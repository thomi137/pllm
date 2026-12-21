//! The training loop, and the settings that are not part of the architecture.
//!
//! Kept apart from `transformer::Config` on purpose: these change from run
//! to run and are not needed to load a checkpoint (design.md D4).

use std::io::Write;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use candle_core::{Device, Result};
use candle_nn::VarMap;

use crate::data::{BatchShape, Dataset, Rng, Split};
use crate::lm::{LanguageModel, Mode, estimate_loss};
use crate::optim::{AdamW, AdamWParams};

/// Everything about a run that is not the model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainSettings {
    /// Optimiser updates in the whole run.
    pub steps: usize,
    /// Peak learning rate for AdamW.
    pub lr: f64,
    /// Linear warmup steps, 0 = none. See [`learning_rate`].
    pub warmup_steps: usize,
    /// Report train and val loss every this many steps, and at the last.
    pub eval_every: usize,
    /// Batches averaged per loss estimate. 20 keeps the noise around
    /// 0.01–0.02 nats (history/m4-transformer.md).
    pub eval_batches: usize,
    /// B: windows per batch. T comes from the model's `block_size`.
    pub batch: usize,
    /// Seed for batch sampling. Not for the weights: candle cannot seed
    /// its CPU RNG (design.md D6).
    pub seed: u64,
}

impl Default for TrainSettings {
    /// The M4 run that beat the bigram: lr 1e-3, 1500 steps, eval every 250,
    /// B = 32, no warmup.
    fn default() -> Self {
        TrainSettings {
            steps: 1500,
            lr: 1e-3,
            warmup_steps: 0,
            eval_every: 250,
            eval_batches: 20,
            batch: 32,
            seed: 1234,
        }
    }
}

/// Train and val loss at one evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Losses {
    pub train: f64,
    pub val: f64,
}

/// What the loop tells its caller: once before the first update, then after
/// every one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// Updates done so far: 0 is the untrained model, `steps` the end.
    pub step: usize,
    /// Updates in the whole run, for a progress bar's length.
    pub steps: usize,
    /// Present only at evaluation steps.
    pub losses: Option<Losses>,
    /// True at an evaluation whose val loss is the lowest of the run so
    /// far, resumes included: the moment to write `best/`.
    pub is_best: bool,
    /// Mean wall time per update so far, loss estimates excluded. 0 before
    /// the first update.
    pub secs_per_step: f64,
}

/// Steps at which the loop measures the loss: every `eval_every`-th, and the
/// last one always, so a run never ends without a final number.
pub fn is_eval_step(step: usize, settings: &TrainSettings) -> bool {
    step % settings.eval_every == 0 || step == settings.steps
}

/// Everything about a run in progress that is not the weights: what a
/// stopped run needs to continue as if it had never stopped (M7).
pub struct TrainState {
    /// AdamW with its moments and update count.
    pub opt: AdamW,
    /// Draws the training batches, and nothing else.
    pub rng: Rng,
    /// Updates done so far. 0 for a fresh run.
    pub step: usize,
    /// Lowest val loss measured so far, so `best/` is only ever replaced by
    /// a better model, across a resume too.
    pub best_val: Option<f64>,
}

impl TrainState {
    /// A run that has not started: zero moments, the seed's first batch.
    pub fn fresh(varmap: &VarMap, settings: &TrainSettings) -> Result<Self> {
        Ok(TrainState {
            opt: AdamW::new(varmap, AdamWParams::default())?,
            rng: Rng::new(settings.seed),
            step: 0,
            best_val: None,
        })
    }
}

/// The generator for the loss estimate at `step`.
///
/// Separate from the training generator on purpose. If evaluation drew from
/// the training sequence, every evaluation would shift which batches the
/// following steps see: changing `eval_every`, or extending a finished run
/// (whose last step was an extra evaluation), would change the training
/// trajectory. Derived from seed and step, it needs no saved state.
pub(crate) fn eval_rng(settings: &TrainSettings, step: usize) -> Rng {
    // Odd multiplier: distinct steps give distinct seeds.
    Rng::new(settings.seed ^ (step as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Trains `model`, whose parameters are `varmap`, on `data`, from wherever
/// `state` stands to `settings.steps`.
///
/// Step k means "after k updates". A fresh run therefore first measures the
/// untrained model as step 0, which should come out near ln V, and then does
/// exactly `settings.steps` updates.
///
/// `on_step` runs after every step and sees a [`StepReport`] and the state
/// after that step. It is where the caller hangs a progress bar and saves
/// checkpoints, so neither needs a loop of its own. Returning
/// `ControlFlow::Break` ends the run after that step, for early stopping.
/// An error from `on_step` (a checkpoint that cannot be written) ends it
/// too, and is returned.
///
/// Returns the last losses measured, `None` only if no evaluation ran.
pub fn train(
    model: &impl LanguageModel,
    data: &Dataset,
    settings: &TrainSettings,
    state: &mut TrainState,
    device: &Device,
    mut on_step: impl FnMut(&StepReport, &TrainState) -> Result<ControlFlow<()>>,
) -> Result<Option<Losses>> {
    let shape = BatchShape {
        batch: settings.batch,
        block: model.block_size(),
    }; // [B, T]

    let mut last = None;
    let mut train_time = Duration::ZERO;
    let resumed_at = state.step;
    // A fresh run starts with step 0, which measures and does not update. A
    // resumed run measured its current step before it stopped.
    let first = if resumed_at == 0 { 0 } else { resumed_at + 1 };
    for step in first..=settings.steps {
        if step > 0 {
            let t0 = Instant::now();
            // step - 1 updates came before this one.
            state.opt.params.lr = learning_rate(step - 1, settings.lr, settings.warmup_steps);
            let (x, y) = data.batch(Split::Train, shape, &mut state.rng, device)?; // [B, T] each
            let loss = model.loss(&x, &y, Mode::Train)?;
            state.opt.backward_step(&loss)?;
            train_time += t0.elapsed();
            state.step = step;
        }

        let mut is_best = false;
        let losses = if is_eval_step(step, settings) {
            let n = settings.eval_batches;
            let mut rng = eval_rng(settings, step);
            let train = estimate_loss(model, data, Split::Train, n, shape, &mut rng, device)?;
            let val = estimate_loss(model, data, Split::Val, n, shape, &mut rng, device)?;
            if state.best_val.is_none_or(|best| val < best) {
                state.best_val = Some(val);
                is_best = true;
            }
            last = Some(Losses { train, val });
            last
        } else {
            None
        };

        let report = StepReport {
            step,
            steps: settings.steps,
            losses,
            is_best,
            // max(1): at step 0 there is no update to divide by yet.
            secs_per_step: train_time.as_secs_f64() / (step - resumed_at).max(1) as f64,
        };
        if on_step(&report, state)?.is_break() {
            break;
        }
    }
    Ok(last)
}

/// First line of a run log: the columns of [`log_line`].
pub const LOG_HEADER: &str = "step,train,val,secs_per_step";

/// One CSV row for a report that carries losses, `None` between evaluations.
///
/// Full precision on purpose: the log is the raw data behind the book's
/// figures, and rounding belongs to whoever draws them.
pub fn log_line(report: &StepReport) -> Option<String> {
    let l = report.losses?;
    Some(format!(
        "{},{},{},{}",
        report.step, l.train, l.val, report.secs_per_step
    ))
}

/// Writes every evaluation of a run to a CSV file (M6), so that a sweep is
/// a loop over `pllm train` and its curves can be drawn afterwards.
///
/// Each row is written and flushed as it comes: an interrupted run keeps
/// everything it measured.
///
/// Without a path it is a log that writes nothing, so the caller records
/// unconditionally instead of branching on whether a log was asked for.
pub struct RunLog {
    file: Option<std::fs::File>,
}

impl RunLog {
    /// Creates (or truncates) `path` and writes the header; `None` logs
    /// nothing.
    pub fn create(path: Option<&std::path::Path>) -> Result<Self> {
        let Some(path) = path else {
            return Ok(RunLog { file: None });
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(candle_core::Error::wrap)?;
        }
        let mut file = std::fs::File::create(path).map_err(candle_core::Error::wrap)?;
        writeln!(file, "{LOG_HEADER}").map_err(candle_core::Error::wrap)?;
        Ok(RunLog { file: Some(file) })
    }

    /// The log for a run in `state`: a new file for a fresh run, the
    /// existing file continued for a resumed one, so a resumed run's log
    /// holds the whole run.
    pub fn for_run(path: Option<&std::path::Path>, state: &TrainState) -> Result<Self> {
        if state.step == 0 {
            return Self::create(path);
        }
        let Some(path) = path else {
            return Ok(RunLog { file: None });
        };
        let exists = path.exists();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(candle_core::Error::wrap)?;
        if !exists {
            writeln!(file, "{LOG_HEADER}").map_err(candle_core::Error::wrap)?;
        }
        Ok(RunLog { file: Some(file) })
    }

    /// Call from `train`'s `on_step`. Does nothing between evaluations.
    pub fn record(&mut self, report: &StepReport) -> Result<()> {
        if let (Some(file), Some(line)) = (&mut self.file, log_line(report)) {
            writeln!(file, "{line}").map_err(candle_core::Error::wrap)?;
            file.flush().map_err(candle_core::Error::wrap)?;
        }
        Ok(())
    }
}

/// Learning rate for the update that follows `step` earlier ones, with an
/// optional linear warmup.
///
/// For the first `warmup_steps` updates the rate climbs linearly from
/// `peak / warmup_steps` to `peak`, then stays there. `warmup_steps = 0`
/// means no warmup: `peak` from the first update on.
///
/// Why warmup exists at all: AdamW divides each update by a running
/// estimate of the gradient's magnitude, and in the first steps that
/// estimate is built from very few samples. A full-size learning rate on top
/// of a noisy estimate can throw the weights somewhere they do not recover
/// from. Post-norm transformers need it to converge; pre-norm at N = 4
/// usually does not. Off by default, so the first measurement is not shaped
/// by it. Switch it on only if the loss actually jumps in the first steps.
pub fn learning_rate(step: usize, peak: f64, warmup_steps: usize) -> f64 {
    if step < warmup_steps {
        // step 0 -> peak / warmup, step warmup-1 -> peak
        peak * (step + 1) as f64 / warmup_steps as f64
    } else {
        peak
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::{Config, Gpt};
    use candle_core::DType;
    use candle_nn::VarBuilder;

    /// A tiny model on the 0 1 0 2 corpus, with its VarMap and data.
    fn toy() -> (Gpt, VarMap, Dataset) {
        let cfg = Config {
            vocab_size: 3,
            block_size: 8,
            n_embd: 16,
            n_head: 2,
            n_layer: 1,
            dropout: 0.0,
        };
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let model = Gpt::new(&cfg, vb).unwrap();
        let tokens: Vec<u32> = [0, 1, 0, 2].iter().copied().cycle().take(400).collect();
        (model, varmap, Dataset::new(tokens, 3, 0.1))
    }

    /// `train` from a fresh state.
    fn run(
        model: &Gpt,
        varmap: &VarMap,
        data: &Dataset,
        settings: &TrainSettings,
        on_step: impl FnMut(&StepReport, &TrainState) -> Result<ControlFlow<()>>,
    ) -> Result<Option<Losses>> {
        let mut state = TrainState::fresh(varmap, settings)?;
        train(model, data, settings, &mut state, &Device::Cpu, on_step)
    }

    fn toy_settings(steps: usize) -> TrainSettings {
        TrainSettings {
            steps,
            lr: 3e-3,
            eval_every: 5,
            eval_batches: 2,
            batch: 4,
            ..TrainSettings::default()
        }
    }

    #[test]
    fn log_has_one_row_per_evaluation() {
        let path = std::env::temp_dir().join(format!("pllm-runlog-{}.csv", std::process::id()));
        let (model, varmap, data) = toy();
        let mut log = RunLog::create(Some(&path)).unwrap();
        run(&model, &varmap, &data, &toy_settings(12), |r, _| {
            log.record(r)?;
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
        drop(log);

        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], LOG_HEADER);
        // Evaluations at 0, 5, 10 and the last step, 12.
        let steps: Vec<&str> = lines[1..]
            .iter()
            .map(|l| l.split(',').next().unwrap())
            .collect();
        assert_eq!(steps, vec!["0", "5", "10", "12"]);
        for l in &lines[1..] {
            let cols: Vec<f64> = l.split(',').map(|c| c.parse().unwrap()).collect();
            assert_eq!(cols.len(), 4);
            assert!(cols[1] > 0.0 && cols[2] > 0.0, "losses are positive: {l}");
        }
    }

    /// The limit of M7, shown rather than claimed: candle draws dropout
    /// masks from its own generator, which cannot be seeded (D6). Two runs
    /// with the same initial weights and the same seed differ as soon as
    /// dropout is on, so a run with dropout cannot be resumed exactly
    /// either. At dropout 0 the same pair is identical.
    #[test]
    fn same_seed_same_weights_differ_only_with_dropout() {
        let losses_of_twins = |dropout: f32| {
            let cfg = Config {
                vocab_size: 3,
                block_size: 8,
                n_embd: 16,
                n_head: 2,
                n_layer: 1,
                dropout,
            };
            let dev = Device::Cpu;
            let (a_vars, b_vars) = (VarMap::new(), VarMap::new());
            let a = Gpt::new(&cfg, VarBuilder::from_varmap(&a_vars, DType::F32, &dev)).unwrap();
            let b = Gpt::new(&cfg, VarBuilder::from_varmap(&b_vars, DType::F32, &dev)).unwrap();
            {
                let from = a_vars.data().lock().unwrap();
                let to = b_vars.data().lock().unwrap();
                for (name, var) in from.iter() {
                    to[name].set(&var.as_tensor().copy().unwrap()).unwrap();
                }
            }
            let (_, _, data) = toy();
            let final_loss = |model: &Gpt, vars: &VarMap| {
                run(model, vars, &data, &toy_settings(10), |_, _| {
                    Ok(ControlFlow::Continue(()))
                })
                .unwrap()
                .unwrap()
            };
            (final_loss(&a, &a_vars), final_loss(&b, &b_vars))
        };

        let (a, b) = losses_of_twins(0.0);
        assert_eq!(a, b, "without dropout the twins must agree");
        let (a, b) = losses_of_twins(0.3);
        assert_ne!(a, b, "with dropout candle's unseeded masks must show");
    }

    #[test]
    fn a_resumed_run_appends_to_its_log() {
        let path =
            std::env::temp_dir().join(format!("pllm-runlog-resume-{}.csv", std::process::id()));
        let (model, varmap, data) = toy();
        let settings = toy_settings(12);
        let mut state = TrainState::fresh(&varmap, &settings).unwrap();
        let mut log = RunLog::for_run(Some(&path), &state).unwrap();
        train(
            &model,
            &data,
            &toy_settings(5),
            &mut state,
            &Device::Cpu,
            |r, _| {
                log.record(r)?;
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
        drop(log);

        let mut log = RunLog::for_run(Some(&path), &state).unwrap();
        train(
            &model,
            &data,
            &settings,
            &mut state,
            &Device::Cpu,
            |r, _| {
                log.record(r)?;
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
        drop(log);

        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let steps: Vec<&str> = text.lines().map(|l| l.split(',').next().unwrap()).collect();
        // One header, then the first part's evaluations (0, 5), then the
        // resumed part's (10, 12).
        assert_eq!(steps, vec!["step", "0", "5", "10", "12"]);
    }

    #[test]
    fn eval_steps_are_every_nth_and_the_last() {
        let s = TrainSettings {
            steps: 12,
            eval_every: 5,
            ..TrainSettings::default()
        };
        let evals: Vec<usize> = (0..=12).filter(|&i| is_eval_step(i, &s)).collect();
        assert_eq!(evals, vec![0, 5, 10, 12]);
    }

    #[test]
    fn train_reports_every_step_and_losses_at_evals_only() {
        let (model, varmap, data) = toy();
        let mut steps = Vec::new();
        let mut evals = Vec::new();
        let last = run(&model, &varmap, &data, &toy_settings(12), |r, _| {
            steps.push(r.step);
            if let Some(l) = r.losses {
                evals.push((r.step, l));
            }
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();

        assert_eq!(steps, (0..=12).collect::<Vec<_>>());
        let at: Vec<usize> = evals.iter().map(|(s, _)| *s).collect();
        assert_eq!(at, vec![0, 5, 10, 12]);
        assert_eq!(last, Some(evals.last().unwrap().1));
    }

    /// Step k is "after k updates": step 0 leaves the weights alone, and N
    /// steps are N updates, not N + 1.
    #[test]
    fn steps_count_updates_and_step_0_is_the_untrained_model() {
        let (model, varmap, data) = toy();
        let weights = || -> Vec<Vec<f32>> {
            let map = varmap.data().lock().unwrap();
            let mut named: Vec<_> = map.iter().collect();
            named.sort_by(|a, b| a.0.cmp(b.0));
            named
                .iter()
                .map(|(_, v)| v.as_tensor().flatten_all().unwrap().to_vec1().unwrap())
                .collect()
        };
        let before = weights();
        let mut updates = Vec::new();
        run(&model, &varmap, &data, &toy_settings(3), |r, st| {
            assert_eq!(r.step, st.step);
            assert_eq!(weights() == before, r.step == 0, "step {}", r.step);
            updates.push(st.opt.t());
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
        assert_eq!(updates, vec![0, 1, 2, 3], "AdamW's own count agrees");
    }

    #[test]
    fn train_lowers_the_loss() {
        // ln 3 = 1.10 is the uniform loss; the bigram floor of 0 1 0 2 is
        // 0.347. 150 steps at lr 3e-3 get well below uniform.
        let (model, varmap, data) = toy();
        let mut first = None;
        let last = run(&model, &varmap, &data, &toy_settings(150), |r, _| {
            if first.is_none() {
                first = r.losses;
            }
            Ok(ControlFlow::Continue(()))
        })
        .unwrap()
        .unwrap();

        let first = first.unwrap();
        assert!(first.train > 0.9, "step 0 should be near ln 3: {first:?}");
        assert!(last.train < 0.6, "no learning: {first:?} -> {last:?}");
    }

    #[test]
    fn break_ends_the_run_after_that_step() {
        let (model, varmap, data) = toy();
        let mut seen = Vec::new();
        run(&model, &varmap, &data, &toy_settings(12), |r, _| {
            seen.push(r.step);
            Ok(if r.step == 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })
        .unwrap();
        assert_eq!(seen, vec![0, 1, 2, 3]);
    }

    #[test]
    fn an_error_from_the_callback_ends_the_run() {
        let (model, varmap, data) = toy();
        let mut calls = 0;
        let out = run(&model, &varmap, &data, &toy_settings(12), |_, _| {
            calls += 1;
            candle_core::bail!("disk full")
        });
        assert!(out.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn no_warmup_is_the_peak_from_the_start() {
        assert_eq!(learning_rate(0, 1e-3, 0), 1e-3);
        assert_eq!(learning_rate(5000, 1e-3, 0), 1e-3);
    }

    #[test]
    fn warmup_climbs_linearly_then_holds() {
        let peak = 1e-3;
        assert!((learning_rate(0, peak, 100) - peak / 100.0).abs() < 1e-12);
        assert!((learning_rate(49, peak, 100) - peak / 2.0).abs() < 1e-12);
        assert_eq!(learning_rate(99, peak, 100), peak);
        assert_eq!(learning_rate(100, peak, 100), peak);
        assert_eq!(learning_rate(3000, peak, 100), peak);
    }
}
