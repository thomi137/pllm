//! Saving a trained model to disk, loading it back, and continuing its
//! training (design.md D9).
//!
//! A checkpoint is a directory. Three files are the model:
//!
//! ```text
//! config.txt             what fixes the model, plus where in training it was
//! weights.safetensors    every parameter, by name (candle's own format)
//! merges.txt             the merge table it was trained with
//! ```
//!
//! and two more are the run, written by `train` so it can be resumed (M7):
//!
//! ```text
//! train_state.txt        step, RNG state, best val loss, settings, corpus id
//! optimizer.safetensors  AdamW's moments m and v, by parameter name
//! ```
//!
//! `generate` reads only the first three.
//!
//! An n-gram model (M8) is a checkpoint of its own kind, with no weights
//! and no run:
//!
//! ```text
//! config.txt             "pllm ngram v1": V, n and the losses measured
//! counts.safetensors     the n-gram counts, the whole model
//! merges.txt             as above
//! ```
//!
//! The header of `config.txt` says which kind a directory holds;
//! [`load_any`] reads it and is the one place that decides (D15).
//!
//! The merge table travels with the weights because a model is only
//! meaningful with the tokenizer it was trained on: token 700 is whatever
//! merge 444 made, and a different table makes it a different token. The
//! same lesson as `clean()` in M3, one level up.
//!
//! Both `.txt` files are plain `key value` lines under a version header,
//! written and parsed by hand: no serde (CLAUDE.md allowlist), and the
//! files stay readable with `cat`.

use std::fs;
use std::path::Path;

use candle_core::{DType, Device, Result};
use candle_nn::{VarBuilder, VarMap};
use pllm_tokenizer::Bpe;

use crate::data::{CorpusId, Rng};
use crate::lm::{LanguageModel, Mode};
use crate::ngram::Ngram;
use crate::optim::{AdamW, AdamWParams};
use crate::sampling::Sampling;
use crate::train::{Losses, StepReport, TrainSettings, TrainState};
use crate::transformer::{Config, Gpt};

/// First line of every `config.txt`. A changed set of keys gets a new
/// version, so an old checkpoint is rejected instead of misread.
const HEADER: &str = "pllm checkpoint v1";
/// First line of every `train_state.txt`, versioned the same way.
/// v2: `step` counts updates done (v1 counted one more than its label), and
/// the corpus is recorded as separate train and val lengths.
const TRAIN_HEADER: &str = "pllm train-state v2";

/// First line of an n-gram checkpoint's `config.txt`.
const NGRAM_HEADER: &str = "pllm ngram v1";

const CONFIG_FILE: &str = "config.txt";
const COUNTS_FILE: &str = "counts.safetensors";
const WEIGHTS_FILE: &str = "weights.safetensors";
const MERGES_FILE: &str = "merges.txt";
const TRAIN_STATE_FILE: &str = "train_state.txt";
const OPTIMIZER_FILE: &str = "optimizer.safetensors";

/// Where in training a checkpoint was taken. Not part of the architecture
/// (D4): it is there so you know what you loaded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Meta {
    pub step: usize,
    pub losses: Losses,
}

/// Reads `header`, then `key value` lines, and returns the values in the
/// order of `keys`.
///
/// Every key must be present exactly once, and no other key may appear: a
/// typo or a key from a newer format is an error, never a silently ignored
/// line or a default.
fn read_keys<'t>(text: &'t str, header: &str, keys: &[&str]) -> Result<Vec<&'t str>> {
    let mut lines = text.lines();
    match lines.next() {
        Some(h) if h == header => {}
        other => candle_core::bail!("unknown header {other:?}, expected {header:?}"),
    }

    let mut values: Vec<Option<&str>> = vec![None; keys.len()];
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let Some((key, value)) = line.split_once(' ') else {
            candle_core::bail!("line without a value: {line:?}");
        };
        let Some(i) = keys.iter().position(|&k| k == key) else {
            candle_core::bail!("unknown key {key:?}");
        };
        if values[i].is_some() {
            candle_core::bail!("key {key:?} appears twice");
        }
        values[i] = Some(value.trim());
    }

    let mut out = Vec::with_capacity(keys.len());
    for (key, value) in keys.iter().zip(values) {
        match value {
            Some(v) => out.push(v),
            None => candle_core::bail!("key {key:?} is missing"),
        }
    }
    Ok(out)
}

/// One value, parsed by its own type, with the key in the error.
fn parse<T: std::str::FromStr>(key: &str, value: &str) -> Result<T> {
    value
        .parse()
        .map_err(|_| candle_core::Error::Msg(format!("key {key:?}: bad value {value:?}")))
}

/// `config.txt`'s contents: header, then one `key value` line per field.
pub fn config_to_text(cfg: &Config, meta: &Meta) -> String {
    let mut s = format!("{HEADER}\n");
    s.push_str(&format!("vocab_size {}\n", cfg.vocab_size));
    s.push_str(&format!("block_size {}\n", cfg.block_size));
    s.push_str(&format!("n_embd {}\n", cfg.n_embd));
    s.push_str(&format!("n_head {}\n", cfg.n_head));
    s.push_str(&format!("n_layer {}\n", cfg.n_layer));
    s.push_str(&format!("dropout {}\n", cfg.dropout));
    s.push_str(&format!("step {}\n", meta.step));
    s.push_str(&format!("train_loss {}\n", meta.losses.train));
    s.push_str(&format!("val_loss {}\n", meta.losses.val));
    s
}

/// Inverse of [`config_to_text`]. Every key must be present exactly once,
/// and no other key may appear: a typo or a key from a newer format is an
/// error, never a silently ignored line or a default.
pub fn config_from_text(text: &str) -> Result<(Config, Meta)> {
    const KEYS: [&str; 9] = [
        "vocab_size",
        "block_size",
        "n_embd",
        "n_head",
        "n_layer",
        "dropout",
        "step",
        "train_loss",
        "val_loss",
    ];
    let v = read_keys(text, HEADER, &KEYS)?;
    let cfg = Config {
        vocab_size: parse(KEYS[0], v[0])?,
        block_size: parse(KEYS[1], v[1])?,
        n_embd: parse(KEYS[2], v[2])?,
        n_head: parse(KEYS[3], v[3])?,
        n_layer: parse(KEYS[4], v[4])?,
        dropout: parse(KEYS[5], v[5])?,
    };
    cfg.validate()?;
    let meta = Meta {
        step: parse(KEYS[6], v[6])?,
        losses: Losses {
            train: parse(KEYS[7], v[7])?,
            val: parse(KEYS[8], v[8])?,
        },
    };
    Ok((cfg, meta))
}

/// What `train_state.txt` holds: the run around the weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunRecord {
    pub settings: TrainSettings,
    pub adamw: AdamWParams,
    /// Updates done so far.
    pub step: usize,
    /// AdamW's update count; its bias correction depends on it.
    pub adam_t: usize,
    /// The training-batch generator, mid-sequence.
    pub rng_state: u64,
    pub best_val: f64,
    pub corpus: CorpusId,
}

/// `train_state.txt`'s contents. The hash is hex, so it reads as one.
pub fn run_record_to_text(r: &RunRecord) -> String {
    let s = &r.settings;
    let a = &r.adamw;
    let mut t = format!("{TRAIN_HEADER}\n");
    t.push_str(&format!("step {}\n", r.step));
    t.push_str(&format!("adam_t {}\n", r.adam_t));
    t.push_str(&format!("rng_state {}\n", r.rng_state));
    t.push_str(&format!("best_val {}\n", r.best_val));
    t.push_str(&format!("train_tokens {}\n", r.corpus.train_tokens));
    t.push_str(&format!("val_tokens {}\n", r.corpus.val_tokens));
    t.push_str(&format!("corpus_hash {:016x}\n", r.corpus.hash));
    t.push_str(&format!("steps {}\n", s.steps));
    t.push_str(&format!("lr {}\n", s.lr));
    t.push_str(&format!("warmup_steps {}\n", s.warmup_steps));
    t.push_str(&format!("eval_every {}\n", s.eval_every));
    t.push_str(&format!("eval_batches {}\n", s.eval_batches));
    t.push_str(&format!("batch {}\n", s.batch));
    t.push_str(&format!("seed {}\n", s.seed));
    t.push_str(&format!("beta1 {}\n", a.beta1));
    t.push_str(&format!("beta2 {}\n", a.beta2));
    t.push_str(&format!("eps {}\n", a.eps));
    t.push_str(&format!("weight_decay {}\n", a.weight_decay));
    t
}

/// Inverse of [`run_record_to_text`], as strict as [`config_from_text`].
pub fn run_record_from_text(text: &str) -> Result<RunRecord> {
    const KEYS: [&str; 18] = [
        "step",
        "adam_t",
        "rng_state",
        "best_val",
        "train_tokens",
        "val_tokens",
        "corpus_hash",
        "steps",
        "lr",
        "warmup_steps",
        "eval_every",
        "eval_batches",
        "batch",
        "seed",
        "beta1",
        "beta2",
        "eps",
        "weight_decay",
    ];
    let v = read_keys(text, TRAIN_HEADER, &KEYS)?;
    let hash = u64::from_str_radix(v[6], 16).map_err(|_| {
        candle_core::Error::Msg(format!("key \"corpus_hash\": bad value {:?}", v[6]))
    })?;
    Ok(RunRecord {
        step: parse(KEYS[0], v[0])?,
        adam_t: parse(KEYS[1], v[1])?,
        rng_state: parse(KEYS[2], v[2])?,
        best_val: parse(KEYS[3], v[3])?,
        corpus: CorpusId {
            train_tokens: parse(KEYS[4], v[4])?,
            val_tokens: parse(KEYS[5], v[5])?,
            hash,
        },
        settings: TrainSettings {
            steps: parse(KEYS[7], v[7])?,
            lr: parse(KEYS[8], v[8])?,
            warmup_steps: parse(KEYS[9], v[9])?,
            eval_every: parse(KEYS[10], v[10])?,
            eval_batches: parse(KEYS[11], v[11])?,
            batch: parse(KEYS[12], v[12])?,
            seed: parse(KEYS[13], v[13])?,
        },
        adamw: AdamWParams {
            // Set from the schedule before every step, so not stored.
            lr: 0.0,
            beta1: parse(KEYS[14], v[14])?,
            beta2: parse(KEYS[15], v[15])?,
            eps: parse(KEYS[16], v[16])?,
            weight_decay: parse(KEYS[17], v[17])?,
        },
    })
}

/// Writes the model's three files, creating the directory if needed.
pub fn save(dir: &Path, cfg: &Config, varmap: &VarMap, bpe: &Bpe, meta: &Meta) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join(CONFIG_FILE), config_to_text(cfg, meta))?;
    fs::write(dir.join(MERGES_FILE), bpe.to_string_repr())?;
    varmap.save(dir.join(WEIGHTS_FILE))
}

/// Writes the run's two files next to the model's.
pub fn save_run(
    dir: &Path,
    state: &TrainState,
    settings: &TrainSettings,
    corpus: CorpusId,
) -> Result<()> {
    let Some(best_val) = state.best_val else {
        candle_core::bail!("no evaluation yet: a run is only saved at an evaluation");
    };
    let record = RunRecord {
        settings: *settings,
        adamw: state.opt.params,
        step: state.step,
        adam_t: state.opt.t(),
        rng_state: state.rng.state(),
        best_val,
        corpus,
    };
    fs::create_dir_all(dir)?;
    fs::write(dir.join(TRAIN_STATE_FILE), run_record_to_text(&record))?;
    state.opt.save_moments(&dir.join(OPTIMIZER_FILE))
}

/// A model loaded from disk, with what it needs to be used.
pub struct Checkpoint {
    pub model: Gpt,
    /// Owns the weights `model` reads. Kept so the model stays trainable.
    pub varmap: VarMap,
    pub bpe: Bpe,
    pub meta: Meta,
}

/// Loads a checkpoint directory's model.
///
/// The config comes from the file, never from the caller (D4): the weight
/// shapes are whatever it says. The model is built empty from it, then
/// every parameter is overwritten from the weights file. A parameter
/// missing from the file, or of a different shape, is an error.
pub fn load(dir: &Path, device: &Device) -> Result<Checkpoint> {
    let (cfg, meta) = config_from_text(&read(&dir.join(CONFIG_FILE))?)?;

    let bpe = read_merges(dir, cfg.vocab_size)?;

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = Gpt::new(&cfg, vb)?;
    varmap.load(dir.join(WEIGHTS_FILE))?;

    Ok(Checkpoint {
        model,
        varmap,
        bpe,
        meta,
    })
}

/// A checkpoint loaded to continue training: the model, and the run.
pub struct Resumed {
    pub ckpt: Checkpoint,
    pub state: TrainState,
    pub settings: TrainSettings,
    /// The corpus the run was trained on, to check against.
    pub corpus: CorpusId,
}

/// Loads a checkpoint with its run state, ready for `train` to continue.
///
/// The optimiser is rebuilt over the loaded weights, then its moments and
/// update count are restored: the weights alone are not the training state.
pub fn load_run(dir: &Path, device: &Device) -> Result<Resumed> {
    let ckpt = load(dir, device)?;
    let record = run_record_from_text(&read(&dir.join(TRAIN_STATE_FILE))?)?;

    let mut opt = AdamW::new(&ckpt.varmap, record.adamw)?;
    opt.load_moments(&dir.join(OPTIMIZER_FILE), record.adam_t, device)?;
    let Some(rng) = Rng::from_state(record.rng_state) else {
        candle_core::bail!("{TRAIN_STATE_FILE}: rng_state 0 is not a state xorshift can be in");
    };
    let state = TrainState {
        opt,
        rng,
        step: record.step,
        best_val: Some(record.best_val),
    };
    Ok(Resumed {
        ckpt,
        state,
        settings: record.settings,
        corpus: record.corpus,
    })
}

/// `fs::read_to_string`, with the path in the error: "No such file" alone
/// does not say which checkpoint was wrong.
fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path)
        .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", path.display())))
}

/// Saves during training: `last/` at every evaluation, `best/` only when
/// the val loss reaches a new minimum (`StepReport::is_best`). Both carry
/// the run state, so either can be resumed.
///
/// The last checkpoint is not always the best one: M3's val loss rose again
/// after step 1500. `best/` keeps the minimum without stopping the run.
pub struct Checkpointer<'a> {
    dir: &'a Path,
    bpe: &'a Bpe,
    settings: &'a TrainSettings,
    corpus: CorpusId,
}

impl<'a> Checkpointer<'a> {
    pub fn new(dir: &'a Path, bpe: &'a Bpe, settings: &'a TrainSettings, corpus: CorpusId) -> Self {
        Checkpointer {
            dir,
            bpe,
            settings,
            corpus,
        }
    }

    /// Call from `train`'s `on_step`. Does nothing between evaluations.
    pub fn record(
        &self,
        report: &StepReport,
        state: &TrainState,
        cfg: &Config,
        varmap: &VarMap,
    ) -> Result<()> {
        let Some(losses) = report.losses else {
            return Ok(());
        };
        let meta = Meta {
            step: report.step,
            losses,
        };
        let mut targets = vec![self.dir.join("last")];
        if report.is_best {
            targets.push(self.dir.join("best"));
        }
        for dir in targets {
            save(&dir, cfg, varmap, self.bpe, &meta)?;
            save_run(&dir, state, self.settings, self.corpus)?;
        }
        Ok(())
    }
}

/// `config.txt` of an n-gram checkpoint.
pub fn ngram_config_to_text(model: &Ngram, losses: &Losses) -> String {
    let mut s = format!("{NGRAM_HEADER}\n");
    s.push_str(&format!("vocab_size {}\n", model.vocab_size()));
    s.push_str(&format!("order {}\n", model.order()));
    s.push_str(&format!("train_loss {}\n", losses.train));
    s.push_str(&format!("val_loss {}\n", losses.val));
    s
}

/// Inverse of [`ngram_config_to_text`]: `(V, n, losses)`.
pub fn ngram_config_from_text(text: &str) -> Result<(usize, usize, Losses)> {
    const KEYS: [&str; 4] = ["vocab_size", "order", "train_loss", "val_loss"];
    let v = read_keys(text, NGRAM_HEADER, &KEYS)?;
    let losses = Losses {
        train: parse(KEYS[2], v[2])?,
        val: parse(KEYS[3], v[3])?,
    };
    Ok((parse(KEYS[0], v[0])?, parse(KEYS[1], v[1])?, losses))
}

/// Writes an n-gram model: its config, its counts and its merge table.
///
/// The counts are two u32 tensors, `ngrams` `[N, n]` (tokens, oldest
/// first) and `counts` `[N]`. Everything else the model uses (lower orders,
/// continuation counts, discounts) is derived from them on load.
pub fn save_ngram(dir: &Path, model: &Ngram, bpe: &Bpe, losses: &Losses) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join(CONFIG_FILE), ngram_config_to_text(model, losses))?;
    fs::write(dir.join(MERGES_FILE), bpe.to_string_repr())?;
    let (grams, counts) = model.to_rows();
    let n = counts.len();
    let tensors = std::collections::HashMap::from([
        (
            "ngrams".to_string(),
            candle_core::Tensor::from_vec(grams, (n, model.order()), &Device::Cpu)?, // [N, n]
        ),
        (
            "counts".to_string(),
            candle_core::Tensor::from_vec(counts, n, &Device::Cpu)?, // [N]
        ),
    ]);
    candle_core::safetensors::save(&tensors, dir.join(COUNTS_FILE))
}

/// Loads an n-gram checkpoint: the model, its merge table and its losses.
pub fn load_ngram(dir: &Path) -> Result<(Ngram, Bpe, Losses)> {
    let (vocab, order, losses) = ngram_config_from_text(&read(&dir.join(CONFIG_FILE))?)?;
    let bpe = read_merges(dir, vocab)?;
    let tensors = candle_core::safetensors::load(dir.join(COUNTS_FILE), &Device::Cpu)?;
    let get = |name: &str| {
        tensors
            .get(name)
            .ok_or_else(|| candle_core::Error::Msg(format!("{COUNTS_FILE}: no tensor {name:?}")))
    };
    let grams: Vec<u32> = get("ngrams")?.flatten_all()?.to_vec1()?;
    let counts: Vec<u32> = get("counts")?.to_vec1()?;
    Ok((
        Ngram::from_rows(vocab, order, &grams, &counts)?,
        bpe,
        losses,
    ))
}

/// The merge table of a checkpoint, checked against the vocabulary its
/// config names.
fn read_merges(dir: &Path, vocab: usize) -> Result<Bpe> {
    let bpe = Bpe::from_string_repr(&read(&dir.join(MERGES_FILE))?)
        .map_err(|e| candle_core::Error::Msg(format!("{MERGES_FILE}: {e}")))?;
    if bpe.vocab_size() != vocab {
        candle_core::bail!(
            "{MERGES_FILE} gives vocab {}, config says {vocab}: not the table this model was trained with",
            bpe.vocab_size()
        );
    }
    Ok(bpe)
}

/// Any model a checkpoint can hold. `generate` needs only the
/// [`LanguageModel`] contract, so it does not care which.
pub enum AnyModel {
    Transformer(Gpt),
    Ngram(Ngram),
}

impl LanguageModel for AnyModel {
    fn forward(&self, idx: &candle_core::Tensor, mode: Mode) -> Result<candle_core::Tensor> {
        match self {
            AnyModel::Transformer(m) => m.forward(idx, mode),
            AnyModel::Ngram(m) => m.forward(idx, mode),
        }
    }

    fn block_size(&self) -> usize {
        match self {
            AnyModel::Transformer(m) => m.block_size(),
            AnyModel::Ngram(m) => m.block_size(),
        }
    }
}

/// A checkpoint of either kind, loaded to generate from.
pub struct Loaded {
    pub model: AnyModel,
    pub bpe: Bpe,
    /// Losses when it was saved.
    pub losses: Losses,
    /// Updates done, for a transformer. An n-gram model has none.
    pub step: Option<usize>,
}

impl Loaded {
    /// One line on what was loaded, e.g. "transformer, step 9500, val 3.4562".
    pub fn describe(&self) -> String {
        match (&self.model, self.step) {
            (AnyModel::Ngram(m), _) => {
                format!("{}-gram model, val {:.4}", m.order(), self.losses.val)
            }
            (AnyModel::Transformer(_), step) => format!(
                "transformer, step {}, val {:.4}",
                step.unwrap_or(0),
                self.losses.val
            ),
        }
    }
}

/// Loads a checkpoint of whichever kind `config.txt`'s header names.
pub fn load_any(dir: &Path, device: &Device) -> Result<Loaded> {
    let text = read(&dir.join(CONFIG_FILE))?;
    match text.lines().next() {
        Some(HEADER) => {
            let ckpt = load(dir, device)?;
            Ok(Loaded {
                model: AnyModel::Transformer(ckpt.model),
                bpe: ckpt.bpe,
                losses: ckpt.meta.losses,
                step: Some(ckpt.meta.step),
            })
        }
        Some(NGRAM_HEADER) => {
            let (model, bpe, losses) = load_ngram(dir)?;
            Ok(Loaded {
                model: AnyModel::Ngram(model),
                bpe,
                losses,
                step: None,
            })
        }
        other => candle_core::bail!(
            "{}: unknown checkpoint kind {other:?}, expected {HEADER:?} or {NGRAM_HEADER:?}",
            dir.join(CONFIG_FILE).display()
        ),
    }
}

/// Continues `prompt` by `new_tokens` tokens and returns the whole text.
///
/// The prompt is encoded with the checkpoint's own merge table, `bpe`. An
/// empty prompt is an error: there is no token to continue from. `sampling`
/// is checked by `generate` ([`Sampling::validate`]).
pub fn generate_text(
    model: &impl LanguageModel,
    bpe: &Bpe,
    prompt: &str,
    new_tokens: usize,
    sampling: &Sampling,
    seed: u64,
    device: &Device,
) -> Result<String> {
    if prompt.is_empty() {
        candle_core::bail!("the prompt is empty: there is no token to continue from");
    }
    let ids = bpe.encode(prompt);
    let mut rng = crate::data::Rng::new(seed);
    let out = model.generate(&ids, new_tokens, sampling, &mut rng, device)?;
    Ok(bpe.decode(&out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::Mode;
    use candle_core::Tensor;
    use std::path::PathBuf;

    fn cfg() -> Config {
        Config {
            vocab_size: 260,
            block_size: 8,
            n_embd: 16,
            n_head: 2,
            n_layer: 2,
            dropout: 0.1,
        }
    }

    fn meta() -> Meta {
        Meta {
            step: 250,
            losses: Losses {
                train: 3.6987,
                val: 3.9262,
            },
        }
    }

    /// A merge table with exactly 4 merges: vocab 260, as `cfg()` says.
    fn bpe() -> Bpe {
        Bpe::from_corpus(&"der die das ".repeat(20), 4, false)
    }

    /// A fresh directory under the system temp dir, emptied first. The
    /// process id keeps two concurrent `cargo test` runs apart.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pllm-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn new_model(cfg: &Config) -> (Gpt, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Gpt::new(cfg, vb).unwrap(), varmap)
    }

    #[test]
    fn config_text_round_trips() {
        let text = config_to_text(&cfg(), &meta());
        assert!(text.starts_with("pllm checkpoint v1\n"));
        let (c, m) = config_from_text(&text).unwrap();
        assert_eq!(c, cfg());
        assert_eq!(m, meta());
    }

    #[test]
    fn config_text_rejects_what_it_did_not_write() {
        let good = config_to_text(&cfg(), &meta());
        let cases = [
            ("wrong header", good.replace("v1", "v2")),
            ("missing key", good.replace("block_size 8\n", "")),
            ("unknown key", format!("{good}n_kv_head 2\n")),
            ("duplicate key", format!("{good}n_layer 4\n")),
            ("bad value", good.replace("n_embd 16", "n_embd sixteen")),
            ("no value", good.replace("n_embd 16", "n_embd")),
            ("invalid config", good.replace("n_head 2", "n_head 3")),
        ];
        for (what, text) in cases {
            assert!(config_from_text(&text).is_err(), "{what} was accepted");
        }
    }

    #[test]
    fn saved_and_loaded_model_is_the_same_model() {
        let dir = scratch("ckpt_round_trip");
        let cfg = cfg();
        let (model, varmap) = new_model(&cfg);
        save(&dir, &cfg, &varmap, &bpe(), &meta()).unwrap();
        let ckpt = load(&dir, &Device::Cpu).unwrap();

        assert_eq!(*ckpt.model.config(), cfg);
        assert_eq!(ckpt.meta, meta());
        assert_eq!(ckpt.bpe.to_string_repr(), bpe().to_string_repr());

        // Identical logits, to the bit.
        let idx = Tensor::new(&[[1u32, 7, 42, 259, 3]], &Device::Cpu).unwrap(); // [1, T]
        let a: Vec<f32> = model
            .forward(&idx, Mode::Eval)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let b: Vec<f32> = ckpt
            .model
            .forward(&idx, Mode::Eval)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_eq!(a, b);

        // And identical text at the same seed: the M5 definition of done.
        let fresh = Checkpoint {
            model,
            varmap,
            bpe: bpe(),
            meta: meta(),
        };
        let x = generate_text(
            &fresh.model,
            &fresh.bpe,
            "der",
            30,
            &Sampling::default(),
            7,
            &Device::Cpu,
        )
        .unwrap();
        let y = generate_text(
            &ckpt.model,
            &ckpt.bpe,
            "der",
            30,
            &Sampling::default(),
            7,
            &Device::Cpu,
        )
        .unwrap();
        assert_eq!(x, y);
        // Not trivially equal: a different seed gives different text.
        let z = generate_text(
            &ckpt.model,
            &ckpt.bpe,
            "der",
            30,
            &Sampling::default(),
            8,
            &Device::Cpu,
        )
        .unwrap();
        assert_ne!(y, z);
    }

    #[test]
    fn load_rejects_a_foreign_merge_table() {
        let dir = scratch("ckpt_foreign_merges");
        let cfg = cfg();
        let (_model, varmap) = new_model(&cfg);
        save(&dir, &cfg, &varmap, &bpe(), &meta()).unwrap();

        let other = Bpe::from_corpus(&"der die das ".repeat(20), 5, false); // vocab 261
        fs::write(dir.join(MERGES_FILE), other.to_string_repr()).unwrap();
        assert!(load(&dir, &Device::Cpu).is_err());
    }

    #[test]
    fn load_rejects_weights_of_another_shape() {
        // config.txt says block_size 8; the weights come from block_size 16.
        // The position table [16, C] cannot go into [8, C].
        let dir = scratch("ckpt_wrong_shape");
        let cfg = cfg();
        let (_model, varmap) = new_model(&cfg);
        save(&dir, &cfg, &varmap, &bpe(), &meta()).unwrap();

        let bigger = Config {
            block_size: 16,
            ..cfg
        };
        let (_model, other) = new_model(&bigger);
        other.save(dir.join(WEIGHTS_FILE)).unwrap();
        assert!(load(&dir, &Device::Cpu).is_err());
    }

    fn toy_data() -> crate::data::Dataset {
        // 0 1 0 2, in ids the 260-token vocab has.
        let tokens: Vec<u32> = [0, 1, 0, 2].iter().copied().cycle().take(400).collect();
        crate::data::Dataset::new(tokens, 260, 0.1)
    }

    fn run_record() -> RunRecord {
        RunRecord {
            settings: TrainSettings::default(),
            adamw: AdamWParams {
                lr: 0.0,
                ..AdamWParams::default()
            },
            step: 250,
            adam_t: 250,
            rng_state: 0x1234_5678_9abc_def1,
            best_val: 3.9262,
            corpus: CorpusId {
                train_tokens: 3_748_245,
                val_tokens: 416_472,
                hash: 0x00a3_f1c9_e4b7_d205,
            },
        }
    }

    #[test]
    fn run_record_round_trips() {
        let text = run_record_to_text(&run_record());
        assert!(text.starts_with("pllm train-state v2\n"));
        assert!(
            text.contains("corpus_hash 00a3f1c9e4b7d205\n"),
            "hash is 16 hex digits: {text}"
        );
        assert_eq!(run_record_from_text(&text).unwrap(), run_record());
    }

    #[test]
    fn run_record_rejects_what_it_did_not_write() {
        let good = run_record_to_text(&run_record());
        let cases = [
            (
                "wrong header",
                good.replace("train-state v2", "train-state v1"),
            ),
            ("missing key", good.replace("adam_t 250\n", "")),
            ("unknown key", format!("{good}momentum 0.9\n")),
            ("duplicate key", format!("{good}seed 7\n")),
            ("bad hash", good.replace("00a3f1c9e4b7d205", "not-hex")),
        ];
        for (what, text) in cases {
            assert!(run_record_from_text(&text).is_err(), "{what} was accepted");
        }
    }

    #[test]
    fn checkpointer_keeps_last_and_best_apart() {
        let dir = scratch("ckpt_last_best");
        let cfg = cfg();
        let (_model, varmap) = new_model(&cfg);
        let bpe = bpe();
        let settings = TrainSettings::default();
        let corpus = toy_data().corpus_id();
        let ckpt = Checkpointer::new(&dir, &bpe, &settings, corpus);
        let mut state = TrainState::fresh(&varmap, &settings).unwrap();
        state.best_val = Some(4.0);

        let at = |step: usize, val: Option<f64>, is_best: bool| StepReport {
            step,
            steps: 1000,
            losses: val.map(|val| Losses { train: 1.0, val }),
            is_best,
            secs_per_step: 0.1,
        };
        let step_of = |sub: &str| {
            let text = fs::read_to_string(dir.join(sub).join(CONFIG_FILE)).unwrap();
            config_from_text(&text).unwrap().1.step
        };

        ckpt.record(&at(1, None, false), &state, &cfg, &varmap)
            .unwrap();
        assert!(!dir.exists(), "a step without losses must write nothing");

        ckpt.record(&at(250, Some(4.0), true), &state, &cfg, &varmap)
            .unwrap();
        assert_eq!((step_of("last"), step_of("best")), (250, 250));

        ckpt.record(&at(500, Some(4.2), false), &state, &cfg, &varmap)
            .unwrap();
        assert_eq!((step_of("last"), step_of("best")), (500, 250));

        ckpt.record(&at(750, Some(3.9), true), &state, &cfg, &varmap)
            .unwrap();
        assert_eq!((step_of("last"), step_of("best")), (750, 750));

        // Both carry a run that can be resumed.
        for sub in ["last", "best"] {
            assert!(dir.join(sub).join(TRAIN_STATE_FILE).exists());
            assert!(dir.join(sub).join(OPTIMIZER_FILE).exists());
        }
    }

    /// Weights of a VarMap, sorted by name.
    fn weights(varmap: &VarMap) -> Vec<(String, Vec<f32>)> {
        let data = varmap.data().lock().unwrap();
        let mut out: Vec<(String, Vec<f32>)> = data
            .iter()
            .map(|(n, v)| {
                (
                    n.clone(),
                    v.as_tensor().flatten_all().unwrap().to_vec1().unwrap(),
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// The M7 definition of done: N steps, stop, resume from disk to 2N
    /// gives the same weights as 2N without stopping.
    ///
    /// N = 10 with eval_every = 4: the stopped run evaluates at 10 because
    /// it is its last step, the straight run does not. Evaluation draws
    /// from its own generator, so that extra evaluation must not shift the
    /// training batches.
    #[test]
    fn resumed_run_ends_where_an_unstopped_run_ends() {
        use std::ops::ControlFlow;
        let dir = scratch("ckpt_resume");
        let cfg = Config {
            dropout: 0.0,
            ..cfg()
        };
        let data = toy_data();
        let bpe = bpe();
        let n = 10;
        let settings = |steps| TrainSettings {
            steps,
            lr: 3e-3,
            eval_every: 4,
            eval_batches: 2,
            batch: 4,
            ..TrainSettings::default()
        };

        // Two models with the same initial weights (candle cannot seed).
        let (straight_model, straight_vars) = new_model(&cfg);
        let (stopped_model, stopped_vars) = new_model(&cfg);
        {
            let from = straight_vars.data().lock().unwrap();
            let to = stopped_vars.data().lock().unwrap();
            for (name, var) in from.iter() {
                to[name].set(&var.as_tensor().copy().unwrap()).unwrap();
            }
        }

        // Straight through to 2N.
        let long = settings(2 * n);
        let mut state = TrainState::fresh(&straight_vars, &long).unwrap();
        crate::train::train(
            &straight_model,
            &data,
            &long,
            &mut state,
            &Device::Cpu,
            |_, _| Ok(ControlFlow::Continue(())),
        )
        .unwrap();

        // N steps, checkpointed, then dropped entirely.
        let short = settings(n);
        let mut state = TrainState::fresh(&stopped_vars, &short).unwrap();
        let ckpt = Checkpointer::new(&dir, &bpe, &short, data.corpus_id());
        crate::train::train(
            &stopped_model,
            &data,
            &short,
            &mut state,
            &Device::Cpu,
            |r, st| {
                ckpt.record(r, st, &cfg, &stopped_vars)?;
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
        drop((stopped_model, stopped_vars, state));

        // Resumed from disk, extended to 2N.
        let mut resumed = load_run(&dir.join("last"), &Device::Cpu).unwrap();
        assert_eq!(resumed.state.step, n);
        assert_eq!(resumed.corpus, data.corpus_id());
        resumed.settings.steps = 2 * n;
        crate::train::train(
            &resumed.ckpt.model,
            &data,
            &resumed.settings,
            &mut resumed.state,
            &Device::Cpu,
            |_, _| Ok(ControlFlow::Continue(())),
        )
        .unwrap();

        assert_eq!(weights(&resumed.ckpt.varmap), weights(&straight_vars));
    }

    #[test]
    fn generate_text_rejects_an_empty_prompt_and_a_negative_temperature() {
        let cfg = cfg();
        let (model, varmap) = new_model(&cfg);
        let ckpt = Checkpoint {
            model,
            varmap,
            bpe: bpe(),
            meta: meta(),
        };
        assert!(
            generate_text(
                &ckpt.model,
                &ckpt.bpe,
                "",
                5,
                &Sampling::default(),
                1,
                &Device::Cpu
            )
            .is_err()
        );
        assert!(
            generate_text(
                &ckpt.model,
                &ckpt.bpe,
                "der",
                5,
                &Sampling::with_temperature(-1.0),
                1,
                &Device::Cpu
            )
            .is_err()
        );
    }

    /// A 3-gram model over the vocabulary of `bpe()`, on a short text.
    fn ngram() -> Ngram {
        let mut tokens = Vec::new();
        for i in 0..400u32 {
            tokens.push((i * 7 + i / 3) % 50 + 200);
        }
        Ngram::count(&tokens, bpe().vocab_size(), 3).unwrap()
    }

    fn losses() -> Losses {
        Losses {
            train: 1.25,
            val: 2.5,
        }
    }

    #[test]
    fn ngram_config_text_round_trips_and_is_strict() {
        let m = ngram();
        let text = ngram_config_to_text(&m, &losses());
        assert!(text.starts_with("pllm ngram v1\n"));
        assert_eq!(
            ngram_config_from_text(&text).unwrap(),
            (m.vocab_size(), 3, losses())
        );
        for bad in [
            text.replace("ngram v1", "ngram v2"),
            text.replace("order 3\n", ""),
            format!("{text}order 4\n"),
            text.replace("order 3", "order three"),
        ] {
            assert!(ngram_config_from_text(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_saved_ngram_model_loads_as_the_same_model() {
        let dir = scratch("ngram_round_trip");
        let m = ngram();
        save_ngram(&dir, &m, &bpe(), &losses()).unwrap();
        let loaded = load_any(&dir, &Device::Cpu).unwrap();
        assert_eq!(loaded.losses, losses());
        assert_eq!(loaded.step, None);
        assert_eq!(loaded.describe(), "3-gram model, val 2.5000");
        let AnyModel::Ngram(back) = &loaded.model else {
            panic!("loaded as a transformer");
        };
        assert_eq!(back.to_rows(), m.to_rows());
        assert_eq!(back.probs(&[207, 214]), m.probs(&[207, 214]));

        // Same text at the same seed, through the shared generate.
        let s = Sampling::default();
        let x = generate_text(&m, &bpe(), "der", 20, &s, 3, &Device::Cpu).unwrap();
        let y = generate_text(&loaded.model, &loaded.bpe, "der", 20, &s, 3, &Device::Cpu).unwrap();
        assert_eq!(x, y);
    }

    #[test]
    fn load_any_tells_the_kinds_apart_by_the_header() {
        let gpt_dir = scratch("any_transformer");
        let (_, varmap) = new_model(&cfg());
        save(&gpt_dir, &cfg(), &varmap, &bpe(), &meta()).unwrap();
        let loaded = load_any(&gpt_dir, &Device::Cpu).unwrap();
        assert!(matches!(loaded.model, AnyModel::Transformer(_)));
        assert_eq!(loaded.step, Some(250));
        assert!(loaded.describe().starts_with("transformer, step 250"));

        let odd = scratch("any_unknown");
        fs::create_dir_all(&odd).unwrap();
        fs::write(odd.join(CONFIG_FILE), "pllm lstm v1\n").unwrap();
        let err = load_any(&odd, &Device::Cpu).err().unwrap().to_string();
        assert!(err.contains("unknown checkpoint kind"), "{err}");
    }

    #[test]
    fn an_ngram_checkpoint_with_another_merge_table_is_refused() {
        let dir = scratch("ngram_foreign_merges");
        save_ngram(&dir, &ngram(), &bpe(), &losses()).unwrap();
        fs::write(dir.join(MERGES_FILE), Bpe::new().to_string_repr()).unwrap();
        assert!(load_any(&dir, &Device::Cpu).is_err());
    }
}
