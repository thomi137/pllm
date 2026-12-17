//! A training run, started fresh or resumed from a checkpoint: everything
//! `train` needs, assembled in one place so `pllm train` only chooses
//! between the two (M7).

use std::path::Path;

use candle_core::{Device, Result};
use candle_nn::VarMap;
use pllm_tokenizer::Bpe;

use crate::checkpoint::load_run;
use crate::data::{Dataset, VAL_FRACTION};
use crate::train::{TrainSettings, TrainState};
use crate::transformer::{Config, Gpt};
use crate::{load_corpus, new_gpt};

/// The architecture as chosen on the command line: a [`Config`] without
/// `vocab_size`, which only the merge table knows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arch {
    pub block_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub dropout: f32,
}

impl Arch {
    pub fn config(&self, vocab_size: usize) -> Config {
        Config {
            vocab_size,
            block_size: self.block_size,
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_layer: self.n_layer,
            dropout: self.dropout,
        }
    }
}

pub struct Run {
    pub model: Gpt,
    pub varmap: VarMap,
    pub cfg: Config,
    pub bpe: Bpe,
    pub data: Dataset,
    pub settings: TrainSettings,
    pub state: TrainState,
}

impl Run {
    /// A new run: fresh weights, zero moments, step 0.
    pub fn start(
        corpus: &Path,
        merges_file: &Path,
        arch: &Arch,
        settings: TrainSettings,
        device: &Device,
    ) -> Result<Run> {
        let (tokens, bpe) = load_corpus(corpus, merges_file)?;
        let cfg = arch.config(bpe.vocab_size());
        let (model, varmap) = new_gpt(&cfg, device)?;
        let data = Dataset::new(tokens, cfg.vocab_size, VAL_FRACTION);
        let state = TrainState::fresh(&varmap, &settings)?;
        Ok(Run {
            model,
            varmap,
            cfg,
            bpe,
            data,
            settings,
            state,
        })
    }

    /// Continues the run saved in `ckpt_dir`.
    ///
    /// Everything comes from the checkpoint (architecture, merge table,
    /// settings, optimiser, RNG) except the corpus text, which is checked
    /// against the one the run was trained on. `steps` may move the end
    /// of the run; every other setting stays, or "continues to the same
    /// result" would mean nothing.
    pub fn resume(
        corpus: &Path,
        ckpt_dir: &Path,
        steps: Option<usize>,
        device: &Device,
    ) -> Result<Run> {
        let r = load_run(ckpt_dir, device)?;
        let (tokens, _) = load_corpus(corpus, ckpt_dir.join("merges.txt"))?;
        let cfg = *r.ckpt.model.config();
        let data = Dataset::new(tokens, cfg.vocab_size, VAL_FRACTION);

        let found = data.corpus_id();
        if found != r.corpus {
            candle_core::bail!(
                "{} is not the corpus this run was trained on: {} tokens, hash {:016x}; \
                 the checkpoint expects {} tokens, hash {:016x}",
                corpus.display(),
                found.tokens,
                found.hash,
                r.corpus.tokens,
                r.corpus.hash
            );
        }

        let mut settings = r.settings;
        if let Some(steps) = steps {
            settings.steps = steps;
        }
        if r.state.next_step > settings.steps {
            candle_core::bail!(
                "the checkpoint has done steps 0..={}; with --steps {} there is nothing \
                 left to train. Pass a larger --steps to extend the run.",
                r.state.next_step - 1,
                settings.steps
            );
        }

        Ok(Run {
            model: r.ckpt.model,
            varmap: r.ckpt.varmap,
            cfg,
            bpe: r.ckpt.bpe,
            data,
            settings,
            state: r.state,
        })
    }

    /// Parameters in the model.
    pub fn parameters(&self) -> usize {
        self.varmap.all_vars().iter().map(|v| v.elem_count()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpointer;
    use crate::train::train;
    use std::fs;
    use std::ops::ControlFlow;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pllm-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    const ARCH: Arch = Arch {
        block_size: 8,
        n_embd: 16,
        n_head: 2,
        n_layer: 1,
        dropout: 0.0,
    };

    /// A corpus, an untrained merge table (vocab 256), and a run of 6 steps
    /// checkpointed to `dir/ckpt/last`.
    fn trained(dir: &Path) -> (PathBuf, PathBuf) {
        let corpus = dir.join("corpus.txt");
        fs::write(&corpus, "1\tder Hund und die Katze\n".repeat(40)).unwrap();
        let merges = dir.join("merges.txt");
        fs::write(&merges, Bpe::new().to_string_repr()).unwrap();

        let settings = TrainSettings {
            steps: 6,
            eval_every: 3,
            eval_batches: 1,
            batch: 2,
            ..TrainSettings::default()
        };
        let mut run = Run::start(&corpus, &merges, &ARCH, settings, &Device::Cpu).unwrap();
        let out = dir.join("ckpt");
        let ckpt = Checkpointer::new(&out, &run.bpe, &run.settings, run.data.corpus_id());
        train(
            &run.model,
            &run.data,
            &run.settings,
            &mut run.state,
            &Device::Cpu,
            |r, st| {
                ckpt.record(r, st, &run.cfg, &run.varmap)?;
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
        (corpus, out.join("last"))
    }

    #[test]
    fn resume_continues_after_the_saved_step() {
        let dir = scratch("run_resume");
        let (corpus, last) = trained(&dir);
        let run = Run::resume(&corpus, &last, Some(12), &Device::Cpu).unwrap();
        assert_eq!(run.state.next_step, 7);
        assert_eq!(run.settings.steps, 12);
        assert_eq!(
            run.settings.eval_every, 3,
            "other settings come from the checkpoint"
        );
        assert_eq!(run.cfg, ARCH.config(256));
    }

    #[test]
    fn resume_refuses_another_corpus() {
        let dir = scratch("run_other_corpus");
        let (_, last) = trained(&dir);
        let other = dir.join("other.txt");
        fs::write(&other, "1\tder Hund und die Maus\n".repeat(40)).unwrap();
        let err = Run::resume(&other, &last, Some(12), &Device::Cpu)
            .err()
            .unwrap();
        assert!(err.to_string().contains("not the corpus"), "{err}");
    }

    #[test]
    fn resume_refuses_a_finished_run_without_more_steps() {
        let dir = scratch("run_finished");
        let (corpus, last) = trained(&dir);
        assert!(Run::resume(&corpus, &last, None, &Device::Cpu).is_err());
        assert!(Run::resume(&corpus, &last, Some(6), &Device::Cpu).is_err());
        assert!(Run::resume(&corpus, &last, Some(7), &Device::Cpu).is_ok());
    }
}
