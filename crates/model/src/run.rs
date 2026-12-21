//! A training run, started fresh or resumed from a checkpoint: everything
//! `train` needs, assembled in one place so `pllm train` only chooses
//! between the two (M7). And the n-gram model's counterpart, [`NgramRun`]
//! (M8), which counts instead of training.

use std::path::Path;

use candle_core::{Device, Result};
use candle_nn::VarMap;
use pllm_tokenizer::Bpe;

use crate::checkpoint::{load_run, save_ngram};
use crate::data::{BatchShape, Dataset, Split, VAL_FRACTION};
use crate::lm::estimate_loss;
use crate::ngram::Ngram;
use crate::train::{Losses, TrainSettings, TrainState, eval_rng};
use crate::transformer::{Config, Gpt};
use crate::{encode_file, load_corpus, new_gpt};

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

/// The train and val tokens of a run. With a `val_file` the corpus is all
/// training text and validation is that file; without one, the corpus's last
/// 10% is held out.
fn dataset(tokens: Vec<u32>, val_file: Option<&Path>, bpe: &Bpe) -> Result<Dataset> {
    let vocab = bpe.vocab_size();
    Ok(match val_file {
        Some(path) => Dataset::with_val(tokens, encode_file(path, bpe)?, vocab),
        None => Dataset::new(tokens, vocab, VAL_FRACTION),
    })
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
        val_file: Option<&Path>,
        merges_file: &Path,
        arch: &Arch,
        settings: TrainSettings,
        device: &Device,
    ) -> Result<Run> {
        let (tokens, bpe) = load_corpus(corpus, merges_file)?;
        let cfg = arch.config(bpe.vocab_size());
        let (model, varmap) = new_gpt(&cfg, device)?;
        let data = dataset(tokens, val_file, &bpe)?;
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
    /// settings, optimiser, RNG) except the text, train and val, which is
    /// checked against what the run was trained on. `steps` may move the end
    /// of the run; every other setting stays, or "continues to the same
    /// result" would mean nothing.
    pub fn resume(
        corpus: &Path,
        val_file: Option<&Path>,
        ckpt_dir: &Path,
        steps: Option<usize>,
        device: &Device,
    ) -> Result<Run> {
        let r = load_run(ckpt_dir, device)?;
        let (tokens, _) = load_corpus(corpus, ckpt_dir.join("merges.txt"))?;
        let cfg = *r.ckpt.model.config();
        let data = dataset(tokens, val_file, &r.ckpt.bpe)?;

        let found = data.corpus_id();
        if found != r.corpus {
            candle_core::bail!(
                "{} is not the corpus this run was trained on: {} train / {} val tokens, \
                 hash {:016x}; the checkpoint expects {} / {}, hash {:016x}. A run started \
                 with --val-file needs the same --val-file to resume.",
                corpus.display(),
                found.train_tokens,
                found.val_tokens,
                found.hash,
                r.corpus.train_tokens,
                r.corpus.val_tokens,
                r.corpus.hash
            );
        }

        let mut settings = r.settings;
        if let Some(steps) = steps {
            settings.steps = steps;
        }
        if r.state.step >= settings.steps {
            candle_core::bail!(
                "the checkpoint has done {} steps; with --steps {} there is nothing \
                 left to train. Pass a larger --steps to extend the run.",
                r.state.step,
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

    /// Bytes of validation text. With the token count, it turns a val loss in
    /// nats per token into bits per byte, the unit in which runs on
    /// different corpora or merge tables can be compared
    /// ([`metrics::bits_per_byte`]).
    ///
    /// [`metrics::bits_per_byte`]: crate::metrics::bits_per_byte
    pub fn val_bytes(&self) -> usize {
        self.bpe.byte_len(&self.data.val)
    }

    /// Parameters in the model.
    pub fn parameters(&self) -> usize {
        self.varmap.all_vars().iter().map(|v| v.elem_count()).sum()
    }
}

/// An n-gram model counted from a corpus, and its losses.
pub struct NgramRun {
    pub model: Ngram,
    pub bpe: Bpe,
    pub data: Dataset,
    pub losses: Losses,
}

impl NgramRun {
    /// Counts the n-grams of the training text, then measures train and val
    /// loss exactly as `train` measures a transformer at step 0: the same
    /// `estimate_loss`, the same evaluation batches (same seed, step 0),
    /// windows of `block` tokens. Inside a window, position t is predicted
    /// from tokens up to t, so both models see the same contexts, cut to
    /// n − 1 tokens for the n-gram.
    pub fn count(
        corpus: &Path,
        val_file: Option<&Path>,
        merges_file: &Path,
        order: usize,
        block: usize,
        settings: &TrainSettings,
        device: &Device,
    ) -> Result<NgramRun> {
        let (tokens, bpe) = load_corpus(corpus, merges_file)?;
        let data = dataset(tokens, val_file, &bpe)?;
        let model = Ngram::count(&data.train, bpe.vocab_size(), order)?;

        let shape = BatchShape {
            batch: settings.batch,
            block,
        }; // [B, T]
        let n = settings.eval_batches;
        let mut rng = eval_rng(settings, 0);
        let train = estimate_loss(&model, &data, Split::Train, n, shape, &mut rng, device)?;
        let val = estimate_loss(&model, &data, Split::Val, n, shape, &mut rng, device)?;
        Ok(NgramRun {
            model,
            bpe,
            data,
            losses: Losses { train, val },
        })
    }

    /// Writes the model as a checkpoint of its own kind (D15).
    pub fn save(&self, dir: &Path) -> Result<()> {
        save_ngram(dir, &self.model, &self.bpe, &self.losses)
    }

    /// Bytes of validation text, as [`Run::val_bytes`].
    pub fn val_bytes(&self) -> usize {
        self.bpe.byte_len(&self.data.val)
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
        trained_on(dir, None)
    }

    fn trained_on(dir: &Path, val_file: Option<&Path>) -> (PathBuf, PathBuf) {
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
        let mut run =
            Run::start(&corpus, val_file, &merges, &ARCH, settings, &Device::Cpu).unwrap();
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
        let run = Run::resume(&corpus, None, &last, Some(12), &Device::Cpu).unwrap();
        assert_eq!(run.state.step, 6);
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
        let err = Run::resume(&other, None, &last, Some(12), &Device::Cpu)
            .err()
            .unwrap();
        assert!(err.to_string().contains("not the corpus"), "{err}");
    }

    #[test]
    fn a_val_file_is_the_validation_set_and_nothing_else() {
        let dir = scratch("run_val_file");
        let (corpus, val) = (dir.join("train.txt"), dir.join("val.txt"));
        fs::write(&corpus, "der Hund und die Katze\n".repeat(20)).unwrap();
        fs::write(&val, "ein ganz anderes Buch\n".repeat(5)).unwrap();
        let merges = dir.join("merges.txt");
        fs::write(&merges, Bpe::new().to_string_repr()).unwrap();

        let run = Run::start(
            &corpus,
            Some(&val),
            &merges,
            &ARCH,
            TrainSettings::default(),
            &Device::Cpu,
        )
        .unwrap();
        // The whole corpus trains: no 10% is cut off any more.
        assert_eq!(
            run.bpe.decode(&run.data.train),
            "der Hund und die Katze\n".repeat(20)
        );
        assert_eq!(
            run.bpe.decode(&run.data.val),
            "ein ganz anderes Buch\n".repeat(5)
        );
        assert_eq!(run.val_bytes(), 22 * 5);
    }

    #[test]
    fn resume_needs_the_same_val_file() {
        let dir = scratch("run_resume_val");
        let val = dir.join("val.txt");
        fs::write(&val, "ein ganz anderes Buch\n".repeat(5)).unwrap();
        let (corpus, last) = trained_on(&dir, Some(&val));

        assert!(Run::resume(&corpus, Some(&val), &last, Some(12), &Device::Cpu).is_ok());

        let err = Run::resume(&corpus, None, &last, Some(12), &Device::Cpu)
            .err()
            .unwrap();
        assert!(err.to_string().contains("--val-file"), "{err}");

        fs::write(&val, "ein ganz anderer Buch\n".repeat(5)).unwrap();
        assert!(Run::resume(&corpus, Some(&val), &last, Some(12), &Device::Cpu).is_err());
    }

    #[test]
    fn resume_refuses_a_finished_run_without_more_steps() {
        let dir = scratch("run_finished");
        let (corpus, last) = trained(&dir);
        assert!(Run::resume(&corpus, None, &last, None, &Device::Cpu).is_err());
        assert!(Run::resume(&corpus, None, &last, Some(6), &Device::Cpu).is_err());
        assert!(Run::resume(&corpus, None, &last, Some(7), &Device::Cpu).is_ok());
    }

    #[test]
    fn an_ngram_run_counts_the_training_text_only() {
        let dir = scratch("ngram_run");
        let (corpus, val) = (dir.join("train.txt"), dir.join("val.txt"));
        fs::write(&corpus, "der Hund und die Katze\n".repeat(20)).unwrap();
        fs::write(&val, "ein ganz anderes Buch\n".repeat(5)).unwrap();
        let merges = dir.join("merges.txt");
        fs::write(&merges, Bpe::new().to_string_repr()).unwrap();
        let settings = TrainSettings {
            eval_batches: 2,
            batch: 2,
            ..TrainSettings::default()
        };

        let run =
            NgramRun::count(&corpus, Some(&val), &merges, 3, 8, &settings, &Device::Cpu).unwrap();
        let expected = Ngram::count(&run.data.train, 256, 3).unwrap();
        assert_eq!(run.model.to_rows(), expected.to_rows());
        // The repeated training sentence is easy, the unseen book is not.
        assert!(run.losses.train < 0.5, "{:?}", run.losses);
        assert!(run.losses.val > run.losses.train + 1.0, "{:?}", run.losses);

        let out = dir.join("ckpt");
        run.save(&out).unwrap();
        let loaded = crate::checkpoint::load_any(&out, &Device::Cpu).unwrap();
        assert_eq!(loaded.losses, run.losses);
    }
}
