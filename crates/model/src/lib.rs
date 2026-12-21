//! Tensors, training loop, and the models that run in it.
//!
//! M3 is the bigram: the loop matters, the model does not. M4 replaces the
//! model and keeps the loop. M8 adds a model without a loop: the n-gram
//! counts instead of training, and is measured by the same code.

pub mod bigram;
pub mod checkpoint;
pub mod data;
pub mod lm;
pub mod metrics;
pub mod ngram;
pub mod optim;
pub mod run;
pub mod sampling;
pub mod train;
pub mod transformer;

pub use bigram::BigramModel;
pub use candle_core::Device;
pub use candle_nn::VarMap;
pub use checkpoint::{AnyModel, Checkpoint, Checkpointer, Loaded, generate_text, load_any};
pub use data::{Dataset, Rng, Split, VAL_FRACTION};
pub use lm::{LanguageModel, Mode, estimate_loss};
pub use ngram::Ngram;
pub use run::{Arch, NgramRun, Run};
pub use sampling::Sampling;
pub use train::{Losses, RunLog, StepReport, TrainSettings, TrainState, train};
pub use transformer::{Config, Gpt};

use candle_core::{DType, Result};
use candle_nn::VarBuilder;
use pllm_tokenizer::{Bpe, clean};
use std::fs;
use std::path::Path;

/// Reads a corpus and a saved merge table, and tokenizes one with the other.
///
/// The tokenizer is trained separately (M1) and only loaded here — training it
/// per run would make every experiment's vocabulary different.
pub fn load_corpus(
    corpus_path: impl AsRef<Path>,
    merges_path: impl AsRef<Path>,
) -> Result<(Vec<u32>, Bpe)> {
    let table = fs::read_to_string(merges_path).map_err(candle_core::Error::wrap)?;
    let bpe = Bpe::from_string_repr(&table)
        .map_err(|e| candle_core::Error::Msg(format!("merge table: {e}")))?;

    Ok((encode_file(corpus_path.as_ref(), &bpe)?, bpe))
}

/// Reads a text file, cleans it and tokenizes it with `bpe`: the one way
/// text becomes training or validation tokens, so both see the same
/// cleaning.
pub fn encode_file(path: &Path, bpe: &Bpe) -> Result<Vec<u32>> {
    let raw = fs::read_to_string(path)
        .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", path.display())))?;
    Ok(bpe.encode(&clean(&raw)))
}

/// A freshly initialised transformer and the `VarMap` that owns its
/// weights. The VarMap is what the optimiser updates and what a checkpoint
/// saves; the model only reads from it.
pub fn new_gpt(cfg: &Config, device: &Device) -> Result<(Gpt, VarMap)> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = Gpt::new(cfg, vb)?;
    Ok((model, varmap))
}
