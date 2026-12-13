//! Tensors, training loop, and the models that run in it.
//!
//! M3 is the bigram: the loop matters, the model does not. M4 replaces the
//! model and keeps the loop.

pub mod bigram;
pub mod data;
pub mod lm;
pub mod train;
pub mod transformer;

pub use bigram::BigramModel;
pub use data::{Dataset, Rng, Split};
pub use lm::{LanguageModel, Mode, estimate_loss};
pub use transformer::{Config, Gpt, WeightInit};

use candle_core::Result;
use pllm_tokenizer::{Bpe, clean};
use std::fs;

/// Reads a corpus and a saved merge table, and tokenizes one with the other.
///
/// The tokenizer is trained separately (M1) and only loaded here — training it
/// per run would make every experiment's vocabulary different.
pub fn load_corpus(corpus_path: &str, merges_path: &str) -> Result<(Vec<u32>, Bpe)> {
    let raw = fs::read_to_string(corpus_path).map_err(candle_core::Error::wrap)?;
    let text = clean(&raw);
    let table = fs::read_to_string(merges_path).map_err(candle_core::Error::wrap)?;
    let bpe = Bpe::from_string_repr(&table)
        .map_err(|e| candle_core::Error::Msg(format!("merge table: {e}")))?;

    Ok((bpe.encode(&text), bpe))
}
