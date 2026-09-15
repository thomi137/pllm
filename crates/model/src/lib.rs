//! Tensors, training loop, and the models that run in it.
//!
//! M3 is the bigram: the loop matters, the model does not. M4 replaces the
//! model and keeps the loop.

pub mod bigram;
pub mod data;

pub use bigram::BigramModel;
pub use data::{Dataset, Rng, Split};

use candle_core::Result;
use pllm_tokenizer::Bpe;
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

/// Strips the Leipzig corpus's `id<TAB>sentence` line prefixes.
///
/// Must match the cleaning used when the merge table was trained, or the model
/// learns a distribution the tokenizer never saw — sentence numbers become
/// frequent tokens and turn up in generated text.
pub fn clean(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        let text = match line.split_once('\t') {
            Some((id, rest)) if id.chars().all(|c| c.is_ascii_digit()) => rest,
            _ => line,
        };
        let text = text.trim();
        if !text.is_empty() {
            out.push_str(text);
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::clean;

    #[test]
    fn clean_strips_leading_ids_only() {
        let raw = "1\tDer Hund bellt.\n42\tDie Katze schläft.\nOhne Nummer.\nx9\tKeine Zahl.\n";
        let cleaned = clean(raw);

        assert_eq!(
            cleaned,
            "Der Hund bellt.\nDie Katze schläft.\nOhne Nummer.\nx9\tKeine Zahl.\n"
        );
        assert!(!cleaned.contains('4'), "sentence ids leak into the corpus");
    }
}
