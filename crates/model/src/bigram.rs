//! The simplest possible language model: look up the last token, read off the
//! distribution over what follows.
//!
//! No context beyond one token, no hidden layer, no attention. It exists to
//! make the *training loop* run end to end — data, loss, optimiser, sampling —
//! against a model too dumb to hide a bug in it.

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Embedding, Module, VarBuilder, embedding};

use crate::lm::{LanguageModel, Mode};

pub struct BigramModel {
    /// Row `i` *is* the logit vector for "what follows token i" — [V, V].
    ///
    /// In a real model the embedding maps a token to a smaller vector that
    /// later layers work on. Here the embedding dimension equals the
    /// vocabulary, so the lookup skips straight to the answer.
    table: Embedding,
    pub vocab_size: usize,
}

impl BigramModel {
    pub fn new(vocab_size: usize, vb: VarBuilder) -> Result<Self> {
        Ok(BigramModel {
            table: embedding(vocab_size, vocab_size, vb.pp("table"))?,
            vocab_size,
        })
    }
}

impl LanguageModel for BigramModel {
    /// `idx` is [B, T] token ids, out is [B, T, V] logits.
    ///
    /// Each position is looked up on its own, so position `t` depends on
    /// token `t` alone — causal by construction, no mask needed.
    ///
    /// No dropout, so `mode` changes nothing here.
    fn forward(&self, idx: &Tensor, _mode: Mode) -> Result<Tensor> {
        self.table.forward(idx)
    }

    /// A bigram sees exactly one token back, so `generate` feeds it the last
    /// token and nothing else.
    ///
    /// Training still uses windows of any length T: each of the T positions
    /// is an independent one-token prediction.
    fn block_size(&self) -> usize {
        1
    }
}

/// A model whose table is all zeros, so every logit is equal and the predicted
/// distribution is exactly uniform.
///
/// Not useful for training — it exists so the loss can be checked against a
/// known number. A randomly initialised model lands *near* `ln(V)` but not on
/// it, and by an amount that depends on candle's own RNG.
pub fn zeroed(vocab_size: usize, device: &Device) -> Result<BigramModel> {
    let weights = Tensor::zeros((vocab_size, vocab_size), DType::F32, device)?;
    Ok(BigramModel {
        table: Embedding::new(weights, vocab_size),
        vocab_size,
    })
}

/// Builds a model with a fresh set of variables on the CPU.
pub fn new_on_cpu(vocab_size: usize) -> Result<(BigramModel, candle_nn::VarMap)> {
    let varmap = candle_nn::VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    let model = BigramModel::new(vocab_size, vb)?;
    Ok((model, varmap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{BatchShape, Dataset, Rng, Split, uniform_baseline};
    use crate::lm::estimate_loss;
    use crate::sampling::Sampling;
    use candle_nn::{AdamW, Optimizer, ParamsAdamW};

    #[test]
    fn forward_has_the_right_shape() {
        let (model, _vm) = new_on_cpu(50).unwrap();
        let idx = Tensor::from_vec(vec![1u32, 2, 3, 4, 5, 6], (2, 3), &Device::Cpu).unwrap();

        let logits = model.forward(&idx, Mode::Eval).unwrap();
        assert_eq!(logits.dims(), &[2, 3, 50]); // [B, T, V]
    }

    #[test]
    fn a_uniform_model_loses_exactly_ln_v() {
        // Equal logits everywhere means the prediction is the uniform
        // distribution, whose cross-entropy is ln(V) by definition. This pins
        // the loss arithmetic to a number derived on paper, with no RNG in it.
        let vocab = 64;
        let model = zeroed(vocab, &Device::Cpu).unwrap();
        let data = Dataset::new((0..2000u32).map(|i| i % vocab as u32).collect(), vocab, 0.1);
        let mut rng = Rng::new(7);

        let loss = estimate_loss(
            &model,
            &data,
            Split::Train,
            5,
            BatchShape {
                batch: 16,
                block: 8,
            },
            &mut rng,
            &Device::Cpu,
        )
        .unwrap();
        assert!((loss - uniform_baseline(vocab)).abs() < 1e-5, "{loss}");
    }

    #[test]
    fn an_untrained_model_starts_above_the_uniform_baseline() {
        // Random weights carry no information about the data, so the loss
        // cannot beat ln(V) — it sits somewhat above it, because unequal
        // logits are *worse* than uniform when they are unrelated to the
        // targets. A start below the baseline means the model is seeing its
        // targets.
        //
        // How far above depends on candle's own RNG, which this test does not
        // seed, so the upper bound is deliberately loose.
        let vocab = 64;
        let (model, _vm) = new_on_cpu(vocab).unwrap();
        let data = Dataset::new((0..2000u32).map(|i| i % vocab as u32).collect(), vocab, 0.1);
        let mut rng = Rng::new(7);

        let loss = estimate_loss(
            &model,
            &data,
            Split::Train,
            5,
            BatchShape {
                batch: 16,
                block: 8,
            },
            &mut rng,
            &Device::Cpu,
        )
        .unwrap();
        let baseline = uniform_baseline(vocab);
        assert!(loss > baseline, "{loss} must not beat {baseline}");
        assert!(
            loss < baseline + 2.0,
            "{loss} is implausibly far above {baseline}"
        );
    }

    #[test]
    fn training_beats_both_baselines_on_a_predictable_corpus() {
        // A cycle of 4 tokens: given one token the next is certain, so a
        // bigram can in principle reach loss 0 — well under the unigram
        // entropy of ln(4), which has no context to use.
        let vocab = 4;
        let tokens: Vec<u32> = (0..4000).map(|i| (i % 4) as u32).collect();
        let data = Dataset::new(tokens, vocab, 0.1);

        let (model, varmap) = new_on_cpu(vocab).unwrap();
        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: 0.1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut rng = Rng::new(3);

        for _ in 0..300 {
            let (x, y) = data
                .batch(
                    Split::Train,
                    BatchShape {
                        batch: 32,
                        block: 8,
                    },
                    &mut rng,
                    &Device::Cpu,
                )
                .unwrap();
            let loss = model.loss(&x, &y, Mode::Train).unwrap();
            opt.backward_step(&loss).unwrap();
        }

        let val = estimate_loss(
            &model,
            &data,
            Split::Val,
            10,
            BatchShape {
                batch: 32,
                block: 8,
            },
            &mut rng,
            &Device::Cpu,
        )
        .unwrap();
        assert!(val < 0.1, "val loss {val} — the cycle should be learnable");
    }

    #[test]
    fn generate_returns_prompt_plus_new_tokens() {
        let (model, _vm) = new_on_cpu(16).unwrap();
        let mut rng = Rng::new(11);
        let out = model
            .generate(&[3], 20, &Sampling::default(), &mut rng, &Device::Cpu)
            .unwrap();

        assert_eq!(out.len(), 21);
        assert_eq!(out[0], 3);
        assert!(out.iter().all(|&t| t < 16));
    }

    #[test]
    fn same_seed_generates_the_same_text() {
        let (model, _vm) = new_on_cpu(16).unwrap();
        let a = model
            .generate(
                &[1],
                30,
                &Sampling::default(),
                &mut Rng::new(42),
                &Device::Cpu,
            )
            .unwrap();
        let b = model
            .generate(
                &[1],
                30,
                &Sampling::default(),
                &mut Rng::new(42),
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(a, b);
    }
}
