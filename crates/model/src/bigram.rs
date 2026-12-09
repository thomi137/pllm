//! The simplest possible language model: look up the last token, read off the
//! distribution over what follows.
//!
//! No context beyond one token, no hidden layer, no attention. It exists to
//! make the *training loop* run end to end — data, loss, optimiser, sampling —
//! against a model too dumb to hide a bug in it.

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Embedding, Module, VarBuilder, embedding, ops::softmax_last_dim};

use crate::data::Rng;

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

    /// `idx` is [B, T] token ids, out is [B, T, V] logits.
    pub fn forward(&self, idx: &Tensor) -> Result<Tensor> {
        self.table.forward(idx)
    }

    /// Mean cross-entropy over every position in the batch.
    ///
    /// candle's cross_entropy wants [N, C] against [N], so the batch and time
    /// axes are flattened together: every one of the B*T positions is just
    /// another independent prediction.
    pub fn loss(&self, idx: &Tensor, targets: &Tensor) -> Result<Tensor> {
        let (b, t) = idx.dims2()?;
        let logits = self.forward(idx)?; // [B, T, V]

        let logits = logits.reshape((b * t, self.vocab_size))?; // [B*T, V]
        let targets = targets.reshape(b * t)?; // [B*T]
        candle_nn::loss::cross_entropy(&logits, &targets)
    }

    /// Continues `prompt` by `new_tokens` sampled tokens.
    ///
    /// `temperature` divides the logits before softmax: below 1 sharpens the
    /// distribution towards the argmax, above 1 flattens it towards uniform.
    pub fn generate(
        &self,
        prompt: &[u32],
        new_tokens: usize,
        temperature: f64,
        rng: &mut Rng,
        device: &Device,
    ) -> Result<Vec<u32>> {
        assert!(
            !prompt.is_empty(),
            "need at least one token to continue from"
        );
        let mut out = prompt.to_vec();

        for _ in 0..new_tokens {
            // A bigram sees exactly one token back, so the context is the last
            // token and nothing else. [1, 1]
            let last = *out.last().unwrap();
            let idx = Tensor::from_vec(vec![last], (1, 1), device)?;

            let logits = self.forward(&idx)?.i((0, 0))?; // [V]
            let logits = (logits / temperature)?;
            let probs: Vec<f32> = softmax_last_dim(&logits)?.to_vec1()?;

            out.push(sample(&probs, rng));
        }
        Ok(out)
    }
}

/// Draws one index from a probability vector: walk the cumulative sum until it
/// passes a uniform draw.
fn sample(probs: &[f32], rng: &mut Rng) -> u32 {
    let threshold = rng.unit() as f32;
    let mut cumulative = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += p;
        if cumulative >= threshold {
            return i as u32;
        }
    }
    // Only reachable when rounding leaves the sum a hair below the draw.
    (probs.len() - 1) as u32
}

/// Mean loss over `batches` freshly sampled batches, for reporting.
///
/// A single batch is too noisy to compare against a baseline: the number moves
/// by more between two batches than a real improvement does.
pub fn estimate_loss(
    model: &BigramModel,
    data: &crate::data::Dataset,
    split: crate::data::Split,
    batches: usize,
    shape: crate::data::BatchShape,
    rng: &mut Rng,
    device: &Device,
) -> Result<f64> {
    let mut total = 0.0;
    for _ in 0..batches {
        let (x, y) = data.batch(split, shape, rng, device)?;
        total += model.loss(&x, &y)?.to_scalar::<f32>()? as f64;
    }
    Ok(total / batches as f64)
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
    use crate::data::{BatchShape, Dataset, Split, uniform_baseline};
    use candle_nn::{AdamW, Optimizer, ParamsAdamW};

    #[test]
    fn forward_has_the_right_shape() {
        let (model, _vm) = new_on_cpu(50).unwrap();
        let idx = Tensor::from_vec(vec![1u32, 2, 3, 4, 5, 6], (2, 3), &Device::Cpu).unwrap();

        let logits = model.forward(&idx).unwrap();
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
            let loss = model.loss(&x, &y).unwrap();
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
            .generate(&[3], 20, 1.0, &mut rng, &Device::Cpu)
            .unwrap();

        assert_eq!(out.len(), 21);
        assert_eq!(out[0], 3);
        assert!(out.iter().all(|&t| t < 16));
    }

    #[test]
    fn same_seed_generates_the_same_text() {
        let (model, _vm) = new_on_cpu(16).unwrap();
        let a = model
            .generate(&[1], 30, 1.0, &mut Rng::new(42), &Device::Cpu)
            .unwrap();
        let b = model
            .generate(&[1], 30, 1.0, &mut Rng::new(42), &Device::Cpu)
            .unwrap();
        assert_eq!(a, b);
    }
}
