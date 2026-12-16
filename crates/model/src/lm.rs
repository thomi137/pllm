//! What every language model in this crate is, seen from the outside.
//!
//! Token ids go in, and for every position out comes a distribution over the
//! next token. That is the whole contract. Everything that only uses the
//! contract — the loss, the loss estimate, sampling — lives here once, so the
//! bigram and the transformer are trained, measured and sampled by the *same*
//! code, and their numbers are comparable.

use candle_core::{Device, IndexOp, Result, Tensor};
use candle_nn::ops::softmax_last_dim;

use crate::data::{BatchShape, Dataset, Rng, Split};
use crate::sampling::{Sampling, argmax};

/// Whether a forward pass is part of training or not.
///
/// It matters only for dropout, which is active in `Train` and a no-op in
/// `Eval`. Passed explicitly on every call rather than stored on the model
/// (PyTorch's `.train()` / `.eval()`), because a mode left switched on
/// silently is exactly the bug: a validation loss measured with dropout
/// active is systematically too high, and nothing errors.
///
/// Only the training step passes `Train`. `estimate_loss` and `generate`
/// pass `Eval`, and do not take a mode at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}

pub trait LanguageModel {
    /// `idx` is [B, T] token ids, out is [B, T, V] logits.
    ///
    /// Position `t` of the output is the prediction for token `t + 1`, made
    /// from tokens `0..=t` at most — never from anything after `t`.
    fn forward(&self, idx: &Tensor, mode: Mode) -> Result<Tensor>;

    /// How many trailing tokens the model looks at.
    ///
    /// `generate` feeds at most this many. For the bigram it is 1; for the
    /// transformer it is the length of its position table, and feeding more
    /// would index past the end of it.
    fn block_size(&self) -> usize;

    /// Mean cross-entropy over every position in the batch.
    ///
    /// candle's cross_entropy wants `[N, C]` against `[N]`, so the batch and time
    /// axes are flattened together: every one of the B*T positions is just
    /// another independent prediction.
    ///
    /// `Mode::Train` in the training step, `Mode::Eval` for anything that
    /// is reported.
    fn loss(&self, idx: &Tensor, targets: &Tensor, mode: Mode) -> Result<Tensor> {
        let logits = self.forward(idx, mode)?; // [B, T, V]
        let (b, t, v) = logits.dims3()?;

        let logits = logits.reshape((b * t, v))?; // [B*T, V]
        let targets = targets.reshape(b * t)?; // [B*T]
        candle_nn::loss::cross_entropy(&logits, &targets)
    }

    /// Continues `prompt` by `new_tokens` tokens, each drawn by `sampling`
    /// (temperature, top-k, top-p; see [`Sampling`]).
    ///
    /// Greedy (`temperature = 0`) takes the argmax of the logits and draws
    /// nothing from `rng`.
    fn generate(
        &self,
        prompt: &[u32],
        new_tokens: usize,
        sampling: &Sampling,
        rng: &mut Rng,
        device: &Device,
    ) -> Result<Vec<u32>> {
        assert!(
            !prompt.is_empty(),
            "need at least one token to continue from"
        );
        sampling.validate()?;
        let mut out = prompt.to_vec();

        for _ in 0..new_tokens {
            // Only the last block_size tokens fit the model's context.
            let start = out.len().saturating_sub(self.block_size());
            let context = out[start..].to_vec();
            let t = context.len();
            let idx = Tensor::from_vec(context, (1, t), device)?; // [1, T]

            // Every position predicts its successor; only the last one
            // predicts a token that does not exist yet.
            let logits = self.forward(&idx, Mode::Eval)?.i((0, t - 1))?; // [V]
            if sampling.is_greedy() {
                out.push(argmax(&logits.to_vec1()?));
                continue;
            }
            let logits = (logits / sampling.temperature)?;
            let probs: Vec<f32> = softmax_last_dim(&logits)?.to_vec1()?; // [V]
            out.push(sampling.draw(&probs, rng));
        }
        Ok(out)
    }
}

/// Mean loss over `batches` freshly sampled batches, for reporting.
///
/// A single batch is too noisy to compare against a baseline: the number moves
/// by more between two batches than a real improvement does.
///
/// Always `Mode::Eval`: a reported loss is a property of the model, not of
/// one particular dropout draw.
pub fn estimate_loss(
    model: &impl LanguageModel,
    data: &Dataset,
    split: Split,
    batches: usize,
    shape: BatchShape,
    rng: &mut Rng,
    device: &Device,
) -> Result<f64> {
    let mut total = 0.0;
    for _ in 0..batches {
        let (x, y) = data.batch(split, shape, rng, device)?;
        total += model.loss(&x, &y, Mode::Eval)?.to_scalar::<f32>()? as f64;
    }
    Ok(total / batches as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records the length of every context it is given, and predicts nothing
    /// useful — it exists to watch what `generate` feeds a model.
    struct ContextSpy {
        block_size: usize,
        vocab: usize,
        seen: std::cell::RefCell<Vec<usize>>,
    }

    impl LanguageModel for ContextSpy {
        fn forward(&self, idx: &Tensor, mode: Mode) -> Result<Tensor> {
            assert_eq!(mode, Mode::Eval, "generate must not run in training mode");
            let (b, t) = idx.dims2()?;
            self.seen.borrow_mut().push(t);
            Tensor::zeros((b, t, self.vocab), candle_core::DType::F32, idx.device())
        }

        fn block_size(&self) -> usize {
            self.block_size
        }
    }

    #[test]
    fn generate_crops_the_context_to_block_size() {
        // The context grows with every sampled token until it hits
        // block_size, then stays there: 1, 2, 3, 3, 3.
        let spy = ContextSpy {
            block_size: 3,
            vocab: 8,
            seen: Default::default(),
        };
        let out = spy
            .generate(
                &[1],
                5,
                &Sampling::default(),
                &mut Rng::new(1),
                &Device::Cpu,
            )
            .unwrap();

        assert_eq!(out.len(), 6);
        assert_eq!(*spy.seen.borrow(), vec![1, 2, 3, 3, 3]);
    }

    /// Prefers "the last token + 1" (mod V) at every position, by a margin
    /// of 2 nats over each of the other tokens: a known argmax, and still a
    /// distribution with mass everywhere.
    struct Counter {
        vocab: usize,
    }

    impl LanguageModel for Counter {
        fn forward(&self, idx: &Tensor, _mode: Mode) -> Result<Tensor> {
            let (b, t) = idx.dims2()?;
            let ids: Vec<u32> = idx.flatten_all()?.to_vec1()?;
            let mut logits = vec![0f32; b * t * self.vocab];
            for (pos, &id) in ids.iter().enumerate() {
                let next = (id as usize + 1) % self.vocab;
                logits[pos * self.vocab + next] = 2.0;
            }
            Tensor::from_vec(logits, (b, t, self.vocab), idx.device()) // [B, T, V]
        }

        fn block_size(&self) -> usize {
            4
        }
    }

    #[test]
    fn greedy_follows_the_argmax_and_draws_nothing() {
        let model = Counter { vocab: 5 };
        let mut rng = Rng::new(21);
        let out = model
            .generate(&[3], 6, &Sampling::greedy(), &mut rng, &Device::Cpu)
            .unwrap();
        assert_eq!(out, vec![3, 4, 0, 1, 2, 3, 4]);
        // The rng is where a fresh one with the same seed is: untouched.
        assert_eq!(rng.unit(), Rng::new(21).unit());
    }

    #[test]
    fn sampling_at_temperature_one_strays_from_the_argmax() {
        // With p(argmax) = e^2 / (e^2 + 4) = 0.65, forty draws that all hit
        // the argmax would be a sampler that is secretly greedy.
        let model = Counter { vocab: 5 };
        let out = model
            .generate(
                &[0],
                40,
                &Sampling::default(),
                &mut Rng::new(2),
                &Device::Cpu,
            )
            .unwrap();
        let strays = out.windows(2).filter(|w| w[1] != (w[0] + 1) % 5).count();
        assert!(strays > 0, "every draw was the argmax: {out:?}");
    }

    #[test]
    fn generate_rejects_invalid_sampling() {
        let model = Counter { vocab: 5 };
        let bad = Sampling {
            top_k: Some(0),
            ..Sampling::default()
        };
        assert!(
            model
                .generate(&[0], 3, &bad, &mut Rng::new(1), &Device::Cpu)
                .is_err()
        );
    }
}
