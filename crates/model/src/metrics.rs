//! Numbers for the M6 experiments: things measured *about* a model or its
//! output, rather than used to train it.

use candle_core::{Result, Tensor};

use crate::lm::{LanguageModel, Mode};

/// Mean cross-entropy over `batches`, once per temperature in `temps`.
///
/// Each batch is pushed through the model once; every temperature then
/// rescales the same logits, so the curve compares temperatures on exactly
/// the same predictions, with no batch noise between its points.
///
/// What this measures: how well `softmax(logits / τ)` predicts real text.
/// The model was trained at τ = 1, so a well-fitted model should have its
/// minimum near 1. A minimum below 1 means the model is *under*-confident
/// (sharpening helps), above 1 *over*-confident.
pub fn temperature_losses(
    model: &impl LanguageModel,
    batches: &[(Tensor, Tensor)],
    temps: &[f64],
) -> Result<Vec<f64>> {
    let mut totals = vec![0.0; temps.len()];
    for (x, y) in batches {
        let logits = model.forward(x, Mode::Eval)?; // [B, T, V]
        let (b, t, v) = logits.dims3()?;
        let logits = logits.reshape((b * t, v))?; // [B*T, V]
        let targets = y.reshape(b * t)?; // [B*T]
        for (i, &tau) in temps.iter().enumerate() {
            let scaled = (&logits / tau)?;
            let loss = candle_nn::loss::cross_entropy(&scaled, &targets)?;
            totals[i] += loss.to_scalar::<f32>()? as f64;
        }
    }
    Ok(totals.iter().map(|t| t / batches.len() as f64).collect())
}

/// The share of `n`-grams in `ids` that already occurred earlier in `ids`.
///
/// A measure of looping: 0 for text that never repeats an `n`-gram, close
/// to 1 for text stuck in a cycle. Natural text is not 0 — "in der" recurs
/// — so it is read against the same number on real text, not against 0.
pub fn repeated_ngram_fraction(ids: &[u32], n: usize) -> f64 {
    if n == 0 || ids.len() < n {
        return 0.0;
    }
    let mut seen = std::collections::HashSet::new();
    let mut repeated = 0;
    let windows = ids.len() - n + 1;
    for w in ids.windows(n) {
        if !seen.insert(w) {
            repeated += 1;
        }
    }
    repeated as f64 / windows as f64
}

/// Converts a loss in nats per token into bits per byte of text.
///
/// Per-token losses of two tokenizers are not comparable: a tokenizer with
/// longer tokens has fewer, harder predictions to make. Spread over the
/// bytes they cover, both measure the same thing — how many bits the model
/// needs to encode the text — and only then can German and English be put
/// side by side.
///
/// `tokens` and `bytes` must describe the same text: the loss times the
/// token count is the total in nats, divided by ln 2 for bits, then by the
/// byte count.
pub fn bits_per_byte(loss_nats_per_token: f64, tokens: usize, bytes: usize) -> f64 {
    loss_nats_per_token * tokens as f64 / std::f64::consts::LN_2 / bytes as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Fixed logits at every position: `margin` on token 0, 0 elsewhere.
    struct Fixed {
        vocab: usize,
        margin: f32,
    }

    impl LanguageModel for Fixed {
        fn forward(&self, idx: &Tensor, _mode: Mode) -> Result<Tensor> {
            let (b, t) = idx.dims2()?;
            let mut logits = vec![0f32; b * t * self.vocab];
            for pos in 0..b * t {
                logits[pos * self.vocab] = self.margin;
            }
            Tensor::from_vec(logits, (b, t, self.vocab), idx.device()) // [B, T, V]
        }

        fn block_size(&self) -> usize {
            8
        }
    }

    fn batch(targets: Vec<u32>) -> (Tensor, Tensor) {
        let n = targets.len();
        let x = Tensor::zeros((1, n), candle_core::DType::U32, &Device::Cpu).unwrap();
        let y = Tensor::from_vec(targets, (1, n), &Device::Cpu).unwrap();
        (x, y)
    }

    #[test]
    fn at_temperature_one_it_is_the_ordinary_loss() {
        let m = Fixed {
            vocab: 4,
            margin: 1.5,
        };
        let b = batch(vec![0, 1, 0, 3]);
        let plain = m
            .loss(&b.0, &b.1, Mode::Eval)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let curve = temperature_losses(&m, &[b], &[1.0]).unwrap();
        assert!((curve[0] - plain as f64).abs() < 1e-6);
    }

    #[test]
    fn uniform_logits_do_not_care_about_temperature() {
        let m = Fixed {
            vocab: 4,
            margin: 0.0,
        };
        let curve = temperature_losses(&m, &[batch(vec![0, 1, 2, 3])], &[0.5, 1.0, 2.0]).unwrap();
        for l in curve {
            assert!((l - 4f64.ln()).abs() < 1e-6, "{l}");
        }
    }

    #[test]
    fn a_model_that_is_always_right_gains_from_sharpening() {
        // Every target is the favoured token 0, so a colder softmax only
        // helps: the loss falls as τ falls.
        let m = Fixed {
            vocab: 4,
            margin: 1.0,
        };
        let curve = temperature_losses(&m, &[batch(vec![0; 6])], &[2.0, 1.0, 0.5, 0.25]).unwrap();
        for w in curve.windows(2) {
            assert!(w[1] < w[0], "not falling: {curve:?}");
        }
    }

    #[test]
    fn calibrated_logits_are_best_at_temperature_one() {
        // Logits ln p for p = (0.5, 1/6, 1/6, 1/6), and targets in exactly
        // those proportions: the model is the data distribution, and no
        // temperature can beat the true entropy.
        let m = Fixed {
            vocab: 4,
            margin: 3f32.ln(),
        };
        let curve =
            temperature_losses(&m, &[batch(vec![0, 0, 0, 1, 2, 3])], &[0.8, 1.0, 1.25]).unwrap();
        assert!(curve[1] < curve[0] && curve[1] < curve[2], "{curve:?}");
    }

    #[test]
    fn repeated_ngrams_count_second_occurrences() {
        // Trigrams of 1 2 3 1 2 3: 123 231 312 123 — the last one repeats.
        assert_eq!(repeated_ngram_fraction(&[1, 2, 3, 1, 2, 3], 3), 0.25);
        assert_eq!(repeated_ngram_fraction(&[1, 2, 3, 4, 5], 2), 0.0);
        // A token stuck on itself: every bigram after the first is a repeat.
        assert_eq!(repeated_ngram_fraction(&[7; 5], 2), 0.75);
        // Too short to hold one n-gram.
        assert_eq!(repeated_ngram_fraction(&[1, 2], 3), 0.0);
    }

    #[test]
    fn bits_per_byte_converts_units_and_spreads_over_bytes() {
        // ln 2 nats per token, one token per byte: one bit per byte.
        assert!((bits_per_byte(std::f64::consts::LN_2, 100, 100) - 1.0).abs() < 1e-12);
        // Same text, tokens twice as long: twice the loss per token is the
        // same bits per byte.
        let a = bits_per_byte(2.0, 1000, 2000);
        let b = bits_per_byte(4.0, 500, 2000);
        assert!((a - b).abs() < 1e-12);
    }
}
