//! How the next token is drawn from the model's distribution (M6).
//!
//! The model ends at a distribution over the vocabulary. Everything after
//! that is the *sampler*, and it is not part of the model: the same weights
//! read very differently under different sampling settings, which is what
//! M6 measures. Three knobs, applied in this order:
//!
//! 1. **temperature** `τ` divides the logits before the softmax. `τ < 1`
//!    sharpens the distribution towards the argmax, `τ > 1` flattens it
//!    towards uniform. `τ = 0` is the limit: greedy, always the argmax.
//! 2. **top-k** keeps the `k` most probable tokens.
//! 3. **top-p** (nucleus) keeps the smallest set of most probable tokens
//!    whose mass reaches `p`.
//!
//! Both truncations cut the *tail*: the many tokens that are each unlikely
//! but together likely enough to be drawn now and then, and that are almost
//! always nonsense in context. After truncation the survivors are
//! renormalised to sum to 1.

use candle_core::Result;

use crate::data::Rng;

/// The sampler's settings. `Default` is plain sampling: `τ = 1`, no
/// truncation, which draws from exactly the distribution the model was
/// trained to produce.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// 0 = greedy (argmax, no randomness). Otherwise divides the logits.
    pub temperature: f64,
    /// Keep only the `k` most probable tokens. `None` keeps all.
    pub top_k: Option<usize>,
    /// Keep the smallest top set whose mass reaches `p`. `None` keeps all.
    pub top_p: Option<f64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 1.0,
            top_k: None,
            top_p: None,
        }
    }
}

impl Sampling {
    /// Temperature only, no truncation.
    pub fn with_temperature(temperature: f64) -> Self {
        Sampling {
            temperature,
            ..Sampling::default()
        }
    }

    /// Greedy decoding: always the most probable token.
    pub fn greedy() -> Self {
        Sampling::with_temperature(0.0)
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// Rejects settings that cannot be sampled from.
    ///
    /// A negative temperature would turn the distribution upside down (the
    /// least likely token becomes the most likely); `k = 0` and `p = 0`
    /// keep nothing; `p > 1` can never be reached.
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature >= 0.0 && self.temperature.is_finite()) {
            candle_core::bail!(
                "temperature {} must be 0 (greedy) or above",
                self.temperature
            );
        }
        if self.top_k == Some(0) {
            candle_core::bail!("top-k must keep at least one token");
        }
        if let Some(p) = self.top_p {
            if !(p > 0.0 && p <= 1.0) {
                candle_core::bail!("top-p {p} must be in (0, 1]");
            }
        }
        Ok(())
    }

    /// Draws one token from `probs`, the softmax of the logits already
    /// divided by the temperature. Not for greedy: see [`argmax`].
    ///
    /// With no truncation `probs` is sampled as it is, so the default
    /// sampler makes exactly the draws an untruncated one always made.
    pub fn draw(&self, probs: &[f32], rng: &mut Rng) -> u32 {
        if self.top_k.is_none() && self.top_p.is_none() {
            return sample(probs, rng);
        }
        let kept = truncate(probs, self.top_k, self.top_p);
        sample(&kept, rng)
    }
}

/// Indices sorted by probability, largest first; equal probabilities keep
/// index order, so the result does not depend on the sort.
fn ranked(probs: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    order
}

/// How many of the most probable tokens it takes for their mass to reach
/// `p`: the size of the top-p nucleus.
///
/// The token that crosses `p` is included, so the nucleus always holds at
/// least `p` of the mass and is never empty. Summed in f64: the sum runs
/// over up to V terms, and f32 rounding would shift where it crosses `p`.
pub fn nucleus_len(probs: &[f32], p: f64) -> usize {
    let mut mass = 0.0f64;
    for (n, &i) in ranked(probs).iter().enumerate() {
        mass += probs[i] as f64;
        if mass >= p {
            return n + 1;
        }
    }
    probs.len()
}

/// `probs` with everything outside the top-k and the top-p set zeroed and
/// the rest renormalised.
///
/// Both sets are prefixes of the same ranking, so applying both is keeping
/// the shorter prefix.
pub fn truncate(probs: &[f32], top_k: Option<usize>, top_p: Option<f64>) -> Vec<f32> {
    let order = ranked(probs);
    let mut keep = probs.len();
    if let Some(k) = top_k {
        keep = keep.min(k);
    }
    if let Some(p) = top_p {
        keep = keep.min(nucleus_len(probs, p));
    }

    let mut out = vec![0.0f32; probs.len()];
    let mut mass = 0.0f32;
    for &i in &order[..keep] {
        out[i] = probs[i];
        mass += probs[i];
    }
    for p in &mut out {
        *p /= mass;
    }
    out
}

/// The most probable token; the lowest index on a tie.
pub fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u32
}

/// Draws one index from a probability vector: walk the cumulative sum until
/// it passes a uniform draw.
pub fn sample(probs: &[f32], rng: &mut Rng) -> u32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    const P: [f32; 5] = [0.1, 0.4, 0.05, 0.3, 0.15];

    #[test]
    fn sample_follows_the_cumulative_sum() {
        // With all mass on index 2, every draw must land there.
        let mut rng = Rng::new(5);
        for _ in 0..50 {
            assert_eq!(sample(&[0.0, 0.0, 1.0, 0.0], &mut rng), 2);
        }
    }

    #[test]
    fn argmax_picks_the_largest_and_the_first_on_a_tie() {
        assert_eq!(argmax(&P), 1);
        assert_eq!(argmax(&[0.2, 0.5, 0.5, 0.1]), 1);
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1); // logits may be negative
    }

    #[test]
    fn top_k_keeps_exactly_the_k_largest() {
        let kept = truncate(&P, Some(2), None);
        // 0.4 and 0.3 survive, renormalised by their sum 0.7.
        let expect = [0.0, 0.4 / 0.7, 0.0, 0.3 / 0.7, 0.0];
        for (a, b) in kept.iter().zip(expect) {
            assert!((a - b).abs() < 1e-6, "{kept:?}");
        }
    }

    #[test]
    fn top_p_keeps_the_smallest_set_that_reaches_p() {
        // Ranked: 0.4, 0.3, 0.15, 0.1, 0.05. Cumulative: 0.4, 0.7, 0.85, 0.95, 1.
        assert_eq!(nucleus_len(&P, 0.3), 1);
        assert_eq!(nucleus_len(&P, 0.65), 2);
        assert_eq!(nucleus_len(&P, 0.8), 3);
        assert_eq!(nucleus_len(&P, 1.0), 5);

        let kept = truncate(&P, None, Some(0.8));
        let survivors: Vec<usize> = (0..5).filter(|&i| kept[i] > 0.0).collect();
        assert_eq!(survivors, vec![1, 3, 4]);
        assert!((kept.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn top_k_and_top_p_together_keep_the_shorter_prefix() {
        // top-p 0.8 alone keeps 3, top-k 2 keeps 2: together 2.
        let both = truncate(&P, Some(2), Some(0.8));
        assert_eq!(both, truncate(&P, Some(2), None));
        // top-p 0.3 keeps 1, which is shorter than k = 4.
        let both = truncate(&P, Some(4), Some(0.3));
        assert_eq!(both, vec![0.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn top_k_one_is_greedy_whatever_the_draw() {
        let s = Sampling {
            top_k: Some(1),
            ..Sampling::default()
        };
        let mut rng = Rng::new(3);
        for _ in 0..50 {
            assert_eq!(s.draw(&P, &mut rng), 1);
        }
    }

    #[test]
    fn the_default_sampler_draws_like_plain_sampling() {
        // Same seed, same draws: no truncation must mean no change.
        let (mut a, mut b) = (Rng::new(11), Rng::new(11));
        for _ in 0..200 {
            assert_eq!(Sampling::default().draw(&P, &mut a), sample(&P, &mut b));
        }
    }

    #[test]
    fn truncated_draws_never_leave_the_kept_set() {
        let s = Sampling {
            top_p: Some(0.8),
            ..Sampling::default()
        };
        let mut rng = Rng::new(7);
        for _ in 0..500 {
            let t = s.draw(&P, &mut rng);
            assert!([1, 3, 4].contains(&t), "drew {t} outside the nucleus");
        }
    }

    #[test]
    fn validate_rejects_what_cannot_be_sampled() {
        assert!(Sampling::default().validate().is_ok());
        assert!(Sampling::greedy().validate().is_ok());
        assert!(Sampling::with_temperature(-0.5).validate().is_err());
        assert!(Sampling::with_temperature(f64::NAN).validate().is_err());
        let k0 = Sampling {
            top_k: Some(0),
            ..Sampling::default()
        };
        assert!(k0.validate().is_err());
        for p in [0.0, 1.5, -0.1] {
            let s = Sampling {
                top_p: Some(p),
                ..Sampling::default()
            };
            assert!(s.validate().is_err(), "top-p {p} accepted");
        }
        let p1 = Sampling {
            top_p: Some(1.0),
            ..Sampling::default()
        };
        assert!(p1.validate().is_ok());
    }
}
