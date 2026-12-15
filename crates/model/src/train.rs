//! Training settings that are not part of the architecture.
//!
//! Kept apart from `transformer::Config` on purpose: these change from run
//! to run and are not needed to load a checkpoint.

/// Learning rate at `step`, with an optional linear warmup.
///
/// For the first `warmup_steps` steps the rate climbs linearly from
/// `peak / warmup_steps` to `peak`, then stays there. `warmup_steps = 0`
/// means no warmup: `peak` from step 0 on.
///
/// Why warmup exists at all: AdamW divides each update by a running
/// estimate of the gradient's magnitude, and in the first steps that
/// estimate is built from very few samples. A full-size learning rate on top
/// of a noisy estimate can throw the weights somewhere they do not recover
/// from. Post-norm transformers need it to converge; pre-norm at N = 4
/// usually does not. Off by default, so the first measurement is not shaped
/// by it. Switch it on only if the loss actually jumps in the first steps.
pub fn learning_rate(step: usize, peak: f64, warmup_steps: usize) -> f64 {
    if step < warmup_steps {
        // step 0 -> peak / warmup, step warmup-1 -> peak
        peak * (step + 1) as f64 / warmup_steps as f64
    } else {
        peak
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_warmup_is_the_peak_from_the_start() {
        assert_eq!(learning_rate(0, 1e-3, 0), 1e-3);
        assert_eq!(learning_rate(5000, 1e-3, 0), 1e-3);
    }

    #[test]
    fn warmup_climbs_linearly_then_holds() {
        let peak = 1e-3;
        assert!((learning_rate(0, peak, 100) - peak / 100.0).abs() < 1e-12);
        assert!((learning_rate(49, peak, 100) - peak / 2.0).abs() < 1e-12);
        assert_eq!(learning_rate(99, peak, 100), peak);
        assert_eq!(learning_rate(100, peak, 100), peak);
        assert_eq!(learning_rate(3000, peak, 100), peak);
    }
}
