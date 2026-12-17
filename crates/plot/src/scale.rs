//! Mapping data values to pixel positions, and choosing tick values.

/// A straight-line map from a data interval to a pixel interval.
///
/// The pixel interval may run backwards: a y axis maps the smallest value to
/// the *bottom* of the plot, which has the largest pixel y.
pub struct Linear {
    d0: f64,
    d1: f64,
    r0: f64,
    r1: f64,
}

impl Linear {
    pub fn new(domain: (f64, f64), range: (f64, f64)) -> Linear {
        Linear {
            d0: domain.0,
            d1: domain.1,
            r0: range.0,
            r1: range.1,
        }
    }

    pub fn at(&self, v: f64) -> f64 {
        let share = (v - self.d0) / (self.d1 - self.d0);
        self.r0 + share * (self.r1 - self.r0)
    }
}

/// `lo, lo + step, …` up to and including `hi`.
///
/// Each value is computed as `lo + i·step` rather than by adding `step`
/// repeatedly, so rounding errors do not pile up, and `hi` is included when
/// it is within a hair of a step.
pub fn ticks(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut i = 0;
    loop {
        let v = lo + i as f64 * step;
        if v > hi + step * 1e-6 {
            break;
        }
        out.push(v);
        i += 1;
    }
    out
}

/// Largest multiple of `step` at or below `v`.
pub fn floor_to(v: f64, step: f64) -> f64 {
    (v / step).floor() * step
}

/// Smallest multiple of `step` at or above `v`.
pub fn ceil_to(v: f64, step: f64) -> f64 {
    (v / step).ceil() * step
}

pub fn min(xs: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &x in xs {
        m = m.min(x);
    }
    m
}

pub fn max(xs: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in xs {
        m = m.max(x);
    }
    m
}

pub fn mean(xs: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &x in xs {
        sum += x;
    }
    sum / xs.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_maps_ends_and_middle() {
        let s = Linear::new((0.0, 10.0), (100.0, 200.0));
        assert_eq!(s.at(0.0), 100.0);
        assert_eq!(s.at(10.0), 200.0);
        assert_eq!(s.at(5.0), 150.0);
    }

    #[test]
    fn a_y_axis_runs_upwards() {
        // Data 3.8 at the bottom (pixel 320), 5.4 at the top (pixel 40).
        let y = Linear::new((3.8, 5.4), (320.0, 40.0));
        assert_eq!(y.at(3.8), 320.0);
        assert_eq!(y.at(5.4), 40.0);
        assert!(y.at(4.0) < 320.0);
    }

    #[test]
    fn ticks_include_the_end_despite_rounding() {
        // 0.1 is not exact in binary; eight additions would give
        // 0.7999999999999999 and could drop the last tick.
        let t = ticks(0.0, 0.8, 0.1);
        assert_eq!(t.len(), 9);
        assert!((t[8] - 0.8).abs() < 1e-12);
        assert_eq!(ticks(0.0, 1500.0, 250.0).len(), 7);
    }

    #[test]
    fn rounding_to_a_step() {
        assert_eq!(floor_to(3.99, 0.5), 3.5);
        assert_eq!(ceil_to(7.54, 0.5), 8.0);
        assert_eq!(ceil_to(4.0, 0.5), 4.0);
    }

    #[test]
    fn min_max_mean() {
        let xs = [4.55, 4.56, 3.98];
        assert_eq!(min(&xs), 3.98);
        assert_eq!(max(&xs), 4.56);
        assert!((mean(&[1.0, 2.0, 3.0]) - 2.0).abs() < 1e-12);
    }
}
