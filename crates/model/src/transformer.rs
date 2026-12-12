//! The decoder-only transformer (M4), built up one piece at a time.
//!
//! Shapes, throughout:
//!
//! - `B` batch, `T` time (positions in the window), `C` channels (embedding
//!   width), `H` head size, `V` vocabulary.
//!
//! Step 3: a single attention head **with** the causal mask. Position `t`
//! reads only positions `s <= t`, so its output cannot depend on any token it
//! is meant to predict.

use candle_core::{Device, IndexOp, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias, ops::softmax_last_dim};

/// One head of self-attention.
///
/// Every position emits three vectors from its own embedding:
///
/// - a **query**: "what am I looking for?"
/// - a **key**: "what do I contain?"
/// - a **value**: "what do I hand over if someone attends to me?"
///
/// The query of position `t` is scored against the key of every position
/// `s`. The scores, masked and softmaxed, say how much of `s`'s value flows
/// into `t`'s output. That weighted sum is the only way information moves
/// *between* positions anywhere in the transformer.
pub struct Head {
    key: Linear,
    query: Linear,
    value: Linear,
    head_size: usize,
    /// Lower-triangular, built once: the *upper bound* on T, `block_size`,
    /// is fixed by the model config. Inputs may be shorter (`generate` feeds
    /// 1, 2, 3, ... tokens), so `weights` slices it to [T, T].
    ///
    /// A plain tensor, not a `Var`: the optimiser never sees it and it is not
    /// part of a checkpoint. It is rebuilt from the config.
    mask: Tensor, // [block_size, block_size]
}

impl Head {
    /// Three bias-free projections `C -> H`, as in GPT-2, plus the causal
    /// mask for contexts up to `block_size` tokens.
    pub fn new(n_embd: usize, head_size: usize, block_size: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Head {
            key: linear_no_bias(n_embd, head_size, vb.pp("key"))?,
            query: linear_no_bias(n_embd, head_size, vb.pp("query"))?,
            value: linear_no_bias(n_embd, head_size, vb.pp("value"))?,
            head_size,
            mask: causal_mask(block_size, vb.device())?,
        })
    }

    /// Longest context this head can mask.
    pub fn block_size(&self) -> usize {
        self.mask.dim(0).expect("mask is 2-d")
    }

    /// The raw attention scores, before mask and softmax. `x` is [B, T, C],
    /// out is [B, T, T].
    ///
    /// `H` is the book's d_k, the width of the query and key vectors.
    /// Indices follow the book: `t` is the querying position, `s` the one
    /// being read, so entry `[t, s]` is how well query `t` matches key `s`.
    ///
    /// These are **unmasked**: row `t` still holds scores for every `s > t`.
    /// [`Head::weights`] masks them before the softmax.
    pub fn scores(&self, x: &Tensor) -> Result<Tensor> {
        let q = self.query.forward(x)?; // [B, T, H]
        let k = self.key.forward(x)?; // [B, T, H]

        // Every query against every key: [B, T, H] @ [B, H, T] -> [B, T, T].
        // Entry [t, s] is the dot product of query t with key s.
        let kt = k.transpose(1, 2)?.contiguous()?; // [B, H, T]
        let scores = q.matmul(&kt)?; // [B, T, T]

        // Why divide by sqrt(H): q and k have roughly unit-variance entries,
        // so their dot product over H terms has variance ~H. Unscaled, large
        // H pushes the scores far apart, softmax saturates towards a one-hot,
        // and its gradient vanishes. Dividing by sqrt(H) brings the variance
        // back to ~1.
        scores / (self.head_size as f64).sqrt() // [B, T, T]
    }

    /// The attention pattern α: row `t` is how position `t` distributes its
    /// attention over positions `s <= t`. `x` is [B, T, C], out is [B, T, T].
    ///
    /// α[t, s] reads "how much of position t comes from s". It is exactly 0
    /// for every `s > t`, and every row sums to 1.
    ///
    /// Errors if T exceeds `block_size`: there is no mask for that, and the
    /// learned position table will not have a row for it either.
    pub fn weights(&self, x: &Tensor) -> Result<Tensor> {
        let scores = self.scores(x)?; // [B, T, T]
        let (b, t, _) = scores.dims3()?;
        if t > self.block_size() {
            candle_core::bail!(
                "context of {t} tokens exceeds block_size {}",
                self.block_size()
            );
        }

        // The mask goes in *before* the softmax, as -inf. The softmax
        // denominator then never contains a future score: e^-inf = 0 drops
        // it from the sum. Zeroing weights *after* the softmax would leave a
        // future score in the denominator, and the future would still leak
        // into the weights on the past.
        // The top-left [T, T] corner of the stored mask is exactly the mask
        // for length T: row t still allows s = 0..=t.
        let allowed = self
            .mask
            .i((..t, ..t))? // [T, T]
            .broadcast_as((b, t, t))?; // [B, T, T]
        let minus_inf = Tensor::full(f32::NEG_INFINITY, (b, t, t), scores.device())?; // [B, T, T]
        let masked = allowed.where_cond(&scores, &minus_inf)?; // [B, T, T]

        // Softmax over s: for each query t, the weights over s <= t are
        // positive and sum to 1. Row t = 0 always has a single allowed entry,
        // so it is [1, 0, 0, ...]: the first token can only read itself.
        softmax_last_dim(&masked) // [B, T, T]
    }

    /// `x` is [B, T, C], out is [B, T, H]: for every position `t`, a weighted
    /// average of the values at positions `s <= t`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let alpha = self.weights(x)?; // [B, T, T]
        let v = self.value.forward(x)?; // [B, T, H]

        // [B, T, T] @ [B, T, H] -> [B, T, H]. Row t of the output is
        // sum over s of α[t, s] * v[s], and α[t, s] = 0 for s > t.
        alpha.matmul(&v)
    }
}

/// Which `[t, s]` pairs may attend: 1 where `s <= t`, 0 where `s > t`.
/// Lower-triangular, [T, T].
///
/// ```text
/// T = 4     s=0 s=1 s=2 s=3
///   t=0      1   0   0   0
///   t=1      1   1   0   0
///   t=2      1   1   1   0
///   t=3      1   1   1   1
/// ```
///
/// The mask is the whole of causality. Nothing else in the model knows which
/// direction time runs in.
fn causal_mask(t: usize, device: &Device) -> Result<Tensor> {
    let mut mask = Vec::with_capacity(t * t);
    for row in 0..t {
        for col in 0..t {
            mask.push(u8::from(col <= row));
        }
    }
    Tensor::from_vec(mask, (t, t), device) // [T, T]
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{D, DType, IndexOp};
    use candle_nn::VarMap;

    const C: usize = 16;
    const H: usize = 8;
    const BLOCK: usize = 6;

    fn head() -> (Head, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Head::new(C, H, BLOCK, vb).unwrap(), varmap)
    }

    #[test]
    fn shorter_contexts_use_the_corner_of_the_mask() {
        // generate() grows the context one token at a time, so every T from
        // 1 to block_size must work, and each must still be causal.
        let (head, _vm) = head();
        for t in 1..=BLOCK {
            let alpha: Vec<Vec<f32>> = head
                .weights(&random_input(1, t))
                .unwrap()
                .i(0)
                .unwrap()
                .to_vec2()
                .unwrap(); // [T, T]
            assert_eq!(alpha.len(), t);
            assert_eq!(alpha[0][0], 1.0, "T = {t}: row 0 must read only itself");
        }
    }

    #[test]
    fn a_context_longer_than_block_size_is_an_error() {
        let (head, _vm) = head();
        assert!(head.weights(&random_input(1, BLOCK + 1)).is_err());
    }

    fn random_input(b: usize, t: usize) -> Tensor {
        Tensor::randn(0f32, 1.0, (b, t, C), &Device::Cpu).unwrap() // [B, T, C]
    }

    /// `x` with its last position replaced by a fresh random vector.
    fn with_new_last_token(x: &Tensor) -> Tensor {
        let (b, t, c) = x.dims3().unwrap();
        let last = Tensor::randn(0f32, 1.0, (b, 1, c), &Device::Cpu).unwrap(); // [B, 1, C]
        Tensor::cat(&[x.i((.., 0..t - 1, ..)).unwrap(), last], 1).unwrap() // [B, T, C]
    }

    /// Largest absolute difference between two tensors of equal shape.
    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn head_maps_channels_to_head_size() {
        let (head, _vm) = head();
        let x = random_input(2, 5);

        assert_eq!(head.scores(&x).unwrap().dims(), &[2, 5, 5]); // [B, T, T]
        assert_eq!(head.weights(&x).unwrap().dims(), &[2, 5, 5]); // [B, T, T]
        assert_eq!(head.forward(&x).unwrap().dims(), &[2, 5, H]); // [B, T, H]
    }

    #[test]
    fn causal_mask_is_lower_triangular() {
        let mask: Vec<Vec<u8>> = causal_mask(3, &Device::Cpu).unwrap().to_vec2().unwrap();
        assert_eq!(mask, vec![vec![1, 0, 0], vec![1, 1, 0], vec![1, 1, 1]]);
    }

    #[test]
    fn every_row_of_attention_sums_to_one() {
        let (head, _vm) = head();
        let x = random_input(2, 5);

        let sums: Vec<Vec<f32>> = head
            .weights(&x)
            .unwrap()
            .sum(D::Minus1) // [B, T]
            .unwrap()
            .to_vec2()
            .unwrap();
        for s in sums.iter().flatten() {
            assert!((s - 1.0).abs() < 1e-5, "row sums to {s}");
        }
    }

    #[test]
    fn future_weights_are_exactly_zero() {
        // Not "small": exactly 0. e^-inf is 0 in floating point, and that
        // is what makes the mask airtight rather than approximately so.
        let (head, _vm) = head();
        let x = random_input(1, 4);
        let alpha: Vec<Vec<f32>> = head.weights(&x).unwrap().i(0).unwrap().to_vec2().unwrap(); // [T, T]

        for (t, row) in alpha.iter().enumerate() {
            for (s, &w) in row.iter().enumerate() {
                if s > t {
                    assert_eq!(w, 0.0, "α[{t}, {s}] = {w}, position {t} reads the future");
                }
            }
        }
        // Row 0 has only itself to read.
        assert_eq!(alpha[0], vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn masked_head_ignores_the_future() {
        // The test from step 2, turned into its opposite. Change only the
        // last position: the outputs at 0..T-1 must not move, and the output
        // at T-1 must, or the test would pass for a head that ignores its
        // input altogether.
        let (head, _vm) = head();
        let x = random_input(1, 4); // [1, 4, C]
        let x2 = with_new_last_token(&x); // [1, 4, C]

        let out1 = head.forward(&x).unwrap(); // [1, 4, H]
        let out2 = head.forward(&x2).unwrap(); // [1, 4, H]

        let past = max_diff(
            &out1.i((.., 0..3, ..)).unwrap(),
            &out2.i((.., 0..3, ..)).unwrap(),
        );
        let last = max_diff(&out1.i((.., 3, ..)).unwrap(), &out2.i((.., 3, ..)).unwrap());

        // A tolerance instead of exact equality, only because the matmul is
        // free to sum in a different order. A real leak moves things by
        // ~0.1, which is five orders of magnitude above this.
        assert!(past < 1e-6, "positions 0..3 reacted to position 3: {past}");
        assert!(
            last > 1e-4,
            "position 3 did not react to its own input: {last}"
        );
    }

    #[test]
    fn without_the_mask_the_future_leaks() {
        // The same experiment on the raw scores softmaxed directly, i.e.
        // the step-2 head. Position 0 now reacts to position 3: the mask,
        // and nothing else, is what stops it.
        let (head, _vm) = head();
        let x = random_input(1, 4);
        let x2 = with_new_last_token(&x);

        let unmasked = |x: &Tensor| softmax_last_dim(&head.scores(x).unwrap()).unwrap(); // [1, T, T]
        let row0 = |a: Tensor| a.i((0, 0)).unwrap(); // [T]

        let diff = max_diff(&row0(unmasked(&x)), &row0(unmasked(&x2)));
        assert!(
            diff > 1e-4,
            "position 0 did not react to position 3: {diff}"
        );
    }
}
