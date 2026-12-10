//! The decoder-only transformer (M4), built up one piece at a time.
//!
//! Shapes, throughout:
//!
//! - `B` batch, `T` time (positions in the window), `C` channels (embedding
//!   width), `H` head size, `V` vocabulary.
//!
//! Step 2: a single attention head, **without** the causal mask. It is not
//! yet usable for language modelling — every position can see the future —
//! and a test below says so out loud. Step 3 adds the mask and flips that
//! test.

use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias, ops::softmax_last_dim};

/// One head of self-attention.
///
/// Every position emits three vectors from its own embedding:
///
/// - a **query** — "what am I looking for?"
/// - a **key** — "what do I contain?"
/// - a **value** — "what do I hand over if someone attends to me?"
///
/// The query of position `i` is scored against the key of every position
/// `j`; the scores, softmaxed, are how much of `j`'s value flows into `i`'s
/// output. That weighted sum is the only way information moves *between*
/// positions anywhere in the transformer.
pub struct Head {
    key: Linear,
    query: Linear,
    value: Linear,
    head_size: usize,
}

impl Head {
    /// Three bias-free projections `C -> H`, as in GPT-2.
    pub fn new(n_embd: usize, head_size: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Head {
            key: linear_no_bias(n_embd, head_size, vb.pp("key"))?,
            query: linear_no_bias(n_embd, head_size, vb.pp("query"))?,
            value: linear_no_bias(n_embd, head_size, vb.pp("value"))?,
            head_size,
        })
    }

    /// The attention pattern: row `i` is how position `i` distributes its
    /// attention over all positions. `x` is [B, T, C], out is [B, T, T].
    pub fn weights(&self, x: &Tensor) -> Result<Tensor> {
        let q = self.query.forward(x)?; // [B, T, H]
        let k = self.key.forward(x)?; // [B, T, H]

        // Every query against every key: [B, T, H] @ [B, H, T] -> [B, T, T].
        // Entry (i, j) is the dot product of query i with key j.
        let kt = k.transpose(1, 2)?.contiguous()?; // [B, H, T]
        let scores = q.matmul(&kt)?; // [B, T, T]

        // Why divide by sqrt(H): q and k have roughly unit-variance entries,
        // so their dot product over H terms has variance ~H. Unscaled, large
        // H pushes the scores far apart, softmax saturates towards a one-hot,
        // and its gradient vanishes. Dividing by sqrt(H) brings the variance
        // back to ~1.
        let scores = (scores / (self.head_size as f64).sqrt())?; // [B, T, T]

        // Softmax over the last axis: for each query i, the weights over all
        // keys j are positive and sum to 1.
        softmax_last_dim(&scores) // [B, T, T]
    }

    /// `x` is [B, T, C], out is [B, T, H]: for every position, a weighted
    /// average of all positions' values.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let wei = self.weights(x)?; // [B, T, T]
        let v = self.value.forward(x)?; // [B, T, H]

        // [B, T, T] @ [B, T, H] -> [B, T, H]. Row i of the output is
        // sum over j of wei[i, j] * v[j].
        wei.matmul(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{D, DType, Device, IndexOp};
    use candle_nn::VarMap;

    const C: usize = 16;
    const H: usize = 8;

    fn head() -> (Head, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Head::new(C, H, vb).unwrap(), varmap)
    }

    fn random_input(b: usize, t: usize) -> Tensor {
        Tensor::randn(0f32, 1.0, (b, t, C), &Device::Cpu).unwrap() // [B, T, C]
    }

    #[test]
    fn head_maps_channels_to_head_size() {
        let (head, _vm) = head();
        let x = random_input(2, 5);

        assert_eq!(head.weights(&x).unwrap().dims(), &[2, 5, 5]); // [B, T, T]
        assert_eq!(head.forward(&x).unwrap().dims(), &[2, 5, H]); // [B, T, H]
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
    fn unmasked_head_sees_the_future() {
        // The bug step 3 fixes, pinned as a test so the fix is visible.
        // Change only the *last* position of the input; without a mask, the
        // output at position 0 changes too — position 0 is reading a token
        // it is supposed to predict.
        //
        // Step 3 turns this into its opposite: outputs at t are unchanged by
        // anything after t.
        let (head, _vm) = head();
        let x = random_input(1, 4); // [1, 4, C]

        let last = Tensor::randn(0f32, 1.0, (1, 1, C), &Device::Cpu).unwrap();
        let x2 = Tensor::cat(&[x.i((.., 0..3, ..)).unwrap(), last], 1).unwrap(); // [1, 4, C]

        let out1 = head.forward(&x).unwrap().i((0, 0)).unwrap(); // [H]
        let out2 = head.forward(&x2).unwrap().i((0, 0)).unwrap(); // [H]
        let diff = (out1 - out2)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff > 1e-4,
            "position 0 did not react to position 3: {diff}"
        );
    }
}
