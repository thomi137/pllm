//! The decoder-only transformer (M4), built up one piece at a time.
//!
//! Shapes, throughout:
//!
//! - `B` batch, `T` time (positions in the window), `C` channels (embedding
//!   width), `H` head size, `V` vocabulary.
//!
//! Bottom up: `Head` (one causal attention head) -> `MultiHeadAttention`
//! -> `Mlp` -> `Block` (pre-norm, residual, ReZero) -> `Gpt` (embeddings, N
//! blocks, final norm, output projection). Everything is sized by one
//! `Config`.

use candle_core::{D, Device, IndexOp, Result, Tensor};
use candle_nn::{Embedding, Init, Linear, Module, VarBuilder, embedding, linear, linear_no_bias};

use crate::lm::{LanguageModel, Mode};

/// The architecture: everything that fixes the *shape* of the weights.
///
/// Chosen once, at training time. A checkpoint is only loadable with the
/// config it was trained with, so this is what gets saved next to the
/// weights, and `generate` reads it from there rather than from flags.
/// Training settings (learning rate, steps, batch) are a separate concern
/// and do not belong here.
///
/// The CLI (M5) fills this from flags; it does not check it. Checking is
/// [`Config::validate`]'s job, so the rules live next to the struct.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// V: rows of the token embedding, columns of the output logits.
    pub vocab_size: usize,
    /// Longest context: rows of the position table, size of the mask.
    pub block_size: usize,
    /// C: width of every token's vector between blocks.
    pub n_embd: usize,
    /// Heads per attention layer. Each gets `n_embd / n_head` channels.
    pub n_head: usize,
    /// Transformer blocks stacked on top of each other.
    ///
    /// 0 is allowed, as an ablation: no blocks leaves
    /// `tok_emb + pos_emb -> ln_f -> w_out`, a bigram factorised through
    /// rank C. Whatever a full model fails to learn that this one learns,
    /// the blocks are responsible for.
    pub n_layer: usize,
    /// Dropout probability, applied in `Mode::Train` only: to α after the
    /// softmax, after each residual branch's output projection, and to the
    /// embeddings. 0.0 turns it off entirely.
    ///
    /// Not a shape, but it belongs to the architecture: the same weights
    /// trained with and without dropout are different models.
    pub dropout: f32,
}

impl Config {
    /// A starting point sized for a laptop CPU: about 1.1M parameters at
    /// vocab 1156, close to the bigram's 1.3M, so M3 vs M4 compares
    /// architectures rather than sizes.
    ///
    /// Dropout 0.0: it fights overfitting, and whether there is any is not
    /// known yet. Switching it on is a second experiment, once train and val
    /// loss actually drift apart.
    pub fn small(vocab_size: usize) -> Self {
        Config {
            vocab_size,
            block_size: 128,
            n_embd: 128,
            n_head: 4,
            n_layer: 4,
            dropout: 0.0,
        }
    }

    /// H: channels per head.
    pub fn head_size(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Rejects configs that cannot be built.
    ///
    /// The one non-obvious rule: `n_embd` must split evenly across the heads,
    /// because the heads' outputs are concatenated back to exactly `n_embd`
    /// channels. 128 / 3 would leave two channels with nowhere to come from.
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("vocab_size", self.vocab_size),
            ("block_size", self.block_size),
            ("n_embd", self.n_embd),
            ("n_head", self.n_head),
        ];
        for (name, value) in fields {
            if value == 0 {
                candle_core::bail!("{name} must be at least 1");
            }
        }
        if self.n_embd % self.n_head != 0 {
            candle_core::bail!(
                "n_embd {} is not divisible by n_head {}",
                self.n_embd,
                self.n_head
            );
        }
        // p = 1 would drop everything and divide the rest by 1 - p = 0.
        if !(0.0..1.0).contains(&self.dropout) {
            candle_core::bail!("dropout {} must be in [0, 1)", self.dropout);
        }
        Ok(())
    }
}

/// `w_out`'s std (design.md D7). Deliberately small, for a reason unrelated
/// to the residual stream: see [`Gpt::new`].
pub const OUTPUT_STD: f64 = 0.02;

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
    /// Additive causal mask, built once: 0 where `s <= t`, -inf where
    /// `s > t`. The *upper bound* on T, `block_size`, is fixed by the model
    /// config. Inputs may be shorter (`generate` feeds 1, 2, 3, ... tokens),
    /// so `weights` slices it to [T, T].
    ///
    /// A plain tensor, not a `Var`: the optimiser never sees it and it is not
    /// part of a checkpoint. It is rebuilt from the config.
    mask: Tensor, // [block_size, block_size], f32
    /// Dropout on α in `Mode::Train`.
    dropout: f32,
}

impl Head {
    /// Three bias-free projections `C -> H`, as in GPT-2, plus the causal
    /// mask for contexts up to `block_size` tokens. Kaiming throughout
    /// (candle's own default for `linear_no_bias`): with ReZero (`Block`)
    /// every branch starts at zero contribution regardless of its internal
    /// scale, so there is no init scale to tune here (design.md D7).
    pub fn new(
        n_embd: usize,
        head_size: usize,
        block_size: usize,
        dropout: f32,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Head {
            key: linear_no_bias(n_embd, head_size, vb.pp("key"))?,
            query: linear_no_bias(n_embd, head_size, vb.pp("query"))?,
            value: linear_no_bias(n_embd, head_size, vb.pp("value"))?,
            head_size,
            mask: causal_mask(block_size, vb.device())?,
            dropout,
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
        let t = scores.dim(1)?;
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
        //
        // Additive: score + 0 = score, score + (-inf) = -inf. The top-left
        // [T, T] corner of the stored mask is exactly the mask for length T,
        // and broadcast_add stretches it over the batch.
        let mask = self.mask.i((..t, ..t))?; // [T, T]
        let masked = scores.broadcast_add(&mask)?; // [B, T, T]

        // Softmax over s: for each query t, the weights over s <= t are
        // positive and sum to 1. Row t = 0 always has a single allowed entry,
        // so it is [1, 0, 0, ...]: the first token can only read itself.
        softmax_last(&masked) // [B, T, T]
    }

    /// `x` is [B, T, C], out is [B, T, H]: for every position `t`, a weighted
    /// average of the values at positions `s <= t`.
    pub fn forward(&self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let alpha = self.weights(x)?; // [B, T, T]

        // In training, randomly cut some of the attention links: position t
        // occasionally cannot read position s, so it cannot come to rely on
        // any single one. Rows then no longer sum to exactly 1; dropout
        // scales the survivors by 1/(1-p) so they do on average.
        let alpha = dropout(&alpha, self.dropout, mode)?; // [B, T, T]
        let v = self.value.forward(x)?; // [B, T, H]

        // [B, T, T] @ [B, T, H] -> [B, T, H]. Row t of the output is
        // sum over s of α[t, s] * v[s], and α[t, s] = 0 for s > t.
        alpha.matmul(&v)
    }
}

/// `n_head` heads side by side, each on its own `H = C / n_head` channels,
/// their outputs concatenated back to `C` and mixed by one projection.
///
/// Why several small heads instead of one big one: a single head produces
/// *one* attention pattern per position, one weighted average. Several heads
/// can attend to different things at once (one to the previous token,
/// another to the start of the word), at the same total width and
/// roughly the same parameter count.
pub struct MultiHeadAttention {
    heads: Vec<Head>,
    /// C -> C. Concatenation only stacks the heads' results next to each
    /// other; this is where they are combined. GPT-2 calls it `c_proj`.
    proj: Linear,
    /// Dropout on the output, before it is added to the residual stream.
    dropout: f32,
}

impl MultiHeadAttention {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        cfg.validate()?;
        let mut heads = Vec::with_capacity(cfg.n_head);
        for i in 0..cfg.n_head {
            // Each head under its own name, so each gets its own weights.
            // With one shared prefix they would silently be the same head
            // n times over.
            let head = Head::new(
                cfg.n_embd,
                cfg.head_size(),
                cfg.block_size,
                cfg.dropout,
                vb.pp(format!("head{i}")),
            )?;
            heads.push(head);
        }
        Ok(MultiHeadAttention {
            heads,
            proj: linear(cfg.n_embd, cfg.n_embd, vb.pp("proj"))?,
            dropout: cfg.dropout,
        })
    }

    /// `x` is [B, T, C], out is [B, T, C].
    pub fn forward(&self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        // One loop over the heads rather than one batched reshape: slower,
        // but every head is visibly the `Head` above, unchanged.
        let mut outs = Vec::with_capacity(self.heads.len());
        for head in &self.heads {
            outs.push(head.forward(x, mode)?); // [B, T, H]
        }
        // n_head pieces of H channels, side by side: n_head * H = C.
        let cat = Tensor::cat(&outs, 2)?; // [B, T, C]
        let out = self.proj.forward(&cat)?; // [B, T, C]
        dropout(&out, self.dropout, mode) // [B, T, C]
    }
}

/// The feed-forward network: `C -> 4C -> C`, with a GELU in between.
///
/// The division of labour in a transformer block: attention is where
/// positions *exchange* information, and this is where each position
/// *processes* what it has gathered, on its own. The same weights are applied
/// to every position independently; nothing here looks sideways.
///
/// Why widen to 4C: the hidden layer is where the non-linearity acts, and a
/// wider one can carve the input space into more regions. 4x is GPT-2's
/// ratio. Most of a transformer's parameters sit here, not in attention:
/// 8C² per block here against 4C² for attention.
pub struct Mlp {
    /// C -> 4C. GPT-2 calls it `c_fc`.
    fc: Linear,
    /// 4C -> C, back to the width the residual stream carries. GPT-2: `c_proj`.
    proj: Linear,
    /// Dropout on the output, before it is added to the residual stream.
    dropout: f32,
}

impl Mlp {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let c = cfg.n_embd;
        Ok(Mlp {
            fc: linear(c, 4 * c, vb.pp("fc"))?,
            proj: linear(4 * c, c, vb.pp("proj"))?,
            dropout: cfg.dropout,
        })
    }

    /// `x` is [B, T, C], out is [B, T, C].
    pub fn forward(&self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let h = self.fc.forward(x)?; // [B, T, 4C]

        // GELU, x·Φ(x): close to ReLU for large |x|, but smooth around 0 and
        // slightly negative just below it, so small negative inputs still
        // pass a gradient. candle's `gelu` is the tanh approximation, which
        // is the one GPT-2 used.
        let h = h.gelu()?; // [B, T, 4C]

        let out = self.proj.forward(&h)?; // [B, T, C]
        dropout(&out, self.dropout, mode) // [B, T, C]
    }
}

/// LayerNorm, written out: normalise each position's C channels to mean 0
/// and variance 1, then scale by γ and shift by β (both learned, `[C]`).
///
/// ```text
/// x̂ = (x - mean(x)) / √(var(x) + ε)        over the last axis, per position
/// y = γ · x̂ + β
/// ```
///
/// Why not candle's `LayerNorm`: for contiguous input it calls a fused
/// kernel through `apply_op3_no_bwd`, which records no backward pass. The
/// output is then a leaf of the graph, and the gradient silently stops
/// there: γ, β and everything *below* the norm never train, with no error.
/// That was M4's bug for its first two weeks: only `w_out`, above `ln_f`,
/// ever learned (history/m4-transformer.md). Built from ordinary tensor ops,
/// every step here has a backward pass.
pub struct LayerNorm {
    gamma: Tensor, // [C], starts at 1
    beta: Tensor,  // [C], starts at 0
    eps: f64,
}

/// A LayerNorm over `size` channels. The parameter names `weight` and
/// `bias` are candle's, so checkpoints and tests see the same names.
pub fn layer_norm(size: usize, eps: f64, vb: VarBuilder) -> Result<LayerNorm> {
    Ok(LayerNorm {
        gamma: vb.get_with_hints(size, "weight", Init::Const(1.0))?,
        beta: vb.get_with_hints(size, "bias", Init::Const(0.0))?,
        eps,
    })
}

impl Module for LayerNorm {
    /// `x` is [..., C], out is [..., C].
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let c = x.dim(D::Minus1)? as f64;
        let mean = (x.sum_keepdim(D::Minus1)? / c)?; // [..., 1]
        let centred = x.broadcast_sub(&mean)?; // [..., C]
        // The biased variance (divide by C, not C - 1), as LayerNorm defines it.
        let var = (centred.sqr()?.sum_keepdim(D::Minus1)? / c)?; // [..., 1]
        let x_hat = centred.broadcast_div(&(var + self.eps)?.sqrt()?)?; // [..., C]
        x_hat.broadcast_mul(&self.gamma)?.broadcast_add(&self.beta) // [..., C]
    }
}

/// One transformer block, pre-norm:
///
/// ```text
/// x = x + attn(ln1(x))
/// x = x + mlp(ln2(x))
/// ```
///
/// The `x +` is the residual connection: each sublayer only *adds* to a
/// running stream instead of replacing it. Through one block the derivative
/// is I + ∂F/∂x, so the gradient always has a direct identity path back to
/// the input, however many blocks are stacked.
///
/// Pre-norm vs post-norm. Post-norm, the original 2017 layout, is
/// `x = LN(x + attn(x))`: the normalisation sits *on* the residual path, so
/// the derivative is no longer I + ∂F/∂x, and deep stacks need
/// learning-rate warmup just to converge. Pre-norm normalises only what
/// goes *into* each sublayer and leaves the stream purely additive. GPT-2
/// onwards does it this way.
///
/// The consequence: the stream itself is never normalised and grows with
/// every block. The model therefore needs one final LayerNorm, `ln_f`, after
/// the last block and before the output projection (step 5).
///
/// **ReZero** (design.md D7). Each branch is scaled by a learned scalar,
/// `alpha_attn` / `alpha_mlp`, started at exactly 0:
///
/// ```text
/// x = x + alpha_attn * attn(ln1(x))
/// x = x + alpha_mlp  * mlp(ln2(x))
/// ```
///
/// At init every block is therefore the exact identity, whatever scale its
/// internal weights start at — a 4-layer and a 0-layer model give bit-
/// identical logits before a single training step. This is what the old
/// `1/√(2N)` scaling on the residual projections was reaching for (keep the
/// stream from being overwritten at init) without actually achieving it:
/// that factor only shrank the branch, it never zeroed it, so it still
/// depended on the embedding scale matching it (history/m4-transformer.md).
/// ReZero makes the two independent, so plain Kaiming is safe everywhere
/// and training decides how much each branch should contribute.
pub struct Block {
    /// Two separate LayerNorms, two separate sets of γ and β. Calling one
    /// LayerNorm twice would share them between the attention and MLP
    /// branches: it still trains, only worse, so nothing flags it.
    ln1: LayerNorm,
    attn: MultiHeadAttention,
    ln2: LayerNorm,
    mlp: Mlp,
    /// Scalar, shape [1]: broadcasts over [B, T, C]. A `Var`, so the
    /// optimiser moves it like any other weight.
    alpha_attn: Tensor,
    alpha_mlp: Tensor,
}

impl Block {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Block {
            ln1: layer_norm(cfg.n_embd, 1e-5, vb.pp("ln1"))?,
            attn: MultiHeadAttention::new(cfg, vb.pp("attn"))?,
            ln2: layer_norm(cfg.n_embd, 1e-5, vb.pp("ln2"))?,
            mlp: Mlp::new(cfg, vb.pp("mlp"))?,
            alpha_attn: vb.get_with_hints(1, "alpha_attn", Init::Const(0.0))?,
            alpha_mlp: vb.get_with_hints(1, "alpha_mlp", Init::Const(0.0))?,
        })
    }

    /// `x` is [B, T, C], out is [B, T, C].
    pub fn forward(&self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        // Communicate: positions read from each other.
        let a = self.attn.forward(&self.ln1.forward(x)?, mode)?; // [B, T, C]
        let x = (x + a.broadcast_mul(&self.alpha_attn)?)?; // [B, T, C]

        // Compute: each position processes what it read, on its own.
        let m = self.mlp.forward(&self.ln2.forward(&x)?, mode)?; // [B, T, C]
        x + m.broadcast_mul(&self.alpha_mlp)? // [B, T, C]
    }
}

/// The whole decoder-only transformer:
///
/// ```text
/// idx [B, T]
///   -> tok_emb[idx] + pos_emb[0..T]     [B, T, C]
///   -> Block x N                        [B, T, C]
///   -> ln_f                             [B, T, C]
///   -> w_out                            [B, T, V]  logits
/// ```
pub struct Gpt {
    cfg: Config,
    /// [V, C]: one learned vector per token. What a token *is*.
    tok_emb: Embedding,
    /// [block_size, C]: one learned vector per position. *Where* it is.
    /// Attention itself is blind to order: permute the inputs and the
    /// outputs permute with them. This table is the only thing that tells
    /// position 3 from position 7 (design.md D2).
    pos_emb: Embedding,
    blocks: Vec<Block>,
    /// The final norm. Pre-norm blocks never normalise the stream itself, so
    /// after N blocks it has grown; this brings it back to unit scale before
    /// the output projection. Easy to forget: it sits outside the block loop.
    ln_f: LayerNorm,
    /// [C] -> [V], no bias, as in GPT-2. GPT-2 also *ties* this weight to
    /// `tok_emb`; not done here, to keep the two roles separate.
    w_out: Linear,
}

impl Gpt {
    /// Kaiming throughout (candle's own defaults for `linear` and
    /// `embedding`), plus one deliberate exception: `w_out` (below). ReZero
    /// in `Block` is what makes this safe — see its doc comment.
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        cfg.validate()?;
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            blocks.push(Block::new(cfg, vb.pp(format!("block{i}")))?);
        }

        // w_out starts small (std 0.02, as GPT-2), unlike every other
        // weight here. ln_f hands it unit-variance vectors, so each logit is
        // a sum of C terms with variance 0.02²: logits ~ N(0, C·0.0004),
        // about 0.05 at C = 128. Nearly equal logits mean a nearly uniform
        // prediction, and a step-0 loss of about ln(V). With candle's
        // default init the logit variance would be ~2 and the loss would
        // start near ln(V) + 1. Unrelated to the residual-stream question
        // that ReZero settles: this is about the *output* distribution, not
        // about one branch overwriting another.
        let w_out = vb.get_with_hints(
            (cfg.vocab_size, cfg.n_embd),
            "w_out.weight",
            Init::Randn {
                mean: 0.0,
                stdev: OUTPUT_STD,
            },
        )?;

        Ok(Gpt {
            cfg: *cfg,
            tok_emb: embedding(cfg.vocab_size, cfg.n_embd, vb.pp("tok_emb"))?,
            pos_emb: embedding(cfg.block_size, cfg.n_embd, vb.pp("pos_emb"))?,
            blocks,
            ln_f: layer_norm(cfg.n_embd, 1e-5, vb.pp("ln_f"))?,
            w_out: Linear::new(w_out, None),
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }
}

impl LanguageModel for Gpt {
    /// `idx` is [B, T] token ids, out is [B, T, V] logits.
    fn forward(&self, idx: &Tensor, mode: Mode) -> Result<Tensor> {
        let (_b, t) = idx.dims2()?;
        if t > self.cfg.block_size {
            candle_core::bail!(
                "context of {t} tokens exceeds block_size {}",
                self.cfg.block_size
            );
        }

        let tok = self.tok_emb.forward(idx)?; // [B, T, C]
        let positions = Tensor::arange(0u32, t as u32, idx.device())?; // [T]: 0, 1, ..., T-1
        let pos = self.pos_emb.forward(&positions)?; // [T, C]

        // Same position vectors for every sequence in the batch.
        let x = tok.broadcast_add(&pos)?; // [B, T, C]

        // x⁽⁰⁾, the start of the residual stream.
        let mut x = dropout(&x, self.cfg.dropout, mode)?; // [B, T, C]

        for block in &self.blocks {
            x = block.forward(&x, mode)?; // [B, T, C]
        }

        let x = self.ln_f.forward(&x)?; // [B, T, C]
        self.w_out.forward(&x) // [B, T, V]
    }

    fn block_size(&self) -> usize {
        self.cfg.block_size
    }
}

/// Dropout, explicitly: in `Mode::Train` each entry is zeroed with
/// probability `p` and the survivors are scaled by 1/(1-p), so the expected
/// value is unchanged. In `Mode::Eval`, or with `p = 0`, `x` passes through
/// untouched: no random mask is drawn at all, so a run with dropout 0.0 is
/// the same computation as a model without dropout.
fn dropout(x: &Tensor, p: f32, mode: Mode) -> Result<Tensor> {
    match mode {
        Mode::Train if p > 0.0 => candle_nn::ops::dropout(x, p),
        _ => Ok(x.clone()),
    }
}

/// Softmax over the last axis, written out:
///
/// ```text
/// softmax(z)_i = exp(z_i - max z) / Σ_j exp(z_j - max z)
/// ```
///
/// Subtracting the row's maximum changes nothing mathematically (it cancels
/// between numerator and denominator) but keeps exp from overflowing. A
/// masked -inf becomes exp(-inf) = 0, exactly.
///
/// Why not candle's `softmax_last_dim`: like its fused LayerNorm, it runs
/// through `apply_op1_no_bwd` and records no backward pass. In attention
/// that cut W_Q and W_K off from the loss; W_V still trained, through the
/// matmul α·V that comes after it.
fn softmax_last(z: &Tensor) -> Result<Tensor> {
    let max = z.max_keepdim(D::Minus1)?; // [..., 1]
    let e = z.broadcast_sub(&max)?.exp()?; // [..., N]
    let sum = e.sum_keepdim(D::Minus1)?; // [..., 1]
    e.broadcast_div(&sum) // [..., N]
}

/// The additive causal mask, [T, T] in f32: 0 where `s <= t` (may attend),
/// -inf where `s > t` (the future). Added to the scores, it leaves the past
/// untouched and pushes the future to -inf.
///
/// ```text
/// T = 4     s=0  s=1  s=2  s=3
///   t=0      0   -∞   -∞   -∞
///   t=1      0    0   -∞   -∞
///   t=2      0    0    0   -∞
///   t=3      0    0    0    0
/// ```
///
/// The diagonal is always 0, so no row is ever *all* -inf. That matters: a
/// softmax over a row of only -inf is 0/0 = NaN.
///
/// The mask is the whole of causality. Nothing else in the model knows which
/// direction time runs in.
fn causal_mask(t: usize, device: &Device) -> Result<Tensor> {
    let mut mask = Vec::with_capacity(t * t);
    for row in 0..t {
        for col in 0..t {
            mask.push(if col <= row {
                0.0f32
            } else {
                f32::NEG_INFINITY
            });
        }
    }
    Tensor::from_vec(mask, (t, t), device) // [T, T]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::Sampling;
    use candle_core::{D, DType, IndexOp};
    use candle_nn::VarMap;

    const C: usize = 16;
    const H: usize = 8;
    const BLOCK: usize = 6;

    fn head() -> (Head, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Head::new(C, H, BLOCK, 0.0, vb).unwrap(), varmap)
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
        assert_eq!(head.forward(&x, Mode::Eval).unwrap().dims(), &[2, 5, H]); // [B, T, H]
    }

    #[test]
    fn causal_mask_is_zero_on_and_below_the_diagonal() {
        let mask: Vec<Vec<f32>> = causal_mask(3, &Device::Cpu).unwrap().to_vec2().unwrap();
        let inf = f32::NEG_INFINITY;
        assert_eq!(
            mask,
            vec![
                vec![0.0, inf, inf],
                vec![0.0, 0.0, inf],
                vec![0.0, 0.0, 0.0]
            ]
        );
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
    fn row_t_reads_exactly_t_plus_one_positions() {
        // Rules out a mask pointing the wrong way. An inverted or transposed
        // mask still gives rows that sum to 1 and zeros somewhere, but row t
        // would read T - t positions (itself and the *future*), not t + 1.
        // The model would then be worse than a bigram with code that looks
        // right.
        let (head, _vm) = head();
        let alpha = head.weights(&random_input(2, BLOCK)).unwrap(); // [2, T, T]
        for b in 0..2 {
            let rows: Vec<Vec<f32>> = alpha.i(b).unwrap().to_vec2().unwrap(); // [T, T]
            for (t, row) in rows.iter().enumerate() {
                let nonzero: Vec<usize> = (0..BLOCK).filter(|&s| row[s] != 0.0).collect();
                let expected: Vec<usize> = (0..=t).collect();
                assert_eq!(nonzero, expected, "row {t} reads the wrong positions");
            }
        }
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

        let out1 = head.forward(&x, Mode::Eval).unwrap(); // [1, 4, H]
        let out2 = head.forward(&x2, Mode::Eval).unwrap(); // [1, 4, H]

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

        let unmasked = |x: &Tensor| softmax_last(&head.scores(x).unwrap()).unwrap(); // [1, T, T]
        let row0 = |a: Tensor| a.i((0, 0)).unwrap(); // [T]

        let diff = max_diff(&row0(unmasked(&x)), &row0(unmasked(&x2)));
        assert!(
            diff > 1e-4,
            "position 0 did not react to position 3: {diff}"
        );
    }

    // Config ----------------------------------------------------------

    /// C = 16 split over 4 heads of H = 4.
    fn small_cfg() -> Config {
        Config {
            vocab_size: 10,
            block_size: BLOCK,
            n_embd: C,
            n_head: 4,
            n_layer: 1,
            dropout: 0.0,
        }
    }

    #[test]
    fn config_rejects_channels_that_do_not_split_across_heads() {
        let cfg = Config {
            n_head: 3,
            ..small_cfg()
        };
        assert!(cfg.validate().is_err(), "16 channels over 3 heads");
        assert!(small_cfg().validate().is_ok());
    }

    #[test]
    fn config_rejects_zero_sizes() {
        let cfg = Config {
            n_embd: 0,
            ..small_cfg()
        };
        assert!(cfg.validate().is_err());
    }

    //  Multi-head attention

    fn mha() -> (MultiHeadAttention, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (MultiHeadAttention::new(&small_cfg(), vb).unwrap(), varmap)
    }

    #[test]
    fn multi_head_keeps_the_channel_width() {
        let (mha, _vm) = mha();
        let x = random_input(2, 5); // [B, T, C]
        assert_eq!(mha.forward(&x, Mode::Eval).unwrap().dims(), &[2, 5, C]); // [B, T, C]
    }

    #[test]
    fn every_head_has_its_own_weights() {
        // 4 heads x (key, query, value) + proj weight + proj bias = 14.
        // If the heads shared a name prefix they would share their weights,
        // the count would be 5, and multi-head would silently be one head.
        let (_mha, varmap) = mha();
        assert_eq!(varmap.all_vars().len(), 4 * 3 + 2);
    }

    #[test]
    fn multi_head_is_still_causal() {
        // Concatenation and projection work on each position separately, so
        // they cannot reintroduce a leak. This checks that they do not.
        let (mha, _vm) = mha();
        let x = random_input(1, 4);
        let x2 = with_new_last_token(&x);

        let out1 = mha.forward(&x, Mode::Eval).unwrap(); // [1, 4, C]
        let out2 = mha.forward(&x2, Mode::Eval).unwrap(); // [1, 4, C]
        let past = max_diff(
            &out1.i((.., 0..3, ..)).unwrap(),
            &out2.i((.., 0..3, ..)).unwrap(),
        );
        assert!(past < 1e-6, "positions 0..3 reacted to position 3: {past}");
    }

    // MLP

    fn mlp() -> (Mlp, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Mlp::new(&small_cfg(), vb).unwrap(), varmap)
    }

    #[test]
    fn mlp_keeps_the_channel_width() {
        let (mlp, _vm) = mlp();
        let x = random_input(2, 5); // [B, T, C]
        assert_eq!(mlp.forward(&x, Mode::Eval).unwrap().dims(), &[2, 5, C]); // [B, T, C]
    }

    #[test]
    fn mlp_has_8c_squared_plus_5c_parameters() {
        // fc: C*4C weights + 4C bias, proj: 4C*C weights + C bias.
        let (_mlp, varmap) = mlp();
        let params: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
        assert_eq!(params, 8 * C * C + 5 * C);
    }

    #[test]
    fn mlp_treats_every_position_on_its_own() {
        // Running the whole sequence at once must give exactly what running
        // each position alone gives. If any position's output depended on
        // another position, the two would differ.
        let (mlp, _vm) = mlp();
        let x = random_input(1, 4); // [1, 4, C]
        let together = mlp.forward(&x, Mode::Eval).unwrap(); // [1, 4, C]

        for t in 0..4 {
            let alone = mlp
                .forward(&x.i((.., t..t + 1, ..)).unwrap(), Mode::Eval)
                .unwrap(); // [1, 1, C]
            let diff = max_diff(&together.i((.., t..t + 1, ..)).unwrap(), &alone);
            assert!(
                diff < 1e-6,
                "position {t} depends on its neighbours: {diff}"
            );
        }
    }

    // Block

    fn block() -> (Block, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Block::new(&small_cfg(), vb).unwrap(), varmap)
    }

    #[test]
    fn block_keeps_the_channel_width() {
        let (block, _vm) = block();
        let x = random_input(2, 5); // [B, T, C]
        assert_eq!(block.forward(&x, Mode::Eval).unwrap().dims(), &[2, 5, C]); // [B, T, C]
    }

    #[test]
    fn block_is_still_causal() {
        // LayerNorm normalises each position over its own C channels, never
        // across positions, so it cannot leak either.
        let (block, _vm) = block();
        let x = random_input(1, 4);
        let x2 = with_new_last_token(&x);

        let out1 = block.forward(&x, Mode::Eval).unwrap(); // [1, 4, C]
        let out2 = block.forward(&x2, Mode::Eval).unwrap(); // [1, 4, C]
        let past = max_diff(
            &out1.i((.., 0..3, ..)).unwrap(),
            &out2.i((.., 0..3, ..)).unwrap(),
        );
        assert!(past < 1e-6, "positions 0..3 reacted to position 3: {past}");
    }

    #[test]
    fn layer_norm_matches_candle() {
        // Same numbers as candle's own LayerNorm, which is right in the
        // forward direction; only its backward is missing.
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let ours = layer_norm(C, 1e-5, vb.pp("ln")).unwrap();
        let theirs = candle_nn::layer_norm(C, 1e-5, vb.pp("ln")).unwrap(); // same γ, β
        let x = random_input(2, 5); // [B, T, C]
        let diff = max_diff(&ours.forward(&x).unwrap(), &theirs.forward(&x).unwrap());
        assert!(diff < 1e-5, "differs from candle by {diff}");
    }

    #[test]
    fn layer_norm_passes_the_gradient_on() {
        // The bug: candle's fused LayerNorm returns no gradient for its
        // input, γ or β. Here all three must get one, and a non-zero one.
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let ln = layer_norm(C, 1e-5, vb).unwrap();
        let x = candle_core::Var::from_tensor(&random_input(2, 5)).unwrap(); // [B, T, C]
        // A random weighting, so the loss is not one that LayerNorm makes
        // constant (the plain sum of a normalised row is always 0).
        let w = random_input(2, 5);
        let loss = (ln.forward(x.as_tensor()).unwrap() * w)
            .unwrap()
            .sum_all()
            .unwrap();
        let grads = loss.backward().unwrap();
        for (name, t) in [("x", x.as_tensor()), ("γ", &ln.gamma), ("β", &ln.beta)] {
            let g = grads
                .get(t)
                .unwrap_or_else(|| panic!("no gradient for {name}"));
            let size = g
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(size > 1e-6, "gradient for {name} is zero");
        }
    }

    #[test]
    fn ln1_and_ln2_have_their_own_parameters() {
        // attention 4*3 + 2, MLP 4, 2 LayerNorms with γ and β each, and the
        // 2 ReZero scalars: 24. One LayerNorm used twice would give 22.
        let (_block, varmap) = block();
        assert_eq!(varmap.all_vars().len(), (4 * 3 + 2) + 4 + 2 * 2 + 2);
    }

    /// Sample standard deviation of all entries of a tensor.
    fn std_of(t: &Tensor) -> f64 {
        let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
        (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt()
    }

    #[test]
    fn rezero_scalars_start_at_zero_and_make_the_block_the_identity() {
        // design.md D7: no residual-projection scaling anymore. A fresh
        // block must add exactly 0 to its input, whatever its internal
        // weights are, because alpha_attn and alpha_mlp start at 0.
        let (block, _vm) = block();
        assert_eq!(std_of(&block.alpha_attn), 0.0);
        assert_eq!(block.alpha_attn.to_vec1::<f32>().unwrap(), vec![0.0]);
        assert_eq!(block.alpha_mlp.to_vec1::<f32>().unwrap(), vec![0.0]);

        let x = random_input(2, 5); // [B, T, C]
        let out = block.forward(&x, Mode::Eval).unwrap();
        assert_eq!(max_diff(&x, &out), 0.0, "a fresh block is not the identity");
    }

    // Gpt

    use crate::data::{BatchShape, Dataset, Rng, Split, uniform_baseline};
    use crate::lm::estimate_loss;
    use candle_nn::{AdamW, Optimizer, ParamsAdamW};

    fn gpt(cfg: &Config) -> (Gpt, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Gpt::new(cfg, vb).unwrap(), varmap)
    }

    fn ids(v: &[u32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), (1, v.len()), &Device::Cpu).unwrap() // [1, T]
    }

    #[test]
    fn gpt_maps_ids_to_logits() {
        let cfg = small_cfg();
        let (gpt, _vm) = gpt(&cfg);
        let idx = Tensor::from_vec(vec![1u32, 2, 3, 4, 5, 6, 7, 8], (2, 4), &Device::Cpu).unwrap(); // [B, T]
        assert_eq!(
            gpt.forward(&idx, Mode::Eval).unwrap().dims(),
            &[2, 4, cfg.vocab_size]
        ); // [B, T, V]
    }

    #[test]
    fn gpt_is_causal_end_to_end() {
        // The same test as for every layer, now through embeddings, all
        // blocks, ln_f and w_out: change the last token, earlier logits stay.
        let (gpt, _vm) = gpt(&small_cfg());
        let a = gpt.forward(&ids(&[1, 2, 3, 4]), Mode::Eval).unwrap(); // [1, 4, V]
        let b = gpt.forward(&ids(&[1, 2, 3, 9]), Mode::Eval).unwrap(); // [1, 4, V]

        let past = max_diff(&a.i((.., 0..3, ..)).unwrap(), &b.i((.., 0..3, ..)).unwrap());
        let last = max_diff(&a.i((.., 3, ..)).unwrap(), &b.i((.., 3, ..)).unwrap());
        assert!(past < 1e-5, "logits 0..3 reacted to token 3: {past}");
        assert!(last > 1e-6, "logits 3 did not react to token 3: {last}");
    }

    #[test]
    fn gpt_rejects_a_context_longer_than_block_size() {
        let (gpt, _vm) = gpt(&small_cfg());
        let too_long: Vec<u32> = vec![1; BLOCK + 1];
        assert!(gpt.forward(&ids(&too_long), Mode::Eval).is_err());
    }

    #[test]
    fn gpt_generates_past_block_size() {
        // generate() crops the context to block_size, so the position table
        // is never indexed past its end, however long the output gets.
        let cfg = small_cfg();
        let (gpt, _vm) = gpt(&cfg);
        let out = gpt
            .generate(
                &[1],
                3 * BLOCK,
                &Sampling::default(),
                &mut Rng::new(1),
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(out.len(), 1 + 3 * BLOCK);
        assert!(out.iter().all(|&t| (t as usize) < cfg.vocab_size));
    }

    #[test]
    fn untrained_gpt_starts_at_ln_v() {
        // The step-0 check. w_out's small init makes the logits nearly equal,
        // so the prediction is nearly uniform and the loss nearly ln(V). If
        // this is clearly off, the init or ln_f is wrong, and that is far
        // easier to find now than after training. ReZero makes this exact
        // rather than approximate for any n_layer: the blocks contribute
        // nothing at all at init, so this is really a test of `w_out` alone.
        let vocab = 64;
        let cfg = Config {
            vocab_size: vocab,
            n_layer: 2,
            ..small_cfg()
        };
        let data = Dataset::new(
            (0..2000u32).map(|i| (i * 7) % vocab as u32).collect(),
            vocab,
            0.1,
        );
        let ln_v = uniform_baseline(vocab);

        let (gpt, _vm) = gpt(&cfg);
        let loss = estimate_loss(
            &gpt,
            &data,
            Split::Train,
            5,
            BatchShape {
                batch: 16,
                block: BLOCK,
            },
            &mut Rng::new(7),
            &Device::Cpu,
        )
        .unwrap();
        assert!(
            (loss - ln_v).abs() < 0.1,
            "step-0 loss {loss:.4}, ln V = {ln_v:.4}"
        );
    }

    #[test]
    fn deep_and_shallow_models_are_bit_identical_at_init() {
        // The residual wiring test, in its ReZero form: unlike the old
        // 1/√(2N) scaling, no manual zeroing is needed to see a 4-block
        // model collapse to the 0-block one. Both are built over one VarMap,
        // so they share tok_emb, pos_emb, ln_f and w_out by name; the only
        // difference is the (inert) blocks. A block that *replaced* the
        // stream anywhere (x = attn(ln1(x))) would fail this immediately.
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let deep = Gpt::new(
            &Config {
                n_layer: 4,
                ..small_cfg()
            },
            vb.clone(),
        )
        .unwrap();
        let shallow = Gpt::new(
            &Config {
                n_layer: 0,
                ..small_cfg()
            },
            vb,
        )
        .unwrap();

        let x = ids(&[1, 2, 3, 4, 5]);
        let diff = max_diff(
            &deep.forward(&x, Mode::Eval).unwrap(),
            &shallow.forward(&x, Mode::Eval).unwrap(),
        );
        assert_eq!(diff, 0.0, "the blocks already change the logits at init");
    }

    #[test]
    fn gpt_learns_what_a_bigram_cannot() {
        // The corpus repeats 0 1 0 2. After a 1 or a 2 the next token is
        // certainly 0, but after a 0 it is 1 or 2, and only the token
        // *before* the 0 says which. A bigram sees one token, so at every
        // 0 it can do no better than a coin flip: half the positions cost
        // ln 2, an average loss of at least 0.5·ln 2 = 0.347.
        //
        // The transformer sees the whole window. Its only unavoidable loss
        // is a window that *starts* on a 0, which has no predecessor: at
        // most 1/T of the positions, half the time, so 0.5·ln 2 / 6 = 0.058.
        //
        // How fast it gets there varies a lot between runs, because candle's
        // init is not seeded. Measured over 600 steps at lr 0.03: 0.09 to
        // 0.17 by step 400 and still falling. (At lr 0.01 one run in four
        // was still at 0.20 after 1250 steps.) The bound 0.25 is clearly
        // below the bigram floor, which is the claim, without demanding full
        // convergence from a unit test.
        let cfg = Config {
            vocab_size: 3,
            n_layer: 2,
            ..small_cfg()
        };
        let tokens: Vec<u32> = (0..4000).map(|i| [0, 1, 0, 2][i % 4]).collect();
        let data = Dataset::new(tokens, cfg.vocab_size, 0.1);
        let shape = BatchShape {
            batch: 16,
            block: BLOCK,
        };

        let (gpt, varmap) = gpt(&cfg);
        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: 0.03,
                ..Default::default()
            },
        )
        .unwrap();
        let mut rng = Rng::new(3);
        for _ in 0..600 {
            let (x, y) = data
                .batch(Split::Train, shape, &mut rng, &Device::Cpu)
                .unwrap();
            let loss = gpt.loss(&x, &y, Mode::Train).unwrap();
            opt.backward_step(&loss).unwrap();
        }

        let val =
            estimate_loss(&gpt, &data, Split::Val, 10, shape, &mut rng, &Device::Cpu).unwrap();
        let bigram_floor = 0.5 * 2f64.ln();
        assert!(
            val < 0.25,
            "val {val:.3}: should head for 0.058, well below the bigram floor {bigram_floor:.3}"
        );
    }

    #[test]
    fn two_steps_move_every_parameter() {
        // The test that would have caught M4's LayerNorm bug on day one:
        // two optimiser steps must change every single parameter. A
        // parameter that stays put gets no gradient, and something between
        // it and the loss has cut the graph. Under the default init every
        // parameter's gradient is non-zero by the second step: under ReZero
        // the branch weights get none in the first, while α is still 0
        // and the branch's output is multiplied away. Step 1 moves α, step
        // 2 everything else.
        let cfg = Config {
            n_layer: 2,
            ..small_cfg()
        };
        let (gpt, varmap) = gpt(&cfg);
        let before: Vec<(String, Tensor)> = {
            let vars = varmap.data().lock().unwrap();
            vars.iter()
                .map(|(n, v)| (n.clone(), v.as_tensor().copy().unwrap()))
                .collect()
        };

        let data = Dataset::new((0..2000u32).map(|i| (i * 7) % 10).collect(), 10, 0.1);
        let shape = BatchShape {
            batch: 8,
            block: BLOCK,
        };
        let (x, y) = data
            .batch(Split::Train, shape, &mut Rng::new(1), &Device::Cpu)
            .unwrap();
        let mut opt = AdamW::new(varmap.all_vars(), ParamsAdamW::default()).unwrap();
        for _ in 0..2 {
            opt.backward_step(&gpt.loss(&x, &y, Mode::Train).unwrap())
                .unwrap();
        }

        let vars = varmap.data().lock().unwrap();
        let mut frozen = Vec::new();
        for (name, old) in &before {
            if max_diff(vars[name].as_tensor(), old) == 0.0 {
                frozen.push(name.clone());
            }
        }
        frozen.sort();
        assert!(frozen.is_empty(), "never updated: {frozen:?}");
        assert_eq!(before.len(), vars.len());
    }

    // Dropout

    #[test]
    fn zero_layers_is_a_valid_ablation() {
        // No blocks: embeddings -> ln_f -> w_out. Must build and run.
        let cfg = Config {
            n_layer: 0,
            ..small_cfg()
        };
        assert!(cfg.validate().is_ok());
        let (gpt, varmap) = gpt(&cfg);
        assert_eq!(
            gpt.forward(&ids(&[1, 2, 3]), Mode::Eval).unwrap().dims(),
            &[1, 3, cfg.vocab_size]
        );
        // tok_emb, pos_emb, ln_f (γ, β), w_out: 5 tensors, no block weights.
        assert_eq!(varmap.all_vars().len(), 5);
    }

    #[test]
    fn config_rejects_dropout_outside_zero_to_one() {
        for p in [-0.1, 1.0, 1.5] {
            let cfg = Config {
                dropout: p,
                ..small_cfg()
            };
            assert!(cfg.validate().is_err(), "dropout {p} accepted");
        }
        let cfg = Config {
            dropout: 0.5,
            ..small_cfg()
        };
        assert!(cfg.validate().is_ok());
    }

    /// Two models over the *same* VarMap: identical weights, one without
    /// dropout and one with p = 0.5. Any difference between them can only
    /// come from dropout.
    fn twins() -> (Gpt, Gpt, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let plain = Gpt::new(&small_cfg(), vb.clone()).unwrap();
        let dropped = Gpt::new(
            &Config {
                dropout: 0.5,
                ..small_cfg()
            },
            vb,
        )
        .unwrap();
        (plain, dropped, varmap)
    }

    #[test]
    fn eval_mode_switches_dropout_off_completely() {
        // Same input, twice, in Eval: identical, and identical to the same
        // weights without dropout. Exactly, not approximately: in Eval no
        // mask is drawn at all.
        let (plain, dropped, _vm) = twins();
        let x = ids(&[1, 2, 3, 4]);

        let a = dropped.forward(&x, Mode::Eval).unwrap();
        let b = dropped.forward(&x, Mode::Eval).unwrap();
        let reference = plain.forward(&x, Mode::Eval).unwrap();
        assert_eq!(max_diff(&a, &b), 0.0, "Eval is not deterministic");
        assert_eq!(max_diff(&a, &reference), 0.0, "dropout leaks into Eval");
    }

    #[test]
    fn train_mode_applies_dropout() {
        // The other half: without this, a model that ignored `mode`
        // entirely would pass the test above.
        let (_plain, dropped, _vm) = twins();
        let x = ids(&[1, 2, 3, 4]);

        let a = dropped.forward(&x, Mode::Train).unwrap();
        let b = dropped.forward(&x, Mode::Train).unwrap();
        assert!(
            max_diff(&a, &b) > 1e-4,
            "two Train passes drew the same mask"
        );
    }

    #[test]
    fn dropout_zero_is_a_no_op_even_in_training() {
        // The reference run trains with p = 0. Its Train pass must be the
        // same computation as Eval, or the comparison with the bigram would
        // carry a second, hidden change.
        let (plain, _dropped, _vm) = twins();
        let x = ids(&[1, 2, 3, 4]);
        let train = plain.forward(&x, Mode::Train).unwrap();
        let eval = plain.forward(&x, Mode::Eval).unwrap();
        assert_eq!(max_diff(&train, &eval), 0.0);
    }

    #[test]
    fn reported_loss_and_sampling_ignore_dropout() {
        // The failure that matters: estimate_loss or generate running with
        // dropout on. Val loss would be systematically too high and the
        // comparison with the bigram's 4.58 worthless. Same weights, same
        // batches, same seed: the numbers must be identical with p = 0 and
        // p = 0.5.
        let (plain, dropped, _vm) = twins();
        let data = Dataset::new((0..2000u32).map(|i| (i * 7) % 10).collect(), 10, 0.1);
        let shape = BatchShape {
            batch: 8,
            block: BLOCK,
        };
        let loss = |m: &Gpt| {
            estimate_loss(
                m,
                &data,
                Split::Val,
                3,
                shape,
                &mut Rng::new(5),
                &Device::Cpu,
            )
            .unwrap()
        };
        assert_eq!(loss(&plain), loss(&dropped), "estimate_loss runs in Train");

        let sample = |m: &Gpt| {
            m.generate(
                &[1],
                20,
                &Sampling::default(),
                &mut Rng::new(9),
                &Device::Cpu,
            )
            .unwrap()
        };
        assert_eq!(sample(&plain), sample(&dropped), "generate runs in Train");
    }

    #[test]
    fn debug_rezero_alpha_after_training() {
        let cfg = Config {
            vocab_size: 3,
            n_layer: 2,
            ..small_cfg()
        };
        let tokens: Vec<u32> = (0..4000).map(|i| [0, 1, 0, 2][i % 4]).collect();
        let data = Dataset::new(tokens, cfg.vocab_size, 0.1);
        let shape = BatchShape {
            batch: 16,
            block: BLOCK,
        };
        let (gpt, varmap) = gpt(&cfg);
        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: 0.03,
                ..Default::default()
            },
        )
        .unwrap();
        let mut rng = Rng::new(3);
        for step in 0..600 {
            let (x, y) = data
                .batch(Split::Train, shape, &mut rng, &Device::Cpu)
                .unwrap();
            let loss = gpt.loss(&x, &y, Mode::Train).unwrap();
            opt.backward_step(&loss).unwrap();
            if step % 100 == 0 {
                for (name, var) in varmap.data().lock().unwrap().iter() {
                    if name.contains("alpha") {
                        println!(
                            "step {step}: {name} = {:?}",
                            var.as_tensor().to_vec1::<f32>().unwrap()
                        );
                    }
                }
            }
        }
    }
}
