# M4 — Transformer

**Dates:** 2026-12-10 to 2026-12-15
**Crate:** `crates/model` (`pllm-model`)
**Branch:** `feature/transformer` (pushed; master gets it when M4 is done)
**Status:** done. Val 3.953 against the bigram's 4.58, and Δ_blocks = 0.60
([Results](#results-2026-12-15)). Gradient bug found and fixed on 2026-12-14
([The gradient bug](#the-gradient-bug-2026-12-14)).

> **Every training result before 2026-12-14 in this file was measured on a
> model in which only `w_out` trained.** candle's fused LayerNorm and
> softmax have no backward pass, so the gradient stopped at `ln_f`:
> embeddings, attention and MLPs never moved. The sections below are kept as
> the record of how the bug was hunted. Their numbers say nothing about the
> transformer, and their conclusions (init, softmax bottleneck, "the blocks
> subtract") are void until re-measured.

Design decisions made along the way are in [design.md](../design.md) D3–D8.
This file is the experiment log: what was run, the numbers, where the logs
are.

## Build steps (done)

| Step | What | Key test |
|---|---|---|
| 1 | `LanguageModel` trait (`lm.rs`), bigram ported | `generate` crops context: 1,2,3,3,3 |
| 2 | `Head`, unmasked | leak test: position 0 reacts to position 3 |
| 3 | causal mask, built once per head, additive (0 / −∞), sliced to [T, T] | α exactly 0 above diagonal; outputs 0..t unchanged by t+1 |
| 4 | `Config`, `MultiHeadAttention` | every head its own weights (14 vars, not 5; mutation-checked) |
| 4a | `Mlp` C→4C→C, GELU (tanh approx.) | per-position: whole sequence = each position alone |
| 4b | `Block`, pre-norm, separate ln1/ln2, residual proj × 1/√(2N) | ln1/ln2 separate (22 vars, not 20; mutation-checked) |
| 5 | `Gpt`: tok+pos → N blocks → ln_f → w_out (0.02, no bias) | step-0 loss within 0.015 of ln V; 0 1 0 2 corpus: 0.07–0.19 vs bigram floor 0.347 |
| 6a | dropout via explicit `Mode` (D5), default 0 | eval identical for p=0 and p=0.5 over one VarMap (mutation-checked) |
| 6b | `train.rs` linear warmup (off), `examples/train_transformer.rs` | — |

The user's notes shaped steps 3–6 (additive mask, mask built once, pre-norm
vs post-norm, ln_f, 1/√(2N), dropout off by default and the eval path).

## Run 1 — first full run (2026-12-12)

`Config::small` with `block_size = 64` (= T, so no position row goes
untrained), lr 1e-3, emb std 0.02, 3000 steps, batch [32, 64], seed 1234.
Log: `out/m4-run1.log`.

```
parameters 1,095,936     0.282 s/step, 904 s total
step     0  train 7.059  val 7.061
step   500  train 5.535  val 5.738
step  3000  train 5.298  val 5.548      bigram: 4.58
```

A nat *behind* the bigram, train flat. Not overfitting (train stuck too).

## Ruled out

- **Initial loss:** step 0 at ln V (7.05), as designed.
- **Mask direction:** `row_t_reads_exactly_t_plus_one_positions` — every row t
  reads exactly s = 0..=t. An inverted or transposed mask would fail it.
- **A bug that stops learning:** `examples/overfit_batch` (one fixed [32, 64]
  batch, 200 steps):

  | lr | emb std | step 100 | step 200 |
  |---|---|---|---|
  | 1e-3 | 1 | 2.54 | 1.26 |
  | 1e-3 | 0.02 | 3.18 | 1.87 |
  | 3e-3 | 0.02 | 1.34 | 0.69 |
  | 1e-2 | 0.02 | 0.42 | 0.21 |

  Speed scales with lr; nothing stalls. Note std 1 memorises faster: random
  vectors of amplitude 1 are already separated (a random-features effect),
  so this test says nothing about the init question.

## Sweep — lr × embedding std (2026-12-13)

500 steps, eval at 250 and 500, two runs per config (candle cannot be seeded,
D6). Logs: `out/sweep/`. Rule fixed beforehand: an effect counts above 2× the
pooled noise.

| config | val@500 mean | train@500 | gap | Δ 250→500 |
|---|---|---|---|---|
| lr 1e-3, std 1 | 5.727 | 5.546 | 0.18 | −0.155 |
| lr 1e-3, std 0.02 | 6.221 | 6.149 | 0.07 | −0.015 |
| lr 3e-3, std 1 | **5.622** | 5.414 | 0.21 | −0.088 |
| lr 3e-3, std 0.02 | 6.235 | 6.153 | 0.08 | −0.012 |
| lr 1e-2, std 1 | 5.680 | 5.484 | 0.20 | −0.035 |
| lr 1e-2, std 0.02 | 6.351 | 6.258 | 0.09 | −0.004 |

Pooled noise 0.013 (@250) / 0.014 (@500); threshold 0.029. Std 1 wins by
0.49–0.67 at every lr. **Std 0.02 runs sit at the unigram baseline (6.196)**:
the model uses no token information at all.

The user's prediction (std 0.02 learns faster, via LayerNorm's 1/σ gradient)
was wrong. The user's correction: Adam divides a uniform gradient scale back
out, so that mechanism barely acts; what matters is σ/η (Adam steps are ~η,
so overwriting noise of amplitude σ takes ~σ/η steps).

## Ablation — `n_layer = 0` (2026-12-13)

Embeddings → ln_f → w_out only: a rank-128 factorised bigram. lr 3e-3, 2000
steps, two runs per init. Logs: `out/ablation/`.

| | 500 | 1000 | 2000 |
|---|---|---|---|
| std 0.02 (r1 / r2) | 5.61 / 5.64 | 5.58 / 5.60 | **5.553 / 5.554** |
| std 1 (r1 / r2) | 5.67 / 5.66 | 5.64 / 5.62 | **5.603 / 5.597** |

Two findings:

1. **Init question explained (user's mechanism).** Without blocks, std 0.02
   works (better than std 1 by 0.05, noise ≤ 0.006). With blocks it collapses
   to unigram. LayerNorm makes each branch's output scale independent of the
   stream's; with Kaiming init a branch adds ~0.7 while the 0.02 stream is
   ~0.03, so block 1 overwrites it ~25×. The 1/√(2N) factor assumes a
   unit-scale stream; 0.02 belongs with 0.02 for *all* weights (GPT-2).
   Std 1's 0.05 disadvantage here is plausibly `pos_emb` noise at full
   amplitude, which the bigram task does not need.
2. **The direct path itself lags the bigram** by ~1 nat and flattens from
   step 1000. The full std-1 model (5.62 @500) is only marginally better than
   no blocks (5.66 @500): +0.05, just above noise.

## Bottleneck test (2026-12-13)

Why does the direct path stall at ~5.55? Two candidates, tested at lr 3e-3,
2000 steps. Logs: `out/bottleneck/`.

- **Learning-rate control:** the M3 bigram at lr 3e-3 instead of 0.05.
- **Softmax bottleneck** (user's hypothesis, Yang et al. 2018): a C-dim
  representation through a softmax over V can only express log-probability
  matrices of rank ~C+1. C = 128 against V = 1156 is 11% of full rank. Test:
  `n_layer = 0` at C = 512.

| model (lr 3e-3) | 500 | 1000 | 1500 | 2000 | train@2000 |
|---|---|---|---|---|---|
| `n_layer=0`, C=128 (mean of 2) | 5.63 | 5.59 | 5.55 | **5.55** | — |
| `n_layer=0`, C=512 | 4.96 | 4.93 | 4.89 | **4.885** | 4.53 |
| bigram V×V | 6.40 | 5.61 | 5.14 | **4.858** | 4.65 |
| bigram V×V at lr 0.05 (M3) | 4.64 | — | 4.56 | 4.58 @3000 | — |

**Result: C is the lever, not the learning rate.**

- At the same lr the bigram passes the C=128 floor without trouble (slow start
  from its std-1 table, σ/η again, then 4.86 and still falling). So lr does
  not explain the plateau.
- C 128 → 512 cuts val by 0.67 nats, level with the full bigram at equal lr
  and steps (4.885 vs 4.858). No bug in the path; its width is the limit.
- That also explains why the blocks barely helped: every context passes
  through the same C dimensions before `w_out` reads it.

**Caveats, not yet resolved:**

- *Rank or parameter count?* C=512 gives the path 2·512·1156 ≈ 1.18M
  parameters, close to the bigram's 1.34M. This test cannot separate "rank"
  from "more parameters".
- *GPT-2's ratio is far more extreme* (C 768 vs V 50,257, 1.5%) and works.
  So "11% rank is too little" holds for this corpus's bigram matrix through a
  direct path, not as a general statement about context models. Whether the
  full model hits the same limit is a separate question.

> **Status after the fix (2026-12-15): suspected, not shown.** The
> `n_layer = 0` rows above were measured on the broken code: the embeddings
> sat below `ln_f` and never trained, so "C is the lever" measured random
> features of width C, not a trained rank-C path. Only the bigram rows (no
> LayerNorm) are valid. On the fixed code the 0-layer path at C = 256
> reaches 4.552 in 1500 steps (lr 1e-3), level with the M3 bigram at the
> same step count (4.56 at lr 0.05). At this scale a rank-256 path shows no
> visible limit. The softmax bottleneck is real as a theorem. Whether it
> binds here has not been measured on working code.

## Final batch at C = 256 (2026-12-13)

Stop rule fixed before the run: val < 4.58 → M4 done; blocks clearly add
more than the 0.05 they added at C = 128 → M4 closes, the gap is the
bottleneck; blocks still add ≈ 0.05 → a real problem, the only case for
more diagnosis. Logs: `out/c256/`. lr 3e-3, batch [32, 64].

**Init, 4 layers, 500 steps** (rule: replace the default only for > 0.029):

| init | val@250 | val@500 |
|---|---|---|
| Mixed (emb 0.02) | 6.259 | 6.248 (unigram collapse again) |
| Gpt2 | 5.613 | **5.492** |

**3000 steps, Gpt2 init:**

| | params | val@500 | val@1000 | val@2000 | val@3000 | train@3000 | s/step |
|---|---|---|---|---|---|---|---|
| 4 layers | 3.76M | 5.524 | 5.449 | 5.423 | **5.406** | 5.111 | 0.40 |
| 0 layers | 0.61M | 5.226 | 5.159 | 5.154 | **5.149** | 4.787 | 0.12 |

**Result: third branch.** The blocks do not add 0.05; they *subtract*
0.26. And not only on val: the 4-layer model is worse on **train** too
(5.11 vs 4.79). The 4-layer model contains the 0-layer one as a special
case (every residual branch at zero), so this is not capacity and not
overfitting. Something stops the blocks from being trained usefully.

Train/val gap: 0.30 (4 layers), 0.36 (0 layers), already 0.25 at step 500.
The bigram at lr 3e-3 has 0.21. Mostly the positional split (val is the
last 10% of the corpus), growing by ~0.05–0.1 over the run. Mild; not the
problem.

The 0-layer path at C = 256 lands at 5.15, between C = 128 (5.55) and
C = 512 (4.885), as the bottleneck predicts.

### The toy test reproduces it

`gpt_learns_what_a_bigram_cannot` (vocab 3, sequence 0 1 0 2, lr 0.03, 600
steps; bigram floor 0.347, context floor 0.058) failed on the committed
code. 20 runs per init, val sorted:

- **Mixed:** 0.108 … 0.576, median ~0.21; 9/20 above the 0.25 bound, 5
  above the bigram floor. (Earlier measured 10/10 passing; that sample was
  lucky.) The test is flaky as committed.
- **Gpt2:** 0.204 … 0.327, median 0.29; 17/20 above 0.25. Reliably just
  below the bigram floor: hardly any use of context.

So a 1.5-second test shows the same failure as the 20-minute run: the
attention does not learn to use context. Not yet explained.

D7 is therefore *not* closed: Gpt2 beats Mixed on the corpus at step 500,
but neither scheme gets the blocks to work. Default stays Mixed.

## Next (superseded by the batch above)

Raise C. Cost grows ~C² in the blocks: C=128 measured 0.28 s/step; C=256
estimated ~0.8–1 s/step (~45 min for 3000 steps); C=512 ~3–4 s/step (~3 h).

1. C = 256 with consistent GPT-2 init (D7): all weights std 0.02, residual
   projections additionally × 1/√(2N).
2. Check step-0 loss at ln V, then a few hundred steps against the existing
   curves.
3. A long run at lr 3e-3 against the bigram's 4.58.

## Tools added for this

- `examples/overfit_batch.rs` — `[steps] [lr]`; the bug-vs-speed discriminator.
- `examples/train_transformer.rs` — now `[steps] [lr] [eval_every] [n_layer]
  [n_embd] [block] [corpus] [merges]`; the init arguments went with ReZero.
  The default corpus is the 1M-sentence file, which is not on the laptop;
  pass `data/deu_news_2025_100K-sentences.txt` there.
- `examples/train_bigram.rs` — gained `[lr]` as 4th argument.
- `examples/toy_context.rs` — the 0 1 0 2 toy task, many runs, val sorted.
- `examples/matmul_bench.rs` — raw candle matmul GFLOP/s on this machine.
- `Config.n_layer = 0`.

## Practical notes

- `grep` misbehaves on files under `out/` in this shell (likely an alias that
  respects `.gitignore`); use `awk` or `python3 -I` to read logs.
- macOS `awk` lacks `asorti`.

### Toy task: learning-rate checks (2026-12-13)

`examples/toy_context.rs`, 20 runs per row, val sorted. Bigram floor 0.347,
context floor 0.058. Before the long run, its three outcomes were assigned:
≈ 0.35 stuck; between the floors, context used but not effectively (the
corpus finding again); ≈ 0.058 only slow. The first two lead to measuring
attention, the third to longer runs at a lower lr.

| init | lr | steps | median | range | < 0.25 |
|---|---|---|---|---|---|
| Mixed | 0.03 | 600 | 0.181 | 0.08–0.44 | 13/20 |
| Mixed | 3e-3 | 600 | 0.460 | 0.32–0.68 | 0/20 |
| Mixed | 1e-3 | 600 | 0.700 | 0.49–0.84 | 0/20 |
| Mixed | 3e-4 | 600 | 0.875 | 0.73–0.99 | 0/20 |
| Gpt2 | 0.03 | 600 | 0.301 | 0.21–0.33 | 1/20 |
| Gpt2 | 3e-3 | 600 | 0.351 | 0.34–0.38 | 0/20 |
| Gpt2 | 1e-3 | 600 | 0.416 | 0.38–0.56 | 0/20 |
| Gpt2 | 3e-4 | 600 | 0.630 | 0.54–0.76 | 0/20 |
| **Gpt2** | **3e-3** | **6000** | **0.281** | 0.23–0.31 | 5/20 |
| **Mixed** | **3e-3** | **6000** | **0.140** | 0.08–0.46 | 14/20 |

At 600 steps a lower lr is simply slower. At 6000 steps both inits land in
the middle case: below the bigram floor, far from 0.058. Gpt2 is tight
around 0.28, about where it got at lr 0.03 in 600 steps (equal lr × steps,
same place): it stalls there. Mixed scatters widely, its best runs near
0.08. Not an lr problem. Next: trace the attention (mass on odd distances,
entropy vs ln(t+1), ‖Δ‖/‖x‖ per block over training).

Earlier checks, same day: the blocks have their own parameters (3,764,736
counted = expected); with zeroed residual projections the 4-block model
gives bitwise the 0-block logits (`blocks_with_zeroed_branches_are_the_identity`).

## The gradient bug (2026-12-14)

**Found by a weight probe.** Every weight that started at zero stayed at
zero, even at a learning rate where it should not. A minimal candle program
showed that zero-initialised Vars do train on their own. So 50 training
steps were run with the whole model's weights compared before and after.
Only `w_out.weight` had changed (max |Δ| 1.197); every other parameter
showed exactly 0.0000.

**Cause, in candle-nn 0.10.2:**

- `LayerNorm::forward` on a contiguous input calls `ops::layer_norm`, which
  is `apply_op3_no_bwd`.
- `ops::softmax_last_dim` is `apply_op1_no_bwd` (`ops.rs:430`).

Neither records a backward pass, and neither complains. The gradient
silently ends there. `ln_f` sits directly below `w_out`, so nothing beneath
it ever received a gradient. Even with LayerNorm fixed, the softmax alone
would still have cut off Q and K.

**Fix (`31cdb28`):** both written out with ordinary tensor ops in
`transformer.rs` (`LayerNorm`, `softmax_last`); design.md D8. Tests:

- `layer_norm_matches_candle`: same output as candle's, within 1e-5.
- `layer_norm_passes_the_gradient_on`: x, γ and β all get non-zero
  gradients.
- `two_steps_move_every_parameter`: two AdamW steps on the whole model, and
  every Var has changed. It takes two steps because under ReZero step 1
  moves only the α scalars. This test catches both halves of the bug:
  candle's LayerNorm leaves almost everything still, candle's softmax leaves
  exactly W_Q and W_K still.

The generic `candle_nn::ops::softmax(xs, dim)` (lines 22–29) is plain tensor
ops and does have a backward pass. It is the same five steps as
`softmax_last`. `lm.rs` keeps `softmax_last_dim` for sampling, where no
gradient is needed.

On the old code (before ReZero) the toy task went from "stuck at the bigram
floor" to a median of 0.059–0.067 for every init (39/40 runs at 0.061, lr
3e-3, 600 steps). lr 0.03 became unstable. The toy numbers on the ReZero
code are not yet measured.

### The general rule: candle's fused ops can drop the gradient

The bug was not three unlucky functions. It is a **property of candle**: a
fused operation may be implemented through `apply_op*_no_bwd`. That gives a
correct forward value and records no backward pass. There is no error, no
warning and no difference in the type, so the graph simply ends there. The
three cases met in M4 are three instances of it:

1. `candle_nn::ops::softmax_last_dim`: W_Q and W_K never train.
2. `candle_nn::ops::layer_norm`: γ, β and everything below the norm never
   train.
3. The `candle_nn::LayerNorm` *module*. Its `forward` calls `ops::layer_norm`
   when the input is contiguous and the norm has a bias, and otherwise falls
   back to plain tensor ops, which do have a backward pass. So whether
   gradients flow depends on the **memory layout of the input**, which is
   invisible at the call site. The same holds for `RmsNorm`.

Every `_no_bwd` call site in candle-nn 0.10.2 (checked against the source on
2026-12-15):

| function | file |
|---|---|
| `ops::softmax_last_dim` | `ops.rs` |
| `ops::rms_norm` (and `RmsNorm::forward` on contiguous input) | `ops.rs`, `layer_norm.rs` |
| `ops::layer_norm` (and `LayerNorm::forward` on contiguous input) | `ops.rs`, `layer_norm.rs` |
| `ops::sdpa` (fused scaled dot-product attention) | `ops.rs` |
| `rotary_emb::rope_i`, `rope`, `rope_thd` | `rotary_emb.rs` |

What is used here and *does* have a backward pass: GELU (a candle-core unary
op), cross-entropy (`log_softmax` and `nll`, both plain tensor ops), the
generic `ops::softmax(xs, dim)`, `Embedding`, `Linear`, and matmul.

**The consequence for the rest of the project:**

- Check every fused candle op for `_no_bwd` in its source **before** it goes
  into the model. The table above is the list to beat for 0.10.2. Re-check it
  after any candle upgrade.
- `two_steps_move_every_parameter` is the safety net underneath. It catches
  all three cases above without knowing about any of them, because it asks
  the only question that matters: did every Var move? Any new parameter must
  be covered by it, which happens automatically as long as it lives in the
  model's `VarMap`.

## Speed on the fixed code (2026-12-15)

Laptop: 2019 MacBook Pro, i9-9880H (8 cores, AVX2, 16 MB L3). C = 256,
4 layers, B = 32, 100K corpus, timing only the training steps:

| T | params | s/step (21 steps) |
|---|---|---|
| 64 | 3.76M | 2.9 |
| 256 | 3.81M | 14.3 |

That is 5× for 4× T, against the ~12% extra a FLOP count predicts
(attention/MLP FLOPs ≈ T/(4C)).

**Is it the hand-written softmax?** As a speed probe only, candle's fused
`softmax_last_dim` was swapped in for 8 steps, then reverted (it cannot
train Q/K). It also skips the whole Q/K backward pass, so it flatters the
fused side:

| T | `softmax_last` (correct) | fused, no backward |
|---|---|---|
| 64 | 2.58 | 2.50 (−3%) |
| 256 | 15.7 | 10.9 (−30%) |

The softmax explains part of the T = 256 cost, which fits a cache cliff: at
T = 256, α is 33.5 MB per block against 16 MB of L3. It explains nothing at
T = 64. T = 256 is the wrong side of the cliff on this machine.

**Is candle slow here?** `examples/matmul_bench.rs`:

| product | GFLOP/s |
|---|---|
| [2048, 2048] × [2048, 2048] | 479 |
| [2048, 256] × [256, 256] (a projection) | 265 |
| [128, 64, 64] × [128, 64, 64] (Q Kᵀ, batched) | 58 |
| [32, 64, 64] × [32, 64, 64] (per head) | 64 |

candle is fast, and per-head versus batched makes no difference. The model
runs at 6·3.76M·2048 ≈ 46 GFLOP per step / 2.58 s ≈ 18 GFLOP/s. At
projection speed, the matmuls would take ~0.17 s. Roughly 2.3 s per step
goes elsewhere: element-wise passes (LayerNorm, softmax, copies), the
embedding backward, or the cross-entropy over V. Not yet profiled. It makes
experiments slower; it does not block the measurement.

Metal is not an option here: candle's Metal backend targets Apple Silicon,
and this is an Intel Mac with an AMD GPU. The faster machine is the Ryzen.

## Re-run on the fixed code: T = 64 (2026-12-15, running)

C = 256, T = 64, lr 1e-3, 1500 steps, eval every 250, 100K corpus, ReZero +
Kaiming. One run each at n_layer = 4 and n_layer = 0; replicate runs only if
the result is borderline. Logs: `out/m4-fixed-T64-L4.log`,
`out/m4-fixed-T64-L0.log`.

Stop rule, fixed before the run: Δ_blocks = val(L0) − val(L4) clearly above
~0.1 means attention has proved its point at this scale. The larger corpus
and the GPU questions are then moot for M4. If Δ_blocks is still about 0,
the next arguments to test are T = 128 (on the Ryzen) and more data, which
would need intent.md's "few MB" constraint revisited first.

**Interim (2026-12-15), n_layer = 4:** val **4.79 at step 250**. The log is
on the machine that ran it, not yet in `out/` here.

| C = 256, N = 4 | steps | val |
|---|---|---|
| broken gradient (only `w_out` trains) | 3000 | 5.406 |
| fixed | **250** | **4.79** |

0.6 nats better in a twelfth of the steps. The bigram's converged 4.58 is
still ahead, and the n_layer = 0 run is still pending, so Δ_blocks is not
known yet. It is the first time in M4 that the model looks like it is
training.

### Results (2026-12-15)

Both runs re-done in full on the Ryzen (AMD Ryzen 7 PRO 250, 8 cores),
since the original logs were on another machine. The corpus was downloaded
again and the merge table retrained (900 merges, `out/bpe-de.txt`, 202 s).
Same corpus size (4,164,717 tokens), vocab (1156) and unigram baseline
(6.1959) as in M3, so the numbers compare.

| step | L4 train | L4 val | L0 train | L0 val | Δ_blocks (val) |
|---|---|---|---|---|---|
| 0 | 7.091 | 7.096 | 7.084 | 7.078 | — |
| 250 | 4.623 | 4.782 | 4.982 | 5.195 | 0.41 |
| 500 | 4.423 | 4.559 | 4.616 | 4.818 | 0.26 |
| 750 | 4.281 | 4.508 | 4.479 | 4.737 | 0.23 |
| 1000 | 4.056 | 4.264 | 4.406 | 4.643 | 0.38 |
| 1250 | 3.866 | 4.091 | 4.367 | 4.596 | 0.50 |
| 1500 | 3.722 | **3.953** | 4.359 | **4.552** | **0.60** |

| | params | s/step | total |
|---|---|---|---|
| n_layer = 4 | 3,764,744 | 2.19 | 3456 s |
| n_layer = 0 | 608,768 | 0.157 | 250 s |

**Stop rule: met.** Δ_blocks = 0.60 at step 1500, six times the 0.1
threshold, and still growing. One run each. The pooled noise measured
earlier (0.013–0.014, D6) is forty times smaller. It was measured on the
frozen model, so it is a guide only, but the result would survive noise ten
times larger. No replicate is needed.
Attention has proved its point at this scale. The larger corpus and the GPU
questions are moot for M4.

**Against the bigram:** val 3.953 against 4.58 is 0.63 nats below M3. The
bigram settles at 4.56–4.58 from step 1500 (lr 0.05) and stays there; the
transformer passed it at step 500.

Three things to read off this:

- **The counting model saturates; the transformer does not.** Δ_blocks
  dips, then climbs: 0.41 → 0.26 → 0.23 → 0.38 → 0.50 → 0.60. Val drop per
  250 steps:

  | interval | L4 | L0 |
  |---|---|---|
  | 250 → 500 | −0.22 | −0.38 |
  | 500 → 750 | −0.05 | −0.08 |
  | 750 → 1000 | −0.24 | −0.09 |
  | 1000 → 1250 | −0.17 | −0.05 |
  | 1250 → 1500 | −0.14 | −0.04 |

  The dip is the 0-layer model catching up. Bigram statistics are learned
  fast, so up to step 500 it gains more than the 4-layer one. From step 750
  it is at its limit, losing a few hundredths per interval, while the
  4-layer model drops again. That is the claim made a few days earlier,
  that the counting model saturates and the transformer does not, now in
  the data. That the restart at 750 is attention beginning to use context is
  a reading, not yet traced.
- **3.953 is a bound, not the end value.** Neither run has converged: L4
  still falls by 0.14 per 250 steps at the end, L0 by 0.04. 3.953 is an
  upper bound on this configuration's loss, not its final value: what it
  can do is at least this good. Longer runs would widen the gap.
- **Step 0 confirms ReZero.** Both runs start at the same loss (7.096 vs
  7.078). With every residual branch at zero, the 4-layer model *is* the
  0-layer model at step 0. The excess over ln V (0.04) fits a w_out std of
  0.02: logit σ ≈ √256 · 0.02 = 0.32, σ²/2 ≈ 0.05, and Jensen puts the true
  value slightly below that.

The train/val gap is 0.23 (L4) and 0.19 (L0), close to the 0.21 the bigram
showed at lr 3e-3. That is mostly the positional split, not overfitting.

### Samples at temperature 0.5

```
L4  Der Charteiverbrauch ist auch ermittelt, dass die Beispiele, die Frage.
    Der Beispieler hatten sich in der heißt es als Bahndie-Trotzdemokratie.
    ... Der 96-Jährige Kriegg hatte der Preis

L0  Der Basser-Verikationen im Jahreshalb, ohne zu können. Die Erstin. AFBes
    bei der Ziele, während der Mittws. Die Polizei im Daten, die
    Feuerwornung. Dieser. Die Rohlexismundert. Die Polizei soldel und
    fündigt. Die Polizei.
```

The 0-layer sample has the bigram's character: correct syllables, short
fragments, and it falls back on frequent openings (`Die Polizei.` four
times). The 4-layer one holds a clause together across several tokens
(`ist auch ermittelt, dass`, `heißt es`, `Der 96-Jährige ... hatte der
Preis`), with subject and verb agreeing. That is context, visible without a
number.

### Speed on the Ryzen

2.19 s/step against 2.58–2.9 on the 2019 i9: 22–30% faster, where eight Zen 4
cores should give 2–3× on parallel work. During training the process kept on
average **1.80 of 16 logical cores** busy (measured over 20 s). Most of the
step time is single-threaded code: candle's element-wise CPU passes and
allocations, not the matmuls. The profiler can start there. This says
nothing about a GPU, where those passes would run as device kernels.

**Status: diagnosed, not fixed.** Nothing was changed for speed. Which
element-wise pass costs most is still unprofiled, and making them faster is
optimisation intent.md §3 does not ask for while training stays practical
(58 min for this run).

Logs: `out/m4-fixed-T64-L4.log`, `out/m4-fixed-T64-L0.log`.
