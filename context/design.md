# Design — `pllm`

> **Layer:** Design decisions and their rationale (the *how*). Scope lives in
> [intent.md](intent.md), the work queue in [plan.md](plan.md), agent rules in
> `../CLAUDE.md`. If a decision here contradicts intent.md, intent.md wins —
> or intent.md gets updated first, deliberately.

Each entry: the decision, the date, the alternatives, and why. Experiment
results (M6) get a short note here too — the number plus the conclusion.

---

## D1 — `candle` for M3 onwards, not the hand-written autograd

**Decided:** before M3 (recorded 2026-12-09, after the fact).

**Decision.** M3–M5 use `candle-core` and `candle-nn` for tensors, autograd
and optimisers. The M2 scalar engine stays in the repo as the reference
implementation of the chain rule and is not a dependency of anything.

**Alternatives.** Extend the M2 engine from scalars to tensors.

**Why.**

- M2's lesson is the chain rule and its bookkeeping (gradients accumulate,
  topological order, numerical checking). That lesson is complete at scalar
  level; a tensor version teaches broadcasting and memory layout, which are
  not what this project is about.
- Cost. M2 trains 17 parameters and rebuilds its graph per epoch. M3's bigram
  has 1.3M and does a full `[32, 64]` forward and backward in ~0.14 s per step
  on CPU. A scalar engine at that size is not slow, it is impossible — and
  the transformer is larger still.
- Legibility is preserved where it matters: every layer in `model` is still
  written out by hand (attention, MLP, LayerNorm), with shapes commented.
  candle supplies the matmul and the backward pass, not the architecture.

> Rationale reconstructed from intent.md §6 and the M2/M3 write-ups. If the
> original reasoning differed, correct it here.

---

## D2 — Learned positional embeddings, not sinusoidal

**Decided:** 2026-12-09. Closes intent.md §9.

**Decision.** M4 uses a learned position embedding table of shape
`[block_size, C]`, added to the token embedding:

```
tok_emb[idx]  : [B, T, C]
pos_emb[0..T] :    [T, C]   broadcast over B
x = tok + pos : [B, T, C]
```

**Alternatives.**

- *Sinusoidal* (original Transformer paper): fixed `sin`/`cos` at geometric
  frequencies, no parameters.
- *Relative / rotary* (RoPE, ALiBi): position enters inside attention rather
  than at the input. Out of scope for M4.

**Why learned.**

- Simplest possible mechanism: one more `Embedding`, the same type the bigram
  already uses. Nothing new to explain except the idea that position is
  information the model must be *given*, because attention by itself is
  permutation-invariant.
- It is what GPT-2 does, so M4 matches the architecture it imitates.
- The block size is fixed and small (≤ 256); the one real advantage of
  sinusoidal — extrapolating past the trained length — does not apply.

**Cost accepted.** The model cannot run on sequences longer than
`block_size`; `generate()` must crop its context to the last `block_size`
tokens. Positions near the end of the block are seen less often in training
than with sinusoidal encodings, where every position shares the same function.

**Revisit as an M6 experiment.** Swapping in sinusoidal is a one-function
change. Comparing val loss and looking at the learned table (do neighbouring
positions end up with similar vectors?) is the instructive version of this
question — answered with numbers instead of taste.

---

## D3 — One `LanguageModel` trait for every model

**Decided:** 2026-12-10 (M4 step 1).

**Decision.** `crates/model/src/lm.rs` defines the contract: `forward`
(`[B, T]` ids → `[B, T, V]` logits) and `block_size`. `loss`, `generate`
and the free function `estimate_loss` are written once against it. The
bigram and the transformer both implement it.

**Alternatives.** Copy `loss` / `estimate_loss` / `generate` per model.

**Why.** The M3-vs-M4 comparison must come from the same code, or it compares
implementations rather than models. `generate` crops the context to
`block_size()`; the bigram reports 1, so it is fed exactly what it was fed
before the refactor.

---

## D4 — Architecture config vs training settings

**Decided:** 2026-12-12.

**Decision.**

- `transformer::Config` holds what fixes the model: `vocab_size`,
  `block_size`, `n_embd`, `n_head`, `n_layer`, `dropout`. It will be saved
  with a checkpoint (M5); `generate` must read it from there, never from
  flags, or the weight shapes will not match.
- Training settings (learning rate, warmup, steps, batch) live apart, in
  `train.rs` and the example. They change per run and are not needed to load
  a model.
- `Config::validate` owns the rules (no zero sizes except `n_layer`,
  `n_embd % n_head == 0`, dropout in `[0, 1)`). The CLI (M5) fills the struct
  from flags and calls `validate`; it decides nothing itself.
- `n_layer = 0` is allowed, as an ablation: embeddings → `ln_f` → `w_out`, a
  bigram factorised through rank C.

---

## D5 — Train/eval mode passed explicitly

**Decided:** 2026-12-13 (M4 step 6a).

**Decision.** `forward` and `loss` take `Mode::Train | Mode::Eval`.
`estimate_loss` and `generate` hard-code `Eval`; only the training step
passes `Train`. Dropout acts only in `Train` and only when `p > 0`, so a
`p = 0` model draws no masks at all.

**Alternatives.** PyTorch-style `.train()` / `.eval()` state on the model.

**Why.** Hidden state left in the wrong mode is a silent bug: a val loss
measured with dropout on is systematically too high and nothing errors.
Explicit modes make every call site state its mode (intent.md §7, "no hidden
magic"). The test `reported_loss_and_sampling_ignore_dropout` builds two
models over one `VarMap` (p = 0 and p = 0.5, same weights) and requires
identical numbers; it was mutation-checked by switching `estimate_loss` to
`Train`.

Dropout defaults to 0.0: it fights overfitting, which has not been observed
yet. Switching it on is a separate experiment with one variable.

---

## D6 — Reproducibility without a seed

**Decided:** 2026-12-13.

**Fact.** candle cannot seed its CPU RNG: `Device::Cpu.set_seed` returns
"cannot seed the CPU rng with set_seed", and two models built in a row have
different weights (checked). Every random init goes through `rand::rng()`.

**Decision.** Experiments run each configuration at least twice. The noise
level is the mean |run 1 − run 2|, pooled over all pairs. The decision rule
is fixed *before* the runs: a difference counts only above twice the pooled
noise. Batch sampling *is* seeded (`data::Rng`, seed 1234), so batches are
identical across runs; only the weight init varies.

**Alternative, deferred.** Generate every init ourselves from `data::Rng`
(Box–Muller), threading an RNG through all constructors. Fully
reproducible, but a change to every module; worth it only if the noise
turns out large. Measured noise so far: 0.013–0.014 nats at 250–500 steps.

---

## D7 — Weight initialisation: Kaiming + ReZero

**Status:** in the code since `379b264`. **Confirmed as viable; alternatives
never compared on correct code.** The first runs on the fixed gradient path
(2026-12-15) train cleanly: step 0 at ln V + 0.04, the 4-layer model equal
to the 0-layer one at step 0, val 3.953 after 1500 steps, Δ_blocks = 0.60
([history/m4-transformer.md](history/m4-transformer.md#results-2026-12-15)).
That shows the scheme works. It does not show it is the best choice. The
sweep meant to compare inits measured a frozen model (D8), and no
alternative has been run since the fix.

**Decision.** Kaiming everywhere (candle's defaults for `linear` and
`embedding`). Each residual branch is scaled by a learned scalar, started at
exactly 0 (ReZero):

```
x = x + alpha_attn * attn(ln1(x))
x = x + alpha_mlp  * mlp(ln2(x))
```

The one exception is `w_out`, with std 0.02 (`OUTPUT_STD`), so that the
step-0 logits are near-uniform and the loss starts at ln V.

**Why.** The earlier mixes coupled two scales that have nothing to do with
each other: the stream's scale (set by the embedding init) and each branch's
output scale (set by LayerNorm and Kaiming). Embeddings at 0.02 next to
Kaiming blocks let block 1 overwrite the stream. GPT-2's consistent 0.02
fixes that only if every weight follows it. With ReZero, every block starts
as the identity, whatever the scales are. The model begins as the 0-layer
path and switches each branch on only as far as the gradient on α asks.

**Caveat.** The evidence that led here (the init sweep, the "Mixed" vs
"Gpt2" comparisons) was measured with the gradient bug (D8) in place, when
only `w_out` trained. That evidence does not support any init choice. ReZero
stands on its argument, not on those numbers.

---

## D8 — LayerNorm and softmax written out by hand

**Status:** decided, M4 (`31cdb28`).

**Decision.** `transformer.rs` has its own `LayerNorm` (mean, centre,
variance, divide, γ/β) and `softmax_last` (max, subtract, exp, sum, divide).
Both are built from ordinary tensor ops. candle-nn's `LayerNorm` and
`ops::softmax_last_dim` are not used anywhere a gradient must flow.

**Why.** In candle-nn 0.10.2 both fused versions are `apply_op*_no_bwd`.
They compute the right forward value and record no backward pass, without
any error. With candle's LayerNorm as `ln_f`, nothing below `w_out` ever
trained. With candle's softmax in attention, W_Q and W_K never train. Every
M4 result before 2026-12-14 was lost to this.

**Cost.** Speed. The hand-written softmax costs ~3% per step at T = 64 and
~30% at T = 256 on the laptop: each step materialises intermediate tensors,
which the backward pass must keep. Accepted. A fused training kernel with
our own backward is the kind of premature optimisation intent.md rules out.
A trace-only fused path is no option either, since training is exactly where
the backward pass is needed.

**Guard.** `two_steps_move_every_parameter` fails if any Var stays still
after two AdamW steps. `layer_norm_passes_the_gradient_on` checks the
LayerNorm gradient directly. Any future candle op should go through the
same check before it goes into the model.

---

## D9 — Checkpoint format: a directory of three plain files

**Status:** decided, M5.

**Decision.** A checkpoint is a directory:

```text
config.txt           "pllm checkpoint v1", then key value lines
weights.safetensors  every Var in the VarMap, by name
merges.txt           the merge table, as written by pllm tokenize
```

`config.txt` holds the six `Config` fields (D4) and, separately, where in
training the checkpoint was taken: `step`, `train_loss`, `val_loss`. Training
writes `OUT/last` at every evaluation and `OUT/best` at every new val
minimum.

**Why each part.**

- **Version header.** Same as `pllm bpe v1` and `pllm ids v1`. A changed key
  set gets v2, and an old checkpoint is rejected instead of misread.
- **Strict keys.** A missing, unknown or duplicate key is an error, never a
  default. A default for a missing `block_size` would build a model whose
  position table does not match the weights.
- **The merge table travels with the weights.** Token ids only mean
  something under the table that made them. A checkpoint paired with
  another table would load without complaint and generate nonsense. `load`
  also checks the table's vocab against `vocab_size`. Same lesson as
  `clean()` in M3.
- **safetensors.** candle's `VarMap::save`/`load` speak it, so there is no
  code of our own to get wrong. `VarMap::load` errors on a missing name or a
  shape mismatch, so a config/weights disagreement cannot load partially.
- **Plain text for the config, parsed by hand.** serde is not on the
  allowlist, and nine `key value` lines do not need it. `cat config.txt`
  tells you what you have.
- **`last/` and `best/`.** The last checkpoint is not always the best: M3's
  val loss rose again after step 1500. Keeping both costs one extra write
  per improvement.

**Alternatives not taken.**

- *One file* (weights plus metadata in the safetensors header): saves a
  directory, but hides the config from `cat` and couples us to candle's
  metadata API.
- *Optimizer state for resuming*: not saved in M5. A resume without
  AdamW's moments behaves like a restart with a learning-rate shock, which
  is worse than no resume. M7 added it; see the update below.
- *Checkpoints named by step*: unbounded disk use for no use case yet.

**Update, M7.** `train` writes two more files into every checkpoint it
saves, `last/` and `best/` alike:

```text
train_state.txt        "pllm train-state v2", then key value lines
optimizer.safetensors  m.<name> and v.<name> for every parameter
```

`train_state.txt` holds the steps done, AdamW's update count `adam_t`, the
batch generator's 64-bit state, the best val loss so far, every training
setting, AdamW's β1, β2, ε and λ, and the corpus's train and val token
counts and FNV-1a hash. It uses the same strict `key value` reader as `config.txt`.
`config.txt` itself is unchanged and stays v1. The model is still three
files, and `generate` reads nothing else.

v1 held the *next* step and one token count for train and val together. v2
(D13, D14) is refused by old code and v1 by new code, so a run started
before 2026-12-19 cannot be resumed. `generate` still loads its model.

Why the corpus hash rather than the token counts alone: two corpora can
have the same length. Other text means losses before and after a resume
that silently stop being comparable. Why both counts rather than their sum:
the hash runs over train then val without a mark between them, so it cannot
see where the cut is. The merge table already covers the
tokenizer; the hash covers the text.

---

## D10 — Our own AdamW

**Status:** decided, M7.

**Decision.** `model::optim::AdamW` replaces candle-nn's in the training
loop. It is the update from the book's Optimization chapter, line for line:
m and v as running means of g and g², bias correction of each, decoupled
weight decay, then the step. Its state (`t`, and m and v per parameter,
sorted by name) is public and can be saved and restored.

**Why.** candle's AdamW keeps its moments and step counter in private
fields, with no accessor. A run that uses it cannot be stopped and
continued (M7). A second reason, which would not have been enough alone:
the book explains AdamW by its formulas, and now the code is those
formulas.

**Checked against candle.**

- *Numbers:* `matches_candle_bit_for_bit` runs 50 steps with both
  optimisers on twin models, and every weight is equal to the bit.
  candle computes in the same unfused form (m̂ and v̂ corrected
  separately), so no tolerance is needed. A mutation (dropping the weight
  decay) makes the test fail.
- *Speed:* `examples/adamw_bench.rs`, at the M4 model's 3.76M
  parameters: ours 37–39 ms per update, candle's 87–90 ms. candle keeps
  m and v as `Var`s and copies each new value into them with `set`; ours
  replaces the tensors. That is ~2% of a 2.5 s training step: a side
  effect, not a reason.

**Unchanged.** candle still provides tensors and autograd (D1). The
diagnostic examples (`toy_context`, `overfit_batch`, `train_bigram`) keep
candle's AdamW; they are never resumed.

---

## D11 — Separate generators for training batches and evaluation

**Status:** decided, M7.

**Decision.** The training batches are drawn from `TrainState::rng`,
seeded once and saved with the checkpoint. Each loss estimate draws from
its own generator, derived from the seed and the step and never saved.

**Why.** With one generator, every evaluation advanced the sequence that
the training batches come from. Two runs differing only in `eval_every`
trained on different batches. Worse for M7: a run of N steps evaluates at
its last step, a run of 2N steps may not. So "train N, resume to 2N" would
see different batches from "train 2N", and could never match it.
Separated, the training trajectory depends on the seed alone, and the
resume test is exact.

**Cost.** The batches of every run from M4–M6 are not reproduced by the
same seed any more. That costs nothing, since candle's initialisation was
never seedable (D6), so no earlier run could be reproduced exactly anyway.

**Limit (D6 still holds).** With dropout above 0, candle draws the masks
from its own unseedable generator. Two runs from the same weights and seed
then differ (`same_seed_same_weights_differ_only_with_dropout`), and so
does a resumed run from an unstopped one. At the default dropout 0,
resume is exact, also across processes and across thread counts (checked
with `RAYON_NUM_THREADS=1` against 16 threads: byte-identical weights).

## D12 — The figures are drawn by a Rust crate, set in Computer Modern

**Decided:** 2026-12-17.

**Decision.** The book's experiment figures come from `crates/plot`, pure
std: `cargo run -p pllm-plot -- .` reads `book/src/data/` and writes
`book/src/img/m6-*.svg`. Text is set in the KaTeX fonts (Computer Modern,
the LaTeX face, and the one the book's formulas use); the two font files are
embedded in every SVG as base64. `--transparent` drops the white card.

**Alternatives.** A Node script (what M6 first used); a plotting crate such
as `plotters`; referencing a system font instead of embedding one.

**Why.**

- The project is Rust only. A script in another language is one more
  toolchain to have installed, and it did not travel between machines.
- The plotting is small: a CSV reader, a linear scale, about a dozen SVG
  elements. Written out, it is readable and testable like the tokenizer;
  a crate would hide it and add dependencies.
- Figures sit in `<img>` tags, which cannot use the page's fonts. Only
  embedding guarantees the face. Cost: about 57 kB per figure. The KaTeX
  fonts are under the MIT licence (`crates/plot/fonts/LICENSE`).

**Dark pages.** Every figure is drawn twice, `<name>.svg` and
`<name>-dark.svg`. The dark set is chosen, not inverted: surface #191919,
its own inks, and the same hues at steps that pass against the dark
surface. The ramp runs dark to light there, so "more blocks" stays "more
contrast". The book shows both `<img>` tags. A rule in `book/theme/head.hbs`
hides the one that does not match mdbook's theme class on `<html>` (coal,
navy and ayu count as dark).

**Checked against the dataviz rules (2026-12-17).** Every colour is a value
of the dataviz reference palette (categorical slots 1–2, blue steps
250/350/500/700, light-mode inks). Its validator passes the blue/orange
pair (colour-blind ΔE 26.6, normal-vision ΔE 35.2). It warns on orange's
2.88:1 contrast, which value labels and a legend relieve. It passes the
depth ramp as ordinal. Five mark deviations were fixed:

- the width figure's single series moved from orange to slot 1;
- the corpus bars went from 56 px to the 24 px cap, with an 8 px pair gap
  so the value labels clear each other;
- reference lines are now 1.5 px, dashed 6/4, in the secondary ink;
- depth end dots are now 8 px across;
- the temperature minimum next to τ = 1 now gets a leader line instead of
  a second dot.

The histogram keeps wide touching bins on purpose. The dark palette passes
the validator in dark mode: blue #338ced and orange #e76624 on #191919 pass
all checks, and ramp #1b64be..#b6d5f8 passes as ordinal. Every figure on
the Experiments page has alt text that carries its values, and E1 and E2,
which had none, now have tables.

---

## D13 — Validation text can be a separate file

**Decided:** 2026-12-19.

**Decision.** `pllm train --val-file <text>` trains on the whole corpus and
validates on that file. Without the flag nothing changes: the corpus's last
10% is held out, as in every run since M3.

**Why.** The positional cut is right for the Leipzig news file, whose lines
are unrelated sentences. On a corpus of novels, the last 10% is the end of
books whose beginning was trained on, so the val loss partly measures
memory. Holding out whole books measures prose the model has not seen. The
merge table must be learned without them too.

**One file, not a list or a directory.** `cat` joins the books, and `clean`
and `encode` stay the single path from text to tokens (`encode_file`).
Windows that cross a seam between two books are left in: at T = 64 and 18
seams they are at most 0.03% of the training windows.

**What is not checked.** That the two files are disjoint, and that the merge
table never saw the val text. Both are up to whoever prepares the files.

**Bits per byte.** `train` prints the val loss in bits per byte as well.
Nats per token cannot be compared across corpora or merge tables.

---

## D14 — Step k means "after k updates"

**Decided:** 2026-12-19.

**Decision.** A fresh run evaluates the untrained model as step 0, then does
exactly `steps` updates. `TrainState::step` counts updates done and always
equals AdamW's `t`.

**Why.** From M3 on the loop ran `0..=steps` and evaluated after updating.
A run of 1500 steps did 1501 updates, and "step 0" was the loss after one
of them, although ln V is the value for a model that has had none.

**Cost.** Logs from M3 to M7 are labelled one lower than their update count.
They are left as they are; the difference is far below the evaluation noise.
`train-state` went to v2 so that an old run is refused rather than resumed
off by one. The examples `train_bigram` and `overfit_batch` have loops of
their own and keep the old counting.

---

## D15 — The n-gram model: counted, Kneser-Ney, its own checkpoint kind

**Decided:** 2026-12-21, M8.

**Decision.** `model::ngram::Ngram` counts every n-gram of the training text
and smooths with interpolated Kneser-Ney, one discount per order,
D = n1 / (n1 + 2·n2)
([Ney, Essen & Kneser 1994](https://www.sciencedirect.com/science/article/abs/pii/S0885230884710011)). It implements `LanguageModel`: `forward` returns ln P,
so the shared cross-entropy, `estimate_loss` and `generate` work unchanged.
`pllm train --ngram N` counts instead of training, measures train and val
loss with the same evaluation batches a transformer gets at step 0, and
writes one checkpoint to `OUT`:

```text
config.txt          "pllm ngram v1": vocab_size, order, train_loss, val_loss
counts.safetensors  ngrams [N, n] u32, counts [N] u32
merges.txt          the merge table
```

`checkpoint::load_any` reads the header of `config.txt` and returns an
`AnyModel`, transformer or n-gram. It is the one place that tells the kinds
apart; `generate` only sees the `LanguageModel` contract.

**Why Kneser-Ney.** It gives proper probabilities (every distribution sums
to 1, nothing is 0), so the val loss is honest and comparable with the
transformer's. It is the standard
([Chen & Goodman 1999](https://doi.org/10.1006/csla.1999.0128)). Add-one smoothing
is simpler and far worse; "stupid backoff" is not a probability at all, and
its cross-entropy would mean nothing. Interpolated rather than backoff:
every order contributes, which is also what makes the recursion short.
Plain rather than modified KN (three discounts per order): one discount is
enough to show the idea, and the difference is small
([Goodman 2001](https://arxiv.org/abs/cs/0108005)).

**Why only the top-order counts are stored.** Everything else is derived on
load: continuation counts of order k are the number of distinct
k+1-grams that end in each k-gram, and the discounts come from the counts.
The checkpoint is the data, the model is arithmetic on it.

**Keys.** A k-gram is one `u64`, its tokens as digits in base V. Context,
last token and the k-gram without its oldest token are then a division, a
remainder and a remainder. V^n must fit into 64 bits: n ≤ 6 at V = 1156.
Checked, not assumed.

**Contexts at the start of a window.** The n-gram model is evaluated on
the same [B, T] windows as the transformer, and position t only sees the
tokens of its window up to t. For t < n − 2 the context is shorter than
n − 1 tokens, and the highest order with enough context answers. At T = 64
this touches at most 4 of 64 positions for n = 5; it is the same handicap
the transformer has.

**The CLI branches once.** `pllm train` calls `NgramRun::count` instead of
`Run::start`, as it already calls `Run::resume` instead of `Run::start`.
Choosing which function to call is not a decision worth testing; what each
kind is, how it is measured and how it is saved is below the CLI.

**Not done.** n-gram corpora at the scale where pruning, sorted arrays or
tries matter; `--resume` (there is nothing to resume); seeded evaluation
beyond what `train` already does. The 5-gram model of the novels counts in
under 2 s and takes about 0.6 GB.
