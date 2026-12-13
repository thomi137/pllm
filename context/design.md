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

## D7 — Weight initialisation (OPEN)

**Status:** under investigation, M4. See
[history/m4-transformer.md](history/m4-transformer.md).

**Current code.** Linear layers: candle's Kaiming normal, std √(2/fan_in).
Residual projections (`attn.proj`, `mlp.proj`): that std × 1/√(2N), zero
bias. `w_out`: std 0.02. Embeddings: `Gpt::EMBEDDING_STD` = 0.02.

**What is known.** This mix does not work. With embeddings at 0.02 and
Kaiming blocks, the first block's output (~0.7 per branch) overwrites a
stream of ~0.03, the residual structure is gone, and the model sits at the
unigram baseline (val ~6.2–6.35). With embeddings at std 1 it learns, but
the 1/√(2N) factor is calibrated for a unit-scale stream, and std 0.02 is
GPT-2's value only together with 0.02 for *all* weights.

**Candidate.** Consistent GPT-2 init: every weight std 0.02, residual
projections additionally × 1/√(2N). To be tested after the bottleneck
question (history/m4) is settled.
