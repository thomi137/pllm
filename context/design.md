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
