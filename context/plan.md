# Plan — M1 to M8

> **Layer:** The ordered work queue. The *why* lives in [intent.md](intent.md),
> design decisions in `design.md`, agent rules in `../CLAUDE.md`. If this file
> and intent.md disagree, intent.md wins — or intent.md gets updated first,
> deliberately.

Milestones are sequential. Each is independently runnable and independently
instructive. Do not start the next before the previous passes its tests.

State on 2026-12-17: **M1 to M7 done, plus the M3.5 consolidation**
([history/m3-5-consolidation.md](history/m3-5-consolidation.md)). M1: 2.35
bytes/token on 11 MB of German news. M2: XOR converges, gradients verified
numerically. M3: bigram val loss 4.58 against a unigram baseline of 6.20.
M3.5: one shared `clean()`, token-id serialisation merged, a `LanguageModel`
trait shared by every model, and design.md written. M4: transformer val loss
3.953 after 1500 steps (C = 256, 4 layers, T = 64); the same model without
blocks reaches 4.552, so the blocks are worth 0.60 nats
([history/m4-transformer.md](history/m4-transformer.md)). M5: the `pllm`
binary with `tokenize`, `train` and `generate`, checkpoints that reload to
identical text ([history/m5-cli.md](history/m5-cli.md)). M6, 2026-12-16:
greedy, top-k and top-p sampling, `train --log`, and five experiments in
the book's *Experiments* page; the model is calibrated at τ = 1, the
softmax bottleneck binds below C = 256 at zero blocks, German and English
cost the same bits per byte
([history/m6-experiments.md](history/m6-experiments.md)). M7 (resume) and
M8 (n-grams) were added to intent.md the same day. M7, 2026-12-17: our own
AdamW (bit-identical to candle's), `pllm train --resume`, and a stopped
and resumed run that ends on exactly the weights of one that never stopped
([history/m7-resume.md](history/m7-resume.md)). Between M7 and M8,
2026-12-20: a second corpus, 21 German novels with two books held out as a
separate val file, bits per byte in every training log, and E6 comparing
news with novels ([history/m7-5-novels.md](history/m7-5-novels.md)). Next
up is M8, on the novels.

---

## M1 — Byte-level BPE tokenizer

**Crate:** `crates/tokenizer` — no dependencies, pure std.

**Goal:** A tokenizer that round-trips arbitrary UTF-8 losslessly, compresses
measurably, and persists its merge table.

### Definition of done

- [x] Round-trip without training (raw bytes)
- [x] Round-trip after training, with measurable compression
- [x] Merge table serialises and reloads stably
- [x] Regex-style pre-split: `train` and `encode` work chunk by chunk
      ([history/m1-5-pre-split.md](history/m1-5-pre-split.md))
- [x] Vocabulary inspection: the learned merges can be printed readably
      ([history/m1-vocab-inspection.md](history/m1-vocab-inspection.md))

### Current state

`Bpe` in [../crates/tokenizer/src/lib.rs](../crates/tokenizer/src/lib.rs):
IDs 0..=255 are the raw bytes, every merge allocates a new ID from 256 up.
Byte-level means no `<UNK>` — any UTF-8 is encodable. Umlauts start as two
bytes and grow back together through merges.

Only the merges are serialised; `ranks` and `vocab` are reconstructible from
them. Training is naive O(num_merges × corpus_len): legibility over speed,
good enough for a few MB.

### What you will observe in practice

**Whitespace is part of the token.** In GPT-style tokenizers `" der"` (with a
leading space) is a different token from `"der"`. Sounds like a detail, but it
is the reason a trailing space in a prompt noticeably degrades output quality
— you force the model into a token distribution it has barely seen.

**The corpus determines everything.** Train on English and `"Zürich"` falls
apart into four or five tokens, because `ü` is already two bytes and was never
merged. German compounds explode. This is also why non-English costs more
tokens, and therefore more money, on commercial models.

**Numbers are a disaster.** Without special handling, `"1234"` becomes
`"12"+"34"` or `"1"+"234"` depending on corpus frequency — inconsistent. That
is why real tokenizers split digits individually up front via regex. It is
also part of the answer to why LLMs are bad at arithmetic.

**The regex pre-split.** Production tokenizers (GPT-2 onwards) first cut the
text into chunks via regex — words, numbers, punctuation — and let BPE merge
only *within* a chunk. That way no token can ever form across a word boundary
(`"der Hund"` never becomes one token, however frequent). The current
tokenizer deliberately does not do this. When you look at the verbose output
and see merges that swallow a space in the middle, you now know why the
professionals prevent it.

### M1.5 — Retrofit the pre-split (before M2)

Run `train` and `encode` chunk by chunk.

Constraint: `tokenizer` has no dependencies, so **no `regex` crate**. The
splitter is hand-written — a small state machine over `char` classes. That is
no loss but the more instructive route: the GPT-2 regex is nothing but an
enumeration of character classes anyway.

Chunk classes, following GPT-2:

1. optional leading space + run of letters (`" der"`)
2. optional leading space + run of digits, **digits split individually**
3. optional leading space + run of punctuation
4. remaining whitespace (newlines)

Code changes:

- `count_pairs` counts per chunk, not across the whole sequence
- `merge` runs per chunk
- `encode` splits first, then encodes each chunk separately and concatenates
- the serialisation format stays (`mini-bpe v1`), but the merges change in
  content — throw old tables away

Tests for it:

- no learned merge crosses a word boundary, even on a corpus where
  `"der Hund"` is highly frequent
- `"1234"` yields four digit tokens, independent of the corpus
- round-trip stays lossless (the existing tests must stay green)
- compression gets *worse* from the split — that is expected, and belongs in
  the notes as an observation, not something to optimise away

### Settled

- Corpus: **German**, `data/deu_news_2025_100K-sentences.txt` (2026-09-15).
  The English comparison moves to M6.
- Token ids can be serialised (`ids_to_bytes`, `examples/encode_corpus.rs`),
  but nothing loads them: encoding costs about 2 s against 424 s of training
  ([history/m3-5-consolidation.md](history/m3-5-consolidation.md)).

---

## M2 — Scalar autograd

**Crate:** `crates/autograd` — `ndarray` only.

**Goal:** Have built backpropagation by hand once. Deliberately a dead end:
M2 is not a dependency of M3–M6.

### Definition of done

- [x] `Value` type with `+`, `*`, `tanh`/`relu`, `pow`
- [x] Topological sort; `backward()` fills every gradient
- [x] Gradients match numerical differentiation within 1e-5
- [x] XOR network (2-4-1) converges to a loss near zero
      ([history/m2-autograd.md](history/m2-autograd.md))

### Steps

1. `Value` holding data, grad, children, and a local backward closure
2. Operators one at a time, each with its own gradient test
3. Topo-sort, then `backward()` walking it in reverse
4. Hand-rolled mini MLP, SGD loop, XOR

### What you will observe

The chain rule is trivial; the bookkeeping is the problem. Gradients
*accumulate* (`+=`, not `=`), otherwise every fan-out in the graph silently
loses a path. That bug is quiet — the loss still drops, only slower. Hence
the numerical check: it is the only honest control.

### Settled

- M2 **stays** in the repo as the instructional reference for the chain rule
  (2026-09-15, confirmed 2026-12-10). It is still a dead end; nothing depends
  on it.

---

## M3 — Bigram model

**Crate:** `crates/model` — `candle-core`, `candle-nn`.

**Goal:** The full training loop on tensors, with the dumbest possible model.
Architecture only comes after the loop stands.

### Definition of done

- [x] Load corpus, tokenize, split train/val (e.g. 90/10)
- [x] Batch sampler: random windows, `[B, T]` input and `[B, T]` target
      shifted by one
- [x] Embedding table `[vocab, vocab]` as logits, cross-entropy loss
- [x] Loss drops visibly below the unigram baseline loss
- [x] `generate()` samples autoregressively and produces (bad) text
      ([history/m3-bigram.md](history/m3-bigram.md))

### What you will observe

The baseline loss is computed, not guessed: `ln(vocab_size)` for a uniform
distribution, and the entropy of the unigram distribution as the sharper bar.
A bigram model must beat that second bar or it has learned nothing.

The output is gibberish with correct letter statistics — and that is exactly
the lesson: the model sees one token back.

---

## M4 — Transformer

**Crate:** `crates/model`, building on M3.

**Goal:** A decoder-only transformer that clearly beats the bigram.

### Definition of done

- [x] Shared `LanguageModel` trait so bigram and transformer run through the
      same loss, estimate and sampler (`lm.rs`,
      [history/m3-5-consolidation.md](history/m3-5-consolidation.md))
- [x] Token embedding + positional encoding (learned, design.md D2)
- [x] Single-head self-attention, causally masked
- [x] Multi-head by splitting `C` across `n_head`
- [x] MLP block (4× expansion), residuals, LayerNorm (pre-norm; own
      implementation, design.md D8)
- [x] Blocks stacked, dropout
- [x] AdamW, learning-rate warmup
- [x] Validation loss clearly below M3: 3.953 against 4.58, with
      Δ_blocks = 0.60 against the 0-layer model (2026-12-15). Every run
      before 2026-12-14 trained only `w_out` (gradient bug, design.md D8)
      ([history/m4-transformer.md](history/m4-transformer.md))
- [x] Shape comments `[B, T, C]` at every change of shape

### Order that surfaces mistakes early

1. Attention for one head, no mask — shape first, physics second
2. Add the causal mask; test: position `t` does not change when you change
   position `t+1` in the input
3. Multi-head, MLP, residual, LayerNorm — one at a time, each with a shape
   test
4. Stack, then train

### What you will observe

The mask is the whole of causality. Without it the loss drops beautifully
fast — because the model is allowed to see the answer. A suspiciously good
loss is a bug signal, not a success.

Pre-norm instead of post-norm is why deep stacks converge at all without
careful warmup.

---

## M5 — CLI

**Crate:** `crates/cli` — `clap`, `indicatif`. The binary is `pllm`.

**Goal:** The three verbs, with no logic in the CLI.

### Definition of done

- [x] `pllm tokenize` — train on a corpus, write the merge table, print stats
- [x] `pllm train` — write checkpoints, progress bar, val loss
- [x] `pllm generate --prompt "..."` — load a checkpoint, print text
- [x] Checkpoints save and reload; a freshly loaded one generates identically
      at the same seed
- [x] No decision in the CLI that would have deserved a test

### What you will observe

Wherever you are tempted to write an `if` in the CLI, a function is missing
in `model` or `tokenizer`. The CLI is the litmus test for the seams below it.

---

## M6 — Sampling and experiments

**Crates:** `model`, `cli`. Write-ups in the book.

**Goal:** Understand how much of perceived model behaviour is the *sampler*,
and answer open questions with measurements instead of taste.

### Definition of done

- [x] `Sampling { temperature, top_k, top_p }` in `model/src/sampling.rs`;
      temperature 0 is greedy. `pllm generate --top-k --top-p`
- [x] Measures in `model/src/metrics.rs`: loss against temperature, share of
      repeated n-grams, bits per byte
- [x] `pllm train --log run.csv`: every evaluation as a CSV row, so a sweep
      is a loop over `pllm train`
- [x] Every configuration run twice; a difference counts only above twice
      the pooled noise (design.md D6)
- [x] Each experiment is a section of the book's *Experiments* page, an
      unnumbered chapter next to *References*: question, setup, number,
      figure, conclusion, caveat. The raw CSVs sit next to the figures in
      `book/src/data/`; `cargo run -p pllm-plot -- .` redraws every figure.
      design.md only records decisions a result changes

### Experiments

| # | Question | Runs |
|---|----------|------|
| E1 | Temperature: where is the loss lowest, and when does text start looping? | one checkpoint, no training |
| E2 | Truncation: how many tokens does the top-p = 0.9 nucleus hold? | one checkpoint, no training |
| E3 | Width at 0 layers, C = 32 … 512: is the softmax bottleneck real? | 10 runs, 1500 steps |
| E4 | German against English: bytes/token, tokens/word, val loss, bits per byte | 4 English runs plus the German ones |
| E5 | Depth, n_layer = 0, 1, 2, 4: what does each block add? | 8 runs, 1500 steps |

E3 settles M4's "suspected, not shown"
([history/m4-transformer.md](history/m4-transformer.md)). E4 answers the
English comparison left open in intent.md, Open questions.

### What you will observe

Measured, details in the book and
[history/m6-experiments.md](history/m6-experiments.md):

- Greedy loops: 73 % of its 4-grams repeat, against 4.7 % in real text.
  From τ = 0.5 up the samples repeat *less* than real text. The model is
  calibrated (loss lowest at τ = 1.05, 0.005 below τ = 1), so temperature
  changes how text looks, not how right the model is.
- The p = 0.9 nucleus holds 1 to 512 tokens depending on the position;
  only a quarter of positions fit in 40. A fixed top-k is the wrong shape.
- Width at zero blocks: each halving below C = 256 costs 0.08 to 0.21
  nats; 256 → 512 changes nothing measurable.
- Per-token losses mislead across tokenizers: English looks 0.06 nats
  easier per token, but per byte the two languages are equal (2.18 against
  2.17 bits).
- The first block buys 0.27 nats, the next three together 0.31. Every model
  with blocks stalls near the bigram loss between steps 500 and 750; when it
  leaves the stall varies from run to run (two-block pair: 0.10 apart).

---

## M7 — Resuming a run

**Crates:** `model`, `cli`.

**Goal:** Stop a long run and continue it later without changing the result.

### Definition of done

- [x] A checkpoint carries what a continuation needs beyond the weights:
      AdamW's moments, the step, the batch sampler's RNG state
- [x] `pllm train --resume <checkpoint>` continues from there
- [x] Test: N steps, stop, resume to 2N gives the same weights as 2N
      without stopping

### What you will observe

The weights alone are not the training state. AdamW keeps two running
averages per parameter, and restarting them at zero is a different
optimiser for its first few hundred steps.

---

## M8 — N-gram models

**Crates:** `model`, `cli`.

**Goal:** The counting baseline between the bigram and the transformer, and
a CLI that can train and load more than one kind of model.

**Corpus:** the novels (`data/train.txt`, val `data/val.txt`, merges
`data/bpe-de.txt`), the author's choice: they are the books the author
wants the model to learn from. The transformer runs to compare against are
the ones of E6.

### Definition of done

- [x] A counting n-gram model (no gradient descent) with interpolated
      Kneser-Ney smoothing, behind the `LanguageModel` trait, so loss,
      estimate and sampler stay shared
- [x] The smoothing is explained in the book, with Kneser & Ney (1995),
      Chen & Goodman (1999) and Goodman (2001) in the references
- [x] The model kind is chosen at `pllm train` and written into the
      checkpoint; `generate` reads it from there, never from a flag
- [x] The choice between kinds is made in one place below the CLI — a glue
      layer, if the CLI would otherwise start branching on the kind
- [ ] Val loss for n = 2, 3, 4, 5 on the novels, in nats per token and bits
      per byte, against the transformer of E6, in the book

### What you will observe

Expected, not yet measured: counting improves from n = 2 to 3 and then
stalls or gets worse, because most long n-grams in the val set never
occurred in training and smoothing has to guess. The transformer is not
limited to contexts it has seen verbatim.
