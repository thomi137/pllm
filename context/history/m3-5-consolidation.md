# M3.5 — Consolidation between bigram and transformer

**Date:** 2026-12-09/10
**Crates:** `tokenizer`, `model`; docs in `context/`
**Status:** done. `cargo test --workspace` green, clippy clean. On `master`.

Housekeeping between M3 and M4: bring the branches together, settle the last
open design question, and give the bigram and the transformer one shared
training loop before the transformer exists.

## What was done

### 1. The baseline test now pins a number

The M3 test "untrained loss within 0.5 of `ln(V)`" had the right idea and
pinned nothing. It is now two tests. A zeroed model loses exactly `ln(V)`, and
a random-init model starts *above* `ln(V)`. Details and the margin argument
are in [m3-bigram.md](m3-bigram.md#splitting-the-baseline-test).

### 2. `design.md` written, positional encoding settled

`design.md` was referenced by intent.md and CLAUDE.md but did not exist. It
now holds:

- **D1:** candle from M3 onwards. The rationale was reconstructed after the
  fact from intent.md and the M2/M3 write-ups, so check it against what the
  reasoning actually was.
- **D2:** learned positional embeddings `[block_size, C]`, as in GPT-2.
  Sinusoidal's one advantage, extrapolating past the trained length, does not
  apply at a fixed small block size. It is kept as an M6 experiment.

All three intent.md §9 questions are now settled: the corpus is German,
autograd stays as an instructional reference, and positional encoding is
learned. Autograd staying was confirmed again on 2026-12-10.

### 3. Branches merged, `encode_tokenizer` brought in

State before: M3 lived only on a local, never-pushed `feature/bigram`, while
`origin/master` already had a README describing the model crate.
`origin/encode_tokenizer` (2026-09-22) added `ids_to_bytes` /
`ids_from_bytes` and an `encode_corpus` example.

Both were rebased onto `origin/master` and fast-forwarded in. The only
conflict was in CLAUDE.md's document table, and both sides were kept. The
remote `encode_tokenizer` branch and all merged local branches were deleted.

Fixes made while merging:

- **One `clean()`.** It existed three times, identically, in `train_bpe`,
  `encode_corpus` and `pllm_model`. The merge table and every model trained on
  it must see the same text, and the M3 loss bug came from exactly that
  drifting. It now lives once in `pllm_tokenizer`, with its test.
- Error and status messages in the examples and in `ids_from_bytes` were
  translated to English.
- `split_chunks`' doc comment had ended up on `char_at`, and is moved back.
- Usage comments now name the corpus actually in `data/`
  (`deu_news_2025_100K`).

### 4. Not done: loading the `.ids` cache in `model`

The plan was for `load_corpus` to read the pre-encoded `.ids` file when it
exists. It was measured first:

```
load + encode 4,164,717 tokens : ~2 s
M3 training, 3000 steps        : 424 s
```

The cache would save under 1% of a run. It would also add a silent failure
mode: a `.ids` file from a different merge table loads without error and
trains on the wrong ids. So it was dropped. `encode_corpus` still writes the
file, but nothing reads it. Revisit if the corpus grows by about 10×.

### 5. `LanguageModel` trait (first step towards M4)

`loss`, `estimate_loss` and `generate` only ever used the model's `forward`,
which maps `[B, T]` ids in to `[B, T, V]` logits out, yet they were written
against `BigramModel`. They now live once in `crates/model/src/lm.rs`,
against a trait:

```rust
pub trait LanguageModel {
    fn forward(&self, idx: &Tensor) -> Result<Tensor>; // [B, T] -> [B, T, V]
    fn block_size(&self) -> usize;                      // context generate() feeds
    // provided: loss(), generate()
}
// free function: estimate_loss(&impl LanguageModel, ...)
```

As a result, the bigram and the transformer will be trained, measured and
sampled by the *same* code, and "bigram 4.58 vs transformer X" compares
models, not implementations.

`generate` crops the context to `block_size()`. The bigram reports 1, so it
is fed the same `[1, 1]` last token as before, and its behaviour is
unchanged. A 500-step run matched M3: step 0 at 7.50, val 4.62 at step 500
against 4.64 in M3. The transformer will report its position-table length.
Feeding it more than that would index past the end of the table.

New tests: `generate` crops the context (lengths 1, 2, 3, 3, 3 for
`block_size` 3), and `sample` follows the cumulative sum.

## Observation worth keeping

At temperature 1.4 the bigram occasionally emits `�`. That is byte-level BPE
at work: the sampler can pick a lone byte from the middle of a multi-byte
UTF-8 character (`ü` is two bytes), and `decode` turns the broken sequence
into the replacement character. The model never learned characters, only byte
sequences that are usually whole characters. This belongs to M6 (sampling).

## Open

- CLAUDE.md's Commands section is now current. `tasks.md` has been dropped
  in favour of `plan.md`.
- Next: M4 step 2, a single attention head with no mask. A draft exists
  locally and is not committed.
