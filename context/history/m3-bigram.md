# M3 — Bigram model

**Date:** 2026-09-15
**Crate:** `crates/model` (`pllm-model`) — candle-core, candle-nn
**Status:** done — `cargo test -p pllm-model` 10 passed, clippy clean

## What was built

- `data.rs` — `Dataset` (positional train/val split), `[B, T]` batch sampler,
  `Rng`, and the two baselines
- `bigram.rs` — `BigramModel`, `loss`, `generate`, `estimate_loss`
- `lib.rs` — `load_corpus`, `clean`
- `examples/train_bigram.rs` — the full loop on the German corpus

The model is one embedding table of shape `[V, V]`: row `i` *is* the logit
vector for what follows token `i`. No hidden layer, no context beyond one
token. That is the point — the loop is what is being built here, and it is
being built against a model too dumb to hide a bug.

## Decisions recorded

Both §9 questions settled by the author: the corpus is **German**
(`deu_news_2025_100K`), and `autograd` **stays** as the reference
implementation. intent.md updated.

## Results

11 MB German news, merge table from M1 (vocab 1156), 3000 steps of AdamW at
lr 0.05, batch `[32, 64]`, CPU:

```
tokens : 4,164,717      train 3,748,245 / val 416,472

baseline uniform : 7.0527   (= ln 1156)
baseline unigram : 6.1959

step     0  train 7.5110  val 7.5008
step   500  train 4.3561  val 4.6358
step  1500  train 4.2395  val 4.5596
step  3000  train 4.1988  val 4.5768

training: 424s
```

**Both baselines beaten.** Val 4.58 against a unigram entropy of 6.20 — 1.6
nats from knowing a single previous token. The uniform baseline is not an
achievement (any frequency count beats it); the unigram one is the honest bar,
because it uses no context at all.

**The starting loss is the first real check.** Step 0 sits at 7.51, slightly
*above* `ln(1156) = 7.05` — random weights, no information, as expected. A
model that starts well below its uniform baseline is reading its own targets.

**Almost all the learning happens in 500 steps.** 7.51 → 4.36, then 2500 more
steps buy 0.16. There is nothing else in a bigram to learn: after one pass
over enough windows the table has seen every frequent pair it will ever see.

**Train/val gap of 0.38 nats.** 1156² = 1.3M parameters for a table that only
needs pair frequencies, on 3.7M training tokens. Some pairs are memorised from
single occurrences. Visible here and it will be worse in M4.

## Generated text

Same weights, three temperatures:

```
0.5  Der jünfangs solduerinter. Das hößbahndrechtigt, das Weiden tragen,
     die Belwichtsichtszielte. Dabei soll der Sosteme. Die Polizeibewert.

1.0  Der Zolletsbombe liegent. Euro am Erfolgaben biums fest in Met werden
     wir eine Feuer dich, das Umwär feigebergt und Vierungspa – erstaturantoden

1.4  Der May 46- das Grüf tum, 4 arhaus das "Nach mehr zum Schl$ oder Unfall
     kam Was glöen Spreame Medbild markgebnis steht Deutschland re.
```

This is what "correct letter statistics, no meaning" looks like. It is
recognisably German — capitalised nouns, `sch`/`ung`/`lich`, plausible
syllables, occasional real words (`Dabei soll der`, `Unfall`, `Deutschland`)
— and it means nothing. The model sees exactly one token back, so it can join
two tokens convincingly and never three.

Temperature behaves as advertised even here: 0.5 stays near frequent
newspaper tokens and repeats sentence shapes; 1.4 reaches into the tail and
produces `Schl$` and `Medbild`.

## The bug worth recording

The first run scored val 4.35 — *better* than the final one — and its samples
were littered with digits and tabs:

```
Derzeitignellezer, die Mutter-Plagewandstützt. 73	Diese, die Geflipe
```

Cause: the Leipzig corpus is `id<TAB>sentence` per line. The M1 example
strips those ids before training the merge table; `load_corpus` did not, so
the model trained on text the tokenizer had never seen. Sentence numbers
became frequent tokens, and predicting a number after a tab is easy — which
is exactly why the loss looked *better*. `clean` now lives in `lib.rs` and is
applied on load, with a test.

The lesson is the one that generalises: a loss that improves for an unknown
reason is a bug report, not a result. The only reason it was caught is that
the samples were readable.

## Cost

424 seconds for 3000 steps on CPU. 1.3M parameters, every step a full
`[32, 64]` forward and backward. For comparison, M2's scalar engine took
17 parameters and rebuilt its graph per epoch — candle does the same work per
step for 80,000× the parameters. That is the whole argument for tensors.

## Tests

`data.rs`: targets are inputs shifted by one, split is positional, baselines
are ordered (and equal on a flat corpus).
`bigram.rs`: forward shape `[B, T, V]`, a zeroed model loses exactly `ln(V)`,
an untrained model starts above `ln(V)`, training beats both baselines on a
learnable cycle, generate returns prompt + n tokens in range, same seed
generates the same text.
`lib.rs`: clean strips leading ids only.

### Splitting the baseline test

The first version had one test: untrained loss within 0.5 of `ln(V)`. That
asserted the right idea loosely and pinned nothing. It is now two:

- **`a_uniform_model_loses_exactly_ln_v`** — `zeroed()` builds an all-zero
  table, so every logit is equal and the prediction is exactly uniform. Its
  cross-entropy is `ln(V)` by definition, checked to 1e-5. This pins the loss
  arithmetic to a number derived on paper, with no RNG involved.
- **`an_untrained_model_starts_above_the_uniform_baseline`** — random logits
  unrelated to the targets are *worse* than uniform, never better. Per row,
  `logsumexp(z) ≥ ln(V) + mean(z)` (Jensen), and the target logit is on
  average the row mean, so the expected loss is above `ln(V)`. With candle's
  `N(0, 1)` init the excess is about σ²/2 ≈ 0.5 nats, against row-to-row
  noise of about 0.13 averaged over 64 rows — a wide enough margin that the
  unseeded test is not flaky (8/8 runs green). The upper bound (`+2.0`) is
  deliberately loose.

The second is the same observation as step 0 in the training run above (7.51
against 7.05), turned into an assertion.

## Open

- No checkpointing yet: the trained table is thrown away when the example
  exits. M5 needs it; `candle_nn::VarMap` has `save`/`load`.
- Next per plan: M4, transformer. The loop, the batching and the baselines
  stay exactly as they are — only the model behind `loss()` changes.
