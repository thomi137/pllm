# M6 — Sampling and experiments

**Date:** 2026-12-16
**Crates:** `model` (`sampling`, `metrics`, `train::RunLog`, two examples),
`cli` (`--log`, `--top-k`, `--top-p`)
**Branch:** `feature/m6`
**Status:** done. Workspace tests green (model 81, autograd 11, tokenizer
17); clippy clean apart from the old unused `ndarray` workspace
dependency. 26 training runs, all to 1500 steps. Write-up:
[book/src/experiments.md](../../book/src/experiments.md).

## What was built

| Where | What | Tests |
|---|---|---|
| `model::sampling` | `Sampling { temperature, top_k, top_p }`; τ = 0 is greedy (argmax, no draw); order: divide by τ, cut to top-k, cut to top-p, renormalise; `validate()`; `nucleus_len` | top-k, top-p, both, k = 1, ties, draws stay in the kept set, default equals plain sampling, invalid settings rejected |
| `model::lm::generate` | takes `&Sampling` instead of a bare temperature | greedy follows the argmax and leaves the RNG untouched; τ = 1 strays from it |
| `model::metrics` | `temperature_losses`, `repeated_ngram_fraction`, `bits_per_byte` | τ = 1 equals the ordinary loss; uniform logits flat in τ; calibrated logits best at τ = 1 |
| `model::train::RunLog` | `--log run.csv`: one row `step,train,val,secs_per_step` per evaluation; `None` writes nothing, so the CLI needs no `if` | one row per evaluation, four columns |
| `examples/sampler_experiments.rs` | E1, E2 on one checkpoint | — |
| `examples/corpus_compare.rs` | E4: bytes/token, tokens/word, val loss, bits per byte | — |
| `crates/plot` (D12) | redraws every M6 figure from `book/src/data/`, pure std, Computer Modern embedded; first written as a Node script, replaced on 2026-12-17 | CSV reading, scales, base64, labels, curve means |

## Results

| | Number | Reading |
|---|---|---|
| E1 temperature | loss 3.995 at τ = 1, minimum 3.990 at τ = 1.05 | calibrated; τ changes the text, not the accuracy |
| E1 repetition | greedy 72.9 % repeated 4-grams, real text 4.7 %, τ ≥ 0.5 below real text | greedy loops; ordinary sampling under-repeats |
| E2 nucleus | p = 0.9 needs ≤ 40 tokens at 26.6 % of positions; mode 129–256 | a fixed top-k is the wrong shape |
| E3 width, 0 blocks | 4.964, 4.752, 4.634, 4.556, 4.551 for C = 32 … 512 | bottleneck binds below 256, not above |
| E4 German / English | 2.177 / 2.168 bits per byte at 4 blocks | equal; per-token loss would have said English is easier |
| E5 depth | 4.556, 4.289, 4.197, 3.977 for 0, 1, 2, 4 blocks | first block 0.27, next three 0.31 together |

Noise (|a − b| of a pair) was 0.001 to 0.020 everywhere except the
two-block pair: **0.103**. Both two-block runs sit in a stall between steps
500 and 750 and leave it at different times. Every model with at least one
block shows that stall, near the bigram loss; the zero-block model does not.
The learning rate is constant, so it is not the schedule. Reading it as
"first the bigram, then the context" fits but was not tested.

## Decisions

- **Experiments live in the book, not in design.md.** No result changed a
  design decision: τ = 1 is already right, and C = 256 sits exactly where
  the width stops mattering at zero blocks.
- **`measuring.md` "What was not shown"** now points to E3 for the
  zero-block case. The four-block case stays open.
- **intent.md, Open questions**: the English comparison that the corpus decision deferred
  to M6 is recorded as run.
- **The figures are reproducible from the repo.** The CSVs are copied into
  `book/src/data/` (out/ is gitignored), and `cargo run -p pllm-plot -- .`
  reads only from there.

## Not done, and why

- **Width sweep at four blocks.** Would answer whether 256 is enough for the
  model that actually matters; ten more runs of the slowest kind.
- **Sinusoidal positions** (intent.md, Open questions, names it as a candidate M6
  experiment). Not run; it needs a model change, and learned positions are
  settled (design.md D2).
- **A third run per configuration.** Would show whether the two-block noise
  of 0.10 is typical.

## Things that went wrong on the way

- The runs went three at a time on one CPU, so `secs_per_step` in the logs is
  inflated (2.3 to 3.6 s/step at four blocks against 2.19 alone) and is not
  used anywhere.
- `RunLog::create` first took a `&Path`, which forced an `if` into the CLI;
  it takes `Option<&Path>` now.
- `transformer::tests::gpt_learns_what_a_bigram_cannot` (M4) failed once in
  nine runs during M6: its convergence depends on candle's unseeded init.
  Known flaky, not touched here.
