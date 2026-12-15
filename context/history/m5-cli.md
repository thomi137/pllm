# M5 — CLI

**Date:** 2026-12-15
**Crates:** `cli` (new, `pllm-cli`, binary `pllm`), `model`, `tokenizer`
**Branch:** `feature/cli`
**Status:** done. 91 tests green; clippy, fmt and rustdoc (`-D warnings`)
clean. Smoke-tested end to end; no full-length run through the CLI yet.

## The three verbs

```sh
pllm tokenize data/deu_news_2025_100K-sentences.txt --merges 900 --out out/bpe-de.txt
pllm train data/deu_news_2025_100K-sentences.txt --merges-file out/bpe-de.txt --out ckpt
pllm generate --checkpoint ckpt/best --prompt "Der" --tokens 200 --temperature 0.8 --seed 1234
```

`train`'s architecture defaults are the M4 model that beat the bigram:
C = 256, T = 64, 4 layers, 4 heads, dropout 0, lr 1e-3, 1500 steps, eval
every 250.

## What had to move below the CLI first

The rule "no logic worth testing in `cli`" meant two things were missing
underneath:

| Where | What | Tests |
|---|---|---|
| `model::train` | `train()`, `TrainSettings`, `StepReport`, `is_eval_step` | eval steps are every n-th plus the last; losses only at evals; loss drops on the toy corpus; `Break` stops after that step; a callback error ends the run |
| `model::checkpoint` | `save`/`load`, `config.txt` format, `Checkpointer` (last/best), `generate_text` | config round-trips; 7 kinds of bad config rejected; save → load gives bit-identical logits and identical text at the same seed (different at another seed); foreign merge table rejected; weights of another shape rejected; last/best kept apart; empty prompt and temperature 0 rejected |
| `tokenizer` | `Bpe::from_corpus` (runs `clean` inside), `bytes_per_token` | compression 1.0 untrained, > 2 trained; `from_corpus` equals training on `clean(raw)`, and differs from training on raw |
| `model` | `new_gpt`, `VAL_FRACTION`, `load_corpus` takes any path | — |

`examples/train_transformer.rs` now calls `train()` too, so the loop exists
once.

The checkpoint format is design.md D9.

## Decisions along the way

- **The callback runs every step and returns `ControlFlow`.** The
  progress bar needs every step. The return value allows early stopping
  without a later signature change (the user's note).
- **No Ctrl-C handler.** std cannot catch SIGINT portably, and `ctrlc` is
  not on the allowlist. `last/` is written at every eval, so an interrupt
  loses at most `eval_every` steps.
- **No resume.** AdamW's moments are not saved; see D9.
- **No `anyhow`.** `main` returns `Box<dyn Error>`; `anyhow` left the
  workspace manifest.
- **The CLI never touches candle.** `model` re-exports `Device` and
  `VarMap`, and `new_gpt` builds the model.

## Two test fixtures that first proved nothing

- `from_corpus_cleans_before_training` first used lines like
  `1\tder Hund ...`. Training on the raw text gave the *same* table: ids
  and tabs are one-character chunks in `split_chunks`, and those never
  merge. The fixture now has trailing spaces, which `clean` trims and raw
  training turns into merges, so the "differs from raw" half of the test
  can fail.
- The CLI first printed the eval lines with `bar.println`. indicatif drops
  those when the bar is hidden, which is the case whenever output goes to
  a log file. Now `bar.suspend(|| println!(..))`.

## Smoke test

A 3,000-line slice of the corpus, 100 merges, C = 32, T = 16, 20 steps:
`tokenize` writes the table (vocab 356, 1.68 bytes/token); `train` writes
`last/` and `best/`; two `generate` calls with the same seed produce
byte-identical output; an empty prompt and a missing checkpoint directory
give errors that name the problem and the path.
