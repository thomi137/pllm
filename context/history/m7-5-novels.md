# M7.5 — Novels, a held-out val file, bits per byte

**Date:** 2026-12-19 to 2026-12-20
**Crates:** `tokenizer`, `model`, `cli`, `plot`; the book
**Status:** done. 158 tests green; clippy, fmt and rustdoc (`-D warnings`)
clean; the book builds without warnings. Not a milestone of intent.md: the
work a second corpus made necessary, between M7 and M8.

## Why

The author assembled a second corpus: 21 German novels and novellas from
Project Gutenberg, from Keller and Storm to Kafka and Thomas Mann, fetched
and cleaned by the Python scripts in `corpus/` (intent.md section 6 allows Python
for data preparation). Training on it exposed three problems in the
existing code:

1. The positional 90/10 split holds out the end of whichever books come
   last, books whose beginning was trained on.
2. Per-token losses of two corpora with different merge tables cannot be
   compared.
3. `--steps 1500` did 1501 updates.

## What was built

| Where | What | Tests |
|---|---|---|
| `tokenizer` | `Bpe::byte_len` | byte count of a decoded id sequence |
| `model` | `encode_file` (read, clean, encode: the one path from text to tokens); `Dataset::with_val`; `CorpusId` with train and val lengths | separate val tokens never reach a training batch; the same stream cut elsewhere changes the id |
| `model::train` | step k = after k updates, step 0 = the untrained model (D14) | a run of k steps does exactly k updates |
| `model::checkpoint` | train-state v2 (`step`, `train_tokens`, `val_tokens`); old run states refused on resume, old models still generate | round trips, refusals |
| `model::run` | `Run::start` / `resume` take `val_file`; `Run::val_bytes` | the val file is the validation set and nothing else; resume needs the same val file |
| `cli` | `train --val-file`; every evaluation line ends in bits per byte | — |
| `plot` | `e6-news-novels` figure; `to_bits_per_byte` | the conversion; one SVG per theme |

Design decisions: D13 (separate val file), D14 (step counting).

## The data

| | works | bytes |
|---|---|---|
| training, `data/train.txt` | 19 | 9,619,167 |
| validation, `data/val.txt`: *Effi Briest*, *Die Verwandlung* | 2 | 726,231 |

Merge table `data/bpe-de.txt`, 900 merges, learned on the training text
only: 2.76 bytes per token on it, 2.79 on the val text. Fontane and Kafka
have other works in the training set, so the val text is unseen books, not
unseen authors.

## Results (E6 in the book)

| | News | Novels |
|---|---|---|
| 1500 steps, V = 1156, two runs, bits/byte | 2.174 (noise 0.011) | **2.051** (noise 0.001) |
| 10,000 steps, one run, best bits/byte | 1.850 (V = 2256, step 9250) | **1.789** (V = 1156, step 9500) |
| train/val gap at step 10,000 | 0.74 nats | 0.45 nats |

The per-token losses at 1500 steps differ by 0.014 nats, within the noise.
Only bits per byte shows the difference: a novels token covers more text.

The novels model reaches the news model's 1500-step value by step 1000,
in both runs. The author's reading, adopted in the book: this does not rank
the corpora, it shows that the choice of corpus decides what the same
training time buys.

The long run flattened: mean val loss over four evaluations fell by 0.040,
0.015, then 0.003 nats towards step 10,000, while the train loss kept
falling. Learning-rate decay is the obvious next lever; it is an open
question in intent.md section 9.

## What you will observe

- Step 0 is ln V plus a little (7.10 for V = 1156): the untrained model
  guesses uniformly.
- The samples learn spelling before sense. At step 3000 at least ten
  invented words per 100; at step 9500 two, and phrases that hold for a
  clause. The model also learned the books' hard line breaks at about 70
  characters.

## The book

Restructured into five parts. A new chapter *Data* (the two corpora,
cleaning and the Leipzig tab bug, what to hold out, what the corpus buys)
and a chapter *Bits per byte* (what the unit means, why fewer is better,
reference points from 8 down to 1.79, the conversion). E6 in
*Experiments*. The footer shows the current year and the time of the last
deployment.
