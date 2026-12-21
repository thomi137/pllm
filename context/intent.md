# Intent — `pllm`

> **Layer:** Intent (the *why* and *what*). Design decisions live in `design.md`,
> the ordered work queue lives in `tasks.md`, agent operating rules live in
> `CLAUDE.md`. This file is the source of truth for scope. If code and this file
> disagree, this file wins — or this file gets updated first, deliberately.

---

## 1. Purpose

Build a small, working GPT-style language model **from scratch in Rust** —
tokenizer, training loop, inference, and a CLI — for the sole purpose of
understanding how LLMs work end to end.

The deliverable is understanding. The artifact is the proof.

## 2. Success criteria

This project is done when all of the following hold:

1. A byte-level BPE tokenizer trains on a local corpus, round-trips arbitrary
   UTF-8 losslessly, and persists/loads its merge table.
2. A hand-written scalar autograd engine trains an XOR network to convergence,
   with gradients verified against numerical differentiation.
3. A decoder-only transformer trains on a few MB of text on CPU and reaches a
   validation loss clearly below the unigram baseline.
4. `pllm generate --prompt "..."` produces text with recognisable word
   structure of the training language.
5. Every component above is explainable by the author without reading the code.

Criterion 5 is the real one. The rest are instrumentation.

## 3. Non-goals

Explicitly out of scope. Do not propose, scaffold, or "helpfully add" these:

- Competitive quality, benchmark scores, or any comparison to real models.
- Distributed or multi-GPU training.
- Fine-tuning, RLHF, instruction tuning, quantization, LoRA.
- A web UI, HTTP server, or REST API.
- Loading pretrained weights from HuggingFace or elsewhere.
- Production concerns: auth, telemetry, containers, deployment, CI beyond
  `cargo test` and `cargo clippy`.
- Premature performance optimisation. Correctness and legibility outrank speed
  everywhere except where training becomes practically impossible.

## 4. Users

A single user: the author, learning. There are no other stakeholders, no
backwards-compatibility obligations, and no external API surface to keep stable.

Consequence: breaking changes are free. Prefer rewriting a module cleanly over
maintaining a migration path.

## 5. Scope — milestones

Each milestone is independently runnable and independently instructive. Do not
start the next before the previous passes its tests.

| # | Milestone | Definition of done |
|---|-----------|--------------------|
| M1 | Byte-level BPE tokenizer | Round-trip tests pass; measurable compression; merge table serialises |
| M2 | Scalar autograd engine | XOR network converges; gradients match numerical check within 1e-5 |
| M3 | Bigram model | Full training loop on tensors; loss decreases; generates (bad) text |
| M4 | Transformer | Multi-head causal attention, MLP, LayerNorm, residuals, AdamW; val loss beats M3 |
| M5 | CLI | `tokenize`, `train`, `generate` subcommands; checkpoints save and reload |
| M6 | Sampling and experiments | Greedy, temperature, top-k, top-p; each experiment written up in the book with its number, figure and conclusion |
| M7 | Resuming a run | A training run stopped at a checkpoint continues to the same result as one that never stopped |
| M8 | N-gram models | A counting n-gram model trained and measured through the same CLI; the model kind is chosen at train time and read back from the checkpoint |


## 6. Architecture intent

A Cargo workspace of five crates, in dependency order:

```
crates/tokenizer   no dependencies at all — pure std
crates/autograd    ndarray only — standalone learning artifact, dead end by design
crates/model       candle-core, candle-nn — transformer + training loop
crates/cli         clap, indicatif — thin orchestration over the above
crates/plot        no dependencies at all — pure std; draws the book's figures
```

Everything is Rust, including the tooling around the book: `plot` reads
the experiment CSVs and writes the SVG figures. It depends on no other
crate and nothing depends on it. An exception to this rule are scripts that do not have anything to do with the LLM itself but serve as a means of data preparation (e.g. downloading corpora). Those may be also written in Python.

The rule that matters: **`cli` contains no logic worth testing.** If a decision
is being made in `cli`, it belongs in `model` or `tokenizer`.

Rationale for using `candle` in M4 rather than continuing hand-written autograd
is recorded in `design.md`. Do not revisit it here.

## 7. Constraints

- **Rust stable.** No nightly features.
- **CPU-first.** GPU via candle's optional backends is allowed but never
  required; the project must remain runnable on a laptop.
- **Data.** Corpora of a few MB. If something needs more data to be
  demonstrable, it is out of scope.
- **Legibility over cleverness.** Code is read far more than run here. Name
  tensor dimensions in comments (`[B, T, C]`) at every shape change.
- **No hidden magic.** Prefer an explicit loop over a clever iterator chain when
  the loop shows the maths more plainly.

## 8. Working agreement with the agent

- Explore and plan before writing code. State the plan; wait for confirmation on
  anything touching more than one file.
- Deliver **complete files**, not fragments or diffs-in-prose.
- Write the test before or alongside the implementation. Untested numerical code
  is assumed wrong.
- When a maths step is non-obvious, add a comment explaining the *shape* and the
  *why*, not the *what*.
- Do not add dependencies not listed in section 6 without asking first.
- Flag disagreement with anything in this file rather than silently working
  around it.

## 9. Open questions

- ~~Which corpus?~~ **Settled 2026-09-15: German.** `deu_news_2025_100K`
  (Leipzig), 11 MB, in `data/`. Measured at 2.35 bytes/token with 500 merges.
  The English comparison ran in M6 (book, *Experiments*, E4): at four blocks
  both languages cost the same bits per byte. The project's corpus stays
  German. Since 2026-12-19 there is a second German corpus, 21 novels and
  novellas from Project Gutenberg (two of them held out for validation);
  M8 is measured on it.
- ~~Positional encoding: learned or sinusoidal?~~ **Settled 2026-12-09:
  learned**, as in GPT-2. Rationale in [design.md](design.md) (D2);
  sinusoidal stays a candidate M6 experiment.
- ~~Does M2 stay in the repo as documentation, or get deleted after M3?~~
  **Settled 2026-09-15: it stays**, as the reference implementation of the
  chain rule. It remains a dead end — nothing depends on it.

- **Learning-rate decay?** Open since 2026-12-20. The learning rate is
  constant after warmup. The 10,000-step novels run (E6) flattened while its
  train loss kept falling; a schedule that lowers the rate towards the end
  might buy more. It would change `TrainSettings` and the train-state
  format, and the runs of E1 to E6 would no longer be comparable with new
  ones. Not decided.

## 10. Glossary

- **Token** — an integer index into the vocabulary. Carries no numeric meaning.
- **Embedding** — the learned lookup table mapping token IDs to vectors. It is
  the first layer of the network, not a preprocessing step.
- **Logits** — unnormalised scores over the vocabulary, shape `[B, T, vocab]`.
- **Merge** — one BPE rule joining two adjacent IDs into a new one. Rank = the
  order it was learned; lower rank applies first.