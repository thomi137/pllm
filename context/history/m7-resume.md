# M7 — Resuming a run

**Date:** 2026-12-17
**Crates:** `model`, `cli`
**Status:** done. 123 tests green; clippy, fmt and rustdoc (`-D warnings`)
clean. The definition-of-done test is exact to the bit, not within a
tolerance.

## What it does

```sh
pllm train data/corpus.txt --merges-file out/bpe-de.txt --out ckpt --steps 1500
pllm train data/corpus.txt --resume ckpt/last --steps 3000
```

The second command continues the first run from its last checkpoint, to
step 3000. The architecture, merge table and training settings come from
the checkpoint; only `--steps` may change. An architecture or settings flag
together with `--resume` is a usage error from clap. Another corpus is
refused, with both fingerprints in the message. A `--steps` that is not
beyond the checkpoint is refused too. `--log` appends to the run's CSV.

## What it took

| Where | What | Tests |
|---|---|---|
| `model::optim` (new) | our own AdamW with public, saveable state (design.md D10) | bit-identical to candle's over 50 steps; save → new optimiser → restore continues exactly; fresh moments after a stop give a *different* run; moments of a wider, deeper or shallower model are refused |
| `model::data` | `Rng::state` / `from_state`; `Dataset::corpus_id` (FNV-1a 64 over the token stream) | the RNG continues from a saved state; 0 is refused; two swapped tokens change the hash but not the count |
| `model::train` | `TrainState` (optimiser, RNG, next step, best val); `train` continues from a state; evaluation has its own generator (D11); `StepReport::is_best`; `RunLog::for_run` appends on resume | the old loop tests; same seed and weights differ only with dropout; a resumed log has one header and all rows |
| `model::checkpoint` | `train_state.txt` + `optimizer.safetensors` (D9 update); one strict `key value` reader for both text files; `load_run` | record round-trips; 5 kinds of bad record refused; last/best both resumable; **the DoD test** |
| `model::run` (new) | `Run::start`, `Run::resume` with corpus and step checks; `Arch` | resume continues after the saved step; another corpus refused; finished run refused without more steps |
| `cli` | `train --resume`, `--steps` optional | — |
| `examples/adamw_bench.rs` (new) | ours vs candle, time per update | — |

## The definition-of-done test

`resumed_run_ends_where_an_unstopped_run_ends`: twin models with the same
initial weights. One trains straight to 2N = 20 steps. The other trains to
N = 10 with checkpoints, is dropped entirely, then is loaded from disk and
extended to 20. All weights are equal to the bit.

eval_every is 4, so the stopped run evaluates at step 10 (its last) and
the straight run does not. That is deliberate: it is the case that broke
the first design (below).

Two mutations make it fail: loading the weights but not the moments, and
evaluation drawing from the training generator.

## The shared-generator problem

Before M7, `train` drew training batches and loss-estimate batches from
one generator. Every evaluation therefore advanced the training sequence.
A run of N steps evaluates at step N because it is the last step; a run of
2N steps evaluates there only if N is a multiple of `eval_every`. From
step N on, the two would train on different batches, and "resume to 2N"
could never equal "2N". The fix is a separate generator per evaluation,
derived from seed and step (design.md D11). Side benefit: `eval_every` no
longer changes the training trajectory.

## The note's prediction, and what was measured

The user's note expected the comparison with candle not to be bit-exact.
The usual AdamW folds the bias correction into the step size,
η·√(1−β2^t)/(1−β1^t), which rounds differently. The note recommended the
clear form from the book with a val-loss tolerance. candle 0.10.2,
however, computes the clear form too: m̂ and v̂ corrected separately
(`optim.rs:159–170`). Ours is that form, so the strict per-weight test
holds and needs no tolerance.

## Determinism across processes and threads

The in-process test cannot show whether separate processes agree. Checked
by hand at C = 128, T = 32, B = 16: one checkpoint at step 10, resumed to
30 three times in separate processes, twice with 16 threads and once with
`RAYON_NUM_THREADS=1`. `weights.safetensors` and `optimizer.safetensors`
were byte-identical in all three. So the thread count is not recorded in
the state; it does not affect the result on this machine.

## Speed

`examples/adamw_bench.rs`, 3.76M parameters (the M4 model), 50–100
updates each, three runs:

| | ms per update |
|---|---|
| candle AdamW | 87–90 |
| our AdamW | 37–39 |

Same arithmetic. candle keeps m and v as `Var`s and copies every new value
into them with `set`; ours replaces the tensors. About 2% of a 2.5 s
training step.

## Limits

- **Dropout above 0 is not reproducible**, resumed or not: candle draws
  the masks from its own unseedable generator (D6). Shown by
  `same_seed_same_weights_differ_only_with_dropout`. The default is 0.
- **No Ctrl-C handler** (unchanged from M5): an interrupt loses the steps
  since the last evaluation, which `--resume` then repeats.
