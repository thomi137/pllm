# Running it: the command line

Everything in the previous chapters can be run with one binary, `pllm`, and
three verbs:

```sh
pllm tokenize data/deu_news_2025_100K-sentences.txt --merges 900 --out out/bpe-de.txt
pllm train    data/deu_news_2025_100K-sentences.txt --merges-file out/bpe-de.txt --out ckpt
pllm generate --checkpoint ckpt/best --prompt "Der"
```

Each verb is one stage of the pipeline: text becomes a merge table, the
merge table and the text become a trained model, and the model becomes text
again. Build it with `cargo build --release -p pllm-cli`; the binary is
`target/release/pllm`.

The command line holds no logic of its own. Each verb reads its flags into a
struct, calls one function in the `tokenizer` or `model` crate, and prints
what comes back. The one exception, the progress bar, only displays. Where a
decision had to be made, the function that makes it lives below the CLI and
has a test.

## `tokenize`: learning the merge table

```sh
pllm tokenize <corpus> [--merges 900] [--out out/bpe-de.txt]
```

Reads a text file and learns `--merges` merge rules, as in
[Tokenization](tokenizer.md). The vocabulary is $V = 256 + \text{merges}$:
the 256 raw bytes, plus one token per merge. 900 merges give the
$V = 1156$ used throughout this book.

Before training, the corpus is cleaned: the sentence ids and tabs that start
every line of a Leipzig news file are removed, and so are blank lines. Plain
text, such as a novel, has no ids and keeps its line breaks. The cleaning
happens inside the tokenizer, not in the command line, because the merge
table and every model trained on it must see exactly the same text.
[Data](data.md#cleaning-and-a-lesson-from-a-real-bug) tells what happened
when they did not.

It writes the merge table and prints three numbers that say whether the
table is any good:

- **vocab**: $V$.
- **bytes/token**: how much the merges compress the corpus. 1.0 means no
  compression; the German corpus reaches about 2.35.
- **longest tokens**: what the corpus repeats most. Frequent words with
  their leading space (`␣die`, `␣und`) come first, then syllables and
  compound pieces.

## `train`: from text to a checkpoint

```sh
pllm train <corpus> [--val-file <text>] [--merges-file out/bpe-de.txt] [--out ckpt]
           [--steps 1500] [--lr 1e-3] [--warmup 0] [--eval-every 250]
           [--batch 32] [--seed 1234]
           [--block 64] [--n-embd 256] [--n-head 4] [--n-layer 4] [--dropout 0]
           [--ngram N]
```

The flags fall into two groups, and the split matters.

The second line is **training settings**: how long to train, how fast, on
how many windows at once. They describe one run and can change between runs
without changing what the model is.

The third line is **the architecture**: $T$ (`--block`), $C$ (`--n-embd`),
the number of heads, the number of blocks $N$ (`--n-layer`), dropout. These
fix the shapes of the weights. A model trained with $C = 256$ has a
$[V, 256]$ embedding table; no later flag can change that. $V$ itself is
not a flag, because it comes from the merge table.

The defaults are the configuration from [The transformer on real
data](measuring.md) that beat the bigram: $C = 256$, $T = 64$, $N = 4$, four
heads, no dropout, learning rate $10^{-3}$, 1500 steps. `--n-layer 0` gives
the ablation from that chapter: a bigram factorised through $C$ dimensions.

While it runs, a progress bar shows the step and the time per step. At every
evaluation it prints the training and validation loss, and the validation
loss once more in [bits per byte](bits-per-byte.md):

```text
step     0  train ...  val ...  (... bits/byte)
step   250  train ...  val ...  (... bits/byte)
```

Step $k$ means *after $k$ updates*. Step 0 is the untrained model, so its
loss should be close to $\ln V$, and `--steps 1500` does 1500 updates. The
runs reported in this book up to December 2026 counted differently: their
step $k$ came after $k + 1$ updates. One update more or less does not change
any conclusion drawn from them.

### Validating on other text

By default the last 10% of the corpus is held out. That suits a file of
unrelated sentences. For a corpus of whole books it does not, for the
reasons given in [What to hold out](data.md#what-to-hold-out), and
`--val-file` names a separate text instead. The whole corpus is then
training text:

```sh
# 19 novels to train on, two held out
cat data/corpus/*.txt     > data/train.txt
cat data/corpus/val/*.txt > data/val.txt

# the merge table sees the training text only
pllm tokenize data/train.txt --merges 900 --out data/bpe-de.txt
pllm train data/train.txt --val-file data/val.txt \
     --merges-file data/bpe-de.txt --out out/ckpt-lit
```

`train` cannot check that the two files are really separate, or that the
merge table was learned without the validation text. Keeping the validation
books in a directory of their own is what guarantees it: `*.txt` does not
reach into `val/`.

### What a checkpoint is

At every evaluation, `train` writes a **checkpoint**: everything needed to
use the model later, as a directory of three files.

```text
ckpt/last/
  config.txt           the architecture, and where in training it was taken
  weights.safetensors  every parameter, by name
  merges.txt           the merge table the model was trained with
```

`config.txt` is plain text, meant to be read with `cat`:

```text
pllm checkpoint v1
vocab_size 1156
block_size 64
n_embd 256
n_head 4
n_layer 4
dropout 0
step 1500
train_loss 3.70
val_loss 3.95
```

Three design points, each guarding against a specific way to load the wrong
thing:

**The merge table travels with the weights.** A token id means nothing on
its own: token 700 is whatever merge 444 created. Pair the weights with a
different merge table and every id means a different piece of text. The
model would load without complaint and write nonsense. So the table is
copied into the checkpoint, and loading checks that its vocabulary size
matches `vocab_size`.

**Every key must be there, and only those keys.** A missing `block_size`
does not fall back to a default; it is an error. A default could build a
position table $P$ with a different number of rows than the one in the
weights. Loading also refuses weights whose shapes disagree with the config,
so a checkpoint can never load half-way.

**The first line is a version.** If the set of keys ever changes, the
version becomes `v2`, and an old checkpoint is rejected rather than misread.

### `last` and `best`

`train` keeps two checkpoints side by side. `ckpt/last` is overwritten at
every evaluation. `ckpt/best` is written only when the validation loss
reaches a new minimum.

The two differ once the model starts to overfit. The bigram's training run
had a mild case: validation loss 4.560 at step 1500 and 4.577 at step 3000,
while training loss kept falling. The last checkpoint of such a run is worse
than an earlier one. `best` keeps the earlier one without stopping the run.

### Resuming a run

```sh
pllm train <corpus> --resume ckpt/last [--steps 3000]
```

continues a run from a checkpoint, either `last` or `best`. An interrupted
run (Ctrl-C) loses only the steps since the last evaluation, and
`--resume` picks up from there. `--steps` can also extend a run that
finished.

The weights alone are not enough for this. AdamW keeps two running averages
per parameter, the moments $m$ and $v$ of [Optimization](optimizer.md), and
a step counter $t$ for the bias correction. Restart them at $m = v = 0$,
$t = 1$, and the bias correction turns the first update into
$\hat m / \sqrt{\hat v} = g / |g| = \pm 1$ per parameter: every weight moves
by a full $\eta$ in the direction of one batch's gradient, whatever its
history. The averages then take on the order of $1/(1-\beta_2) = 1000$
steps to rebuild. Until then it is a different optimiser. So every
checkpoint `train` writes carries two more files:

```text
train_state.txt        steps done, t, the batch generator's state,
                       best val loss, the settings, a fingerprint of the corpus
optimizer.safetensors  m and v for every parameter
```

With these, a resumed run is not merely similar to one that never stopped.
It ends on exactly the same weights, to the last bit, and a test checks
that: ten steps, stop, resume to twenty, against twenty straight. Three
details make it exact:

- **Nothing about the run is taken from flags.** Learning rate, batch size,
  seed and architecture come from the checkpoint; only `--steps` can
  change.
- **The text must be the same**, training and validation. Both are checked by
  their lengths and by a hash over their tokens. With other validation
  text, the losses before and after the resume would no longer be
  comparable. A run started with `--val-file` therefore needs the same
  `--val-file` to resume.
- **Evaluation does not touch the training batches.** The loss estimates
  draw from their own random numbers. Otherwise every evaluation would
  shift which batches training sees next, and a run that evaluated at
  step 10 would train differently afterwards from one that did not.

One limit: with dropout above 0, candle draws its dropout masks from a
generator that cannot be seeded. Such a run is not reproducible even
without stopping, so it cannot be resumed exactly either. The default
dropout is 0.

### Counting an n-gram model instead

```sh
pllm train data/train.txt --val-file data/val.txt \
     --merges-file data/bpe-de.txt --ngram 3 --out out/ngram-3
```

`--ngram N` replaces the transformer by the counted model of
[n-grams](ngram.md). There is nothing to train, so there are no steps, no
learning rate and nothing to resume; those flags are refused together with
it. The text, the merge table, the validation file, `--batch`, `--seed` and
`--block` mean what they mean for the transformer. The last three decide the
evaluation windows, so the two kinds of model are measured on the same
contexts.

It prints how many different k-grams each order holds and its discount,
then one line of losses, and writes a single checkpoint into `--out` itself:

```text
out/ngram-3/
  config.txt           "pllm ngram v1": V, n and the losses
  counts.safetensors   every 3-gram and how often it occurred
  merges.txt           the merge table
```

## `generate`: from a checkpoint to text

```sh
pllm generate --checkpoint ckpt/best [--prompt "Der"] [--tokens 200]
              [--temperature 0.8] [--top-k K] [--top-p P] [--seed 1234]
```

Loads a checkpoint, encodes the prompt with the checkpoint's own merge table,
and samples `--tokens` new tokens, as in [Generation: sampling](sampling.md).
`--temperature` is the $\tau$ of that chapter, and `--temperature 0` means
greedy decoding: always the most probable token. `--top-k` and `--top-p`
are the two truncations from that chapter.

There are no architecture flags here, on purpose. The kind of model and
its shapes come from `config.txt`: its first line says whether the
directory holds a transformer or an n-gram model, and `generate` loads
either. A `--n-embd` flag could only ever agree with the file or
break the load.

The same checkpoint, prompt and seed always give the same text, character
for character. That is tested: a model saved and loaded again produces
bit-identical logits and the same sampled text as the model that was saved.
A different seed gives different text. The seed controls only the sampling.
The weights' initial values cannot be seeded in candle, so two training runs
are never identical, but a checkpoint is.

An empty prompt is an error, because generation needs at least one token to
continue from. A negative temperature is an error too.

## What the command line does not do

- **No bigram.** The command line trains the transformer and counts n-gram
  models; `--ngram 2` is the counted bigram. The learned bigram of M3
  remains a runnable example in the `model` crate (`train_bigram`).
- **No Ctrl-C handler.** An interrupt ends the process at once; the steps
  since the last evaluation are lost and repeated by `--resume`.
