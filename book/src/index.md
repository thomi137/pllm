# How a small language model works

These notes explain the machinery behind a small language model: a byte-level
BPE tokenizer, a scalar autograd engine, a bigram model and a decoder-only
transformer.

They are written to be read top to bottom once and then used as a reference.
Every symbol is defined before it is used, and the notation is the same
throughout — start with [Notation](notation.md) and return there whenever a
symbol is unfamiliar.

The text explains the mechanism, not the implementation. Where a measured
number appears, it comes from an actual training run. Unless the text says
otherwise, that run used 11 MB of German news and a vocabulary of 1156 tokens.

## How it is organised

- **Text becomes numbers**: the tokenizer and the embedding.
- **Learning, with the simplest model**: gradients, loss and optimizer,
  worked out on a bigram model so simple that counting would give the same
  answer.
- **Longer context: counting, then attention**: n-gram models and where
  counting stops, then the transformer: the mechanism, what it does on real
  text, and how it writes.
- **Data and experiments**: which text to train on and how to judge the
  result, the commands to run it, and seven measured questions.
- **Perspective**: what would change at a larger scale, and what would not.

## What this is not

It is not a tutorial that ends in a working production model, and not a
survey of the field. The emphasis is on *why* each piece has the shape it
has: why byte-pair encoding applies rules in rank order rather than frequency
order, why cross-entropy is paired with softmax, why attention needs three
projection matrices instead of one, why depth buys relationships that width
cannot.

Where a design choice has a plausible-looking alternative, that alternative
is named and the reason against it given.

## Reading paths

**Straight through** if the whole subject is new. Each chapter depends on the
one before it.

**Tokenizer and embedding only** if the question is how text becomes numbers:
chapters [2](tokenizer.md) and [3](embedding.md) are self-contained.

**Autograd only** if the question is how training works at all:
chapter [4](autograd.md) uses nothing from the chapters before it.

**Transformer only** if the mechanism of attention is the goal: read
[Notation](notation.md), then [9](transformer.md). It refers back to the
bigram model as a baseline, but the argument stands alone.

**Data only** if the model is clear and the question is what to train it on:
chapter [12](data.md) covers held-out text and
[bits per byte](bits-per-byte.md), and
[E6](experiments.md#e6-news-against-novels) shows them in use.

## API documentation

The generated crate documentation lives alongside this book at
[`api/`](api/index.html).
