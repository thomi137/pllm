# What scales and what does not

## The gap

| | a small model | GPT-3 |
|---|---|---|
| Parameters | ~1 M | 175 B |
| Training tokens | 4 M | 300 B |
| Compute | hours, CPU | thousands of GPU-years |

Six orders of magnitude, and not bridgeable by patience. At four million
training tokens the corpus itself is the binding constraint, before compute
enters the picture: there is simply not enough information in the data to
support a larger model.

What is realistically achievable at this scale: correct word formation,
plausible sentence structure over five to ten tokens, occasional real words.
No content, no factual accuracy, no coherence beyond a sentence.

## What does not change

The architecture is the same one. The difference between a model of this
size and a production model is $N$, $C$, $T$ and data — not structure.
Attention, the residual stream, the causal mask, cross-entropy and the
optimizer are identical.

This is worth stating plainly because it is unusual. In most fields the
toy version and the production version differ in kind. Here they differ in
magnitude, which means that understanding the small one is understanding the
large one, up to the engineering of scale.

## What the quadratic term costs

The attention matrix $\alpha$ is $T \times T$ per instance per layer. At $T
= 128$ that is 16384 entries; at $T = 100{,}000$ it is $10^{10}$. Context
length is therefore the expensive dimension, and extending it is a research
area of its own — sparse attention, linear approximations, and various forms
of caching.

Everything else scales linearly: doubling $C$ doubles the width of every
matrix; doubling $N$ doubles the depth; doubling $V$ doubles the embedding
and output tables.

## The compression view

The loss in nats is the code length under the model
(see [Loss](loss.md)). This is the most useful lens for thinking about
scale: a larger model and more data buy a shorter code for the same text.

Everything that looks like capability follows from that objective. Modelling
syntax, facts and argument structure is cheaper than memorizing, given
bounded capacity — so the pressure to generalize comes from the shortage of
parameters relative to the data, not from anything in the architecture.

This also predicts where the approach fails: when the data does not contain
the regularity, no amount of parameters will invent it.

## If the goal is to run a model rather than build one

Building and using are separate disciplines. A small open model —
quantized, a few billion parameters — runs on a laptop and will outperform
anything trainable from scratch on a personal machine by an enormous margin.

The value of building one is understanding, which is not obtainable the
other way round.
