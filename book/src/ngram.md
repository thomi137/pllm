# Counting: n-gram models

The bigram model sees one token. The transformer sees 64. In between is
the oldest idea in language modelling: look at the last $n - 1$ tokens, and
count what came after them in the training text. No weights, no gradients,
no training loop. A *5-gram* model predicts a token from the four before it.

This chapter builds that model and asks how far counting gets. The answer
is the clearest argument for attention this book has.

## Counting

An n-gram is $n$ tokens in a row. One pass over the training text counts
every n-gram that occurs. For a context $h$ of $n - 1$ tokens the obvious
estimate is

$$P(w \mid h) = \frac{c(h\,w)}{c(h\,\cdot)}$$

where $c(h\,w)$ is how often $h$ was followed by $w$ and $c(h\,\cdot)$ is
how often $h$ occurred at all. For $n = 2$ that is the table the
[bigram model](bigram.md) converges to, here counted instead of learned.

It fails at once on unseen text. Most 5-grams of a new book never occurred
in the training books. Then $c(h\,\cdot) = 0$ and the formula has no
answer. Worse, a context that *was* seen gives probability 0 to every token
that never followed it, and a single 0 makes the cross-entropy infinite.
The raw counts are a perfect model of the training text and useless
outside it.

## Smoothing: take a little, pass it down

The fix has to take some probability away from what was seen and give it
to what was not. *Interpolated Kneser-Ney* does it with two moves
([Kneser & Ney 1995][kneser1995], [Chen & Goodman 1999][chen1999]).

**Discount.** Every count gives up a fixed amount $D$ between 0 and 1. A
context seen with $N(h\,\cdot)$ different next tokens frees
$D \cdot N(h\,\cdot)$ counts. That freed mass goes to a shorter context: the
same $h$ without its oldest token, $h'$.

$$
P_k(w \mid h) = \frac{\max\big(c(h\,w) - D_k,\, 0\big)}{c(h\,\cdot)}
  \;+\; \frac{D_k \cdot N(h\,\cdot)}{c(h\,\cdot)}\; P_{k-1}(w \mid h')
$$

$P_k$ is the order-$k$ model, with $k - 1$ tokens of context. The
recursion ends at the uniform distribution, $P_0(w) = 1/V$, so no token is
ever impossible. A context never seen at order $k$ passes $P_{k-1}$ through
unchanged. The second term is exactly the mass the first term gave up, so
every $P_k$ sums to 1. That matters: only then is the loss an honest
cross-entropy that can stand next to the transformer's.

Read bottom-up, the model is a short loop: start from uniform, and let each
order from 1 to $n$ scale what it inherited by its freed share and add its
own discounted counts.

**The discount** is not tuned. It comes from the counts themselves, by a
formula of [Ney, Essen & Kneser (1994)][ney1994] that
[Chen & Goodman (1999)][chen1999] also use:

$$D_k = \frac{n_1}{n_1 + 2\,n_2}$$

with $n_1$ and $n_2$ the number of k-grams seen exactly once and exactly
twice. Many singletons mean a lot of what the text contains has been seen
only by luck, so more is taken away.

**Continuation counts.** The second move is Kneser and Ney's. Below the top
order, $c$ is not how *often* a k-gram occurred but after how *many
different* tokens. A lower order is only asked when the longer context had
little to say, and then the question is "how likely is this token in a
context I have not seen", not "how frequent is it".

The novels have the textbook case. *Castorp* occurs 873 times, 761 of them
after *Hans*, and after only 12 different words in all. *Unrat* occurs
about as often, 735 times, after 187 different words. By frequency they
are equals. As a guess after a context the model has never seen, *Unrat*
is far more plausible, and continuation counts say so: 187 against 12.
(Counted on words here; the model counts tokens, and the effect is the
same.)

[Goodman 2001][goodman2001], section 2, gives this formula with the uniform
floor exactly as it is used here, and is the best place to read further.

## What is stored

A k-gram is kept as one number: its tokens as the digits of a number in
base $V$, oldest first. With $V = 10$ the tokens $[3, 7]$ are 37. The
context of a k-gram is then a division by $V$, its last token the
remainder, and the same k-gram without its oldest token the remainder of a
division by $V^{k-1}$. With $V = 1156$ a 64-bit number holds up to six
tokens.

A checkpoint stores only the top-order counts, the n-grams and how often
each occurred. Everything else (the lower orders, the continuation counts,
the discounts) is recomputed from them when the model is loaded. The data
is the model; the rest is arithmetic.

## Running it

```sh
for N in 2 3 4 5; do
  pllm train data/train.txt --val-file data/val.txt \
       --merges-file data/bpe-de.txt --ngram $N --out out/ngram-$N
done
pllm generate --checkpoint out/ngram-3 --prompt "Der"
```

Counting the 5-grams of the 3.5 million training tokens takes about two
seconds. The losses are measured exactly like the transformer's: the same
function, the same 20 batches of $32 \times 64$ windows. Inside a window
every model sees only the tokens before the position it predicts.

## What to expect

Counting should improve from $n = 2$ to $n = 3$ and then stall or get
worse. The longer the context, the more of the validation text consists of
contexts the training text never contained, and the more of every
prediction comes from the smoothing rather than from the counts. The train
loss, meanwhile, keeps falling: a 5-gram model can nearly recite the books
it counted.

The transformer is not limited to contexts it has seen verbatim. It
compares the current context with everything it learned, by similarity
rather than by identity. [E7](experiments.md#e7-counting-against-attention)
measures how much that is worth.

{{#include links.md}}
