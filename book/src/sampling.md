# Generation: sampling

## Temperature

Given logits $z \in \R^V$ at the final position:

$$p = \softmax(z/\tau)$$

$\tau$ is the Boltzmann temperature of [Loss and softmax](loss.md). Small
$\tau$ spreads the logits apart, sharpening the distribution towards
deterministic; large $\tau$ compresses them, adding randomness. As $\tau \to
0$ the system freezes into its ground state, which is `argmax`.

The effect is visible even in a bigram model. The same weights at $\tau =
0.5$ stay close to frequent newspaper tokens and repeat sentence shapes; at
$\tau = 1.4$ they reach into the tail and produce fragments like `Schl$` and
`Medbild`.

## Inverse transform sampling

1. accumulate $F_k = \sum_{v=0}^{k} p_v$
2. draw $u \sim \mathcal{U}[0,1)$
3. take the smallest $k$ with $F_k > u$

Formally $k = F^{-1}(u)$, the generalized inverse of the cumulative
distribution function.

The interval $[0,1)$ is partitioned into segments whose lengths are exactly
the $p_v$, so the probability of landing in segment $k$ is $p_k$. With

$$p = [\,0.173,\; 0.128,\; 0.211,\; 0.141,\; 0.156,\; 0.191\,]$$

$$F = [\,0.173,\; 0.301,\; 0.512,\; 0.653,\; 0.809,\; 1.000\,]$$

a draw of $u = 0.44$ gives token 2, a draw of $u = 0.95$ gives token 5.

```rust
let u: f32 = rng.next_f32();
let mut cum = 0.0;
let mut choice = probs.len() - 1;   // fallback against rounding error
for (v, &p) in probs.iter().enumerate() {
    cum += p;
    if u < cum { choice = v; break; }
}
```

This differs from Metropolis-style sampling, which exists because the
partition function is intractable. Here the softmax denominator is an
explicit sum over $V$ terms, so the normalized distribution is available and
no Markov chain is needed. Successive draws are independent, with no burn-in
and no autocorrelation.

## Do not use argmax

A deterministic model repeats itself: the same token always follows the
same context, and the text falls into a loop within a few steps. Sampling is
what makes generation variable, and it is why the model is trained to
reproduce the full distribution rather than to name a single most likely
successor.

## Truncation

Two standard refinements, applied before the draw:

**Top-$k$** — keep the $k$ largest probabilities, zero the rest,
renormalize. Typically $k = 40$.

**Top-$p$ (nucleus)** — sort descending, keep the smallest set with $\sum
p_v \ge 0.9$, renormalize. Adaptive: a confident prediction keeps few
candidates, an uncertain one many.

Both address the tail. With $V = 1156$, a thousand tokens at 0.01% each
contribute 10% of the probability mass, and essentially every one of them is
nonsense in context. Drawing one breaks the sentence.

## Two implementation traps

**Slice off the last position.** The model returns $T$ distributions; only
the last predicts an unknown token. Forgetting the slice means sampling from
a prediction about the past.

**Buffer incomplete UTF-8.** A token can end mid-character — the first byte
of `ü` is a legal token. A streaming decoder must hold bytes back and emit
only complete sequences; otherwise the output shows replacement characters
that resolve a step later.
