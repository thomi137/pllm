# The transformer on real data

The previous chapter says what a transformer is. This one says what it does
on eleven megabytes of German news, and how to tell whether that number can
be trusted.

## The question, stated as a measurement

"The transformer beats the bigram" is too weak a claim. The bigram and the
transformer differ in almost everything: parameter count, initialisation,
learning rate, how the output layer is built. A win could come from any of
them.

The sharper comparison holds everything fixed except the blocks. Set $N = 0$
and the model is embedding, position, final LayerNorm and $W_{\text{out}}$:

$$z_t = W_{\text{out}}^\top\,\LN\big(E_{\,\mathrm{idx}_t,:} + P_{t,:}\big)$$

That is a bigram factorised through $C$ dimensions. It sees one token, like
the bigram, but has the transformer's shapes, initialisation and optimiser.
Whatever $N = 4$ learns that $N = 0$ cannot is what the blocks contribute:

$$\Delta_{\text{blocks}} = L_{\text{val}}(N{=}0) - L_{\text{val}}(N{=}4)$$

The rule was fixed before the runs: clearly above 0.1 nats, and attention
has done its job at this scale.

| | value |
|---|---|
| corpus | 11 MB German news, 4,164,717 tokens, last 10% held out |
| $V$ | 1156 (256 bytes + 900 merges) |
| $C$, $n$, $T$, $B$ | 256, 4, 64, 32 |
| optimiser | AdamW, learning rate $10^{-3}$, no warmup |
| steps | 1500, validation every 250 |
| parameters | 3,764,744 at $N = 4$; 608,768 at $N = 0$ |

## First, a model that did not train

For two weeks every measurement in this chapter came out wrong, and nothing
reported an error.

The library's fused LayerNorm computes the right forward value and records
no backward pass. In the graph its output is a leaf: the gradient arrives,
finds nothing to pass on to, and stops. With it as the final
normalisation, everything below $\LN_f$ was frozen at its random
initialisation:

![The gradient stops at a fused operation](img/gradient-stop.svg)

The loss still fell, from 7.05 to about 5.4. That is the treacherous part.
$W_{\text{out}}$ alone, sitting above the wall, is a linear model over a
fixed random projection of the input, and a linear model learns something.
The curve looked like a weak model training. It was a strong model not
training at all.

It was found by comparing every weight before and after 50 steps. Only
$W_{\text{out}}$ had moved. The fix is to write LayerNorm and the softmax out
of ordinary tensor operations (mean, subtract, divide; max, exponentiate,
sum, divide), each of which has a backward pass. A test now trains two steps
and fails if any parameter is unchanged.

Two lessons generalise beyond this library:

- **A falling loss does not show that a model trains.** It shows that
  *something* trains. Only a check on the parameters themselves tells which.
- **A backward pass can be missing without any sign.** No error, no warning,
  no difference in type. Any fused operation from a library has to be
  checked for this before it goes into a model that learns.

## The starting point

Before any step, the loss should sit at the uniform baseline $\log V =
7.053$: random weights, no information. Both models start at

$$L_0(N{=}4) = 7.096, \qquad L_0(N{=}0) = 7.078$$

slightly above. The excess has a size that can be computed. $W_{\text{out}}$
is initialised with standard deviation $\sigma_W = 0.02$, and the vector it
reads has unit variance per component after LayerNorm, so each logit has
variance

$$\mathrm{Var}(z_v) = C\,\sigma_W^2 = 256 \cdot 0.0004 = 0.102$$

For logits of variance $\sigma^2$, the expected cross-entropy is about
$\log V + \sigma^2/2 = 7.104$. That estimate takes $\log \mathbb{E}[S]$ for
$\mathbb{E}[\log S]$, with $S = \sum_v e^{z_v}$. By Jensen's inequality the
true value lies slightly below it, and the measured 7.096 does.

The two starting values agree because of how the blocks are initialised.
Each residual branch is scaled by a learned scalar that starts at zero
([Bachlechner et al. 2020][bachlechner2020]):

$$x \leftarrow x + \alpha_{\text{attn}}\,\MHA(\LN(x)), \qquad x \leftarrow x + \alpha_{\text{mlp}}\,\MLP(\LN(x))$$

At $\alpha = 0$ every block is the identity, so at step 0 the four-block
model *is* the zero-block model. The blocks switch on only as far as the
gradient on $\alpha$ asks them to.

## The curves

![Validation loss with 4 blocks and with 0 blocks](img/loss-curves.svg)

| step | $N{=}4$ train | $N{=}4$ val | $N{=}0$ train | $N{=}0$ val | $\Delta_{\text{blocks}}$ |
|---|---|---|---|---|---|
| 0 | 7.091 | 7.096 | 7.084 | 7.078 | — |
| 250 | 4.623 | 4.782 | 4.982 | 5.195 | 0.41 |
| 500 | 4.423 | 4.559 | 4.616 | 4.818 | 0.26 |
| 750 | 4.281 | 4.508 | 4.479 | 4.737 | 0.23 |
| 1000 | 4.056 | 4.264 | 4.406 | 4.643 | 0.38 |
| 1250 | 3.866 | 4.091 | 4.367 | 4.596 | 0.50 |
| 1500 | 3.722 | **3.953** | 4.359 | **4.552** | **0.60** |

$\Delta_{\text{blocks}} = 0.60$, six times the threshold. The run-to-run
noise measured earlier was about 0.013 nats. That figure came from the
frozen model, so it is only a guide, but the gap would survive noise ten
times larger. One run each is enough.

Against the bigram of [the bigram chapter](bigram.md): 3.953 against 4.58,
0.63 nats better. In perplexity, $e^{3.953} \approx 52$ candidates per token
instead of $e^{4.58} \approx 98$. The bigram settles at 4.58 and stays
there. The transformer passed it at step 500.

The zero-block model lands at 4.552, level with the bigram. That is the
first stage of the build order in [the transformer chapter](transformer.md)
confirmed: without blocks, the wiring reproduces the bigram.

## The shape of the gap

![What the blocks are worth over training](img/delta-blocks.svg)

$\Delta_{\text{blocks}}$ does not grow steadily. It falls, then climbs. The
drop in validation loss per 250 steps shows why:

| interval | $N{=}4$ | $N{=}0$ |
|---|---|---|
| 250 → 500 | −0.22 | −0.38 |
| 500 → 750 | −0.05 | −0.08 |
| 750 → 1000 | −0.24 | −0.09 |
| 1000 → 1250 | −0.17 | −0.05 |
| 1250 → 1500 | −0.14 | −0.04 |

Up to step 500 the zero-block model gains *more*. Pair statistics are
learned fast, and it is catching up. From step 750 it is at its limit,
gaining a few hundredths per interval, while the four-block model drops
again.

This is the difference between a model that counts and a model that
represents. A table of transitions saturates once it has seen every
frequent pair. A model that builds a context vector keeps finding structure
that a single preceding token cannot carry. That the restart at step 750 is
attention beginning to use context is a reading of the curve; it has not
been confirmed by looking at the attention weights.

Neither run has converged. At the end the four-block model still falls by
0.14 per 250 steps. 3.953 is a bound on this configuration, not its final
value.

## What it writes

Both models sampled at temperature 0.5, from the prompt `Der`:

```text
N = 0   Der Basser-Verikationen im Jahreshalb, ohne zu können. Die Erstin.
        AFBes bei der Ziele, während der Mittws. Die Polizei im Daten, die
        Feuerwornung. Dieser. Die Rohlexismundert. Die Polizei soldel und
        fündigt. Die Polizei.

N = 4   Der Charteiverbrauch ist auch ermittelt, dass die Beispiele, die
        Frage. Der Beispieler hatten sich in der heißt es als
        Bahndie-Trotzdemokratie. ... Der 96-Jährige Kriegg hatte der Preis
```

The zero-block text is bigram text: correct syllables, fragments that end
after two or three tokens, and a retreat to the most frequent opening, *Die
Polizei.*, four times.

The four-block text holds a clause together. *ist auch ermittelt, dass*
is a construction that spans several tokens. *Der 96-Jährige … hatte der
Preis* keeps a subject in view across several words and gives it a verb
that agrees. None of it means anything, but it has grammar that reaches
further than one token. A number that falls by 0.63 nats can be read in
several ways. These two paragraphs cannot.

## What was not shown

Three things this measurement does not establish, stated so they are not
read into it:

**That the initialisation is the best one.** Zero-gated residuals with
Kaiming-initialised weights train cleanly. No other scheme was compared on
working code: the comparison that was run happened while the gradient was
still stopped, so it measured a frozen model.

**That width limits the output.** A model whose last layer reads a
$C$-dimensional vector can only produce log-probability matrices of rank
about $C + 1$ ([Yang et al. 2018][yang2018]). At $C = 256$ against $V = 1156$ that is a
real restriction in principle. Here it is not visible: the zero-block model
at $C = 256$ matches a full $V \times V$ bigram. The width sweep in
[Experiments, E3](experiments.md#e3-does-width-limit-the-output) later
measured the zero-block case: the limit binds below $C = 256$ and not above
it. Whether it binds in the four-block model has still not been measured.

**How fast it could run.** One step takes 2.2 s on an eight-core laptop
CPU. During training the process keeps on average 1.8 of 16 logical cores
busy. The matrix products are parallel and fast; most of the time goes to
element-wise passes (normalisation, softmax, copies) that run on a single
thread. That is a diagnosis, not a fix, and it says nothing about a GPU,
where those passes would run in parallel too.

{{#include links.md}}
