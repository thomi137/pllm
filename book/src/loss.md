# Loss, softmax and what the numbers mean

## Softmax

$$\sigma: \R^V \to \Delta^{V-1}, \qquad \sigma(z)_v = \frac{e^{z_v}}{\sum_{v'} e^{z_{v'}}}$$

Positive, summing to one, and **monotone in every logit** — the ranking of
the scores is preserved exactly. Exponentiation supplies positivity,
division supplies normalization.

The choice of $\exp$ is not arbitrary: $p_v \propto z_v$ would also
normalize. Softmax is the Gibbs distribution, the maximum-entropy
distribution at a fixed expected value, and it makes logits additive rather
than multiplicative. Writing $\varepsilon_v = -z_v$ and $\beta = 1/\tau$
recovers the Boltzmann form exactly — which is where the temperature
parameter of [Generation](sampling.md) comes from.

It is invariant under a constant shift, $\sigma(z + c\mathbf{1}) =
\sigma(z)$, which is exploited numerically by subtracting $\max_v z_v$
before exponentiating; otherwise $e^{z}$ overflows.

The inputs $z_v$ are called **logits**: unbounded real scores. The output
layer deliberately has no activation so that they stay unbounded. The name
comes from the inverse of the logistic function, $\log(p/(1-p))$, and is now
used loosely for any pre-softmax value.

Unlike an activation function, softmax is not elementwise: every output
depends on every input, and its Jacobian

$$\frac{\partial \sigma_v}{\partial z_{v'}} = \sigma_v(\delta_{vv'} - \sigma_{v'})$$

is fully populated.

## Cross-entropy

$$L = -\frac{1}{T}\sum_t \log \sigma(z_t)_{\,y_t} \;=\; \frac{1}{T}\sum_t \left[\log\sum_v e^{z_{t,v}} - z_{t,y_t}\right]$$

The right-hand form needs no softmax at all, which is why library functions
take **logits** rather than probabilities: computing the two separately is
more expensive and numerically worse. Applying a softmax before such a
function is a bug that does not crash — it merely trains worse.

Only one entry of $p$ enters the formula, the one at the true next token.
The alternatives are punished through the normalization in the denominator,
not through a separate term.

The mean over positions makes the loss independent of batch size and
therefore comparable across runs. It must be a scalar: there is no
meaningful derivative with respect to a vector-valued objective.

Why $-\log p$ rather than, say, $1 - p$:

| $p_{\text{true}}$ | $-\log p$ |
|---|---|
| 1.0 | 0 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| → 0 | → ∞ |

Confident error is punished without bound, which is what is wanted; under
$1-p$ the worst possible mistake would cost only twice as much as guessing.
The second reason is informational: $-\log p$ is the information content in
nats, so $L$ measures how many nats the model needs to encode the token that
actually occurred.

## The gradient

$$\boxed{\;\bar z_v = p_v - \delta_{v,y}\;}$$

Predicted probability minus desired probability, where the desired
distribution is one-hot. The full softmax Jacobian cancels against the
logarithm — this cancellation is the reason the two are always paired.

Three properties worth noting.

The sum is exactly zero, $\sum_v \bar z_v = 1 - 1 = 0$: softmax can
redistribute probability but never create it.

The sign is right. Since the update is $z \leftarrow z - \eta\bar z$, the
negative $\bar z_y$ raises the true token's score and the positive entries
lower all others.

The magnitude scales with the error automatically. As $p_y \to 1$ the
gradient vanishes — nothing to learn. As $p_y \to 0$ it saturates at $-1$,
the maximum. A squared-error loss would introduce a factor $p_y(1-p_y)$
that vanishes on confident errors, stalling learning exactly when it is most
needed.

## Baselines

Two reference values make the loss interpretable:

$$L_{\text{uniform}} = \log V, \qquad L_{\text{unigram}} = H(p) = -\sum_v p_v \log p_v$$

The first is the value at random initialization, when all logits are
approximately equal. **A starting loss substantially below it means the
model is reading its own targets** — the single most useful check in the
whole pipeline.

The second, the entropy of the token distribution, is the honest bar: it
uses no context at all, and any frequency count beats the uniform baseline.

Measured on 11 MB of German news with $V = 1156$:

```
baseline uniform : 7.0527   (= ln 1156)
baseline unigram : 6.1959

step     0  train 7.5110  val 7.5008
step   500  train 4.3561  val 4.6358
step  1500  train 4.2395  val 4.5596
step  3000  train 4.1988  val 4.5768
```

A validation loss of 4.58 against a unigram entropy of 6.20 is 1.62 nats of
information gained from knowing a single previous token.

Note also that nearly all learning happens in the first 500 steps. There is
nothing else in a bigram to learn: once enough windows have been seen, the
table has encountered every frequent pair it ever will.

## Two readings of the number

$e^L$ is the **perplexity**, the effective number of equally likely
alternatives per token: $e^{4.58} \approx 98$ rather than 1156. More
intuitive than the loss itself.

Equivalently, the model is a **compressor**. The loss in nats is exactly the
code length needed to encode the corpus arithmetically under the model.
4.58 against 7.05 means the corpus could be stored at about 65% of its naive
size.

This second reading explains what a language model is doing in general.
Everything that looks like understanding follows from the compression
objective: modelling syntax, facts and argument structure is cheaper than
memorizing, given bounded capacity. The pressure to generalize comes from
the shortage of parameters.

## Train and validation

The corpus is split, typically 90/10. Gradients are computed on the training
split only; the validation split is never trained on and exists to answer
the question that actually matters — how well does the model predict text it
has never seen.

| Observation | Meaning |
|---|---|
| both falling | healthy |
| train falls, validation flat | capacity reached |
| train falls, validation rises | overfitting; stop |

In the run above, validation reached its minimum near step 1500 and rose
slightly afterwards while training continued to fall. The last 1500 steps
bought nothing; stopping at the validation minimum is *early stopping*.

The gap of 0.38 nats is the generalization error. With 1.3 million
parameters for a table that only needs pair frequencies, on 3.7 million
training tokens, some pairs are memorized from single occurrences.

Comparisons between models must use **validation**. A larger model memorizes
its training split more easily, so comparing training losses across model
sizes is misleading.

### What to hold out

Where the cut goes decides what the validation loss measures.

For the news corpus, the last 10% is a fair sample. Its lines are 100,000
unrelated sentences, so the tail is the same kind of text as the rest, and
no sentence in it continues one from the training split.

A corpus of novels is different. Joined into one file and cut at 90%, the
validation split is the end of whichever books come last. The model has
trained on the beginning of one of them: its characters, its places, its
author's favourite turns. The loss then partly measures how well the model
remembers that book, and it comes out too low.

So with books, whole books are held out. The novel corpus here has 21
works. Two of them, Fontane's *Effi Briest* and Kafka's *Die Verwandlung*,
are validation only:

| | works | bytes |
|---|---|---|
| training | 19 | 9,619,167 |
| validation | 2 | 726,231 (7.0%) |

Two books rather than one, so that a single style does not decide the
number, and two authors for the same reason. What this measures is prose
from *books* the model has never seen, not from *authors* it has never
seen: other works by Fontane and Kafka are in the training split.

The held-out text has to stay out of the tokenizer as well. The merge table
is learned from text too. If it has seen the validation books, their
frequent words have already become single tokens, and the validation loss
profits from text that was supposed to be unseen. This leak is easy to miss
because building the merge table does not look like training.

Two things that matter less than they seem to:

- **Joining files creates false neighbours.** The last token of one book is
  followed by the first of the next. A window of $T$ tokens crosses a given
  seam from at most $T$ starting positions. With 18 seams and $T = 64$, that
  is at most 1152 windows out of about 3.5 million, or 0.03%.
- **The merge table hardly notices the seams either.** 18 byte pairs out of
  9.6 million cannot change which pair is the most frequent.

[Running it](cli.md#validating-on-other-text) shows the commands.

### Comparing losses across corpora

A new corpus brings a new merge table, and the loss in nats per token then
changes its meaning: longer tokens are fewer and harder to predict. Loss
values from two corpora, or two vocabulary sizes, cannot be compared
directly. Divided by the bytes they cover, they can:

$$
\text{bits per byte} = \frac{L \cdot n_{\text{tokens}}}{\ln 2 \cdot n_{\text{bytes}}}
$$

Both counts are taken on the validation text. This is the compression view
from above in its usual unit: how many bits the model needs for each byte of
text. `pllm train` prints it next to every validation loss, and
[E4](experiments.md#e4-german-against-english) uses it to compare German
with English.

**Why fewer is better.** A token to which the model gave probability $p$
costs $-\log_2 p$ bits to write down. A certain prediction costs nothing, a
coin flip one bit, a 1-in-1000 surprise about ten. Bits per byte is the
total bill divided by the length of the text, so it falls only if the model
puts more probability on what actually came next. Some reference points:

| | bits/byte |
|---|---|
| plain file, no model | 8 |
| untrained model, all 1156 tokens equally likely (novels) | 3.65 |
| token frequencies only, no context (German news) | 3.39 |
| the best model of [E6](experiments.md#e6-news-against-novels) (novels) | 1.79 |

The untrained model already beats the plain file, and that gain belongs to
the tokenizer: one token covers 2.79 bytes on average, and choosing among
1156 tokens costs $\log_2 1156 \approx 10.2$ bits where 2.79 plain bytes cost
22.3.

At 1.79 bits per byte, the two validation books would shrink from 724 kB to
about 162 kB, not counting the model itself. The floor is not 0: text is
never fully predictable, and on average no model can beat the true
uncertainty of the language. The number also only counts on text the model
has not seen. A model that had memorised its training text would need almost
no bits for it, and would have learned nothing about German.

The unit is comparable, but the texts may still differ in difficulty. A
lower value on novels than on news can mean a better model or easier text.

## A lesson from a real bug

The first run of this model scored validation 4.35 — *better* than the final
one — and its samples were full of digits and tab characters:

```
Derzeitignellezer, die Mutter-Plagewandstützt. 73	Diese, die Geflipe
```

The Leipzig corpus stores one sentence per line as `id<TAB>sentence`. The
tokenizer had been trained on cleaned text, the model on raw text. Sentence
numbers became frequent tokens, and predicting a number after a tab is easy
— which is exactly why the loss looked better.

> A loss that improves for an unknown reason is a bug report, not a result.

The only reason it was caught is that the samples were readable. Always look
at the output, not only at the number.
