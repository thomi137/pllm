# The bigram model

The simplest possible language model: predict the next token from the
current one, and nothing else.

$$P(x_{t+1} \mid x_t)$$

## The model

One parameter block, $E \in \R^{V \times V}$:

$$z_t = E_{\,\mathrm{idx}_t,\;:}$$

Row $n$ holds the logits for what follows token $n$. **Rows are the input,
columns are the candidate.** $E_{n,v}$ scores the transition from token $n$
to token $v$ — an unbounded real number, not a probability. Only after
softmax over a whole row does a distribution appear:

$$\softmax(E_{n,:})_v \;\approx\; P(\text{next} = v \mid \text{current} = n)$$

The forward pass is a row lookup. No matrix product, no activation, no
hidden layer. The embedding table *is* the output layer, which is why the
matrix is square — and why this model is computationally *simpler* than a
two-layer XOR network, not more complex.

Backward is equally short. Since $z = E_{n,:}$ directly,

$$\bar E_{n,:} = \bar z, \qquad \bar E_{m,:} = 0 \text{ for } m \ne n$$

A note on terminology: *bigram* here means a language model with a context
of one token. The same word also describes a pair of adjacent characters,
which is what byte-pair encoding counts. The two uses are unrelated beyond
both involving pairs.

## What it converges to

The training objective drives each row towards the empirical conditional
distribution:

$$\softmax(E_{n,:})_v \;\longrightarrow\; \frac{\#(n \to v)}{\#(n)}$$

The same table could be obtained by counting, in thirty lines of code,
without gradients at all. That is deliberate: the model is too simple to
hide a bug in the apparatus around it.

Note that the target is the **full distribution**, not the single most
likely successor. If `der` is followed by `Hund` 60% of the time and `Katze`
30%, the minimum of the cross-entropy sits at 60/30 — assigning probability
1 to `Hund` would incur unbounded loss on every `Katze` occurrence. This is
a provable property of cross-entropy, not an accident.

## Training and generation are different modes

The same table is used in both, but what happens after the softmax differs
completely.

| | Training | Generation |
|---|---|---|
| Where does the next token come from? | the corpus | it is sampled |
| Known in advance? | yes | no |
| What is $p$ used for? | measuring how good $p_y$ was | drawing from it |
| Is anything selected? | never | always |
| Does $E$ change? | every step | never |

In training the target is simply the next entry in the array. From
$\mathrm{idx} = [0, 2, 4, 5]$ come three examples at once:

$$x = [0, 2, 4], \qquad y = [2, 4, 5]$$

| $t$ | input | row read | target |
|---|---|---|---|
| 0 | 0 | $E_{0,:}$ | 2 |
| 1 | 2 | $E_{2,:}$ | 4 |
| 2 | 4 | $E_{4,:}$ | 5 |

The target column is the input column shifted up by one — a slice offset in
code. Each position contributes a gradient, and because different rows are
read, different rows are updated.

During a forward pass $E$ is constant: all $B \cdot T$ positions read the
same matrix, their gradients accumulate, and the matrix is written once at
the end of the step. Not thousands of small updates but one update from
thousands of contributions — which is what *batch* means.

## A single step, with numbers

Take a toy vocabulary of six tokens and an input of token 0 whose true
successor is token 2.

$$z = E_{0,:} = [\,0.10,\; -0.20,\; 0.30,\; -0.10,\; 0.00,\; 0.20\,]$$

$$p = \softmax(z) = [\,0.173,\; 0.128,\; 0.211,\; 0.141,\; 0.156,\; 0.191\,]$$

$$L = -\log p_2 = 1.556$$

$$\bar z = p - e_2 = [\,0.173,\; 0.128,\; -0.789,\; 0.141,\; 0.156,\; 0.191\,]$$

With learning rate $0.1$:

$$E_{0,:} \leftarrow [\,0.083,\; -0.213,\; \mathbf{0.379},\; -0.114,\; -0.016,\; 0.181\,]$$

Column 2 rose, the others fell slightly, and the remaining five rows are
untouched. Next time the model sees token 0 it will assign token 2 a little
more probability.

## What it cannot do

Context is exactly one token. The model cannot know what stood three tokens
back, whether the sentence is a question, what the text is about, or what it
generated two steps ago.

Sample output on German news text, same weights, three temperatures:

```
0.5  Der jünfangs solduerinter. Das hößbahndrechtigt, das Weiden tragen,
     die Belwichtsichtszielte. Dabei soll der Sosteme. Die Polizeibewert.

1.0  Der Zolletsbombe liegent. Euro am Erfolgaben biums fest in Met werden
     wir eine Feuer dich, das Umwär feigebergt und Vierungspa – erstaturantoden

1.4  Der May 46- das Grüf tum, 4 arhaus das "Nach mehr zum Schl$ oder Unfall
     kam Was glöen Spreame Medbild markgebnis steht Deutschland re.
```

Recognisably German — capitalised nouns, plausible syllables, occasional
real words — and meaningless. Any two adjacent tokens fit; three never do.
That is exactly the model's reach, visible in the output.

## Why a bigger table is not the answer

The obvious extension is more context:

$$P(x_{t+1} \mid x_{t-1}, x_t) \quad \text{needs } V^3 \text{ entries}$$

At $V = 1156$ that is 1.5 billion, almost all of them never observed.
Context length 10 would need $V^{11}$.

This is the dead end that n-gram models reached, and the reason neural
language models exist. The resolution is to stop **enumerating** contexts
and start **representing** them — see [The transformer](transformer.md).

## What this milestone actually delivers

Not the model. The apparatus around it:

- reading and tokenizing a corpus
- cutting windows of shape $B \times T$ and forming targets by shifting
- a train/validation split and the baselines
- cross-entropy on logits
- the backward pass and the optimizer step
- sampling with temperature

Six pieces that carry over unchanged to the transformer, built against a
model that cannot disguise a mistake in any of them.
