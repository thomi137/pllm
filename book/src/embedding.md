# Embedding: from symbols to vectors

## What the word means

An embedding is a map from a discrete set into a continuous space:

$$\varepsilon: \{0, \dots, V-1\} \longrightarrow \R^C, \qquad n \longmapsto E_{n,:}$$

On the left, $V$ symbols with no structure: no distance, no order, no
addition. Token 383 and token 384 have nothing to do with each other; the
ids are arbitrary labels assigned by the merge order of the tokenizer.

On the right, a vector space with a metric, directions and intermediate
values.

**This is why it exists.** Gradient descent needs differentiable quantities.
The expression $\partial L / \partial(\text{token }383)$ is meaningless;
$\partial L / \partial E_{383,j}$ is not. The embedding converts a
combinatorial problem into an analytic one.

The side effect is what makes it interesting: tokens occurring in similar
contexts receive similar gradients during training and end up pointing in
similar directions. The structure missing on the left emerges on the right,
from the data rather than from a specification.

## It is a layer, not a preprocessing step

The lookup is a matrix multiplication by a one-hot vector:

$$E^\top e_n = E_{n,:}, \qquad (e_n)_i = \delta_{ni}$$

The only thing saved is the multiplication by $V-1$ zeros. Formally the
embedding is therefore **a linear layer without bias, applied to a one-hot
input — the first layer of the network.** It is trained by the same backward
pass as everything else, and the gradient that reaches it is

$$\bar E_{n,:} = \bar z, \qquad \bar E_{m,:} = 0 \text{ for } m \ne n$$

Only the row that was read receives a gradient. The lookup never touched the
others, so they cannot have influenced the loss. This is the same rule as
anywhere else in backpropagation: where no signal flowed, the gradient is
zero.

In code the one-hot vector never appears. It is a device for seeing what the
operation is, not an implementation.

## Width

$C$ is a free hyperparameter, not something derived from the data. It
determines how much information a single token vector can carry — 64 or 128
for a small model, 12288 for GPT-3.

Two things follow:

**All token vectors have the same width.** They pass through the same
matrices $W_Q, W_K, W_V$, so a uniform $C$ is forced by the shapes. More
fundamentally, the embedding maps all tokens into *one* vector space, which
is what makes them comparable, addable and averageable.

**$E$ does not depend on the text.** Its shape is $V \times C$: one row per
*possible* token, not per occurring one. A longer input does not make the
table larger — it makes the sequence of lookups longer, which is $T$, not
$C$. $E$ is the only major object in the model whose shape contains no $T$.

## Static versus contextual

This is where static embeddings such as word2vec
([Mikolov et al. 2013][mikolov2013])
differ.

Word2vec is trained as a **separate task** — skip-gram predicts context
words from a centre word — and the resulting matrix is then frozen and
reused elsewhere. One word, one vector, forever. `Bank` has a single vector
whether it is a financial institution or a place to sit.

In a transformer $E_{n,:}$ is only the *starting value*. After each block the
vector at a given position has been reshaped by its surroundings, so the
representation is contextual. That is precisely what attention provides, and
it is why word2vec appears so rarely in modern accounts: it was not improved
upon, it was made unnecessary.

The intuition it supplied survives. After training, nearby rows of $E$ tend
to be tokens with related roles — a worthwhile thing to check once a model
has trained.

## Position

A second table is indexed by position rather than by token:

$$P \in \R^{T\times C}, \qquad x_t = E_{\,\mathrm{idx}_t,\,:} + P_{t,:}$$

It is required because attention is a weighted sum and sums are
permutation-invariant. Without it, `"Hund beisst Mann"` and `"Mann beisst
Hund"` would be indistinguishable.

Addition rather than concatenation keeps the width at $C$ and lets both
kinds of information share one space; the model separates them again through
learned projections. There is no compelling theoretical argument for
addition, only that it works.

The two variants of $P$ — learned table or fixed sinusoidal basis — are
discussed in [The transformer](transformer.md).

{{#include links.md}}
