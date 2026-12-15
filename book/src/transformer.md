# The transformer

## The problem restated

The bigram model conditions on one token. The goal is

$$P(x_{t+1} \mid x_0, x_1, \dots, x_t)$$

without a table of size $V^{k}$.

The resolution is to stop **enumerating** contexts and start
**representing** them. A vector of $C$ real numbers is continuous and can
encode unboundedly many distinct contexts without the parameter count
growing with context length.

Everything below answers one question: how is that vector built?

## The residual stream

After embedding there are $T$ vectors in $\R^C$, one per position. Call the
collection the **residual stream**. It is the state the model carries
through:

$$x^{(0)} \to x^{(1)} \to \cdots \to x^{(N)}, \qquad \text{each in } \R^{T\times C}$$

The shape never changes. Each block **adds** to it:

$$x^{(\ell+1)} = x^{(\ell)} + \Delta_{\text{attn}} + \Delta_{\text{mlp}}$$

This is accumulation, not a cascade of replacements — a linear channel that
layers read from and write into ([Elhage et al. 2021](references.md#elhage2021)).

![The transformer as a residual stream](img/architecture.svg)

The diagram is the whole model. The steps below go through it top to
bottom.

Written as $\Phi_\ell(x) = x + F_\ell(x)$, the stack is a discrete flow:

$$x^{(\ell+1)} - x^{(\ell)} = F_\ell\big(x^{(\ell)}\big)$$

formally an explicit Euler step of unit size, with depth playing the role of
time. The gradient consequence is immediate:

$$\frac{\partial x^{(\ell+1)}}{\partial x^{(\ell)}} = I + \frac{\partial F_\ell}{\partial x^{(\ell)}}$$

The identity term keeps the product over all layers from vanishing
exponentially. Without residual connections ([He et al. 2015](references.md#he2015)) deep networks
do not train.

## Step 1 — embedding

$$E \in \R^{V\times C}, \qquad C \ll V$$

A row is no longer a prediction but a description of the token in $C$
numbers. What those numbers mean is not specified; training decides which
properties are useful.

This is the key difference from the bigram model. There the lookup was
already the answer; here it is only the starting point.

## Step 2 — position

Attention is a weighted sum, and sums are permutation-invariant: without
position information `"Hund beisst Mann"` and `"Mann beisst Hund"` would be
indistinguishable.

$$x_t = E_{\,\mathrm{idx}_t,\,:} + P_{t,:}$$

$P$ has two common forms.

**Learned.** An ordinary parameter of shape $T \times C$, initialized
randomly. Since addition passes gradients through unchanged,

$$\bar P_{t,:} = \bar x_{t,:}$$

Row $t$ accumulates a gradient from position $t$ of every window in the
batch. Simple, and what GPT-2 and GPT-3 use. Costs $T \cdot C$ parameters
and cannot extend beyond the trained length.

**Sinusoidal.** No parameters, a fixed formula ([Vaswani et al. 2017](references.md#vaswani2017)):

$$P_{t,2j} = \sin\!\left(\frac{t}{10000^{2j/C}}\right), \qquad P_{t,2j+1} = \cos\!\left(\frac{t}{10000^{2j/C}}\right)$$

a Fourier basis over position, with $C/2$ geometrically spaced frequencies
from $\omega = 1$ down to $10^{-4}$. Low frequencies encode coarse location
in the window, high frequencies fine neighbourhood.

Its appeal is that for a fixed offset $\Delta$, $P_{t+\Delta,:}$ is a
*linear* function of $P_{t,:}$ — a rotation per frequency pair:

$$\begin{pmatrix}\sin\omega(t+\Delta)\\ \cos\omega(t+\Delta)\end{pmatrix} = \begin{pmatrix}\cos\omega\Delta & \sin\omega\Delta\\ -\sin\omega\Delta & \cos\omega\Delta\end{pmatrix}\begin{pmatrix}\sin\omega t\\ \cos\omega t\end{pmatrix}$$

so a linear projection can extract relative distance without learning it,
and the formula is defined for any $t$. Mathematically the nicer option;
empirically rarely better.

Either way $T$ is bounded, which is what gives a model its context limit.

**RoPE.** Modern models often drop $P$ entirely and rotate position directly
into $q$ and $k$, in every layer ([Su et al. 2021](references.md#su2021)), using the same rotation
matrices. Then

$$q_t\cdot k_s = q^\top R(\omega(s-t))\,k$$

depends only on $t - s$ — relative position, no extra parameters, no fixed
table.

## Step 3 — layer normalization

Per position, across the $C$ components ([Ba et al. 2016](references.md#ba2016)):

$$\LN(x_t) = \gamma \odot \frac{x_t - \mu_t}{\sigma_t} + \beta$$

$$\mu_t = \frac{1}{C}\sum_j x_{t,j}, \qquad \sigma_t^2 = \frac{1}{C}\sum_j (x_{t,j}-\mu_t)^2$$

with learned $\gamma, \beta \in \R^C$. The purpose is numerical: residual
additions make the vectors grow with depth, and without normalization scales
and gradients run away.

No mixing between positions, none between batch elements — only within one
vector.

## Step 4 — attention

Position $t$ must read, with learned weights, from positions $s \le t$.

### Three projections

$$q_t = W_Q^\top x_t, \qquad k_s = W_K^\top x_s, \qquad v_s = W_V^\top x_s$$

| | Role |
|---|---|
| $q_t$ | what position $t$ is asking the past for |
| $k_s$ | how position $s$ advertises itself |
| $v_s$ | what position $s$ contributes when matched |

Note what "asking" means here. The query is not about the unknown next
token — that is settled at the very end, by the projection to logits. It
asks *where in the text so far is information that is useful to me now*. The
thing sought is already present; it only has to be found.

Why three matrices rather than one. Using $x_t \cdot x_s$ directly would be
symmetric, so a verb could not seek a subject without the subject seeking a
verb to the same degree; distinct $W_Q \ne W_K$ break that symmetry. Key and
value are separated because what makes a token findable is not the same as
what it contributes once found.

### Score every pair

$$a_{ts} = \frac{q_t \cdot k_s}{\sqrt{d_k}}$$

A single number per pair — the sum runs over the $d_k$ components and
collapses them. The scaling is variance control: for unit-variance
independent components, $q\cdot k$ has variance $d_k$. Without division by
$\sqrt{d_k}$ the softmax argument grows with dimension, saturates, and
gradients vanish.

Cosine similarity would be the obvious alternative and is not used. Its
range $[-1,1]$ caps the post-softmax contrast at $e^1/e^{-1} \approx 7.4$,
which cannot focus on one position out of 128; the norms $\|q_t\|$ and
$\|k_s\|$ carry information about how strongly a position is seeking or
offering; and $QK^\top$ is a single BLAS call. The $1/\sqrt{d_k}$ factor is
a *constant*, correcting dimensional growth while leaving differences
between vectors intact.

### Mask

Position $t$ must not see the future, or during training it would copy the
answer directly from the input:

$$a_{ts} \leftarrow -\infty \quad \text{for } s > t$$

### Normalize per row

$$\alpha_{ts} = \frac{e^{a_{ts}}}{\sum_{s'} e^{a_{ts'}}}$$

Since $e^{-\infty} = 0$, masked entries drop out exactly and the
normalization runs over permitted positions only — which is why the mask is
applied *before* the softmax and as $-\infty$ rather than as a zero weight
afterwards. Each row sums to one, and $\alpha$ is lower triangular.

![The causal mask before and after the softmax](img/causal-mask.svg)

The right panel is the reference case: if all permitted scores are equal,
row $t$ spreads its weight evenly over its $t + 1$ permitted positions.
Position 0 can only read itself, whatever the scores. Training moves the
weight away from this even spread, towards the positions that help.

### Average the values

$$\mathrm{out}_t = \sum_{s\le t}\alpha_{ts}\,v_s$$

This is where information crosses between positions, and it is the whole
mechanism.

Note the index convention: in $\alpha_{ts}$ the first index is the
destination and the second the source. Position $t$ *looks* backwards;
information *flows* forwards. Both descriptions are correct and describe the
same arrow from opposite ends.

Attention is **linear in the channel dimension**. Its job is routing, not
computation.

And $\alpha$ is **not a parameter**. It is recomputed from the content on
every forward pass. What is learned is $W_Q, W_K, W_V$ — the rule by which
questions are asked, not the answers. The model does not learn "position 5
attends to position 2" but "a token with property A seeks a token with
property B", which is why the same model works on text it has never seen.

### Multiple instances

One $\alpha$ per layer allows one kind of relationship per layer. Run $n$
independent instances in parallel, each with its own triple of matrices and
$d_k = d_v = C/n$, concatenate the outputs, and mix:

$$\MHA(x)_t = W_O^\top\big[\mathrm{out}^{(1)}_t \,\|\, \cdots \,\|\, \mathrm{out}^{(n)}_t\big]$$

Parameter count and compute are unchanged: $n \cdot 3 \cdot C \cdot (C/n) =
3C^2$ either way. The trade is resolution for variety — each instance has
fewer dimensions in which to compare.

Concatenation rather than summation keeps the instances independent; $W_O$
then decides, by learning, how to combine them. Without it the subspaces
would stay isolated.

These instances are conventionally called **heads**, a name that explains
nothing. "Instance" or "subspace" would be clearer, but the term is
unavoidable when reading the literature.

Empirically, after training, some instances attend almost exclusively to the
immediately preceding token, some to sentence boundaries, some track
syntactic dependencies, and many are redundant and can be pruned
([Clark et al. 2019](references.md#clark2019)). None of this is specified in advance.

## Step 5 — the MLP

Attention mixes but barely computes. The nonlinearity lives here:

$$\MLP(u) = W_2^\top\,\varphi\big(W_1^\top u + \beta_1\big) + \beta_2$$

with $W_1 \in \R^{C\times 4C}$, $W_2 \in \R^{4C\times C}$ and $\varphi$ a
nonlinearity. Each position passes through independently, blind to the
others. The width expands to $4C$ in the middle and contracts again, which
is where most of a transformer's parameters sit.

### The activation

ReLU works, but transformers conventionally use **GELU**
([Hendrycks & Gimpel 2016](references.md#hendrycks2016)):

$$\mathrm{GELU}(z) = z\,\Phi(z), \qquad \Phi(z) = \tfrac{1}{2}\left[1 + \mathrm{erf}\!\left(\tfrac{z}{\sqrt{2}}\right)\right]$$

ReLU gates hard on the sign. GELU weights the input by the probability that
a standard normal variable falls below it — a soft gate rather than a
switch.

Two practical differences. The derivative is continuous everywhere, whereas
ReLU's jumps at zero. And for $z$ slightly negative GELU is slightly
negative rather than exactly zero, so a weak signal still passes; this
avoids ReLU units that are driven negative, receive zero gradient forever
and never recover.

In practice the tanh approximation is computed, since `erf` is expensive:

$$\mathrm{GELU}(z) \approx 0.5\,z\left[1 + \tanh\!\left(\sqrt{\tfrac{2}{\pi}}\left(z + 0.044715\,z^3\right)\right)\right]$$

The two agree to about $10^{-3}$. Libraries usually expose both — in candle
they are `gelu` and `gelu_erf` — which matters only when comparing numbers
against a reference implementation that chose the other branch.

The division of labour is clean:

$$\underbrace{\text{attention}}_{\text{across positions, linear}} \qquad \underbrace{\text{MLP}}_{\text{per position, nonlinear}}$$

Attention alone cannot compute — the XOR argument of
[Learning](autograd.md) applies directly. MLP alone means no position knows
about any other.

### A note on biases

Whether a linear layer carries a bias depends on where it sits, and the
answer differs in three places.

**At the embedding and at $W_{\text{out}}$ a bias is meaningless.** The
lookup is a matrix product with a one-hot vector, so a bias would add the
same vector $\beta$ to every row — fully absorbable into $E$ itself, with
$C$ parameters saved.

**At $W_Q, W_K, W_V$ it is redundant.** Expanding the score with biases on
both sides:

$$q_t \cdot k_s = \underbrace{(W_Q^\top x_t)\cdot(W_K^\top x_s)}_{\text{content-dependent}} + \underbrace{(W_Q^\top x_t)\cdot\beta_K + \beta_Q\cdot(W_K^\top x_s)}_{\text{one side only}} + \underbrace{\beta_Q\cdot\beta_K}_{\text{constant}}$$

The constant term drops out of the softmax, which is shift-invariant. The
middle terms add an offset that depends on only one position, acting as a
position-independent preference for certain keys — reachable through the
residual stream without a dedicated parameter. And LayerNorm sits
immediately before these projections with its own learned $\beta$, which
supplies any such shift once for all four projections instead of four times.

**In current models they are dropped everywhere**, including the MLP and the
normalization layer, which then becomes RMSNorm. GPT-2 still had them; PaLM
and Llama do not. The reasons are no measurable loss of quality, better
training stability at scale, and one fewer memory access in a
bandwidth-bound operation.

| Layer | Bias |
|---|---|
| $E$, $W_{\text{out}}$ | no — absorbable |
| $W_Q, W_K, W_V, W_O$ | no — LayerNorm $\beta$ supplies the shift |
| MLP $W_1, W_2$ | optional; in the original paper, usually dropped now |
| LayerNorm $\gamma, \beta$ | yes — these are the architecture's real biases |

The formula above keeps $\beta_1, \beta_2$ because the original paper has
them. Dropping them changes nothing measurable.

## Step 6 — residual connections

Both parts are added rather than substituted, each preceded by its own
normalization:

$$\tilde x = x + \MHA(\LN(x))$$

$$x' = \tilde x + \MLP(\LN(\tilde x))$$

The addition is onto the **un-normalized** $x$: normalization acts on the
branch, not on the through-line.

Conceptually a block need not regenerate everything, only contribute a
correction. That is the sense in which the stream is "residual".

### Starting every block at zero

One refinement takes the idea to its limit. Scale each branch by a learned
scalar that starts at exactly zero (Bachlechner et al. 2020, "ReZero"):

$$\tilde x = x + \alpha_{\text{attn}}\,\MHA(\LN(x)), \qquad x' = \tilde x + \alpha_{\text{mlp}}\,\MLP(\LN(\tilde x))$$

At $\alpha = 0$ every block is the identity, so the untrained model is the
model with no blocks at all: embedding, position, $\LN_f$, $W_{\text{out}}$.
The gradient on each $\alpha$ then decides how far that branch is switched
on.

The reason to do this is the scale of the branch outputs. LayerNorm fixes
the scale of what a branch *reads*, but not the scale of what it *writes*.
That is set by the initialisation of the branch's own weights. If a branch
adds vectors much larger than the stream, block 1 overwrites the embedding
before training has started. A zero gate removes the question: nothing is
added until the gradient asks for it. This is what the model in
[the next chapter](measuring.md) uses.

## Step 7 — stacking

Steps 3 to 6 constitute a **block**. Each

$$\Phi_\ell: \R^{T\times C} \to \R^{T\times C}$$

maps the state space to itself, which is precisely what makes stacking well
defined for any $N$:

$$x^{(N)} = (\Phi_N \circ \cdots \circ \Phi_1)\big(x^{(0)}\big)$$

Depth matters here for a transformer-specific reason beyond general
expressiveness. In the first layer,

$$\alpha^{(1)}_{ts} = f\big(x^{(0)}_t,\, x^{(0)}_s\big)$$

depends only on the raw tokens at those two positions, so only relationships
readable from a token pair can be resolved. In the second layer,

$$\alpha^{(2)}_{ts} = f\big(x^{(1)}_t,\, x^{(1)}_s\big)$$

and $x^{(1)}_s$ already carries information from all $s' \le s$. The second
layer can therefore query properties that the first layer *created*.

The canonical example is the **induction head** ([Elhage et al. 2021](references.md#elhage2021)): two
layers together recognise the pattern `A B ... A → B`. Layer 1 lets each
position record its predecessor; layer 2 searches for an earlier position
with the same token and reads off its successor. One layer provably cannot
do this, because the predecessor relation does not yet exist when it would
be needed.

Depth buys qualitatively different relationships, not merely more capacity.

## Step 8 — logits

A final normalization, then projection back to the vocabulary:

$$z_t = W_{\text{out}}^\top\,\LN\big(x^{(N)}_t\big) \;\in\; \R^V$$

**From here everything is identical to the bigram model:** softmax,
cross-entropy against $y_t = \mathrm{idx}_{t+1}$, backward pass, AdamW,
sampling.

Often $W_{\text{out}} = E^\top$ — *weight tying* ([Press & Wolf 2016](references.md#press2016)). It
saves $V\cdot C$ parameters and generally performs better, since both map
between the same two spaces.

## Why all $T$ predictions are usable

The model emits a distribution at **every** position, not only the last.
Position $t$ predicts $t+1$, and the mask guarantees each of those
predictions is honest — no position has seen its own target.

One forward pass therefore yields $T$ training examples rather than one. At
$T = 128$ that is a factor of 128 in learning signal for the same compute,
and it is why transformer training parallelizes while recurrent training
does not.

During generation $T-1$ of those outputs are discarded and only the last is
used, since the earlier ones predict tokens that are already known.

## Parameter inventory

| Parameter | Shape | Per |
|---|---|---|
| $E$ | $V\times C$ | model |
| $P$ | $T\times C$ | model |
| $W_Q, W_K, W_V$ | $C\times d_k$ | instance |
| $W_O$ | $C\times C$ | block |
| $W_1, W_2$ | $C\times 4C$, $4C\times C$ | block |
| $\gamma, \beta$ | $C$ each, twice | block |
| $W_{\text{out}}$ | $C\times V$ | model |

At $C = 128$, $N = 4$, $n = 4$, $T = 128$, $V = 1156$ this comes to roughly
one million parameters. The model measured in
[the next chapter](measuring.md) has $C = 256$ and $T = 64$: 3,764,744
parameters, of which the blocks hold about 3.2 million. The width enters
squared.

## Build order

Each stage is runnable and measurable, which is the point:

1. Embedding, positions and $W_{\text{out}}$ with **no** blocks. Must roughly
   match the bigram baseline — a wiring smoke test.
2. One instance, **no mask**, in a test only: the loss must collapse
   implausibly far. If it does not, attention is not actually connected.
3. Add the mask. The loss rises again and generation becomes usable.
4. Multiple instances, then the MLP, then $N$ blocks.

Stage 2 provokes the bug deliberately, to confirm the mechanism works at
all, before fixing it. A loss that is too good together with poor generation
always means information is leaking from the future.

The opposite failure is quieter: a loss that falls, but not far enough,
because part of the model is not training at all. Stage 1 does not catch it.
A check that every parameter actually changes does. Both are in
[the next chapter](measuring.md), with the numbers.
