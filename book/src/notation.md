# Notation

Fixed throughout the book. Dimensions first:

| Symbol | Meaning | Typical value |
|---|---|---|
| $V$ | vocabulary size — number of distinct token ids | 1156 |
| $C$ | model width — components of one token vector | 128 |
| $T$ | context length — positions in one window | 128 |
| $B$ | batch size — independent windows processed together | 32 |
| $d_k$ | width of query and key vectors | $C/n$ |
| $n$ | number of attention instances ("heads") per layer | 4 |
| $N$ | number of transformer blocks stacked | 4 |

Indices:

| Symbol | Ranges over | Meaning |
|---|---|---|
| $t, s$ | $0 \dots T-1$ | positions in a window; $t$ queries, $s$ is read |
| $v$ | $0 \dots V-1$ | an entry in the vocabulary |
| $b$ | $0 \dots B-1$ | a window in the batch |
| $\ell$ | $1 \dots N$ | a block in the stack |

## On the batch dimension

$B$ is pure parallelism. The $B$ windows never interact, their gradients are
averaged at the end, and nothing in the model refers to $b$. It exists
because a matrix multiplication with 32 rows costs barely more than one with
a single row — the bottleneck is memory access, not arithmetic.

$B$ is therefore omitted from every formula in this book and reappears only
as a leading tensor axis in code. When a shape is written $[B, T, C]$, the
first axis can be ignored while reasoning about the model.

## Objects

| Symbol | Shape | Learned? |
|---|---|---|
| $\mathrm{idx}$ | $T$ integers | no — data |
| $y$ | $T$ integers | no — data, $y_t = \mathrm{idx}_{t+1}$ |
| $E$ | $V \times C$ | yes — embedding table |
| $P$ | $T \times C$ | yes — position table |
| $x_t$ | $C$ | no — computed |
| $W_Q, W_K, W_V$ | $C \times d_k$ | yes — one triple per instance |
| $W_O$ | $C \times C$ | yes — one per attention layer |
| $W_1, W_2$ | $C \times 4C$, $4C \times C$ | yes — the MLP |
| $W_{\text{out}}$ | $C \times V$ | yes — projection to logits |
| $\alpha_{ts}$ | $T \times T$ | no — recomputed every forward pass |
| $z_t$ | $V$ | no — logits |
| $L$ | scalar | no — the loss |

## Conventions

$E_{n,:}$ means row $n$ of $E$, a vector in $\R^C$. The colon is "all columns
of that row"; the convention is borrowed from NumPy.

$E_{\,\mathrm{idx}_t,\,:}$ is a nested index: $\mathrm{idx}_t$ evaluates to a
single integer, which is then used as a row number. The row is selected by
the data, not by a fixed constant.

$\bar u := \partial L / \partial u$ is the adjoint of $u$ — the derivative of
the *loss* with respect to $u$, not a derivative of $u$ itself. See
[Learning](autograd.md).

In $\alpha_{ts}$ the first index is the destination and the second the
source: row $t$ describes what position $t$ is composed of.

$[a \,\|\, b]$ denotes concatenation — the components of $b$ written after
those of $a$, giving a vector in $\R^{m+n}$.

The subscripts on $W_Q, W_K, W_V, W_O$ are labels, not indices. They stand
for query, key, value and output. All four are independent parameter
matrices.

## A warning on the word "tensor"

In machine learning a *tensor* is a multidimensional array: a block of memory
plus a shape. There is no basis, no transformation law under change of
coordinates, no distinction between covariant and contravariant indices. The
axes mean whatever the programmer decides they mean.

The name was chosen for a software library, not for the mathematical object.
Readers with a physics background should resist looking for a structure that
is not there: swapping two axes is a memory reordering, not a change of
basis.
