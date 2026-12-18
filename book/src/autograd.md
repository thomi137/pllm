# Learning: gradients and backpropagation

## The quantity being computed

For every intermediate value $u$ in the computation, define the **adjoint**

$$\bar u := \frac{\partial L}{\partial u}$$

This is not "the derivative of $u$" but the derivative of the *loss* with
respect to $u$. The loss appears in every one of these quantities even
though it is nowhere in the local expression.

The structure is identical to the adjoint method in optimal control and in
PDE-constrained optimization: a backward pass propagating sensitivities of a
scalar objective.

## The computation graph

A **node** is an intermediate result together with the operation that
produced it. If

$$u = \phi(p_1, \dots, p_m)$$

then the $p_i$ are the **parents** of $u$, and $u$ is a **child** of each
$p_i$.

Nodes without parents are **leaves**: the parameters $\theta$ (learned) and
the data (fixed). Exactly one node has no children: the scalar loss $L$.

The graph is a **directed acyclic graph, not a tree**. A value used twice —
`c * c`, or a residual connection — has two children pointing at it. This
single fact drives everything that follows; in a tree neither the
accumulation rule nor the topological sort would be needed.

The graph is never built explicitly. It arises as a side effect of the
forward computation: `c = a * b` both multiplies and records that $c$ has
parents $a$ and $b$ together with a closure that knows how to differentiate
multiplication. This is called *define-by-run* — the structure of the
network is whatever the code just executed.

## The chain rule

One equation carries the whole method:

$$\bar p \;=\; \sum_{u \,\in\, \mathrm{children}(p)} \bar u \,\frac{\partial u}{\partial p}$$

The two factors are of different kinds. $\bar u$ is **global** — it arrives
from above and is already a number by the time it is used; the operation
knows nothing about what lies between $u$ and $L$, and does not need to.
$\partial u / \partial p$ is **local** — it depends only on the operation,
and is schoolbook calculus:

$$
\begin{aligned}
u = p + q &\;\Longrightarrow\; \bar p \mathrel{+}= \bar u, && \bar q \mathrel{+}= \bar u \\
u = p\,q &\;\Longrightarrow\; \bar p \mathrel{+}= \bar u\,q, && \bar q \mathrel{+}= \bar u\,p \\
u = \varphi(p) &\;\Longrightarrow\; \bar p \mathrel{+}= \bar u\,\varphi'(p) \\
u = W^\top p &\;\Longrightarrow\; \bar p \mathrel{+}= W\bar u, && \bar W \mathrel{+}= p\,\bar u^\top
\end{aligned}
$$

The pattern for weights, stated in words: *the gradient of a weight is the
incoming gradient times the value that flowed through it*. For a bias a 1
flowed, so the gradient passes through unchanged. Where no signal flowed —
an input component that was zero, a table row that was not read — the
gradient is zero.

For $\tanh$ the local derivative can be computed from the stored output
rather than the input, since $\varphi'(z) = 1 - \tanh^2 z = 1 - h^2$.

Initial value for the whole backward pass: $\bar L = \partial L / \partial L
= 1$.

## Worked example

Take $a = 2$, $b = 3$ and

$$c_1 = a\,b, \qquad c_2 = a + b, \qquad L = c_1 c_2$$

so $L = ab(a+b) = a^2b + ab^2 = 30$. The point of this graph is that $a$
influences $L$ along **two** paths.

Backwards. The product at the top gives

$$\frac{\partial L}{\partial c_1} = c_2 = 5, \qquad \frac{\partial L}{\partial c_2} = c_1 = 6$$

— crosswise, as the product rule requires. Then $a$ collects two
contributions:

$$\text{via } c_1: \; 5 \cdot b = 15, \qquad \text{via } c_2: \; 6 \cdot 1 = 6, \qquad \bar a = 21$$

Checking against the closed form: $\partial L/\partial a = 2ab + b^2 = 21$
and $\partial L/\partial b = a^2 + 2ab = 16$. An engine that reports 15
instead of 21 has overwritten rather than accumulated.

## Why accumulation, and why reverse order

The sum over children is why `+=` is required rather than `=`. With
assignment the last path overwrites all earlier ones, giving a partial
derivative along one path only. This is the classic bug and it is insidious:
the network still trains, the loss still falls, and the optimum is simply
worse.

The sum also forces an **order**. $\bar p$ must not be propagated to $p$'s
own parents until every child of $p$ has contributed. Reverse topological
order guarantees exactly that.

The order is obtained by depth-first search — a traversal that descends as
far as possible along one branch before backtracking — emitting each node
after its dependencies, then walking the resulting list backwards. A
`visited` set keyed on node identity prevents a shared node from being
emitted twice, which would double-count its contribution.

An iterative traversal is preferable to a recursive one: depth follows the
longest chain of operations, not the parameter count, and a loss summed over
many terms nests deeply enough to overflow the stack.

## Why reverse mode

With $m$ parameters and a scalar loss there are two options.

**Forward mode** propagates $\partial v / \partial \theta_i$ for one fixed
$i$ through the graph. The result is one column of the Jacobian — the
derivative with respect to a single parameter — so the full gradient needs
$m$ passes.

**Reverse mode** propagates $\partial L / \partial v$ backwards from $L$. The
result is one row of the Jacobian, and since $L$ is scalar that row *is* the
complete gradient. One pass.

The [Baur–Strassen theorem (1983)][baurstrassen1983] bounds the cost:

$$\mathrm{cost}(\nabla L) \le c \cdot \mathrm{cost}(L), \qquad c \approx 3\text{–}4$$

independent of $m$. This is the reason deep learning is computationally
feasible at all. The price is memory: every intermediate value of the
forward pass must be retained, because the local derivatives refer to them
($\partial c/\partial a = b$ needs $b$). That is why training requires far
more memory than inference.

## Why the name

"Autograd" is short for automatic differentiation. It was first the name of
a specific Python library
([Maclaurin, Duvenaud & Adams 2015][maclaurin2015]), which
differentiated native NumPy code by tracing the operations actually
executed. PyTorch adopted the approach and the name, and `torch.autograd` is
why the word is now used generically for any such engine.

Automatic differentiation contrasts with two alternatives.

**Symbolic** differentiation returns an expression. Exact, but expressions
grow explosively under nesting — *expression swell* — and are not
representable for a model with millions of parameters.

**Numerical** differentiation needs no structure but costs two evaluations
per parameter and carries both truncation and rounding error.

**Automatic** differentiation is exact to machine precision like the
symbolic method, but propagates *numbers* through a graph rather than
building expressions. That is the trick the name celebrates.

What is built here is more precisely **reverse-mode automatic
differentiation**. The same algorithm has been used in computational fluid
dynamics and optimal control since the 1970s under the name *adjoint
method*; [Griewank & Walther (2008)][griewank2008] formalise
the equivalence. An adjoint Navier–Stokes solver and `loss.backward()` are
the same procedure with different bookkeeping.

## Verification

The numerical method is useless for training but indispensable as a test
oracle:

$$\frac{\partial L}{\partial \theta} \bigg|_{\text{autograd}} \;\overset{?}{\approx}\; \frac{L(\theta + h) - L(\theta - h)}{2h}$$

The central difference has truncation error $\mathcal{O}(h^2)$ against
$\mathcal{O}(h)$ for the one-sided form, competing against rounding error
$\mathcal{O}(\epsilon/h)$, so the optimum sits near $h \approx
\sqrt[3]{\epsilon}$ — about $10^{-3}$ in 32-bit floating point. Smaller $h$
makes the estimate worse, not better.

Run it over **every** parameter, not a sample. On a model small enough for
that to be cheap, it is the only way to be sure the engine is correct.

## Why a nonlinearity is required

Composition of affine maps collapses:

$$W_2^\top(W_1^\top x + \beta_1) + \beta_2 = (W_1W_2)^\top x + (W_2^\top\beta_1 + \beta_2)$$

A product of matrices is a matrix. Depth without a nonlinearity is
worthless — a hundred stacked layers remain one affine map.

XOR is the smallest problem that demonstrates this. With output 1 when
$w_1x_1 + w_2x_2 + b > 0$, the four cases require

$$b \le 0, \quad w_2 + b > 0, \quad w_1 + b > 0, \quad w_1 + w_2 + b \le 0$$

Adding the two strict inequalities gives $w_1 + w_2 + 2b > 0$; substituting
$w_1 + w_2 \le -b$ from the fourth yields $b > 0$, contradicting the first.
No weights exist, so no amount of training will find any. Geometrically, the
two positive cases lie on one diagonal of the unit square and the two
negative cases on the other, and no straight line separates them.

With one hidden layer it becomes easy. For instance

$$h_1 = \mathrm{ReLU}(x_1 + x_2 - 0.5), \quad h_2 = \mathrm{ReLU}(x_1 + x_2 - 1.5), \quad y = h_1 - 2h_2$$

The hidden layer has transformed the problem into a space where it *is*
linearly separable — which is the job of every hidden layer, here and in a
transformer.

[Cybenko (1989)][cybenko1989] shows that one hidden layer suffices to approximate any
continuous function on a compact set, but the required width can be
exponential. Depth buys the same expressiveness with polynomially many
parameters: a function requiring $k$ nested decisions costs
$\mathcal{O}(2^k)$ units when flat and $\mathcal{O}(k)$ layers when deep.

The practical significance is narrower than the theorem. Activation
functions are explicit lines of code that can be omitted, and a network
missing one still compiles, runs and reports a falling loss. Output layers
legitimately have no activation; attention is itself linear in the channel
dimension. A deliberately tiny XOR test is the cheapest way to confirm that
gradients really do flow through a nonlinearity before debugging a model
that takes an hour to train.

## What the autograd crate does

The autograd crate in this repository is kept for instructional purposes and solves a simple problem:

Given $`x`$ and $`y`$, predict $`x \oplus y`$. We chan easily check the correctnes of the neural network because we know the truth table for XOR:

 |$`x`$|$`y`$|$`x \oplus y`$|
 |:---:|:---:|:---:|
 |$`1`$|$`0`$|$`1`$|
 |$`0`$|$`1`$|$`1`$|
 |$`0`$|$`0`$|$`0`$|
 |$`1`$|$`1`$|$`0`$|

We chose this problem because it is the simplest one which is not linearly separatable (i.e. there is no mapping $`f(x, y) = w_1x + w_2y + b`$ which reproduces the truth table above). So we can use this 
to predict the results using a multilayered neural network (a multilayered perceptron, or MLP for short) to illustrate backpropagation [Rumelhart, Hinton & Williams (1986)][rumelhart1986] and training of a neural network.

{{#include links.md}}
