# Optimization: SGD and AdamW

## Plain gradient descent

$$\theta \leftarrow \theta - \eta\,g, \qquad g := \bar\theta = \frac{\partial L}{\partial\theta}$$

A step against the gradient, the direction of steepest descent. $\eta$ is
the learning rate.

This is poor when the curvature is strongly anisotropic: a step size stable
in a steep direction is far too small in a flat one, and a single $\eta$
must serve both.

## Adam

Adam ([Kingma & Ba 2014](references.md#kingma2014)) estimates the first two moments of the gradient per
parameter, as exponential moving averages:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2$$

Both start at zero and are therefore biased towards zero early on, which is
corrected:

$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}$$

## AdamW

AdamW ([Loshchilov & Hutter 2017](references.md#loshchilov2017)) then steps:

$$\theta \leftarrow \theta - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} \;-\; \eta\lambda\,\theta$$

**$\hat m$ is momentum.** It smooths the noise introduced by random batch
selection and carries the trajectory through flat valleys.

**$1/\sqrt{\hat v}$ is normalization.** Since $\hat v \approx \langle
g^2\rangle$, the quotient is roughly dimensionless: the effective step is
$\eta$ times the signal-to-noise ratio of the gradient, independent of
absolute scale. This is why one learning rate works for parameters of very
different magnitudes.

Viewed as a whole, the method is a cheap diagonal preconditioner — an
approximation to Newton's method that estimates only the diagonal of the
Hessian, and that only from squared gradients.

**$-\eta\lambda\theta$ is weight decay.** A pull towards zero proportional
to the parameter itself, independent of the gradient. In isolation it gives

$$\theta_t = (1-\eta\lambda)^t\,\theta_0$$

hence the name. It corresponds to adding $\tfrac{\lambda}{2}\|\theta\|^2$ to
the loss — formally a Gaussian prior on the weights, turning maximum
likelihood into MAP estimation. Its effect is that parameters no gradient
actively holds in place decay away, so the model keeps only what earns its
place and is less prone to memorizing.

**$\epsilon$ prevents division by zero** when $\hat v \to 0$, which happens
for parameters that rarely receive a gradient — the embedding row of a rare
token, for instance. Its only other role is to cap the largest possible step
at $\eta\hat m/\epsilon$, which is occasionally raised deliberately to tame
an unstable run.

## The "W"

In the original Adam the decay term sat inside the gradient and was
therefore divided by $\sqrt{\hat v}$:

$$\frac{\hat m + \lambda\theta}{\sqrt{\hat v}+\epsilon}$$

Regularization strength then depended on each parameter's gradient history,
which nobody intended. Pulling the term out of the fraction — *decoupling*
it — makes $\lambda$ act uniformly. That is the entire difference between
Adam and AdamW.

## Hyperparameters

| Symbol | Default | Needs tuning? |
|---|---|---|
| $\eta$ | $3\cdot10^{-4}$ | yes — the one that matters |
| $\beta_1$ | 0.9 | no |
| $\beta_2$ | 0.999 | no |
| $\lambda$ | 0.01–0.1 | sometimes |
| $\epsilon$ | $10^{-8}$ | no |

$\beta_1 = 0.9$ gives the momentum a half-life of roughly seven steps;
$\beta_2 = 0.999$ gives the variance estimate a half-life of roughly seven
hundred.

The memory cost is two extra numbers per parameter for $m$ and $v$ — three
times the optimizer state of plain SGD, which becomes a real consideration
at scale.

One convention from practice: apply weight decay to **matrices only**, not
to biases or normalization parameters. Those are scales and offsets; pulling
them towards zero does not regularize, it merely impedes. In code this means
two parameter groups.

## Initialization

Weights start random, scaled to preserve variance:

$$W_{ij} \sim \mathcal{N}\!\left(0,\ \tfrac{1}{C}\right)$$

With $z_j = \sum_{i=1}^{C} W_{ij}x_i$ and independent components,

$$\mathrm{Var}(z) = C\,\mathrm{Var}(W)\,\mathrm{Var}(x)$$

so $\mathrm{Var}(W) = 1/C$ keeps the signal from growing or shrinking
exponentially with depth. These are the Xavier and He initializations; GPT-2
uses $\mathcal{N}(0, 0.02^2)$ with an additional $1/\sqrt{2N}$ scaling on
residual branches.

Zero initialization is impossible. All units in a layer would receive
identical gradients and remain identical forever, so the network would
behave as though it had one unit per layer. The symmetry must be broken by
randomness. Biases, having no such symmetry, may start at zero.
