# Portfolio Loss Functions

This note describes the loss functions implemented in `u_loss_functions.py` and
`ss_loss_functions.py`. Each function returns a scalar for a minibatch. The
current training pipeline supplies one-day forward returns for each sample;
these losses estimate portfolio statistics across the minibatch, not across a
multi-day forward-return window.

## Inputs and portfolio returns

Let there be $B$ samples and $N$ assets. The model's portfolio weights and
corresponding one-day asset returns are

$$
W = (w_{b,i}) \in \mathbb{R}^{B \times N},
\qquad
R = (r_{b,i}) \in \mathbb{R}^{B \times N}.
$$

The portfolio return for sample $b$ is

$$
p_b = \sum_{i=1}^{N} w_{b,i} r_{b,i}.
$$

The unsupervised objectives operate directly on
$\mathbf{p} = (p_1,\ldots,p_B)$. Its batch mean and stabilized population
volatility are

$$
\bar{p} = \frac{1}{B}\sum_{b=1}^{B}p_b,
\qquad
\sigma_{\varepsilon}(\mathbf{p}) =
\sqrt{\frac{1}{B}\sum_{b=1}^{B}(p_b-\bar{p})^2 + \varepsilon^2},
\qquad
\varepsilon = 10^{-8}.
$$

The variance uses the population convention, dividing by $B$. The small
$\varepsilon$ keeps the volatility and Sharpe objectives finite when returns
are constant or the minibatch contains one sample. Weights and asset returns
must have matching batch-by-asset shapes.

## Unsupervised objectives

The unsupervised functions, whose names end in `U`, do not compare against a
benchmark:

| Function | Objective |
| --- | --- |
| `SharpeLossU` | $-\bar{p}/\sigma_{\varepsilon}(\mathbf{p})$ |
| `ReturnLossU` | $-\sum_{b=1}^{B}p_b$ |
| `VolLossU` | $\sigma_{\varepsilon}(\mathbf{p})$ |
| `ARLossU` | $-\bar{p}$ |

The negative signs for Sharpe and return turn maximization objectives into
minimization losses. `ReturnLossU` maximizes cumulative return, using the
project's additive convention, while `ARLossU` maximizes average return.
Volatility is minimized directly. Since additive cumulative return equals
$B\bar{p}$, the two unsupervised return losses differ by a batch-size scale and
therefore have the same maximizing portfolios.

## Equal-weight benchmark objectives

The self-supervised functions compare the model with an equal-weight portfolio:

$$
\bar{w}_i = \frac{1}{N},
\qquad
q_b = \sum_{i=1}^{N}\bar{w}_i r_{b,i}.
$$

For any measured excess $e$ and margin $m$, the hinge penalty is

$$
H(e,m) = \max(0,m-e).
$$

Consequently, a loss is zero when the model exceeds its benchmark target by at
least the configured margin. Define the stabilized batch Sharpe measure as

$$
S(\mathbf{x}) =
\frac{\frac{1}{B}\sum_{b=1}^{B}x_b}
{\sigma_{\varepsilon}(\mathbf{x})}.
$$

The objectives are:

| Function | Excess and margin | Loss |
| --- | --- | --- |
| `SharpeLoss` | $e_S = S(\mathbf{p})-S(\mathbf{q})$, $m_S = \alpha$ | $H(e_S,m_S)$ |
| `ReturnLoss` | $e_C = \sum_{b=1}^{B}p_b-\sum_{b=1}^{B}q_b$, $m_C = \alpha\,\sigma_{\varepsilon}(\mathbf{q})$ | $H(e_C,m_C)$ |
| `VolLoss` | $e_V = \sigma_{\varepsilon}(\mathbf{q})-\sigma_{\varepsilon}(\mathbf{p})$, $m_V = \alpha\,\sigma_{\varepsilon}(\mathbf{q})$ | $H(e_V,m_V)$ |
| `ARLoss` | $e_A = \bar{p}-\bar{q}$, $m_A = \alpha\,\sigma_{\varepsilon}(\mathbf{q})$ | $H(e_A,m_A)$ |

The benchmark margin hyperparameter is

$$
\alpha = \texttt{benchmark\textunderscore margin\textunderscore fraction},
\qquad
\alpha_{\mathrm{default}} = 0.05.
$$

It is named `margin_fraction` on the loss classes and configured as
`benchmark_margin_fraction` in `TrainConfig`. It sets how much the model must
exceed the benchmark target before the hinge loss reaches zero. The Sharpe
ratio is already normalized by volatility, so its margin is the additive
Sharpe-ratio difference $m_S=\alpha$ (default $0.05$ Sharpe points). Return
and volatility are measured in return units, so their margins use
$\alpha\,\sigma_{\varepsilon}(\mathbf{q})$: this scales the hurdle to the
benchmark's typical return variability instead of imposing a fixed absolute
return hurdle across different volatility levels. The benchmark volatility is
detached from gradient computation.

Thus `ReturnLoss` compares cumulative excess with this volatility-based margin,
while `ARLoss` compares average excess with it. For `VolLoss`, the same margin
requires the model volatility to be at most
$(1-\alpha)\sigma_{\varepsilon}(\mathbf{q})$ for the hinge loss to reach zero.

The cumulative return here uses the same additive convention as the evaluator:
daily returns are summed, rather than geometrically compounded. `ReturnLoss`
and `ARLoss` therefore differ by their reduction and the resulting hinge
threshold; both use the same additive margin. Both compute their statistics over the minibatch of one-day targets;
neither applies an annualization factor or uses a separate multi-day forward
window. The benchmark hinge is minibatch-level, not a per-window,
multi-horizon Sharpe hinge.

While a benchmark hinge is active, its gradient with respect to the model
parameters matches the corresponding unsupervised objective: the benchmark
return and volatility are constants with respect to the model weights, so the
hinge margin shifts the loss value but not its gradient direction. The
self-supervised and unsupervised models can therefore learn very similar
portfolios until the benchmark margin is met and the hinge becomes inactive.

The `margin_fraction` parameter must be finite and non-negative. The training
configuration exposes it as `benchmark_margin_fraction`, also defaulting to
$0.05$, and passes it to the benchmark objectives. It does not affect the
unsupervised objectives.
