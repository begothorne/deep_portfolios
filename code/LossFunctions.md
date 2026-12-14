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
| `ReturnLossU` | $-\bar{p}$ |
| `VolLossU` | $\sigma_{\varepsilon}(\mathbf{p})$ |
| `ARLossU` | $-\bar{p}$ |

The negative signs for Sharpe and return turn maximization objectives into
minimization losses. Volatility is minimized directly. `ReturnLossU` and
`ARLossU` are exactly the same objective for the current one-day targets; no
separate annualization factor is applied.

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
| `SharpeLoss` | $e_S = S(\mathbf{p})-S(\mathbf{q})$, $m_S = \texttt{margin\_fraction}$ | $H(e_S,m_S)$ |
| `ReturnLoss` | $e_R = \bar{p}-\bar{q}$, $m_R = \alpha\,\sigma_{\varepsilon}(\mathbf{q})$ | $H(e_R,m_R)$ |
| `VolLoss` | $e_V = \sigma_{\varepsilon}(\mathbf{q})-\sigma_{\varepsilon}(\mathbf{p})$, $m_V = \alpha\,\sigma_{\varepsilon}(\mathbf{q})$ | $H(e_V,m_V)$ |
| `ARLoss` | Same as `ReturnLoss` | Same as `ReturnLoss` |

Here $\alpha$ denotes `margin_fraction`. Its default is $0.05$. For
`SharpeLoss`, the value is an additive Sharpe-ratio margin of $0.05$ Sharpe
units. For `ReturnLoss` and `VolLoss`, it sets the target margin to $5\%$ of
the equal-weight portfolio's batch volatility. The benchmark volatility used
to scale these margins is detached from gradient computation.

`ARLoss` inherits the `ReturnLoss` objective, and therefore is exactly the same
for the current one-day targets. Neither loss compounds returns over a
multi-day window or applies an annualization factor. Likewise, the benchmark
hinge is computed over the minibatch; it is not the per-window,
multi-horizon Sharpe hinge.

The `margin_fraction` parameter must be finite and non-negative. The training
configuration exposes it as `benchmark_margin_fraction`, also defaulting to
$0.05$, and passes it to the benchmark objectives. It does not affect the
unsupervised objectives.
