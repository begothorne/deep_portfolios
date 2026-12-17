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

### Smooth-margin active objective with asymmetric continuous penalty

The legacy implementation used a piecewise-linear hard ReLU hinge $H(e,m) = \max(0, m - e)$
(preserved in `code/ss_loss_functions_hinge.py` and documented in `code/LossFunctions_hinge.md`).
The hard hinge suffered from two critical pathologies:
1. **Gradient starvation**: As soon as the model meets the margin threshold ($e \ge m$), the loss hits zero and the gradient vanishes ($\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$), terminating any incentive to generate additional outperformance.
2. **The $1/N$ anchor trap**: At zero excess ($e = 0$, equal weighting), noisy daily returns were overpowered by L2 weight decay, locking networks into identical $1/N$ allocations across seeds.

To solve both issues, the benchmark objectives implement a **smooth-margin asymmetric penalty**:

$$
\mathcal{L}_{\mathrm{smooth}}(e, m; \alpha_{\mathrm{reward}}) = \mathrm{softplus}(m - e) - \alpha_{\mathrm{reward}} \cdot e
$$

where $\mathrm{softplus}(x) = \log(1 + e^x)$ provides $C^1$ continuous differentiability everywhere, and $\alpha_{\mathrm{reward}} \ge 0$ (default $0.1$) provides an active, non-vanishing outperformance gradient.

Define the stabilized batch Sharpe measure as:

$$
S(\mathbf{x}) =
\frac{\frac{1}{B}\sum_{b=1}^{B}x_b}
{\sigma_{\varepsilon}(\mathbf{x})}.
$$

The objectives are:

| Function | Excess and margin | Loss |
| --- | --- | --- |
| `SharpeLoss` | $e_S = S(\mathbf{p})-S(\mathbf{q})$, $m_S = m_{\mathrm{frac}}$ | $\mathcal{L}_{\mathrm{smooth}}(e_S, m_S; \alpha_{\mathrm{reward}})$ |
| `ReturnLoss` | $e_C = \sum_{b=1}^{B}p_b-\sum_{b=1}^{B}q_b$, $m_C = m_{\mathrm{frac}}\,\sigma_{\varepsilon}(\mathbf{q})$ | $\mathcal{L}_{\mathrm{smooth}}(e_C, m_C; \alpha_{\mathrm{reward}})$ |
| `VolLoss` | $e_V = \sigma_{\varepsilon}(\mathbf{q})-\sigma_{\varepsilon}(\mathbf{p})$, $m_V = m_{\mathrm{frac}}\,\sigma_{\varepsilon}(\mathbf{q})$ | $\mathcal{L}_{\mathrm{smooth}}(e_V, m_V; \alpha_{\mathrm{reward}})$ |
| `ARLoss` | $e_A = \bar{p}-\bar{q}$, $m_A = m_{\mathrm{frac}}\,\sigma_{\varepsilon}(\mathbf{q})$ | $\mathcal{L}_{\mathrm{smooth}}(e_A, m_A; \alpha_{\mathrm{reward}})$ |

### Hyperparameters

The benchmark margin hyperparameter is:

$$
m_{\mathrm{frac}} = \texttt{benchmark\textunderscore margin\textunderscore fraction},
\qquad
m_{\mathrm{frac, default}} = 0.05.
$$

It is named `margin_fraction` on the loss classes and configured as
`benchmark_margin_fraction` in `TrainConfig`.

The outperformance reward slope hyperparameter is:

$$
\alpha_{\mathrm{reward}} = \texttt{alpha},
\qquad
\alpha_{\mathrm{reward, default}} = 0.1.
$$

It ensures that when the portfolio exceeds the benchmark hurdle ($e > m$), the gradient remains active with constant magnitude $-\alpha_{\mathrm{reward}}$, continuously rewarding the network for generating alpha, higher Sharpe ratios, or lower volatility.

The Sharpe ratio is already normalized by volatility, so its margin is the additive Sharpe-ratio difference $m_S = m_{\mathrm{frac}}$ (default $0.05$ Sharpe points). Return and volatility are measured in return units, so their margins use $m_{\mathrm{frac}}\,\sigma_{\varepsilon}(\mathbf{q})$: this scales the hurdle to the benchmark's typical return variability instead of imposing a fixed absolute return hurdle across different volatility levels. The benchmark volatility is detached from gradient computation.

`ReturnLoss` compares cumulative excess with this volatility-based margin, while `ARLoss` compares average excess with it. For `VolLoss`, $e_V = \sigma_{\varepsilon}(\mathbf{q}) - \sigma_{\varepsilon}(\mathbf{p})$ measures the reduction in volatility relative to the benchmark; positive values indicate lower model risk.

The cumulative return uses the project's additive convention (sum of daily returns). Both `ReturnLoss` and `ARLoss` compute their statistics over the minibatch of one-day targets; neither applies an annualization factor. The benchmark evaluation is minibatch-level.

