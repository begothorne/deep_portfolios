from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from u_loss_functions import neg_sharpe, portfolio_returns, portfolio_volatility
except ImportError:
    from .u_loss_functions import neg_sharpe, portfolio_returns, portfolio_volatility

__all__ = [
    "SharpeLoss",
    "ReturnLoss",
    "VolLoss",
    "ARLoss",
    "_BenchmarkSmoothLoss",
    "_BenchmarkHingeLoss",
]


class _BenchmarkSmoothLoss(nn.Module):
    """Smooth-margin active objective with asymmetric continuous penalty.

    Replaces the hard ReLU hinge (max(0, m - excess)) with a continuously differentiable
    softplus penalty and a non-vanishing outperformance reward:

        Loss = softplus(margin - excess) - alpha * excess

    Properties:
    1. C1 Smoothness: No discontinuous kink or vanishing gradients.
    2. Active Outperformance Reward: When excess exceeds the hurdle margin, the gradient
       remains non-zero (-alpha), continuously rewarding superior alpha, Sharpe, or risk reduction.
    3. Overcomes 1/N Anchor Trap: At zero excess (equal weighting), the gradient is
       strictly negative, pulling weights in the direction of outperformance instead of
       collapsing into 1/N due to L2 weight decay.
    """

    def __init__(self, margin_fraction: float = 0.05, alpha: float = 0.1) -> None:
        super().__init__()
        if not math.isfinite(margin_fraction) or margin_fraction < 0:
            raise ValueError("margin_fraction must be a finite, non-negative value")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite, non-negative value")
        self.margin_fraction = margin_fraction
        self.alpha = alpha

    @staticmethod
    def _benchmark_weights_like(weights: torch.Tensor) -> torch.Tensor:
        return torch.full_like(weights, 1.0 / weights.shape[-1])

    def _penalty(self, excess: torch.Tensor, margin: torch.Tensor | float) -> torch.Tensor:
        margin_t = torch.as_tensor(margin, device=excess.device, dtype=excess.dtype)
        diff = margin_t - excess
        return F.softplus(diff) - self.alpha * excess

    def _hinge(self, excess: torch.Tensor, margin: torch.Tensor | float) -> torch.Tensor:
        """Alias for backward compatibility."""
        return self._penalty(excess, margin)


# Backward compatibility alias
_BenchmarkHingeLoss = _BenchmarkSmoothLoss


class SharpeLoss(_BenchmarkSmoothLoss):
    """Smooth-margin active Sharpe loss relative to equal-weight benchmark."""

    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        excess_sharpe = -neg_sharpe(model_returns) - (-neg_sharpe(benchmark_returns))
        return self._penalty(excess_sharpe, self.margin_fraction)


class ReturnLoss(_BenchmarkSmoothLoss):
    """Smooth-margin active cumulative return loss relative to equal-weight benchmark."""

    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        margin = self.margin_fraction * portfolio_volatility(benchmark_returns).detach()
        excess_cumulative_return = model_returns.sum() - benchmark_returns.sum()
        return self._penalty(excess_cumulative_return, margin)


class VolLoss(_BenchmarkSmoothLoss):
    """Smooth-margin active volatility reduction loss relative to equal-weight benchmark."""

    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        benchmark_volatility = portfolio_volatility(benchmark_returns)
        margin = self.margin_fraction * benchmark_volatility.detach()
        excess_volatility = benchmark_volatility - portfolio_volatility(model_returns)
        return self._penalty(excess_volatility, margin)


class ARLoss(ReturnLoss):
    """Smooth-margin active average return loss relative to equal-weight benchmark."""

    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        margin = self.margin_fraction * portfolio_volatility(benchmark_returns).detach()
        excess_average_return = model_returns.mean() - benchmark_returns.mean()
        return self._penalty(excess_average_return, margin)
