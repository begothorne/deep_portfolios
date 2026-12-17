from __future__ import annotations

import math

import torch
import torch.nn as nn

try:
    from u_loss_functions import neg_sharpe, portfolio_returns, portfolio_volatility
except ImportError:
    from .u_loss_functions import neg_sharpe, portfolio_returns, portfolio_volatility

__all__ = [
    "SharpeLoss",
    "ReturnLoss",
    "VolLoss",
    "ARLoss",
]


class _BenchmarkHingeLoss(nn.Module):
    def __init__(self, margin_fraction: float = 0.05) -> None:
        super().__init__()
        if not math.isfinite(margin_fraction) or margin_fraction < 0:
            raise ValueError("margin_fraction must be a finite, non-negative value")
        self.margin_fraction = margin_fraction

    @staticmethod
    def _benchmark_weights_like(weights: torch.Tensor) -> torch.Tensor:
        return torch.full_like(weights, 1.0 / weights.shape[-1])

    @staticmethod
    def _hinge(excess: torch.Tensor, margin: torch.Tensor | float) -> torch.Tensor:
        return torch.relu(torch.as_tensor(margin, device=excess.device, dtype=excess.dtype) - excess)


class SharpeLoss(_BenchmarkHingeLoss):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        excess_sharpe = -neg_sharpe(model_returns) - (-neg_sharpe(benchmark_returns))
        return self._hinge(excess_sharpe, self.margin_fraction)


class ReturnLoss(_BenchmarkHingeLoss):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        margin = self.margin_fraction * portfolio_volatility(benchmark_returns).detach()
        excess_cumulative_return = model_returns.sum() - benchmark_returns.sum()
        return self._hinge(excess_cumulative_return, margin)


class VolLoss(_BenchmarkHingeLoss):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        benchmark_volatility = portfolio_volatility(benchmark_returns)
        margin = self.margin_fraction * benchmark_volatility.detach()
        excess_volatility = benchmark_volatility - portfolio_volatility(model_returns)
        return self._hinge(excess_volatility, margin)


class ARLoss(ReturnLoss):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        model_returns = portfolio_returns(outputs_prev, future_rets)
        benchmark_weights = self._benchmark_weights_like(outputs_prev)
        benchmark_returns = portfolio_returns(benchmark_weights, future_rets)
        margin = self.margin_fraction * portfolio_volatility(benchmark_returns).detach()
        excess_average_return = model_returns.mean() - benchmark_returns.mean()
        return self._hinge(excess_average_return, margin)
