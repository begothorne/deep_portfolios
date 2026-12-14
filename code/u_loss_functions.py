from __future__ import annotations

import torch
import torch.nn as nn

__all__ = [
    "portfolio_returns",
    "portfolio_volatility",
    "neg_sharpe",
    "SharpeLossU",
    "ReturnLossU",
    "VolLossU",
    "ARLossU",
]

_EPS = 1e-8


def portfolio_returns(weights: torch.Tensor, asset_returns: torch.Tensor) -> torch.Tensor:
    if weights.ndim != 2 or asset_returns.shape != weights.shape:
        raise ValueError("weights and asset_returns must have matching (batch, assets) shapes")
    return torch.sum(weights * asset_returns, dim=-1)


def portfolio_volatility(returns: torch.Tensor) -> torch.Tensor:
    if returns.ndim != 1 or returns.numel() == 0:
        raise ValueError("portfolio returns must be a non-empty 1D batch")
    variance = torch.var(returns, correction=0)
    return torch.sqrt(variance + _EPS**2)


def neg_sharpe(returns: torch.Tensor) -> torch.Tensor:
    if returns.ndim != 1 or returns.numel() == 0:
        raise ValueError("portfolio returns must be a non-empty 1D batch")
    return -torch.mean(returns) / portfolio_volatility(returns)


class SharpeLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        returns = portfolio_returns(outputs_prev, future_rets)
        return neg_sharpe(returns)


class ReturnLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        returns = portfolio_returns(outputs_prev, future_rets)
        return -torch.mean(returns)


class VolLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        returns = portfolio_returns(outputs_prev, future_rets)
        return portfolio_volatility(returns)


class ARLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        returns = portfolio_returns(outputs_prev, future_rets)
        return -torch.mean(returns)
