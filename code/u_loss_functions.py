from __future__ import annotations

import torch
import torch.nn as nn

__all__ = [
    "neg_sharpe",
    "SharpeLossU",
    "ReturnLossU",
    "VolLossU",
    "ARLossU",
]


def neg_sharpe(portfolio: torch.Tensor) -> torch.Tensor:
    return -torch.mean(portfolio) / torch.std(portfolio)


class SharpeLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return neg_sharpe(portfolio)


class ReturnLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return -torch.sum(portfolio)


class VolLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return torch.std(portfolio)


class ARLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return -torch.mean(portfolio)
