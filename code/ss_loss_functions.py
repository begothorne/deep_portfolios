from __future__ import annotations

import torch
import torch.nn as nn

try:
    from u_loss_functions import neg_sharpe
except ImportError:
    from .u_loss_functions import neg_sharpe

__all__ = [
    "SharpeLoss",
    "ReturnLoss",
    "VolLoss",
    "ARLoss",
]


class SharpeLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return neg_sharpe(portfolio) - neg_sharpe(portfolio_ben)


class ReturnLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return torch.sum(portfolio_ben) - torch.sum(portfolio)


class VolLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return torch.std(portfolio) - torch.std(portfolio_ben)


class ARLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return torch.mean(portfolio_ben) - torch.mean(portfolio)
