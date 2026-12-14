from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.module import _addindent


class Attention(nn.Module):
    """
    Single-head self-attention block over flattened features.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.feature_size = input_dim
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        keys = self.key(x)
        queries = self.query(x)
        values = self.value(x)

        scores = torch.matmul(queries.transpose(0, 1), keys) / (self.feature_size ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = torch.softmax(scores, dim=-1)
        return torch.matmul(values, attention_weights)


class MLP(nn.Module):
    def __init__(self, seq_length: int, n_features: int, y_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(seq_length * n_features, y_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc(x)
        return torch.softmax(y, dim=-1)


class AttentionMLP(nn.Module):
    def __init__(self, seq_length: int, n_features: int, y_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            Attention(seq_length * n_features),
            nn.ReLU(),
            nn.Linear(seq_length * n_features, y_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc(x)
        return torch.softmax(y, dim=-1)


class MLPWithHiddenLayer(nn.Module):
    def __init__(self, seq_length: int, n_features: int, y_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(seq_length * n_features, 4),
            nn.ReLU(),
            nn.Linear(4, y_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        return torch.softmax(self.fc(x), dim=1)


class LSTMWrapper(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return output


class SeqMLP(nn.Module):
    def __init__(self, seq_length: int, n_features: int, y_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            LSTMWrapper(seq_length * n_features, 64),
            nn.ReLU(),
            nn.Linear(64, y_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        return torch.softmax(self.fc(x), dim=1)


class SeqLSTM(nn.Module):
    def __init__(self, seq_length: int, n_features: int, y_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            LSTMWrapper(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, y_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        return torch.softmax(torch.sum(x, dim=1), dim=1)


class TimeSeriesAttention(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.feature_size = input_dim
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        keys = self.key(x)
        queries = self.query(x)
        values = self.value(x)
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / (self.feature_size**0.5)
        attention_weights = torch.softmax(scores, dim=-1)
        return torch.matmul(values, attention_weights)


class TimeSeriesAttentionMLP(nn.Module):
    def __init__(self, seq_length: int, n_features: int, y_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(TimeSeriesAttention(n_features), nn.ReLU())
        self.lin = nn.Linear(n_features, y_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        return self.lin(x.mean(dim=1))


def torch_summarize(model: nn.Module, show_weights: bool = True, show_parameters: bool = True) -> str:
    """
    Pretty summary of trainable parameters.
    """
    tmpstr = model.__class__.__name__ + " (\n"
    for key, module in model._modules.items():
        if isinstance(module, (torch.nn.modules.container.Container, torch.nn.modules.container.Sequential)):
            modstr = torch_summarize(module)
        else:
            modstr = module.__repr__()

        modstr = _addindent(modstr, 2)
        params = sum(np.prod(p.size()) for p in module.parameters())
        weights = tuple(tuple(p.size()) for p in module.parameters())
        tmpstr += "  (" + key + "): " + modstr
        if show_weights:
            tmpstr += f", weights={weights}"
        if show_parameters:
            tmpstr += f", parameters={params}"
        tmpstr += "\n"

    tmpstr += ")"
    return tmpstr
