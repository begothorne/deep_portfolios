from __future__ import annotations

import os
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


LOSSES = ["sharpe", "sharpe_u", "creturn", "creturn_u", "vol", "vol_u", "areturn", "areturn_u"]


@dataclass
class TrainConfig:
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-3
    patience: int = 50
    window: int = 20
    horizon: int = 1
    l2_lambda: float = 1e-3
    optimizer_name: str = "Adam"
    min_delta: float = 1e-4
    early_stopping: bool = False
    verbose: bool = False


class EarlyStopping:
    def __init__(self, savepath: str, patience: int = 5, min_delta: float = 0.0, verbose: bool = False) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.savepath = savepath
        self.counter = 0
        self.best_loss: float | None = None
        self.early_stop = False

    def __call__(self, model: nn.Module, val_loss: float) -> None:
        if self.best_loss is None:
            self.best_loss = val_loss
            torch.save(model.state_dict(), self.savepath)
            return

        if (self.best_loss - val_loss) > self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.savepath)
            if self.verbose:
                print("Validation loss improved. Resetting counter.")
        else:
            self.counter += 1
            if self.verbose:
                print(f"No improvement in validation loss. Counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True


def make_deterministic(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.0)
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def neg_sharpe(portfolio: torch.Tensor) -> torch.Tensor:
    return -torch.mean(portfolio) / torch.std(portfolio)


class SharpeLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return neg_sharpe(portfolio) - neg_sharpe(portfolio_ben)


class SharpeLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return neg_sharpe(portfolio)


class ReturnLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return torch.sum(portfolio_ben) - torch.sum(portfolio)


class ReturnLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return -torch.sum(portfolio)


class VolLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return torch.std(portfolio) - torch.std(portfolio_ben)


class VolLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return torch.std(portfolio)


class ARLoss(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        outputs_ben = torch.ones_like(portfolio)
        outputs_ben = torch.softmax(outputs_ben, dim=-1)
        portfolio_ben = outputs_ben * future_rets
        return torch.mean(portfolio_ben) - torch.mean(portfolio)


class ARLossU(nn.Module):
    def forward(self, outputs_prev: torch.Tensor, future_rets: torch.Tensor) -> torch.Tensor:
        portfolio = outputs_prev * future_rets
        return -torch.mean(portfolio)


def get_loss(criterion: str) -> nn.Module:
    mapping = {
        "sharpe": SharpeLoss,
        "sharpe_u": SharpeLossU,
        "creturn": ReturnLoss,
        "creturn_u": ReturnLossU,
        "vol": VolLoss,
        "vol_u": VolLossU,
        "areturn": ARLoss,
        "areturn_u": ARLossU,
    }
    if criterion not in mapping:
        raise ValueError(f"Unsupported criterion: {criterion}")
    return mapping[criterion]()


def get_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float) -> optim.Optimizer:
    if name == "AdamW":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "SGD":
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def train_model(
    model: nn.Module,
    train_data_loader: DataLoader,
    val_data_loader: DataLoader,
    savepath: str,
    config: TrainConfig,
    criterion: str,
    experiment_name: str,
    device: torch.device,
) -> dict[str, list[float]]:
    loss_fn = get_loss(criterion)
    optimizer = get_optimizer(model, config.optimizer_name, config.learning_rate, config.l2_lambda)
    early_stopper = EarlyStopping(
        savepath=savepath,
        patience=config.patience,
        min_delta=config.min_delta,
        verbose=config.verbose,
    )

    train_loss: list[float] = []
    val_loss: list[float] = []

    for epoch in range(config.num_epochs):
        train_epoch_loss: list[float] = []
        val_epoch_loss: list[float] = []

        model.train()
        for batch_x, batch_y in train_data_loader:
            optimizer.zero_grad()
            out = model(batch_x.to(device))
            loss = loss_fn(out, batch_y.to(device))
            loss.backward()
            optimizer.step()
            train_epoch_loss.append(loss.item())

        model.eval()
        with torch.no_grad():
            for batch_x, batch_y in val_data_loader:
                out = model(batch_x.to(device))
                loss = loss_fn(out, batch_y.to(device))
                val_epoch_loss.append(loss.item())

        train_epoch = float(np.mean(train_epoch_loss))
        val_epoch = float(np.mean(val_epoch_loss))

        train_loss.append(train_epoch)
        val_loss.append(val_epoch)

        if config.verbose:
            print(
                f"Epoch {epoch + 1}/{config.num_epochs}, "
                f"Train loss ({criterion}): {train_epoch:.4f}, "
                f"Validation loss ({criterion}): {val_epoch:.4f}"
            )

        if config.early_stopping:
            early_stopper(model, val_epoch)
            if early_stopper.early_stop:
                print("Early stopping triggered!")
                break

    print(f"Training finished after {epoch + 1} epochs ({experiment_name}).")

    plt.figure(figsize=(6, 3))
    plt.title(f"Learning curve -- {experiment_name}")
    plt.plot(train_loss, label="Train")
    plt.plot(val_loss, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()

    return {"train_loss": train_loss, "val_loss": val_loss}
