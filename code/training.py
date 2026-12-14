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

try:
    from ss_loss_functions import ARLoss, ReturnLoss, SharpeLoss, VolLoss
    from u_loss_functions import ARLossU, ReturnLossU, SharpeLossU, VolLossU
except ImportError:
    from .ss_loss_functions import ARLoss, ReturnLoss, SharpeLoss, VolLoss
    from .u_loss_functions import ARLossU, ReturnLossU, SharpeLossU, VolLossU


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
    benchmark_margin_fraction: float = 0.05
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
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "tpu") and hasattr(torch.tpu, "manual_seed_all"):
        try:
            torch.tpu.manual_seed_all(seed)
        except Exception:
            pass
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def is_colab_environment() -> bool:
    """Return True if executing inside Google Colab."""
    return (
        os.path.exists("/content")
        or "COLAB_GPU" in os.environ
        or "COLAB_RELEASE_TAG" in os.environ
        or "TBE_CREDS_ADDR" in os.environ
        or "TPU_NAME" in os.environ
        or "PJRT_DEVICE" in os.environ
    )


def get_tpu_device() -> torch.device | None:
    """Detect and return torch.device('tpu') in Google Colab."""
    if not is_colab_environment():
        return None

    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        pass

    try:
        dev = torch.device("tpu")
        _ = torch.tensor(1.0, device=dev)
        return dev
    except Exception:
        pass

    return None


def select_device(preferred: str | None = None) -> torch.device:
    """Select compute device: TPU (Colab only), CUDA, MPS, or CPU.

    Can be explicitly controlled via the `preferred` parameter or the `DEVICE`
    environment variable (e.g. 'tpu', 'xla', 'cuda', 'gpu', 'mps', 'cpu').

    Selection rules:
    1. TPU: only considered when running inside Google Colab (or explicitly requested)
    2. CUDA: selected when an NVIDIA GPU is available
    3. MPS: selected on Apple Silicon locally
    4. CPU: fallback when no accelerator is available
    """
    target = (preferred or os.environ.get("DEVICE", "")).strip().lower()

    if target in ("tpu", "xla"):
        tpu_dev = get_tpu_device()
        if tpu_dev is not None:
            return tpu_dev
        print("Warning: TPU requested but not available. Falling back to auto-detection.")

    elif target in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("Warning: CUDA requested but not available. Falling back to auto-detection.")

    elif target == "mps":
        if torch.backends.mps.is_available():
            torch.mps.set_per_process_memory_fraction(0.0)
            return torch.device("mps")
        print("Warning: MPS requested but not available. Falling back to auto-detection.")

    elif target == "cpu":
        return torch.device("cpu")

    # Auto-detection hierarchy:
    # 1. TPU only if in Colab
    if is_colab_environment():
        tpu_dev = get_tpu_device()
        if tpu_dev is not None:
            return tpu_dev

    # 2. CUDA (NVIDIA GPU)
    if torch.cuda.is_available():
        return torch.device("cuda")

    # 3. MPS (Apple Silicon local)
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.0)
        return torch.device("mps")

    # 4. CPU (fallback)
    return torch.device("cpu")


def get_loss(criterion: str, benchmark_margin_fraction: float = 0.05) -> nn.Module:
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
    if criterion in {"sharpe", "creturn", "vol", "areturn"}:
        return mapping[criterion](margin_fraction=benchmark_margin_fraction)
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
    loss_fn = get_loss(criterion, config.benchmark_margin_fraction)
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
            if getattr(device, "type", "") == "xla":
                try:
                    import torch_xla.core.xla_model as xm
                    xm.mark_step()
                except Exception:
                    pass
            train_epoch_loss.append(loss.item())

        model.eval()
        with torch.no_grad():
            for batch_x, batch_y in val_data_loader:
                out = model(batch_x.to(device))
                loss = loss_fn(out, batch_y.to(device))
                if getattr(device, "type", "") == "xla":
                    try:
                        import torch_xla.core.xla_model as xm
                        xm.mark_step()
                    except Exception:
                        pass
                val_epoch_loss.append(loss.item())

        train_epoch = float(np.mean(train_epoch_loss))
        val_epoch = float(np.mean(val_epoch_loss))

        train_loss.append(train_epoch)
        val_loss.append(val_epoch)

        if config.verbose or (epoch + 1) % 25 == 0 or (epoch + 1) == config.num_epochs:
            print(
                f"Epoch {epoch + 1}/{config.num_epochs}, "
                f"Train loss ({criterion}): {train_epoch:.4f}, "
                f"Validation loss ({criterion}): {val_epoch:.4f}",
                flush=True,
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
