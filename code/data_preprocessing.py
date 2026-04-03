from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


DEFAULT_TICKERS = [
    "AXP", "CI", "GD", "HON", "MMM",
    "MO", "MRK", "PFE", "PG", "SO",
    "NEM", "NSC", "GE", "AEP", "AAPL",
    "ABT", "SNA", "PTC", "BAC", "NKE",
]


@dataclass
class DataSplits:
    train_data: pd.DataFrame
    val_data: pd.DataFrame
    test_data: pd.DataFrame
    full_data: pd.DataFrame


@dataclass
class PreparedData:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray


class PortfolioDataset(Dataset):
    def __init__(self, datax: np.ndarray, datay: np.ndarray) -> None:
        self.datax = torch.from_numpy(datax.astype(np.float32))
        self.datay = torch.from_numpy(datay.astype(np.float32))

    def __len__(self) -> int:
        return len(self.datax)

    def __getitem__(self, index: int):
        return self.datax[index], self.datay[index]


def read_data(data_path: str) -> DataSplits:
    df = pd.read_csv(data_path)
    df.index = pd.to_datetime(df["Date"])
    df = df.drop(columns=["Date"])

    train_data = df[:"2017"]
    val_data = pd.concat((df.loc["2018"], df.loc["2019"]))
    test_data = pd.concat((df.loc["2020"], df.loc["2022":]))

    return DataSplits(
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        full_data=df,
    )


def data_classification(X: pd.DataFrame, k: int, T: int) -> np.ndarray:
    n_rows, n_features = X.shape
    arr = np.array(X)
    data_x = np.zeros((n_rows - T + 1, T, n_features))

    for i in range(T, n_rows + 1):
        data_x[i - T] = arr[i - T : i, :]

    return data_x[:-k]


def prepare_y(y_df: pd.DataFrame, k: int, T: int) -> np.ndarray:
    return np.array(y_df[T - 1 + k :])


def convert_to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x.astype(np.float32))


def split_transform_data(
    splits: DataSplits,
    ticker_list: Sequence[str],
    k: int,
    T: int,
) -> PreparedData:
    return_cols = [f"{tic}_Return" for tic in ticker_list]

    train_x = data_classification(splits.train_data[return_cols], k, T)
    train_y = prepare_y(splits.train_data[return_cols], k, T)

    val_x = data_classification(splits.val_data[return_cols], k, T)
    val_y = prepare_y(splits.val_data[return_cols], k, T)

    test_x = data_classification(splits.test_data[return_cols], k, T)
    test_y = prepare_y(splits.test_data[return_cols], k, T)

    return PreparedData(
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
    )


def build_dataloaders(
    prepared: PreparedData,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(seed)

    def seed_worker(worker_id: int) -> None:
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    train_loader = DataLoader(
        dataset=PortfolioDataset(prepared.train_x, prepared.train_y),
        batch_size=batch_size,
        worker_init_fn=seed_worker,
        generator=generator,
        shuffle=shuffle,
    )

    val_loader = DataLoader(
        dataset=PortfolioDataset(prepared.val_x, prepared.val_y),
        batch_size=batch_size,
        worker_init_fn=seed_worker,
        generator=generator,
        shuffle=shuffle,
    )

    return train_loader, val_loader
