from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import ShrunkCovariance


def infer_cov_matrix(data: np.ndarray) -> ShrunkCovariance:
    return ShrunkCovariance().fit(data)


def max_diversification_weights(data: np.ndarray, cov_matrix: ShrunkCovariance, tdata: np.ndarray | None) -> np.ndarray:
    data_df = pd.DataFrame(data)
    cov = cov_matrix.covariance_
    inv_cov = np.linalg.inv(cov)

    if tdata is None:
        vol_vector = np.array(data_df.std())
    else:
        tdata_df = pd.DataFrame(tdata)
        vol_vector = np.array(tdata_df.std())

    vol_vector = vol_vector.reshape(len(vol_vector), 1)

    numerator = np.dot(inv_cov, vol_vector).reshape(len(vol_vector),)
    denominator = np.dot(np.dot(vol_vector.T, inv_cov), vol_vector)[0]
    weights = numerator / denominator
    weights = weights * vol_vector.reshape(vol_vector.shape[0],)
    return weights


def min_variance_weights(data: np.ndarray, cov_matrix: ShrunkCovariance) -> np.ndarray:
    data_df = pd.DataFrame(data)
    _, dim = data_df.shape
    cov = cov_matrix.covariance_
    inv_cov = np.linalg.inv(cov)

    one_vector = np.ones(dim).reshape(dim, 1)
    numerator = np.dot(inv_cov, one_vector).reshape(dim,)
    denominator = np.dot(np.dot(one_vector.T, inv_cov), one_vector)[0]

    return numerator / denominator


def create_strategy(train_data: np.ndarray, test_data: np.ndarray, history_t: int, method: str) -> np.ndarray:
    train_data = np.sum(train_data, axis=1)
    test_data = np.sum(test_data, axis=1)

    all_weights = []
    cov_matrix = infer_cov_matrix(train_data)

    for i in range(history_t, len(test_data) + history_t):
        state = test_data[i - history_t : i]
        if method == "maximum_diversification":
            weights = max_diversification_weights(state, cov_matrix, tdata=None)
        elif method == "maximum_diversification_static":
            weights = max_diversification_weights(state, cov_matrix, tdata=train_data)
        elif method == "min_variance":
            weights = min_variance_weights(state, cov_matrix)
        else:
            raise ValueError(f"Unsupported method: {method}")
        all_weights.append(weights)

    all_weights = np.array(all_weights)
    all_weights[0] = 0
    all_weights[-1] = 0
    return all_weights
