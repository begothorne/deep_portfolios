from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from scipy.stats import linregress


def report_metrics(ret: np.ndarray) -> dict[str, float]:
    return {
        "annual_ret": np.mean(ret) * 252,
        "annual_std": np.std(ret) * np.sqrt(252),
        "annual_sharpe": (np.mean(ret) / np.std(ret)) * np.sqrt(252),
        "cumulative_ret": np.cumsum(ret)[-1],
    }


def evaluate_deep_models(
    models: dict[str, torch.nn.Module],
    losses: list[str],
    test_x: np.ndarray,
    test_y: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    x_test = torch.from_numpy(test_x.astype(np.float32))

    ret = np.array(test_y)
    port_ret = np.mean(ret, axis=1)
    port_cumret = np.cumsum(port_ret)

    deep_evals: dict[str, np.ndarray] = {}
    for loss in losses:
        models[loss].eval()
        with torch.no_grad():
            y_pred_test = models[loss](x_test.to(device))
        y_pred = y_pred_test.detach().cpu().numpy()
        port_ret_y = np.array(test_y) * np.array(y_pred)
        port_ret_y = np.sum(port_ret_y, axis=1)
        port_cumret_y = np.cumsum(port_ret_y)
        deep_evals[loss] = port_cumret_y

    return deep_evals, port_ret, port_cumret


def plot_deep_only(
    losses: list[str],
    deep_evals: dict[str, np.ndarray],
    port_ret: np.ndarray,
    model_label: str,
    output_path: Path,
) -> None:
    cmap = plt.get_cmap("tab20", len(losses))
    plt.figure(figsize=(16, 8))
    plt.plot(port_ret.cumsum(), label=f"SR = {report_metrics(port_ret)['annual_sharpe']:.2f} -- Benchmark", color="r")

    for loss in losses:
        series = deep_evals[loss]
        sr = report_metrics(np.diff(series))["annual_sharpe"]
        plt.plot(series, label=f"SR = {sr:.2f} -- {model_label} ({loss})", color=cmap(losses.index(loss)))

    plt.xlabel(f"Time ({len(port_ret)} trading days)")
    plt.ylabel("Cumulative return")
    plt.title("Predicted Returns on Test Set per Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path.with_suffix(".png"), bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.show()


def plot_with_classical(
    losses: list[str],
    deep_evals: dict[str, np.ndarray],
    port_ret: np.ndarray,
    port_cumret_mv: np.ndarray,
    port_cumret_md: np.ndarray,
    model_label: str,
    output_path: Path,
) -> dict[str, dict[str, float]]:
    evals: dict[str, dict[str, float]] = {}

    cmap = plt.get_cmap("tab20", len(losses))
    plt.figure(figsize=(16, 8))

    benchmark_cum = np.cumsum(port_ret)
    plt.plot(benchmark_cum, label=f"SR = {report_metrics(port_ret)['annual_sharpe']:.2f} -- Benchmark", color="r")
    plt.plot(port_cumret_mv, label=f"SR = {report_metrics(np.diff(port_cumret_mv))['annual_sharpe']:.2f} -- Min Var", color="b")
    plt.plot(port_cumret_md, label=f"SR = {report_metrics(np.diff(port_cumret_md))['annual_sharpe']:.2f} -- Max Div", color="y")

    evals["Benchmark"] = report_metrics(port_ret)
    evals["Min Var"] = report_metrics(np.diff(port_cumret_mv))
    evals["Max Div"] = report_metrics(np.diff(port_cumret_md))

    for loss in losses:
        series = deep_evals[loss]
        sr = report_metrics(np.diff(series))["annual_sharpe"]
        plt.plot(series, label=f"SR = {sr:.2f} -- {model_label} ({loss})", color=cmap(losses.index(loss)))
        evals[f"{model_label}_{loss}"] = report_metrics(np.diff(series))

    plt.xlabel(f"Time ({len(port_ret)} trading days)")
    plt.ylabel("Cumulative return")
    plt.title("Predicted Returns on Test Set per Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path.with_suffix(".png"), bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.show()

    return evals


def diff_corr2(x: np.ndarray, y: np.ndarray, max_lags: int | None = None, one_sided: bool = False) -> tuple[float, float]:
    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) != len(y):
        raise ValueError("Series must have the same length")

    d = x - y
    t = len(d)
    d_bar = d.mean()

    if max_lags is None:
        max_lags = int(np.floor(4 * (t / 100) ** (2 / 9)))

    u = d - d_bar
    gamma0 = np.mean(u * u)
    lrv = gamma0

    for lag in range(1, max_lags + 1):
        weight = 1.0 - lag / (max_lags + 1.0)
        gamma = np.mean(u[lag:] * u[:-lag])
        lrv += 2.0 * weight * gamma

    se = np.sqrt(lrv / t)
    t_stat = d_bar / se

    if one_sided:
        p_value = 1.0 - stats.norm.cdf(t_stat)
    else:
        p_value = 2.0 * (1.0 - stats.norm.cdf(abs(t_stat)))

    return t_stat, p_value


def pairwise_newey_west(portfolios: dict[str, np.ndarray]) -> pd.DataFrame:
    comparisons = {}
    for key1, v1 in portfolios.items():
        row = {}
        for key2, v2 in portfolios.items():
            if key1 == key2:
                score = np.nan
            else:
                score, _ = diff_corr2(v1, v2)
            row[key2] = score
        comparisons[key1] = row
    return pd.DataFrame(comparisons)


def pairwise_pearson(portfolios: dict[str, np.ndarray]) -> pd.DataFrame:
    correlations = {}
    for key1, v1 in portfolios.items():
        row = {}
        for key2, v2 in portfolios.items():
            if key1 == key2:
                score = np.nan
            else:
                score = stats.pearsonr(v1, v2).statistic
            row[key2] = score
        correlations[key1] = row
    return pd.DataFrame(correlations)


def pairwise_alpha(portfolios: dict[str, np.ndarray]) -> pd.DataFrame:
    alphas = {}
    for key1, v1 in portfolios.items():
        row = {}
        for key2, v2 in portfolios.items():
            if key1 == key2:
                score = np.nan
            else:
                score = linregress(v1, v2).slope
            row[key2] = score
        alphas[key1] = row
    return pd.DataFrame(alphas)


def save_table_bundle(df: pd.DataFrame, out_base: Path) -> None:
    df.to_csv(out_base.with_suffix(".csv"), index=True)
    out_base.with_suffix(".tex").write_text(df.round(2).to_latex(index=True, float_format="{:.2f}".format))
