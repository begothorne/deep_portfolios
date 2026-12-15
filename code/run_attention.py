from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from architectures import AttentionMLP
from classical_portfolios import create_strategy
from data_preprocessing import DEFAULT_TICKERS, build_dataloaders, read_data, split_transform_data
from evaluation import (
    evaluate_deep_models,
    pairwise_alpha,
    pairwise_newey_west,
    pairwise_pearson,
    plot_deep_only,
    plot_with_classical,
    save_table_bundle,
)
from training import LOSSES, TrainConfig, make_deterministic, select_device, train_model


def resolve_data_path(repo_root: Path) -> Path:
    candidates = [
        repo_root / "notebooks" / "data" / "portfolio_data.csv",
        repo_root / "financial_data" / "portfolio_data.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find portfolio_data.csv in notebooks/data or financial_data")


def main(seed: int = 42) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = repo_root / "results" / "attention"
    output_dir.mkdir(parents=True, exist_ok=True)

    make_deterministic(seed)

    config = TrainConfig(
        batch_size=32,
        num_epochs=100,
        learning_rate=1e-3,
        patience=50,
        window=20,
        horizon=1,
        l2_lambda=1e-3,
        optimizer_name="Adam",
        min_delta=1e-4,
        early_stopping=False,
        verbose=False,
    )

    data_path = resolve_data_path(repo_root)
    splits = read_data(str(data_path))
    prepared = split_transform_data(splits, DEFAULT_TICKERS, config.horizon, config.window)

    train_loader, val_loader = build_dataloaders(
        prepared=prepared,
        batch_size=config.batch_size,
        shuffle=True,
        seed=seed,
    )

    device = select_device()
    print(f"Using device: {device}")

    models: dict[str, AttentionMLP] = {}
    for loss in LOSSES:
        torch.manual_seed(seed)
        models[loss] = AttentionMLP(config.window, len(DEFAULT_TICKERS), y_dim=len(DEFAULT_TICKERS)).to(device)

    base_name = f"b{config.batch_size}_w{config.window}_e{config.num_epochs}"

    for idx, loss in enumerate(LOSSES, start=1):
        print(f"Training model {idx} ({loss}) of {len(LOSSES)}", flush=True)
        train_model(
            model=models[loss],
            train_data_loader=train_loader,
            val_data_loader=val_loader,
            savepath=str(output_dir / f"{base_name}_best_attention_{loss}.pt"),
            config=config,
            criterion=loss,
            experiment_name=f"Attention ({loss})",
            device=device,
        )

    deep_evals, port_ret, _ = evaluate_deep_models(
        models=models,
        losses=LOSSES,
        test_x=prepared.test_x,
        test_y=prepared.test_y,
        device=device,
    )

    plot_deep_only(
        losses=LOSSES,
        deep_evals=deep_evals,
        port_ret=port_ret,
        model_label="Attention",
        output_path=output_dir / f"{base_name}_simp_returns_attention",
    )

    y_pred_mv = create_strategy(prepared.train_x, prepared.test_x, history_t=config.window, method="min_variance")
    y_pred_md = create_strategy(prepared.train_x, prepared.test_x, history_t=config.window, method="maximum_diversification")

    port_ret_mv = np.sum(np.array(prepared.test_y) * np.array(y_pred_mv), axis=1)
    port_cumret_mv = np.cumsum(port_ret_mv)

    port_ret_md = np.sum(np.array(prepared.test_y) * np.array(y_pred_md), axis=1)
    port_cumret_md = np.cumsum(port_ret_md)

    evals = plot_with_classical(
        losses=LOSSES,
        deep_evals=deep_evals,
        port_ret=port_ret,
        port_cumret_mv=port_cumret_mv,
        port_cumret_md=port_cumret_md,
        model_label="Attention",
        output_path=output_dir / f"{base_name}_returns_attention",
    )

    df_evals = pd.DataFrame(evals).transpose()
    df_evals = df_evals.sort_values(by=["cumulative_ret", "annual_sharpe", "annual_ret"], ascending=False)
    df_evals.to_csv(output_dir / f"{base_name}_evals_attention.csv", index=True)
    (output_dir / f"{base_name}_evals_attention.tex").write_text(df_evals.round(4).to_latex(index=True))

    portfolios = dict(deep_evals)
    portfolios["benchmark"] = np.cumsum(port_ret)
    portfolios["max-div"] = port_cumret_md
    portfolios["min-var"] = port_cumret_mv

    pd.DataFrame(portfolios).to_csv(output_dir / f"{base_name}_attention_portfolios.csv", index=False)

    save_table_bundle(pairwise_newey_west(portfolios), output_dir / f"{base_name}_comparisons_attention")
    save_table_bundle(pairwise_pearson(portfolios), output_dir / f"{base_name}_correlations_attention")
    save_table_bundle(pairwise_alpha(portfolios), output_dir / f"{base_name}_alphas_attention")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Attention portfolio experiment.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    main(seed=parser.parse_args().seed)
