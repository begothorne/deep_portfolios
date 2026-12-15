# Hyperparameters and Experiment Settings

This document records the defaults and hard-coded settings used by the shared
modules in `code/` and the current MLP and Attention experiment runners. The
runners explicitly set several `TrainConfig` fields, so their values take
precedence over the dataclass defaults shown below.

## Training configuration

[`TrainConfig`](./training.py) in [`training.py`](./training.py) has these defaults:

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `batch_size` | 32 | Samples per training and validation batch |
| `num_epochs` | 100 | Maximum training epochs |
| `learning_rate` | 0.001 | Optimizer learning rate |
| `patience` | 50 | Early-stopping patience, when enabled |
| `window` | 20 | Historical time steps in each input |
| `horizon` | 1 | Forward-return horizon in steps |
| `l2_lambda` | 0.001 | Optimizer weight decay |
| `benchmark_margin_fraction` | 0.05 | Margin for benchmark-relative loss functions |
| `optimizer_name` | `"Adam"` | Optimizer selector |
| `min_delta` | 0.0001 | Minimum validation-loss improvement for early stopping |
| `early_stopping` | `False` | Whether to stop early using validation loss |
| `verbose` | `False` | Whether to print per-epoch training progress |

Both [`run_mlp.py`](./run_mlp.py) and [`run_attention.py`](./run_attention.py) explicitly configure batch size 32,
100 epochs, learning rate 0.001, patience 50, window 20, horizon 1, weight
decay 0.001, optimizer `"Adam"`, minimum delta 0.0001, early stopping disabled,
and verbose output disabled. They use random seed 42 by default; `--seed`
overrides it.

The runner's active training behavior is therefore 100 epochs per model/loss
combination. The configured patience and minimum delta do not affect a run
while early stopping remains disabled.

## Data and minibatches

- `DEFAULT_TICKERS` in [`data_preprocessing.py`](./data_preprocessing.py) contains 20 assets.
- `read_data()` in [`data_preprocessing.py`](./data_preprocessing.py) uses observations through 2017 for training, 2018–2019 for
  validation, and 2020 plus 2022 onward for testing. 2021 is not included in
  those three splits.
- Inputs are rolling windows of length `window`; the target is the return
  `horizon` steps ahead.
- Both current runners request `shuffle=True` for their training and validation
  loaders. The other `DataLoader` defaults remain in effect, including
  `num_workers=0` and `drop_last=False`.
- `build_dataloaders()` in [`data_preprocessing.py`](./data_preprocessing.py) takes an explicit seed and uses it to seed its
  `torch.Generator`; its worker initializer derives worker seeds as
  `seed + worker_id`.

## Models

The current runners use one of the following models, with sequence length and
asset dimensions supplied from the data configuration:

- **MLP**: flatten the `window × asset_count` input; a linear projection to
  `asset_count` outputs, ReLU, then softmax over assets.
- **AttentionMLP**: input projection from one scalar per asset to
  `asset_count` features; learned time and asset embeddings initialized from a
  normal distribution with standard deviation 0.02; one temporal attention
  head and one asset attention head; residual LayerNorm blocks; scalar asset
  scores followed by softmax.
- The attention layers use PyTorch's default dropout of 0.0. LayerNorm uses
  its PyTorch default epsilon of `1e-5`.
- Portfolio outputs are softmax weights. The model constructors receive
  `y_dim=asset_count`; `AttentionMLP` requires this to equal its asset count.

Other reusable architectures are defined in [`architectures.py`](./architectures.py): `Attention`,
`MLPWithHiddenLayer` (hidden width 4), `SeqMLP` and `SeqLSTM` (LSTM hidden width
64), and the time-series attention models. They are not selected by the
current MLP and Attention runners.

## Losses and optimization

The runner evaluates these eight losses, in order:

`sharpe`, `sharpe_u`, `creturn`, `creturn_u`, `vol`, `vol_u`, `areturn`,
`areturn_u`.

The unsuffixed losses compare against an equal-weight benchmark. Their default
`margin_fraction` is 0.05; the `_u` losses have no benchmark margin. Portfolio
volatility uses population variance and stabilizer `epsilon = 1e-8`.
Loss statistics are computed per minibatch.

`get_optimizer()` in [`training.py`](./training.py) supports `"AdamW"` and `"SGD"`; any other name selects Adam.
The current runners select Adam and pass `l2_lambda` as `weight_decay`.
Other optimizer parameters use PyTorch defaults: Adam and AdamW use
`betas=(0.9, 0.999)` and `eps=1e-8`; SGD uses `momentum=0`, `dampening=0`, and
`nesterov=False`. The configured `l2_lambda` is passed as `weight_decay` for
all three choices (so AdamW's library weight-decay default is overridden).

The standalone `EarlyStopping` class in [`training.py`](./training.py) defaults to patience 5 and minimum delta
0.0. In the current training configuration it receives patience 50 and minimum
delta 0.0001, but is not activated.

## Evaluation and classical baselines

- Annualized return and volatility use 252 trading days per year.
- `report_metrics()` in [`evaluation.py`](./evaluation.py) uses NumPy's population standard deviation (`ddof=0`) and
  additive cumulative returns.
- The Newey–West comparison selects its default lag count as
  `floor(4 * (n / 100) ** (2 / 9))`; its test is two-sided by default.
- Classical strategies in [`classical_portfolios.py`](./classical_portfolios.py) use scikit-learn `ShrunkCovariance` with
  `shrinkage=0.1`, `store_precision=True`, and `assume_centered=False`, and use
  the configured input window as their history length.

## Runtime defaults

- `select_device()` in [`training.py`](./training.py) auto-selects Colab TPU when available, then CUDA, MPS, or
  CPU. A device can be requested with the `DEVICE` environment variable.
- The Colab wrappers default to GPU `L4`, session name `deep-portfolios`, and
  seed 42. CPU or TPU can be selected explicitly.

## Legacy notebook settings

The older portfolio and time-series notebooks use a window of 20 and a
one-step horizon. The older optimization notebooks use batch size 32, learning
rate 0.001, 1,000 epochs, and patience 500 in their training calls. Their
notebook-specific trainer selects Adam and uses a hard-coded early-stopping
minimum delta of 0.0001; it does not pass weight decay, so the optimizer uses
its default of 0. The time-series deep-learning notebook uses batch size 32,
learning rate 0.001, 100 epochs, and patience 10. The efficient-frontier
notebook uses batch size 32 and 100 epochs when referring to the saved models.
These are notebook-specific experiment settings, not defaults of the current
runners or `TrainConfig`.
