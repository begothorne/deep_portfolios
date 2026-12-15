# Deep Portfolios

Deep-learning portfolio optimization experiments comparing two model families:

- **MLP** allocation model
- **Attention-MLP** allocation model

Both pipelines optimize portfolio weights end-to-end under multiple objective functions (Sharpe, return, volatility, and annual return variants), and compare against classical baselines (minimum variance and maximum diversification).

## Repository layout

- [code](code): modular experiment code
	- [code/architectures.py](code/architectures.py): shared MLP, factorized temporal/asset attention, and time-series architectures
	- [code/data_preprocessing.py](code/data_preprocessing.py): data loading, splitting, windowing, loaders
	- [code/ss_loss_functions.py](code/ss_loss_functions.py): self-supervised portfolio loss functions
	- [code/u_loss_functions.py](code/u_loss_functions.py): unsupervised portfolio loss functions
	- [code/LossFunctions.md](code/LossFunctions.md): equations, sign conventions, and loss hyperparameters
	- [code/HyperParams.md](code/HyperParams.md): shared defaults and experiment-specific parameter values
	- [code/training.py](code/training.py): optimization, deterministic training, training loop, loss factory
	- [code/classical_portfolios.py](code/classical_portfolios.py): Min-Var and Max-Div strategies
	- [code/evaluation.py](code/evaluation.py): metrics, plots, statistical tests, table export
	- [code/run_mlp.py](code/run_mlp.py): full MLP experiment runner
	- [code/run_attention.py](code/run_attention.py): full Attention experiment runner
- [notebooks](notebooks): research notebooks that import shared implementations from `code`, alongside notebook-specific analyses
- [notebooks/data](notebooks/data): sample input data (including `portfolio_data.csv`)
- [tests](tests): focused unit tests for loss-function behavior
- [colab](colab): remote execution scripts for Google Colab via Colab CLI
	- [colab/run_colab.sh](colab/run_colab.sh): Bash orchestrator for provisioning GPU instances, syncing workspace, running experiments, and retrieving results
	- [colab/run_colab.py](colab/run_colab.py): Python orchestrator and Colab entrypoint

## What each runner does

Each runner executes the full workflow:

1. load and split portfolio return data
2. create rolling windows for supervised training
3. train one model per loss specification
4. evaluate on the test period
5. compare with classical portfolios
6. save plots, performance tables, and statistical test outputs

`AttentionMLP` applies factorized attention across each sample's time window and
assets, independently of other samples in a batch. Evaluation CSVs retain full
precision; the LaTeX summary tables are rounded to four decimal places.

## Quick start

### Local execution

From the repository root:

- run MLP experiment: `python code/run_mlp.py` (default seed: 42)
- run Attention experiment: `python code/run_attention.py` (default seed: 42)
- override the seed: `python code/run_mlp.py --seed 123`

Results are written to:

- [results/mlp](results/mlp)
- [results/attention](results/attention)

### Tests

With the project's Python environment and PyTorch available, run the focused
unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The loss regression tests cover portfolio-return aggregation, objective signs,
benchmark hinges and margins, finite values and gradients, input-shape
validation, and loss-factory configuration.

### Loss functions

All losses first sum weighted asset returns across assets to form one portfolio
return per batch sample. The `_u` losses optimize the portfolio metric directly;
the unsuffixed losses compare the model with an equal-weight benchmark using a
margin hinge. `creturn` maximizes the sum of batch portfolio returns using the
evaluator's additive cumulative-return convention; `areturn` maximizes their
average. `sharpe` maximizes the batch Sharpe ratio, while `vol` minimizes
portfolio volatility. The default benchmark margin is `0.05` and can be changed
through `TrainConfig.benchmark_margin_fraction`. Return and volatility margins
are based on benchmark volatility; `creturn` compares cumulative excess while
`areturn` compares average excess against that margin. See
[code/LossFunctions.md](code/LossFunctions.md) for the equations and details.

### Device support

In automatic mode, `select_device()` checks devices in this order:

- **TPU** (`tpu`): Colab TPU runtimes (for example, `v5e1` or `v6e1`), using PyTorch's `torch_tpu` backend. TPU selection is restricted to Colab.
- **NVIDIA GPU** (`cuda`): CUDA-capable GPUs, including Colab GPU runtimes such as T4, L4, or A100 when available to the account.
- **Apple GPU** (`mps`): Apple Silicon Macs, for local runs only.
- **CPU** (`cpu`): fallback when no supported accelerator is available; can also be explicitly requested.

The `DEVICE` environment variable can request `tpu`, `cuda`, `mps`, or `cpu`; TPU is only considered in a Colab environment.

The Colab CLI wrappers accept `--gpu <type>`, `--tpu <variant>`, or `--cpu`. Runtime availability and entitlement are controlled by Colab and may differ between CLI and browser sessions.

### Remote execution on Google Colab via CLI

The CLI scripts provision a runtime, transfer the repository, run the experiment, download results, and stop the session by default:

```bash
# TPU
./colab/run_colab.sh --tpu v5e1 --experiment mlp

# NVIDIA GPU or CPU
./colab/run_colab.sh --gpu L4 --experiment attention
./colab/run_colab.sh --cpu --experiment mlp
./colab/run_colab.sh --gpu L4 --experiment attention --seed 123

# Enable verbose Colab CLI logging (off by default)
./colab/run_colab.sh --verbose --tpu v5e1 --experiment mlp
```

Equivalent Python entrypoint:
```bash
python colab/run_colab.py --tpu v5e1 --experiment mlp
python colab/run_colab.py --gpu L4 --experiment attention
python colab/run_colab.py --gpu L4 --experiment attention --seed 123
```

The Colab wrappers default to seed `42`; downloaded ZIP files and extracted
folders include the seed in their names.

Other useful options are available on both runners:

- `--keep`: leave the Colab session running after the experiment.
- `--no-download`: skip downloading the result archive.
- `--status`, `--url`, `--stop`: check, print the browser URL for, or stop the named session.
- `--verbose` / `-v`: enable extended Colab CLI debug logging; concise logging is the default.

The downloaded ZIP archives and Colab session logs go under `experiments/`.
Each archive is extracted into a sibling directory named after the ZIP (without
the `.zip` extension), preserving the archive's internal `results/` directory.

### Colab CLI vs. browser with prepaid compute units

Use the browser for GPU runs when the CLI cannot allocate a GPU for your account. These are the observed outcomes for the account used to test this workflow, not a guarantee of current Colab availability:

| Runtime | Colab CLI | Colab browser | Suggested path |
|---|---|---|---|
| GPU (L4, T4, or A100) with prepaid compute units | GPU allocation requests returned HTTP 503 in the observed attempts, despite available compute units. The cause was not confirmed. | GPU allocation succeeded in the observed browser run using prepaid compute units. | Prefer the browser for GPU runs on this account; check current availability before assuming the CLI will fail or succeed. |
| TPU (`v5e1`) | Provisioned successfully in the observed CLI run. | Available when offered by the runtime selector. | CLI is suitable for script-driven TPU runs; browser is also an option. |
| CPU | Provisioned successfully in the observed CLI run. | Available in the runtime selector. | Use the CLI for straightforward, repeatable CPU runs. |

This comparison does not establish that a monthly subscription is required for CLI GPU access. Colab may change account eligibility and runtime availability over time.

### Run an experiment in the Colab browser

Choose the hardware in Colab's **Runtime → Change runtime type** menu, then open a notebook and run these cells. Select an available GPU (for example, L4), TPU, or CPU in the runtime settings. The browser may offer runtime options that the CLI cannot currently allocate for your account.

```python
# Clone the repository into the runtime.
!git clone https://github.com/begothorne/deep_portfolios.git /content/deep_portfolios
%cd /content/deep_portfolios

# Run either experiment.
!python code/run_mlp.py
# Or:
# !python code/run_attention.py

# Bundle and download the generated results.
!zip -r /content/results.zip results/
from google.colab import files
files.download("/content/results.zip")
```

For a TPU runtime, the code selects `torch.device("tpu")` when the Colab TPU backend is available. If the runtime does not have the backend installed, install Google's PyTorch TPU package in a cell before running the experiment:
```python
!pip install torch_tpu
```
