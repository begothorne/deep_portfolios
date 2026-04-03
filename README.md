# deep_portfolios

Deep-learning portfolio optimization experiments comparing two model families:

- **MLP** allocation model
- **Attention-MLP** allocation model

Both pipelines optimize portfolio weights end-to-end under multiple objective functions (Sharpe, return, volatility, and annual return variants), and compare against classical baselines (minimum variance and maximum diversification).

## Repository layout

- [code](code): modular experiment code
	- [code/architectures.py](code/architectures.py): MLP and attention architectures
	- [code/data_preprocessing.py](code/data_preprocessing.py): data loading, splitting, windowing, loaders
	- [code/training.py](code/training.py): losses, optimization, deterministic training, training loop
	- [code/classical_portfolios.py](code/classical_portfolios.py): Min-Var and Max-Div strategies
	- [code/evaluation.py](code/evaluation.py): metrics, plots, statistical tests, table export
	- [code/run_mlp.py](code/run_mlp.py): full MLP experiment runner
	- [code/run_attention.py](code/run_attention.py): full Attention experiment runner
- [notebooks](notebooks): original research notebooks
- [notebooks/data](notebooks/data): sample input data (including `portfolio_data.csv`)

## What each runner does

Each runner executes the full workflow:

1. load and split portfolio return data
2. create rolling windows for supervised training
3. train one model per loss specification
4. evaluate on the test period
5. compare with classical portfolios
6. save plots, performance tables, and statistical test outputs

## Quick start

From the repository root:

- run MLP experiment: `python code/run_mlp.py`
- run Attention experiment: `python code/run_attention.py`

Results are written to:

- [results/mlp](results/mlp)
- [results/attention](results/attention)
