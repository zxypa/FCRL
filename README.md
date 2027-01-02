# Time Series Interval Prediction via Observation Feedback and Risk Minimization

**Feedback-Guided Center and Scale Risk Learning (FCRL)** is a post-processing method for time series prediction intervals. This repository accompanies the submitted manuscript.

## Installation and quick start

Use a fresh **Python 3.12** environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python run.py
```

This deterministic synthetic example uses only NumPy and SciPy. It prints an interval and scores 432 pairs with two refits. Expect coverage **89.12%**, mean width **0.804229** and Winkler score **1.016375**. Run `python -m unittest discover -s tests` for the timing, optimization and scoring checks.

## Data preparation

Install the benchmark dependencies and run Exchange with GRU on the full test set.

```sh
python -m pip install -r requirements-benchmark.txt
python download.py --dataset exchange
python run.py --dataset exchange --model GRU --repo data/rescp --exchange data/exchange_rate.txt.gz --out outputs/exchange
```

[download.py](download.py) downloads the selected files directly from [ResCP](https://github.com/RobertoNeglia/reservoir-conformal-prediction/tree/1d8e560b77890ee1fc7acad591d33b7b3e4b694f) and the [multivariate time series archive](https://github.com/TorchSpatiotemporal/multivariate-time-series-data/blob/7f402f185cc2435b5e66aed13a3b560ed142e023/exchange_rate/exchange_rate.txt.gz). It verifies [SHA-256 checksums](fcrl/sources.sha256) and reuses matching files. Omit `--dataset` to fetch all four datasets. Data and upstream source code stay local.

You can also supply a trusted checkout of the linked ResCP revision via `--repo`. The code reads the following files relative to that directory.

- `data/solar/*.csv`, `data/air_quality/PRSA*.csv` and `data/elec_rome/Elec_Rome.npz` supply hourly DHI, hourly PM10 and ten-minute Rome electricity load. Pass the compressed eight-series daily Exchange file separately with `--exchange`.
- `reservoir_conformal_prediction/logs/base/` contains the point runs listed in [settings.json](fcrl/settings.json). Each needs its original `indices.npz` and `residuals.h5`. The loader checks these files and aligns nodes and timestamps.
- `reservoir_conformal_prediction/src/torch_reservoir_computing/reservoir.py` supplies the encoder for full and retrospective runs. The code rebuilds reservoir states from residuals. It requires no model checkpoints.


## Acknowledgments

- Neglia, Cini, Bronstein and Bianchi. [ResCP: Reservoir Conformal Prediction for Time Series Forecasting](https://arxiv.org/abs/2510.05060v3). The comparison scores in [published_winkler.csv](results/published_winkler.csv) are reported means from [Table 1](https://arxiv.org/html/2510.05060v3#S3.T1). The external reservoir implementation is [MIT-licensed](https://github.com/RobertoNeglia/reservoir-conformal-prediction/blob/1d8e560b77890ee1fc7acad591d33b7b3e4b694f/LICENSE), © 2025 Roberto Neglia.
- Xu and Xie. [Sequential Predictive Conformal Inference for Time Series](https://github.com/hamrel-cxu/SPCI-code), ICML 2023. The quantile forest follows the benchmark settings.
- Gibbs and Candès. Adaptive Conformal Inference Under Distribution Shift, NeurIPS 2021.

Data, prediction archives and third-party code remain subject to their respective terms. This repository does not redistribute them. No separate reuse license has been specified for FCRL.
