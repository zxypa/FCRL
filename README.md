# FCRL

**Feedback-Guided Center and Scale Risk Learning for Time-Series Prediction Intervals**

FCRL builds 90% prediction intervals around fixed point forecasts. Four residual estimators supply candidate intervals. FCRL learns separate center and half-width weights by minimizing a regularized Winkler score. The previous observation relative to the median candidate center guides a signed shift. Its distance from the current median center and absolute errors at lags 1 and 24 inform the half-width.

## Quick start

Use an activated Python 3.12 environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py
```

The second command runs a deterministic example using synthetic candidate intervals. It needs no external files. Expect 432 valid pairs, two refits and Winkler scores of about 1.016375 (Native) and 1.030046 (Common ACI). The benchmark uses CPU execution. PyTorch is needed only when rebuilding the retrospective reservoir states.

## Reproduce the benchmark

Use a trusted local copy of [ResCP](https://github.com/RobertoNeglia/reservoir-conformal-prediction). The commands below assume the following layout. Change the two input paths to match your machine.

```text
parent/
  FCRL/                               # this repository
  reservoir-conformal-prediction/
    data/{solar,air_quality,elec_rome}/
    reservoir_conformal_prediction/
      logs/base/                      # archived point runs
      src/torch_reservoir_computing/reservoir.py
  exchange_rate.txt.gz
```

- **Solar, Beijing and Elec** use ResCP's station CSVs and Rome load archive. Solar uses hourly DHI, Beijing uses hourly PM10 and Elec uses ten-minute ACEA load.
- **Exchange** uses the [eight-series daily file from the TSL benchmark](https://github.com/TorchSpatiotemporal/multivariate-time-series-data/blob/master/exchange_rate/exchange_rate.txt.gz?raw=true). Keep the file compressed and preserve the column order.
- **Point forecasts** come from the runs in [settings.json](fcrl/settings.json). Each run needs its original `indices.npz` and `residuals.h5`. The configuration fixes the corresponding run, delay and reservoir parameters. Retrospective reconstruction loads the reservoir class directly from the local ResCP source. No upstream code edits, point training or checkpoint loading are required. If the exact archives are unavailable, request them from the authors.

```sh
python run.py DE05 --repo ../reservoir-conformal-prediction
python run.py all --repo ../reservoir-conformal-prediction --exchange ../exchange_rate.txt.gz --out outputs
python run.py all --panels outputs
```

The first command reconstructs Beijing ARIMA. The second rebuilds four experts in all 24 settings. This is the expensive step. The third refits FCRL and recalculates both evaluations from saved candidates. Replace `all` with any table ID to run one setting. Use a fresh output directory for new results. The runner refuses to replace an existing output file.

### Inputs and timing

**D** denotes the 12 development windows. **N** denotes 12 retrospective windows from the same source–forecaster pairs, each with 3,200 preceding steps for the experts. For example, E05 in the configuration supplies DE05 and NE05. Indices are zero-based, with an exclusive stop. The development scoring window begins at `first + start`. The retrospective bounds are in `retrospective`. The `delay` field sets the archive index offset. The observation cutoff of a fitted point predictor can differ from this offset.

[Data preparation](fcrl/data.py) matches node names, timestamps and source indices. It recovers the archived forecast once as target minus the original, unclipped residual. Within the development history, the first `warm` rows initialize the estimators with residuals. Beijing development uses the intersection of the source mask and the observed PM10 mask. Forward-filled levels can supply lag features. DE05 excludes 103 imputed targets, leaving 7,097 scored pairs. NE05 follows the retrospective benchmark mask, which retains 18 filled values.

For target time *t*, the archived GRU and Transformer use observations through *t*−1 on Solar and Beijing, *t*−8 on Exchange and *t*−7 on Elec. The usual cutoffs inferred for ARIMA are *t*−1, *t*−1, *t*−8 and *t*−14, respectively. The interval estimators use the supplied forecast and observations through *t*−1. The label at *t* becomes available after issuance. Each step is a new one-step prediction. The windows evaluate fixed archived forecasts and do not establish independence from upstream model selection.

### Candidate panels and evaluation

Each `--out` file is named after its setting. To supply your own aligned panel, provide these arrays in a NumPy NPZ file. Include only the scored rows in chronological order.

| Key | Shape | Contents |
|---|---|---|
| `idx` | (T,) | Absolute target indices for this setting |
| `y`, `valid` | (T, N) | Targets in original units and a Boolean scoring mask |
| `C`, `H` | (T, N, 4) | Centers and nonnegative half-widths in linear quantile, quantile boosting, reservoir retrieval and quantile forest order |

The runner also saves `native` and `aci`, each shaped (2, T, N), lower endpoint first. Panel replay ignores these saved endpoints. In Python, `from fcrl import predict` exposes `(lo, hi), log = predict(C, H, y, valid)`.

**Native** uses the [frozen fit](fcrl/core.py). Both weight vectors start at (1/3, 1/3, 1/3, 0) with zero feedback coefficients. Every 48 steps FCRL refits on up to 320 completed steps pooled across nodes, with ridge coefficient 0.1. A failed fit retains the last parameters. Incomplete candidates fall back to retrieval.

**Common ACI** keeps the center fixed and rescales the native half-width. [The controller](fcrl/evaluation.py) starts at 0.1. It scores all of the first 48 steps at the original width and updates the level after every step with valid observations. Thereafter it uses up to 320 past steps of valid absolute errors divided by native half-widths above 1e−12. Among *n* ratios, the rank is ceil((*n* + 1)(1 − α)), clipped to [1, *n*]. An empty pool leaves the width unchanged. The update adds 0.01 times (0.1 − valid-node miss fraction) and clips α to [0.001, 0.999].

## Main results

W is mean width plus 20 times the mean distance outside the interval. Coverage counts both endpoints. Width is the mean full interval length. Each row averages over valid time–node pairs. Values use **original units**. Multiply Exchange W by 1,000 for comparison with Table 1A. Small numerical differences can arise across numerical libraries.

### Development windows

| ID | Dataset | Model | Pairs | Native W | Cov. | Width | ACI W | Cov. | Width |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| DE01 | Solar | GRU | 30,000 | 59.508364 | 92.02% | 35.948035 | 60.311716 | 89.92% | 32.929057 |
| DE02 | Solar | ARIMA | 30,000 | 86.409160 | 93.92% | 69.569285 | 87.621719 | 90.04% | 65.334620 |
| DE03 | Solar | Transformer | 20,000 | 122.538160 | 88.89% | 71.110784 | 125.868258 | 90.28% | 80.509037 |
| DE04 | Beijing | GRU | 7,118 | 103.180713 | 91.28% | 69.142294 | 102.639255 | 90.69% | 68.272231 |
| DE05 | Beijing | ARIMA | 7,097 | 59.220827 | 89.53% | 39.735009 | 59.260856 | 89.70% | 40.978626 |
| DE06 | Beijing | Transformer | 4,767 | 102.815912 | 89.53% | 54.622536 | 102.090853 | 89.43% | 59.065170 |
| DE07 | Exchange | GRU | 4,448 | 0.030994 | 93.32% | 0.023839 | 0.030380 | 89.52% | 0.022895 |
| DE08 | Exchange | ARIMA | 4,448 | 0.029198 | 93.17% | 0.022720 | 0.028913 | 90.33% | 0.020581 |
| DE09 | Exchange | Transformer | 4,448 | 0.033587 | 91.68% | 0.024376 | 0.034392 | 89.16% | 0.026735 |
| DE10 | Elec | GRU | 1,000 | 7.314256 | 88.70% | 4.866812 | 7.395651 | 90.10% | 5.170644 |
| DE11 | Elec | ARIMA | 1,000 | 7.121929 | 89.50% | 5.070578 | 7.113219 | 90.40% | 5.187228 |
| DE12 | Elec | Transformer | 1,000 | 6.824367 | 90.30% | 5.048795 | 6.898825 | 90.10% | 4.997722 |

115,326 valid pairs. Equal-weight mean coverage across settings is 90.99% for Native and 89.97% for Common ACI.

### Retrospective windows

| ID | Dataset | Model | Pairs | Native W | Cov. | Width | ACI W | Cov. | Width |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| NE01 | Solar | GRU | 24,000 | 48.819395 | 91.68% | 28.545137 | 49.219271 | 90.01% | 26.916489 |
| NE02 | Solar | ARIMA | 24,000 | 64.440808 | 91.54% | 46.818661 | 65.015066 | 89.78% | 46.066192 |
| NE03 | Solar | Transformer | 24,000 | 41.876294 | 90.36% | 28.658218 | 42.325389 | 89.89% | 29.218289 |
| NE04 | Beijing | GRU | 5,742 | 100.561944 | 90.67% | 61.366894 | 100.675068 | 90.02% | 60.285528 |
| NE05 | Beijing | ARIMA | 5,760 | 99.619271 | 91.15% | 61.838305 | 99.826542 | 89.93% | 59.022367 |
| NE06 | Beijing | Transformer | 5,742 | 99.167181 | 90.40% | 59.469739 | 99.480808 | 90.25% | 60.069318 |
| NE07 | Exchange | GRU | 1,920 | 0.018217 | 91.61% | 0.013963 | 0.018341 | 89.11% | 0.013523 |
| NE08 | Exchange | ARIMA | 1,920 | 0.017786 | 91.15% | 0.013736 | 0.018076 | 88.85% | 0.012852 |
| NE09 | Exchange | Transformer | 1,920 | 0.022637 | 89.01% | 0.014793 | 0.023139 | 90.21% | 0.015979 |
| NE10 | Elec | GRU | 480 | 6.384613 | 87.08% | 4.559256 | 6.485870 | 90.62% | 5.572728 |
| NE11 | Elec | ARIMA | 480 | 6.694080 | 90.42% | 5.244308 | 6.827335 | 90.21% | 5.569606 |
| NE12 | Elec | Transformer | 480 | 6.419426 | 88.12% | 5.009233 | 6.426256 | 90.62% | 5.507584 |

96,444 valid pairs. Equal-weight mean coverage across settings is 90.27% for Native and 89.96% for Common ACI.

## References and licensing

- Neglia, Cini, Bronstein and Bianchi. [ResCP: Reservoir Conformal Prediction for Time Series Forecasting](https://arxiv.org/abs/2510.05060), ICLR 2026. The external ResCP code is MIT-licensed, © 2025 Roberto Neglia.
- Xu and Xie. [Sequential Predictive Conformal Inference for Time Series](https://github.com/hamrel-cxu/SPCI-code), ICML 2023. The quantile forest here uses the paper's benchmark settings.
- Gibbs and Candès. Adaptive Conformal Inference Under Distribution Shift, NeurIPS 2021.

Please cite the FCRL paper above when reporting these results. Data, forecast archives and third-party software remain subject to their respective terms. This repository does not redistribute them. The authors have not specified a separate reuse license for FCRL.
