# Time Series Interval Prediction via Observation Feedback and Risk Minimization

**Feedback-Guided Center and Scale Risk Learning (FCRL)** is a post-processing method for time series prediction intervals. This repository accompanies the submitted manuscript.

## Overview

When residual estimators share a point forecast, their intervals may all shift in the same direction. A convex average cannot move the center beyond the range of those candidates. FCRL uses the latest observation to correct the center. The size of this discrepancy and past errors guide the half-width. FCRL learns both adjustments jointly from completed forecasts.

This code reproduces the full-test FCRL results and feedback ablations in Tables 1 and 2 and the shorter development and retrospective windows. Point forecasts stay fixed throughout.

## Method

For each target, the four candidate intervals give vectors of centers $C_t=(L_t+U_t)/2$ and half-widths $H_t=(U_t-L_t)/2$. Suppressing the node index, let $M_t$ denote the median of the four centers and $e_t=y_t-M_t$. At issuance, compute

$$
\Delta_t=y_{t-1}-M_t,\qquad
G_t=(|e_{t-1}|, |\Delta_t|, |e_{t-24}|)^\top.
$$

The predicted interval is $[c_t-h_t,c_t+h_t]$, where

$$
c_t=C_t^\top a+d\Delta_t,\qquad h_t=H_t^\top b+G_t^\top g.
$$

Every 48 steps, [the solver](fcrl/core.py) pools valid, complete time–node pairs from the preceding 320 steps and minimizes

$$
\frac{1}{s}\operatorname{mean}\left[2h+20\max(0,|y-c|-h)\right]
+0.1\lVert\theta-\theta_0\rVert_2^2.
$$

Here $s$ is the mean candidate half-width in the fit window, floored at $10^{-10}$. The center weights $a$ lie on the simplex, $b,g$ are nonnegative and $-1\le d\le 1$. Both weight vectors start at $(1/3,1/3,1/3,0)$ with zero feedback coefficients. SLSQP starts from the previous parameters and retains them on failure. The forest enters the median immediately. Its initial weight is zero.

**Timing.** Each step is a new one-step interval. Lag 1 means the previous retained row, possibly earlier than the preceding clock tick. Missing feedback terms are zero. A label enters history only after its own interval is issued. The feedback features change at every step even when the weights are fixed. Incomplete candidates trigger the retrieval interval and are excluded from fitting.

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

## Reproducing the experiments

To run all 12 full tests and ablations, fetch the remaining data and run

```sh
python download.py
python run.py all --repo data/rescp --exchange data/exchange_rate.txt.gz --ablation --out outputs/full
```

The runner processes settings sequentially on CPU. Allow several hours for all four [candidate estimators](fcrl/estimators.py). Linear quantile regression and quantile boosting refit every 48 and 128 steps. Reservoir retrieval queries a growing pool of complete past rows at every step. The quantile forest uses ten residual lags and 50 trees and refits every 192 steps.

IDs follow the order GRU, ARIMA, Transformer within Solar (01–03), Beijing (04–06), Exchange (07–09) and Elec (10–12). Select one ID or filter by `--dataset`, `--model` or both.

| Protocol | IDs | Scoring window |
|---|---|---|
| `full` (default) | FT01–FT12 | Filtered ResCP sampling grid in the nominal final 20%. Up to 3,200 preceding calibration rows initialize the candidates. |
| `development` | DE01–DE12 | Earlier 400–1,000-step windows used to choose the shared hyperparameters. A residual-only prefix initializes the estimators. |
| `retrospective` | NE01–NE12 | Short windows inside the test period. Each uses 3,200 preceding steps and scores 240 steps on Exchange or 480 elsewhere. |

For example, run the two Beijing ARIMA windows or repeat the Exchange ablation from saved candidates.

```sh
python run.py DE05 --repo data/rescp --out outputs/dev
python run.py NE05 --repo data/rescp --out outputs/retro
python run.py FT07 --panels outputs/exchange --ablation --out outputs/ablation
```

Use `all --protocol development` or `all --protocol retrospective` with the same input options as the complete benchmark for each set of 12. All three protocols start fusion at the first scored row and include the first 48 steps. Each window has its own history. The shorter runs cannot be recovered by slicing full-test predictions.

### Alignment and masks

[Data preparation](fcrl/data.py) recovers the fixed point forecast once as the target minus the archived, unclipped residual. The full test retains an archive test index $i$ when both $i$ and $i+1+\mathrm{delay}$ have residuals. It scores $i$ and preserves gaps. The encoder uses calibration training statistics only. Feedback lags and refit periods count retained rows. Point input cutoffs and ARIMA repair lags use absolute source indices.

- The nominal neural point input cutoffs for Solar, Beijing, Exchange and Elec are $t-1,t-1,t-8,t-7$. The regular ARIMA cutoffs inferred from the archive are $t-1,t-1,t-8,t-14$. Interval issuance can use later observations through $t-1$. The archives do not establish independence from upstream model selection.
- Full-test scoring intersects the archive mask with observed targets and finite residuals. Beijing uses forward-filled levels for lag features and no whole-sample clipping. FT05 excludes 1,324 imputed targets. DE05 excludes 103. NE05 keeps 18 filled targets under its historical mask. Empty rows retain their place in the clock.
- Two archived ARIMA runs have anomalous initial forecasts. In both the calibration and point-test batches, FT08 replaces the first eight forecasts with $y_{t-8}$ and FT11 replaces the first seven with $y_{t-14}$. Residuals are recomputed before encoding. These repairs are specific to the full test. The short runs retain their original histories.

### Ablations and outputs

`--ablation` fits **No-FB** (neither correction), **Signed** (center only), **Magnitude** (half-width only), **Anchor-G** (previous level as a fifth convex center with the same magnitude features) and **FCRL** on identical candidates and masks. The 95% interval for score reduction against No-FB uses 2,000 paired bootstrap samples of 48-step blocks, including the final partial block, with all nodes together and seed 42.

The paper reports the native intervals. `--aci` additionally evaluates [adaptive conformal calibration](fcrl/evaluation.py) as a separate output. Use a fresh `--out` directory for each command.

- `metrics.csv` contains per-setting valid counts, hits, coverage, mean width and mean Winkler score. The native FCRL ablation row also records reductions and confidence bounds in percent.
- Each `<ID>.npz` contains absolute indices `idx` of shape (T,), targets `y` and Boolean mask `valid` of shape (T, N), and `C`, `H` of shape (T, N, 4) in linear, boosting, retrieval, forest order. The `native` endpoints have shape (2, T, N), lower first. Additional keys hold the selected comparisons.
- `--panels` reads only `idx`, `y`, `valid`, `C` and `H` and refits the model. It checks dimensions, mask type and indices. The caller is responsible for panel provenance. For other time series, call `from fcrl import predict` and then `(lo, hi), log = predict(C, H, y, valid)`.

## Reference results

At 90% nominal coverage, the 12 full tests contain **1,152,026** valid time–node pairs. Coverage includes both endpoints. Width is the full interval length. The Winkler score adds 20 times the distance outside the interval to its width. Each setting averages over valid pairs in original units. CSV coverage is a fraction. Table 1 reports $100(\mathrm{coverage}-0.90)$ in percentage points. Multiply Exchange widths and scores by 1,000 for the manuscript tables.

| Full test | Pairs | Coverage | Width | Winkler |
|---|---:|---:|---:|---:|
| Solar · GRU | 261,600 | 92.74% | 59.96662 | 95.62513 |
| Beijing · GRU | 82,493 | 90.37% | 62.63124 | 98.09433 |
| Exchange · GRU | 11,784 | 90.21% | 0.011970 | 0.018087 |
| Elec · GRU | 27,461 | 89.23% | 4.53090 | 7.65548 |

[Reference results](results/reference_results.csv) give the native manuscript runs and historical short-window FCRL results. Averaging the 12 full tests equally gives **90.24% coverage**. Relative to No-FB, mean score and width decrease by **13.10%** and **13.72%**. Each reduction is computed as $100(1-m_{\mathrm{FCRL}}/m_{\mathrm{reference}})$ per setting before averaging. Numerical libraries can affect solver trajectories.

The [seven published sets of scores](results/published_winkler.csv) come from [Neglia et al., Table 1](https://arxiv.org/html/2510.05060v3#S3.T1), with RNN labeled GRU and ACEA labeled Elec. FCRL has the lowest score in **9 of 12** comparisons and averages **23.68%** below the reported ResCP scores. These are descriptive comparisons to rounded literature means. We did not rerun the published baselines. Histories and scoring grids can differ. Three Beijing runs and two ARIMA runs on other datasets also differ in input or mask handling.

The delay intervention, training-history comparisons and external datasets in Tables 3–5 use separate experiments outside this release.

## Acknowledgments

- Neglia, Cini, Bronstein and Bianchi. [ResCP: Reservoir Conformal Prediction for Time Series Forecasting](https://arxiv.org/abs/2510.05060v3). The external reservoir implementation is [MIT-licensed](https://github.com/RobertoNeglia/reservoir-conformal-prediction/blob/1d8e560b77890ee1fc7acad591d33b7b3e4b694f/LICENSE), © 2025 Roberto Neglia.
- Xu and Xie. [Sequential Predictive Conformal Inference for Time Series](https://github.com/hamrel-cxu/SPCI-code), ICML 2023. The quantile forest follows the benchmark settings.
- Gibbs and Candès. Adaptive Conformal Inference Under Distribution Shift, NeurIPS 2021.

Data, prediction archives and third-party code remain subject to their respective terms. This repository does not redistribute them. No separate reuse license has been specified for FCRL.
