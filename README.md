# FCRL

**Feedback-Guided Center and Scale Risk Learning for Time-Series Prediction Intervals**

Xiangyuan Zhu, Xin Peng, Xuchong Liu, Xin Su, Wei Zhao, Xianhong Wen  
Correspondence: [Xin Su](mailto:hnpacv@163.com)

FCRL constructs 90% prediction intervals around fixed one-step forecasts. It learns separate weights for the centers and half-widths of four residual intervals. The last observed level relative to the current median center provides a signed correction. Its magnitude and absolute errors at lags 1 and 24 inform the scale.

Every 48 steps, FCRL fits a regularized Winkler objective on up to 320 completed steps pooled across nodes. The miss penalty is 20 and the ridge coefficient is 0.1. Both weight vectors start at (1/3, 1/3, 1/3, 0), with zero feedback coefficients. An unsuccessful optimization retains the last coefficients. Incomplete candidates fall back to retrieval. Each observation becomes available after its interval is issued.

## Quick start

Use Python 3.12 in a fresh environment. Run from the repository root.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 on Windows or source .venv/bin/activate on Unix.
python -m pip install -r requirements.txt
python run.py
```

The deterministic example needs no downloads after installation. It scores 432 synthetic pairs and performs two refits. Expected Winkler score is approximately 1.01637.

## Reproduce the main experiment

The setting IDs below select the forecast run, reservoir parameters and zero-based score window in [settings.json](fcrl/settings.json). Use the same node order and chronological stream throughout.

1. Obtain the [ResCP repository](https://github.com/RobertoNeglia/reservoir-conformal-prediction) and follow its environment instructions separately. Solar, Beijing and Rome electricity data are under its data directory. The upstream loader obtains Exchange through tsl. Use the specified run under reservoir_conformal_prediction/logs/base with residuals.h5, indices.npz and config.yaml. No point-model training is required with matching caches.
2. In a local copy of the upstream sampling entry point run_RExCP_sampling.py, export the unscaled tensors immediately after loading target, residuals_input and mask_target, before sampling. Use the training portion of calib_indices after the upstream 10% validation split and sample offset. Skip its first entry. Preserve the source delay, align residual and mask columns to the dataset, and enable 0.5% / 99.5% residual clipping only for Beijing (append `+clip_residuals=True` to its command). For E07, insert the following inside the function and choose an absolute output location or locate the file in the upstream working directory.

```python
idx = calib_indices[1:][:1556]  # start + steps for E07
def panel(tensor):
    return tensor[idx, :, 0].detach().cpu().numpy()

np.savez("E07.npz", y=panel(y), residual=panel(residuals_input),
         valid=panel(mask) > 0)
return
```

3. In the upstream environment, use the sampling command for the matching model. For E07 run the following from reservoir_conformal_prediction.

```sh
python run_RExCP_sampling.py src_dir=logs/base/exchange/rnn/2025-08-25/14-38-06 dataset=exchange add_exogenous=False conformal_predictor=rexcp_sampling_exchange_rnn sampler=exchange_rnn
```

4. Place the exported file in data/ here and switch back to the FCRL environment.

```sh
python run.py E07 data/E07.npz --steps 96
python run.py E07 data/E07.npz
```

The first command scores 768 pairs with Winkler about 0.029335. The second scores all 556 steps. For another setting, change the run and dataset, use its dataset_model suffix (GRU uses rnn), export start + steps rows and substitute its ID and filename. The first warm rows use residuals as observations with zero forecasts. Subsequent forecasts equal target minus residual in float32. The remaining pre-score history trains the estimators. Fusion starts at the score boundary.

**Alternative inputs.** For an already prepared stream supply y, yhat and valid including that warm prefix. For fusion alone supply only the scored rows with y and valid shaped (time, nodes) and C and H shaped (time, nodes, 4) in linear, boosting, retrieval, forest order. Use nonnegative half-widths. The same command detects the format. In Python, `from fcrl import predict` exposes `(lo, hi), refits = predict(C, H, y, valid)`.

Exact replay depends on external cache availability, version, ordering and masks. Contact the corresponding author about unavailable inputs or alignment questions. Numerical libraries can affect optimizer tolerances. This package covers the main FCRL rows. Comparator runs, sensitivity studies and point-model training are outside its scope.

## Main results

The manuscript reports the lowest Winkler score in 11 of 12 settings. The table gives FCRL results from Table 2 in original units, including unscaled Exchange values. Coverage is the fraction of valid pairs inside the closed interval.

| ID | Dataset | Forecast | Pairs | Winkler | Coverage | Width |
|---|---|---|---:|---:|---:|---:|
| E01 | Solar | GRU | 30000 | 59.508364 | 92.02% | 35.948035 |
| E02 | Solar | ARIMA | 30000 | 86.409160 | 93.92% | 69.569285 |
| E03 | Solar | Transformer | 20000 | 122.538160 | 88.89% | 71.110784 |
| E04 | Beijing | GRU | 7118 | 96.995227 | 91.23% | 68.094808 |
| E05 | Beijing | ARIMA | 7200 | 55.743424 | 89.64% | 39.274496 |
| E06 | Beijing | Transformer | 4767 | 81.966536 | 89.39% | 52.587649 |
| E07 | Exchange | GRU | 4448 | 0.030994 | 93.32% | 0.023839 |
| E08 | Exchange | ARIMA | 4448 | 0.029198 | 93.17% | 0.022720 |
| E09 | Exchange | Transformer | 4448 | 0.033587 | 91.68% | 0.024376 |
| E10 | Elec | GRU | 1000 | 7.314256 | 88.70% | 4.866812 |
| E11 | Elec | ARIMA | 1000 | 7.121929 | 89.50% | 5.070578 |
| E12 | Elec | Transformer | 1000 | 6.824367 | 90.30% | 5.048795 |

## Citation

```bibtex
@unpublished{zhu_fcrl,
  title = {Feedback-Guided Center and Scale Risk Learning for Time-Series Prediction Intervals},
  author = {Zhu, Xiangyuan and Peng, Xin and Liu, Xuchong and Su, Xin and Zhao, Wei and Wen, Xianhong},
  note = {Manuscript}
}
```

## Third-party materials and licensing

The [ResCP implementation](https://github.com/RobertoNeglia/reservoir-conformal-prediction) by Neglia et al. supplies the external benchmark protocol and caches (code under MIT, copyright 2025 Roberto Neglia). For the original [SPCI implementation](https://github.com/hamrel-cxu/SPCI-code) by Xu and Xie, see its tutorial notebook. Our forest estimator implements the paper-specific configuration with uniform training weights. Use the upstream projects in separate environments for their own examples. Their default experiments may use different windows.

No upstream repository, dataset, checkpoint or forecast cache is bundled. Follow the respective data terms and software licenses. NumPy, SciPy and scikit-learn are separately installed BSD-licensed dependencies. The authors have yet to select a license for this code. No reuse license is granted here.

