"""Read local ResCP benchmark files in their original units. No network access."""

from functools import lru_cache

import numpy as np
import pandas as pd

from .estimators import candidates


@lru_cache(maxsize=4)
def _targets(data, dataset, exchange):
    if dataset in ("solar", "beijing"):
        solar = dataset == "solar"
        folder = data / ("solar" if solar else "air_quality")
        cols = ["year", "month", "day", "hour"] + (["minute"] if solar else [])
        channel = "dhi" if solar else "PM10"
        values = {}
        # Match the benchmark's case-insensitive station order across platforms.
        paths = folder.glob("*.csv" if solar else "PRSA*.csv")
        for path in sorted(paths, key=lambda p: p.name.upper()):
            frame = pd.read_csv(path, usecols=cols + [channel])
            frame.index = pd.to_datetime(frame[cols])
            key = path.stem if solar else path.stem.split("_")[2]
            values[key] = frame[channel]
        if not values:
            raise FileNotFoundError(f"No station files in {folder}")
        target = pd.DataFrame(values)
        return target.resample("1h").nearest() if solar else target
    if dataset == "exchange":
        if exchange is None:
            raise ValueError("Supply --exchange pointing to exchange_rate.txt.gz")
        target = pd.read_csv(exchange, header=None)
        target.index = pd.date_range("1990-01-01", periods=len(target), freq="D")
        return target
    with np.load(data / "elec_rome" / "Elec_Rome.npz") as z:
        y = z["X"].reshape(-1)
    return pd.DataFrame({"consumption": y},
                        index=pd.date_range("2020-01-01", periods=len(y), freq="10min"))


def _aligned(path, key, targets, indices):
    frame = pd.read_hdf(path, key)
    frame.columns = frame.columns.get_level_values(0)
    if not (frame.columns.is_unique and set(frame.columns) == set(targets.columns)
            and frame.index.equals(targets.index[indices])):
        raise ValueError(f"Station or timestamp mismatch in {path} ({key})")
    return frame[targets.columns].to_numpy()


def window(cfg, retro):
    if retro:
        return cfg["retrospective"]
    start = cfg["first"] + cfg["start"]
    return start, start + cfg["steps"]


def prepare(repo, cfg, retro, exchange=None):
    """Return expert inputs and absolute scoring indices for one frozen point run."""
    src = repo / "reservoir_conformal_prediction" / cfg["run"]
    target = _targets(repo / "data", cfg["dataset"], exchange)
    if target.shape[1] != cfg["nodes"] or not target.index.is_unique:
        raise ValueError("Unexpected target dimensions or duplicate timestamps")
    start, stop = window(cfg, retro)
    first = start - 3200 if retro else cfg["first"]
    rows = slice(first, stop)
    with np.load(src / "indices.npz", allow_pickle=False) as indices:
        ix = indices["valid_input_indices"]
        if (not np.array_equal(ix, indices["valid_target_indices"])
                or not np.all(np.diff(ix) > 0) or ix[1] != cfg["first"]
                or ix[0] < 0 or ix[-1] >= len(target) or stop > len(target)):
            raise ValueError(f"Unexpected residual indices in {src}")
        path = src / "residuals.h5"
        raw = _aligned(path, "input", target, ix).astype(np.float32)
        mask = _aligned(path, "target_mask", target, ix).astype(bool)
        residuals = np.full(target.shape, np.nan, np.float32)
        valid = np.zeros(target.shape, bool)
        residuals[ix] = raw
        valid[ix] = mask & np.isfinite(raw)
        states = None
        if retro:
            from .encoding import retrospective_states

            states = retrospective_states(repo, cfg, indices, residuals, first, stop)
    y = target.ffill().iloc[rows].to_numpy(dtype=np.float32)
    r, v = residuals[rows], valid[rows]
    if not np.isfinite(y).all():
        raise ValueError("Non-finite target after forward filling")
    if retro:
        # Preserve the published retrospective mask, including the ARIMA series.
        # Column-major targets preserve the reduction order of the upstream tensors.
        y = np.asfortranarray(y, dtype=float)
        r = np.where(v, r, np.nan)
        f = y - np.nan_to_num(r.astype(float))
    else:
        if not np.isfinite(r).all():
            raise ValueError("Missing development residuals")
        f = y - r
        w = cfg["warm"]
        if cfg["dataset"] == "beijing":
            v &= target.iloc[rows].notna().to_numpy()
            # Carry the last genuinely observed level only for lag features.
            if not v[0].all():
                raise ValueError("The first Beijing row must be observed")
            last = np.maximum.accumulate(np.where(v, np.arange(len(v))[:, None], 0), axis=0)
            y = y[last, np.arange(y.shape[1])]
        else:
            v[:w] = True
        # Development uses a residual-only prefix before the level features start.
        # Keep the separate unmodified point stream for the scored period.
        y, f = y.astype(float), f.astype(float)
    return y, f, v, r.astype(float), states, np.arange(start, stop)


def build(repo, cfg, retro, exchange=None):
    """Decode archived forecasts once, then build candidates without refitting them."""
    y, f, v, r, states, idx = prepare(repo, cfg, retro, exchange)
    start = len(y) - len(idx)
    if not retro:
        w = cfg["warm"]
        y, f = y.copy(), f.copy()
        if cfg["dataset"] == "beijing":
            # Round-trip exactly as in the original single-precision point stream.
            r = (y.astype(np.float32) - f.astype(np.float32)).astype(float)
        y[:w] = np.where(v[:w], r[:w], 0.0)
        f[:w] = 0.0
    C, H = candidates(y, f, v, dict(cfg, start=start), states=states, residuals=r)
    return C, H, y[start:], v[start:], idx
