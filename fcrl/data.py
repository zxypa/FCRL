"""Read local ResCP benchmark files in their original units. No network access."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from .estimators import candidates


def _check_archive(repo, src):
    """Require the exact point streams before applying archive-specific rules."""
    manifest = Path(__file__).with_name("sources.sha256").read_text("ascii")
    hashes = {name: digest for digest, name in (row.split("  ", 1) for row in manifest.splitlines())}
    for path in (src / "indices.npz", src / "residuals.h5"):
        if sha256(path.read_bytes()).hexdigest() != hashes[path.relative_to(repo).as_posix()]:
            raise ValueError(f"Unexpected archive {path}. Check the pinned ResCP revision.")


@lru_cache(maxsize=4)
def _targets(data, dataset, exchange):
    import pandas as pd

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
    import pandas as pd

    frame = pd.read_hdf(path, key)
    frame.columns = frame.columns.get_level_values(0)
    if not (frame.columns.is_unique and set(frame.columns) == set(targets.columns)
            and frame.index.equals(targets.index[indices])):
        raise ValueError(f"Station or timestamp mismatch in {path} ({key})")
    return frame[targets.columns].to_numpy()


def scoring_indices(cfg, protocol):
    """Expected absolute indices for panel validation, with exclusive stops."""
    if protocol == "full":
        return np.concatenate([np.arange(a, b) for a, b in cfg["test_ranges"]])
    if protocol == "retrospective":
        return np.arange(*cfg["retrospective"])
    if protocol == "development":
        return cfg["first"] + cfg["start"] + np.arange(cfg["steps"])
    raise ValueError(f"Unknown protocol {protocol}")


def sampling_split(indices, shift):
    """Match the ResCP sampling filter for one-step windows.

    Both ends must exist in the residual archive. The sampled residual at
    the input index is the target here, even when the horizon index differs.
    """
    available = indices["valid_input_indices"]

    def retain(rows):
        return rows[np.isin(rows, available) & np.isin(rows + shift, available)]

    test = retain(indices["test_indices"])
    cal = np.setdiff1d(retain(indices["calib_indices"]), test)
    if not len(test) or not len(cal) or cal[-1] >= test[0]:
        raise ValueError("Invalid calibration and test split")
    history = available[(available >= cal[0]) & (available < test[0])][-3200:]
    return cal, history, test


def repair_initialization(residuals, levels, starts, shift, lag):
    """Replace anomalous ARIMA starts in both archived batches with persistence."""
    for start in starts:
        at = np.arange(start, start + shift)
        residuals[at] = levels[at] - levels[at - lag]


def prepare(repo, cfg, protocol, exchange=None):
    """Decode the fixed point stream before running any online estimator."""
    src = repo / "reservoir_conformal_prediction" / cfg["run"]
    _check_archive(repo, src)
    target = _targets(repo / "data", cfg["dataset"], exchange)
    if (target.shape[1] != cfg["nodes"] or not target.index.is_unique
            or not target.index.is_monotonic_increasing):
        raise ValueError("Unexpected target dimensions or timestamps")
    idx = scoring_indices(cfg, protocol)
    shift = 1 + cfg["delay"]
    with np.load(src / "indices.npz", allow_pickle=False) as indices:
        ix = indices["valid_input_indices"]
        if (not np.array_equal(ix, indices["valid_target_indices"])
                or not np.all(np.diff(ix) > 0) or ix[1] != cfg["first"]
                or ix[0] < 0 or ix[-1] >= len(target) or idx[-1] >= len(target)):
            raise ValueError(f"Unexpected residual indices in {src}")
        cal, history, test = sampling_split(indices, shift)
        starts = ix[[0, len(indices["calib_indices"])]]

    path = src / "residuals.h5"
    raw = _aligned(path, "input", target, ix).astype(np.float32)
    mask = _aligned(path, "target_mask", target, ix).astype(bool)
    residuals = np.full(target.shape, np.nan, np.float32)
    valid = np.zeros(target.shape, bool)
    residuals[ix] = raw
    valid[ix] = mask & np.isfinite(raw)
    levels = target.ffill().to_numpy(dtype=np.float32)
    states = None

    if protocol == "full":
        if not np.array_equal(idx, test) or not len(history):
            raise ValueError(f"Unexpected sampling grid in {src}")
        if not np.isfinite(raw).all() or not np.array_equal(raw, _aligned(path, "target", target, ix)):
            raise ValueError(f"Inconsistent input and target residuals in {src}")
        rows = np.concatenate([history, test])
        # Do not clip residuals using statistics of the entire test archive.
        valid &= target.notna().to_numpy()
        if "repair_lag" in cfg:
            repair_initialization(residuals, levels, starts, shift, cfg["repair_lag"])
    elif protocol == "retrospective":
        # The historical comparison retains the archive mask, including NE05.
        rows = np.arange(idx[0] - 3200, idx[-1] + 1)
    else:
        rows = np.arange(cfg["first"], idx[-1] + 1)

    y, r, v = levels[rows], residuals[rows], valid[rows]
    if not np.isfinite(y).all():
        raise ValueError("Non-finite target after forward filling")
    if protocol != "development":
        from .encoding import encode

        states = encode(repo, cfg, cal, residuals, rows, idx[0])
        # Keep the frozen float64 subtraction and column-major reduction order.
        y = np.asfortranarray(y, dtype=float)
        if protocol == "retrospective":
            r = np.where(v, r, np.nan)
        r = np.asfortranarray(r, dtype=float)
        f = y - np.nan_to_num(r)
    else:
        if not np.isfinite(r).all():
            raise ValueError("Missing development residuals")
        f = y - r
        w = cfg["warm"]
        if cfg["dataset"] == "beijing":
            v &= target.iloc[rows].notna().to_numpy()
            if not v[0].all():
                raise ValueError("The first Beijing row must be observed")
            last = np.maximum.accumulate(np.where(v, np.arange(len(v))[:, None], 0), axis=0)
            y = y[last, np.arange(y.shape[1])]
            r = y - f
        else:
            v[:w] = True
        # The development history starts with a residual-only prefix.
        y[:w] = np.where(v[:w], r[:w], 0.0)
        f[:w] = 0.0
        y, f, r = y.astype(float), f.astype(float), r.astype(float)
    return y, f, v, r, states, idx


def build(repo, cfg, protocol, exchange=None):
    """Return the scored panel only. Start feedback afresh at its first row."""
    y, f, v, r, states, idx = prepare(repo, cfg, protocol, exchange)
    start = len(y) - len(idx)
    C, H = candidates(y, f, v, dict(cfg, start=start), states=states, residuals=r)
    return C, H, y[start:], v[start:], idx
