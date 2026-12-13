"""Replay one setting or run a self-contained example."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
from pathlib import Path
import numpy as np
from fcrl import predict

settings = json.loads(
    Path(__file__).with_name("fcrl").joinpath("settings.json").read_text()
)


def example():
    rng = np.random.default_rng(42)
    t = np.arange(144)[:, None]
    signal = np.sin(t / 12)
    y = signal + rng.normal(0, 0.25, (144, 3))
    C = signal[:, :, None] + rng.normal(0, 0.12, (144, 3, 4))
    H = np.broadcast_to([0.31, 0.43, 0.52, 0.35], C.shape)
    return C, H, y, np.ones_like(y, bool)


def load(path, cfg, steps):
    from fcrl.estimators import candidates

    with np.load(path, allow_pickle=False) as data:
        y = data["y"]
        valid = data["valid"].astype(bool)
        if y.ndim != 2 or valid.shape != y.shape:
            raise ValueError("Expected aligned time by node arrays")
        if "C" in data:
            if len(y) < steps:
                raise ValueError("Insufficient issued intervals")
            return data["C"][:steps], data["H"][:steps], y[:steps], valid[:steps]
        start = cfg["start"]
        end = start + steps
        if len(y) < end:
            raise ValueError("Include the complete history before the score window")
        y = y[:end].astype(np.float32)
        valid = valid[:end]
        if "residual" in data:
            r = data["residual"][:end].astype(np.float32)
            if r.shape != y.shape:
                raise ValueError("Residual shape mismatch")
            yhat = y - r
            w = cfg["warm"]
            y[:w], yhat[:w], valid[:w] = r[:w], 0, True
        else:
            yhat = data["yhat"][:end].astype(np.float32)
            if yhat.shape != y.shape:
                raise ValueError("Forecast shape mismatch")
        valid &= np.isfinite(y - yhat)
        y, yhat = y.astype(float), yhat.astype(float)
        C, H = candidates(y, yhat, valid, cfg)
        return C, H, y[start:], valid[start:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=list(settings), nargs="?")
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.setting:
        cfg = settings[args.setting]
        n = cfg["steps"] if args.steps is None else args.steps
        if not args.file or not 1 <= n <= cfg["steps"]:
            parser.error("Supply a file and a valid window length")
        C, H, y, v = load(args.file, cfg, n)
    else:
        if args.steps is not None:
            parser.error("--steps requires a setting and file")
        C, H, y, v = example()
    (lo, hi), log = predict(C, H, y, v)
    width = hi - lo
    score = width + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    covered = (lo <= y) & (y <= hi)
    print(
        f"{args.setting or 'Example'} | steps={len(y)} pairs={v.sum()} successful refits={sum(row['success'] for row in log)}/{len(log)}"
    )
    print(
        f"Winkler={score[v].mean():.9f} coverage={covered[v].mean():.2%} width={width[v].mean():.9f}"
    )


if __name__ == "__main__":
    main()
