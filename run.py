"""Run the FCRL example, one benchmark setting, or the full benchmark."""

import argparse
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from fcrl import predict
from fcrl.data import build, window
from fcrl.evaluation import common_aci, metrics

SETTINGS = json.loads((Path(__file__).parent / "fcrl/settings.json").read_text("utf-8"))
CASES = [group + key for group in "DN" for key in SETTINGS]


def example():
    rng = np.random.default_rng(42)
    signal = np.sin(np.arange(144)[:, None] / 12)
    y = signal + rng.normal(0, 0.25, (144, 3))
    C = signal[:, :, None] + rng.normal(0, 0.12, (144, 3, 4))
    H = np.broadcast_to([0.31, 0.43, 0.52, 0.35], C.shape)
    return C, H, y, np.ones_like(y, bool), np.arange(len(y))


def inputs(case, args):
    if case == "example":
        return example()
    cfg = SETTINGS[case[1:]]
    retro = case.startswith("N")
    if args.repo:
        return build(args.repo, cfg, retro, args.exchange)
    with np.load(args.panels / f"{case}.npz", allow_pickle=False) as z:
        C, H, y, valid, idx = (z[k] for k in ("C", "H", "y", "valid", "idx"))
    expected = np.arange(*window(cfg, retro))
    if not np.array_equal(idx, expected) or y.shape != (len(expected), cfg["nodes"]):
        raise ValueError(f"{case}: wrong window or node count")
    if valid.dtype != bool:
        raise ValueError(f"{case}: valid must be a Boolean mask")
    return C, H, y, valid, idx


def evaluate(case, args):
    C, H, y, valid, idx = inputs(case, args)
    native, log = predict(C, H, y, valid)
    aci = common_aci(native, y, valid)
    print(f"{case} | steps={len(y)} | refits={sum(r['success'] for r in log)}/{len(log)}")
    for label, pair in [("Native", native), ("Common ACI", aci)]:
        m = metrics(pair, y, valid)
        print(f"  {label:10}  W={m['winkler']:.9f}  coverage={m['coverage']:.4%}  "
              f"hits={m['hits']}/{m['n']}  width={m['width']:.9f}", flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / f"{case}.npz").open("xb") as fh:
            np.savez_compressed(fh, C=C, H=H, y=y, valid=valid, idx=idx,
                                native=native, aci=aci)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("setting", nargs="?", default="example", choices=["example", "all", *CASES])
    source = p.add_mutually_exclusive_group()
    source.add_argument("--repo", type=Path, help="Root of a trusted local ResCP checkout")
    source.add_argument("--panels", type=Path, help="Folder of scored four-expert panels")
    p.add_argument("--exchange", type=Path, help="Local exchange_rate.txt.gz")
    p.add_argument("--out", type=Path, help="Write new NPZ files without replacing existing files")
    args = p.parse_args()
    if args.setting != "example" and not (args.repo or args.panels):
        p.error("Supply --repo or --panels")
    cases = CASES if args.setting == "all" else [args.setting]
    if args.repo and any(k[1:] in ("E07", "E08", "E09") for k in cases) and not args.exchange:
        p.error("Exchange requires --exchange")
    for case in cases:
        if args.out and (args.out / f"{case}.npz").exists():
            p.error(f"Output already exists for {case}. Choose a fresh --out directory.")
        evaluate(case, args)


if __name__ == "__main__":
    main()
