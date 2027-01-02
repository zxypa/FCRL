"""Run a synthetic example or reproduce FCRL from point archives or candidate panels."""

import argparse
import csv
import json
import logging
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from fcrl import predict
from fcrl.core import METHODS
from fcrl.data import build, scoring_indices
from fcrl.evaluation import common_aci, metrics, paired_interval

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / "fcrl/settings.json").read_text("utf-8"))
PROTOCOLS = {"FT": "full", "DE": "development", "NE": "retrospective"}
CASES = {prefix + key[1:]: cfg for prefix in PROTOCOLS for key, cfg in SETTINGS.items()}


def example():
    """Generate reproducible, synthetic candidates around a known signal."""
    rng = np.random.default_rng(42)
    signal = np.sin(np.arange(144)[:, None] / 12)
    y = signal + rng.normal(0, 0.25, (144, 3))
    C = signal[:, :, None] + rng.normal(0, 0.12, (144, 3, 4))
    H = np.broadcast_to([0.31, 0.43, 0.52, 0.35], C.shape)
    return C, H, y, np.ones_like(y, bool), np.arange(len(y))


def inputs(case, args):
    if case == "example":
        return example()
    cfg = CASES[case]
    protocol = PROTOCOLS[case[:2]]
    if args.repo:
        return build(args.repo, cfg, protocol, args.exchange)
    with np.load(args.panels / f"{case}.npz", allow_pickle=False) as z:
        C, H, y, valid, idx = (z[k] for k in ("C", "H", "y", "valid", "idx"))
    expected = scoring_indices(cfg, protocol)
    if not np.array_equal(idx, expected) or y.shape != (len(expected), cfg["nodes"]):
        raise ValueError(f"{case} has the wrong window or node count")
    if valid.dtype != bool:
        raise ValueError(f"{case} requires a Boolean mask")
    return C, H, y, valid, idx


def evaluate(case, args):
    if case in CASES:
        cfg = CASES[case]
        label = f"{cfg['dataset'].title()} {cfg['model']} ({PROTOCOLS[case[:2]]})"
    else:
        label = "synthetic example"
    print(f"Running {case} | {label}", flush=True)
    C, H, y, valid, idx = inputs(case, args)
    endpoints, rows = {}, []
    for method in METHODS if args.ablation else ("FCRL",):
        native, log = predict(C, H, y, valid, method)
        if case == "example" and method == "FCRL":
            lo, hi = native[:, -1, 0]
            print(f"  Synthetic interval at step {idx[-1]}, node 0 = [{lo:.6f}, {hi:.6f}]")
        refits = sum(r["success"] for r in log)
        print(f"  {method}   steps={len(y)}   successful refits={refits}/{len(log)}")
        pairs = {"native": native}
        if args.aci:
            pairs["aci"] = common_aci(native, y, valid)
        for output, pair in pairs.items():
            name = method if output == "native" else "ACI_" + method
            endpoints[name] = pair
            m = metrics(pair, y, valid)
            print(f"    {output:6}  W={m['winkler']:.9f}  coverage={m['coverage']:.4%}  "
                  f"hits={m['hits']}/{m['n']}  width={m['width']:.9f}", flush=True)
            rows.append(dict(id=case, method=method, output=output, **m,
                             score_gain_pct="", ci_low_pct="", ci_high_pct="", width_gain_pct=""))

    if args.ablation:
        native = {r["method"]: r for r in rows if r["output"] == "native"}
        full, base = native["FCRL"], native["No-FB"]
        low, high = paired_interval(endpoints["FCRL"], endpoints["No-FB"], y, valid)
        full.update(score_gain_pct=100 * (1 - full["winkler"] / base["winkler"]),
                    ci_low_pct=low, ci_high_pct=high,
                    width_gain_pct=100 * (1 - full["width"] / base["width"]))
        print(f"  FCRL vs No-FB   W reduction={full['score_gain_pct']:.2f}%   "
              f"95% CI=[{low:.2f}, {high:.2f}]%   width reduction={full['width_gain_pct']:.2f}%")

    if args.out:
        # Preserve the original FCRL names for panel replay across releases.
        endpoints["native"] = endpoints.pop("FCRL")
        if args.aci:
            endpoints["aci"] = endpoints.pop("ACI_FCRL")
        with (args.out / f"{case}.npz").open("xb") as fh:
            np.savez_compressed(fh, C=C, H=H, y=y, valid=valid, idx=idx, **endpoints)
    return rows


def summarize(rows):
    """Compare full-test runs to published scores only after prediction."""
    full = [r for r in rows if r["id"].startswith("FT") and
            r["method"] == "FCRL" and r["output"] == "native"]
    if not full:
        return
    with (ROOT / "results/published_winkler.csv").open(encoding="utf-8") as fh:
        published = {r["id"]: r for r in csv.DictReader(fh)}
    ranks, gains = [], []
    for r in full:
        reference = published[r["id"]]
        scores = np.array([float(x) for key, x in reference.items() if key != "id"])
        w = r["winkler"]
        ranks.append(1 + (scores < w).sum() + 0.5 * (scores == w).sum())
        gains.append(100 * (1 - w / float(reference["ResCP"])))

    print(f"Full test   {len(full)} settings   {sum(r['n'] for r in full)} valid pairs")
    print(f"  Mean coverage={np.mean([r['coverage'] for r in full]):.2%}")
    if full[0]["score_gain_pct"] != "":
        print(f"  Mean reductions vs No-FB   W={np.mean([r['score_gain_pct'] for r in full]):.2f}%"
              f"   width={np.mean([r['width_gain_pct'] for r in full]):.2f}%")
    print(f"  Published comparisons   mean W reduction vs ResCP={np.mean(gains):.2f}%"
          f"   lowest W vs seven reported means={ranks.count(1)}/{len(full)}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("setting", nargs="?", help="example (default), all, or one ID such as FT08")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--repo", type=Path, help="Root of a trusted ResCP checkout")
    source.add_argument("--panels", type=Path, help="Directory of scored candidate panels")
    p.add_argument("--protocol", choices=[*PROTOCOLS.values(), "all"], help="Filter all (default full)")
    p.add_argument("--dataset", type=str.lower, choices=["solar", "beijing", "exchange", "elec"])
    p.add_argument("--model", type=str.lower, choices=["gru", "arima", "transformer"])
    p.add_argument("--exchange", type=Path, help="Local exchange_rate.txt.gz")
    p.add_argument("--ablation", action="store_true", help="Fit all five feedback variants")
    p.add_argument("--aci", action="store_true", help="Also evaluate the optional ACI controller")
    p.add_argument("--out", type=Path, help="Save panels, endpoints and metrics in a fresh directory")
    args = p.parse_args()
    filters = args.protocol or args.dataset or args.model
    setting = args.setting or ("all" if filters or args.repo or args.panels else "example")
    if setting == "all":
        protocol = args.protocol or "full"
        cases = [k for k, cfg in CASES.items()
                 if protocol in ("all", PROTOCOLS[k[:2]])
                 and (not args.dataset or args.dataset == cfg["dataset"])
                 and (not args.model or args.model == cfg["model"].lower())]
    elif setting in CASES or setting == "example":
        if filters:
            p.error("Use filters with all or omit the setting ID")
        cases = [setting]
    else:
        p.error("Expected example, all, FT01-FT12, DE01-DE12 or NE01-NE12")
    if setting == "example":
        if args.repo or args.panels or args.exchange:
            p.error("The synthetic example takes no data files")
    elif not (args.repo or args.panels):
        p.error("Supply --repo or --panels")
    if args.repo and any(CASES[k]["dataset"] == "exchange" for k in cases) and not args.exchange:
        p.error("Exchange requires --exchange")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for filename in ["metrics.csv", *(k + ".npz" for k in cases)]:
            if (args.out / filename).exists():
                p.error(f"{filename} already exists. Choose a fresh --out directory.")

    rows = []
    for case in cases:
        result = evaluate(case, args)
        if args.out:
            with (args.out / "metrics.csv").open("a" if rows else "x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=result[0])
                if not rows:
                    writer.writeheader()
                writer.writerows(result)
        rows.extend(result)
    summarize(rows)


if __name__ == "__main__":
    main()
