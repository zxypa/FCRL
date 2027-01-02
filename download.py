"""Fetch only the upstream files used by the benchmark and verify their SHA-256 digests."""

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

RESCP = ("https://raw.githubusercontent.com/RobertoNeglia/reservoir-conformal-prediction/"
         "1d8e560b77890ee1fc7acad591d33b7b3e4b694f/")
TSL = ("https://raw.githubusercontent.com/TorchSpatiotemporal/multivariate-time-series-data/"
       "7f402f185cc2435b5e66aed13a3b560ed142e023/exchange_rate/")
MANIFEST = Path(__file__).resolve().parent / "fcrl/sources.sha256"
FOLDERS = {"solar": "solar", "beijing": "air_quality", "elec": "elec_rome", "exchange": None}


def needed(name, dataset):
    if not dataset:
        return True
    if name.startswith("data/"):
        return name.split("/")[1] == FOLDERS[dataset]
    if "/logs/base/" in name:
        return f"/logs/base/{dataset}/" in name
    if name == "exchange_rate.txt.gz":
        return dataset == "exchange"
    return True


def fetch(item):
    digest, name = item
    exchange = name == "exchange_rate.txt.gz"
    dest = (Path("data") if exchange else Path("data/rescp")) / name
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for existing {dest}. Move it aside before retrying.")
        return
    url = (TSL if exchange else RESCP) + name
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise OSError(f"Checksum mismatch for {url}")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    with dest.open("xb") as stream:
        stream.write(data)
    print(f"Verified {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=FOLDERS, type=str.lower, help="Default: all datasets")
    args = parser.parse_args()
    files = [line.split("  ", 1) for line in MANIFEST.read_text("ascii").splitlines()]
    selected = [item for item in files if needed(item[1], args.dataset)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, selected))
    print(f"Ready to use {len(selected)} verified files in data/")
