"""Download PhysioNet 2019 sepsis challenge training sets A and B (open access, CC BY 4.0).

    python scripts/download_data.py [--out data/raw]

About 315 MB in 40,336 small files. Files already downloaded are skipped.
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INDEX = "https://physionet.org/files/challenge-2019/1.0.0/training/training_set{s}/"
FILES = "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/training_set{s}/{name}"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            dest.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    for s in ("A", "B"):
        out = Path(args.out) / f"set{s}"
        out.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(INDEX.format(s=s), timeout=60) as r:
            names = sorted(set(re.findall(r"p\d+\.psv", r.read().decode())))
        print(f"set {s}: {len(names)} patients")
        with ThreadPoolExecutor(args.workers) as pool:
            urls = [FILES.format(s=s, name=n) for n in names]
            list(pool.map(fetch, urls, [out / n for n in names]))
    print("done")


if __name__ == "__main__":
    main()
