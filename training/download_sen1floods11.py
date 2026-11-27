"""Download the hand-labelled Sen1Floods11 subset (Sentinel-1 chips + water masks).

Source: Bonafilia et al., "Sen1Floods11", CVPR-W 2020, public GCS bucket
``gs://sen1floods11`` (CC BY 4.0). Only the official hand-labelled split is
fetched (446 chips of 512x512, ~600 MB).

Usage:
    .venv\\Scripts\\python.exe training\\download_sen1floods11.py --out datasets\\sen1floods11
"""

from __future__ import annotations

import argparse
import csv
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLITS = ["train", "valid", "test", "bolivia"]


def fetch(url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as fh:
        fh.write(response.read())
    tmp.replace(dest)
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("datasets/sen1floods11"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for split in SPLITS:
        url = f"{BASE}/splits/flood_handlabeled/flood_{split}_data.csv"
        text = urllib.request.urlopen(url, timeout=60).read().decode()
        (args.out / f"flood_{split}_data.csv").write_text(text)
        rows = [r for r in csv.reader(io.StringIO(text)) if r]
        print(f"{split}: {len(rows)} chips")
        for s1_name, label_name in rows:
            jobs.append((f"{BASE}/data/flood_events/HandLabeled/S1Hand/{s1_name}",
                         args.out / "S1Hand" / s1_name))
            jobs.append((f"{BASE}/data/flood_events/HandLabeled/LabelHand/{label_name}",
                         args.out / "LabelHand" / label_name))

    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for _ in pool.map(lambda job: fetch(*job), jobs):
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(jobs)} files", flush=True)
    print(f"Downloaded {done} files to {args.out.resolve()}")


if __name__ == "__main__":
    main()
