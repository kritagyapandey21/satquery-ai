"""Stream BigEarthNet v2.0 archives and keep only the selected patches.

The S1/S2 archives are single ~55-63 GB tar.gz files (split into parts), so we
stream them over HTTP and decode only the patches listed in patches.csv. No
large disk space is needed; each kept patch is written as a 448x448 PNG using
the same preprocessing as the app (backend/satquery/vlm_preprocess.py).

Usage (on Kaggle/Colab, ~30-60 min per sensor depending on bandwidth):
    python training/qwen/extract_patches.py --patches work/ben_subset/patches.csv \
        --sensor s2 --out work/images
    python training/qwen/extract_patches.py --patches work/ben_subset/patches.csv \
        --sensor s1 --out work/images

Writes  <out>/<patch_id>_s2.png  and  <out>/<patch_id>_s1.png  (named by S2 id
so both modalities share a key). Re-running skips patches already written.
Local archive parts can be given with --source instead of the HF mirror.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "satquery"))
from vlm_preprocess import optical_image, sar_image  # noqa: E402

HF = "https://huggingface.co/datasets/torchgeo/bigearthnet/resolve/main/V2"
SOURCES = {
    "s2": [f"{HF}/BigEarthNet-S2.tar.gzaa", f"{HF}/BigEarthNet-S2.tar.gzab"],
    "s1": [f"{HF}/BigEarthNet-S1.tar.gzaa", f"{HF}/BigEarthNet-S1.tar.gzab"],
}
BANDS = {"s2": ("B04", "B03", "B02"), "s1": ("VV", "VH")}


class ConcatStream(io.RawIOBase):
    """Read several URLs / files back-to-back as one byte stream."""

    def __init__(self, sources: list[str], max_bytes: int = 0) -> None:
        self.sources = list(sources)
        self.current = None
        self.read_total = 0
        self.max_bytes = max_bytes

    def readable(self) -> bool:
        return True

    def _next(self) -> bool:
        if not self.sources:
            return False
        source = self.sources.pop(0)
        print(f"  opening {source}", flush=True)
        if source.startswith("http"):
            request = urllib.request.Request(source, headers={"User-Agent": "satquery-extract"})
            self.current = urllib.request.urlopen(request, timeout=300)
        else:
            self.current = open(source, "rb")
        return True

    def readinto(self, buffer) -> int:
        if self.max_bytes and self.read_total >= self.max_bytes:
            return 0
        while True:
            if self.current is None and not self._next():
                return 0
            data = self.current.read(len(buffer))
            if data:
                buffer[:len(data)] = data
                self.read_total += len(data)
                return len(data)
            self.current.close()
            self.current = None


def read_tif(data: bytes) -> np.ndarray:
    from rasterio.io import MemoryFile

    with MemoryFile(data) as memfile, memfile.open() as dataset:
        return dataset.read(1).astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--sensor", choices=["s1", "s2"], required=True)
    parser.add_argument("--out", type=Path, default=Path("work/images"))
    parser.add_argument("--source", nargs="*", help="override archive part paths/URLs")
    parser.add_argument("--max-gb", type=float, default=0,
                        help="stop after reading this many compressed GB (testing)")
    parser.add_argument("--any", type=int, default=0,
                        help="testing: extract the first N patches regardless of list")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    key_col = "patch_id" if args.sensor == "s2" else "s1_name"
    wanted: dict[str, str] = {}  # archive folder name -> output stem (S2 patch id)
    with open(args.patches, newline="") as fh:
        for row in csv.DictReader(fh):
            out = args.out / f"{row['patch_id']}_{args.sensor}.png"
            if not out.exists():
                wanted[row[key_col]] = row["patch_id"]
    print(f"{len(wanted)} {args.sensor} patches still to extract")
    if not wanted and not args.any:
        return

    bands = BANDS[args.sensor]
    pending: dict[str, dict[str, np.ndarray]] = {}
    written, t0 = 0, time.time()
    stream = ConcatStream(args.source or SOURCES[args.sensor],
                          int(args.max_gb * 1024 ** 3))
    with tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".tif"):
                continue
            parts = member.name.split("/")
            folder = parts[-2]
            band = parts[-1][len(folder) + 1:-4]
            if args.any and folder not in wanted and len(wanted) < 10 ** 7:
                if written + len(pending) < args.any:
                    wanted[folder] = folder
            if folder not in wanted or band not in bands:
                continue
            pending.setdefault(folder, {})[band] = read_tif(tar.extractfile(member).read())
            if len(pending[folder]) == len(bands):
                arrays = pending.pop(folder)
                if args.sensor == "s2":
                    image = optical_image(arrays["B04"], arrays["B03"], arrays["B02"])
                else:
                    image = sar_image(arrays["VV"], arrays["VH"])
                image.save(args.out / f"{wanted.pop(folder)}_{args.sensor}.png")
                written += 1
                if written % 200 == 0:
                    gb = stream.read_total / 1024 ** 3
                    print(f"  {written} written, {len(wanted)} left, {gb:.1f} GB read, "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
                if not wanted or (args.any and written >= args.any):
                    break
    print(f"Done: {written} {args.sensor} images written; {len(wanted)} not found; "
          f"{stream.read_total / 1024 ** 3:.2f} GB read.")


if __name__ == "__main__":
    main()
