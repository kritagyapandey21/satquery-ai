"""Build a real-imagery demo GeoTIFF from EuroSAT test-split tiles.

Creates samples/real_mosaic_s2.tif: a 4x4 grid of 64x64 Sentinel-2 RGB tiles
with a known layout, so captions, presence answers and grounding boxes from
the trained land-cover model can be checked by eye. Tiles come from the
held-out test split used by training/train_landcover.py (same seed), so the
model never trained on them.

Usage:
    .venv\\Scripts\\python.exe samples\\make_real_mosaic.py --data datasets\\eurosat
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from train_landcover import CLASSES, find_root, stratified_split  # noqa: E402

LAYOUT = [
    ["Forest", "Forest", "River", "Residential"],
    ["Forest", "River", "Residential", "Residential"],
    ["River", "AnnualCrop", "AnnualCrop", "Industrial"],
    ["SeaLake", "SeaLake", "AnnualCrop", "Highway"],
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "eurosat")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = find_root(args.data)
    files, labels = [], []
    for index, name in enumerate(CLASSES):
        for path in sorted((root / name).glob("*.jpg")):
            files.append(path)
            labels.append(index)
    labels = np.asarray(labels)
    _, _, test_idx = stratified_split(labels, args.seed)
    pools = {name: [files[i] for i in test_idx if labels[i] == CLASSES.index(name)]
             for name in CLASSES}

    used: dict[str, int] = {}
    mosaic = np.zeros((256, 256, 3), dtype=np.uint8)
    for r, row in enumerate(LAYOUT):
        for c, name in enumerate(row):
            k = used.get(name, 0)
            used[name] = k + 1
            tile = np.asarray(Image.open(pools[name][k * 7]).convert("RGB"))
            mosaic[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = tile

    out = ROOT / "samples" / "real_mosaic_s2.tif"
    # 10 m pixels; placed near the other samples' area for the map view.
    transform = from_origin(78.0, 23.0, 10 / 111_320, 10 / 111_320)
    with rasterio.open(out, "w", driver="GTiff", height=256, width=256, count=3,
                       dtype="uint8", crs="EPSG:4326", transform=transform) as dst:
        dst.write(np.transpose(mosaic, (2, 0, 1)))
        dst.update_tags(SATQUERY_KIND="optical", SENSOR="Sentinel-2 (EuroSAT test tiles)")
    (ROOT / "samples" / "real_mosaic_s2.layout.json").write_text(
        json.dumps({"tile_px": 64, "layout": LAYOUT}, indent=2))
    preview = ROOT / "frontend" / "public" / "samples" / "real_mosaic_s2.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mosaic).save(preview)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
