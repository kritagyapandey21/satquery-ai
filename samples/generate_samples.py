"""Generate three small synthetic GeoTIFF cases for the SatQuery demo."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from PIL import Image


OUT = Path(__file__).resolve().parent
SIZE = 64
TRANSFORM = from_origin(78.0, 23.0, 0.001, 0.001)
CRS = "EPSG:4326"


def write_tif(path: Path, data: np.ndarray, kind: str) -> None:
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    with rasterio.open(
        path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2],
        count=data.shape[0], dtype=str(data.dtype), crs=CRS,
        transform=TRANSFORM,
        tags={"SATQUERY_KIND": kind},
    ) as dst:
        dst.write(data)


def flood_case() -> None:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    vv = 11.0 + (xx / SIZE) * 2.0
    vv[(xx < 24) & (yy > 34)] = -18.0
    write_tif(OUT / "flood_sar_20261123.tif", vv.astype("float32"), "SAR")

    optical = np.zeros((3, SIZE, SIZE), dtype="uint8")
    optical[0] = 55 + (xx * 2)
    optical[1] = 95 + (yy * 1)
    optical[2] = 45
    optical[:, 32:, :] = 245
    write_tif(OUT / "flood_optical_20261123.tif", optical, "OPTICAL")


def change_case() -> None:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    before = np.zeros((3, SIZE, SIZE), dtype="uint8")
    before[:] = 70
    before[:, xx > 24] = 110

    after = before.copy()
    after[:, 38:50, 20:44] = 180
    write_tif(OUT / "urban_before_20240115.tif", before, "OPTICAL")
    write_tif(OUT / "urban_after_20261115.tif", after, "OPTICAL")


def cloudy_case() -> None:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    optical = np.zeros((3, SIZE, SIZE), dtype="uint8")
    optical[:] = 70
    optical[:, 0:27, 18:52] = 248
    write_tif(OUT / "cloudy_optical_20261123.tif", optical, "OPTICAL")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    flood_case()
    change_case()
    cloudy_case()
    preview_dir = OUT.parent / "frontend" / "public" / "samples"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name in ("flood_optical", "flood_sar", "urban_before", "urban_after", "cloudy_optical"):
        tif = OUT / f"{name}_20261123.tif"
        if not tif.exists():
            tif = OUT / ("urban_before_20240115.tif" if name == "urban_before"
                         else "urban_after_20261115.tif")
        with rasterio.open(tif) as dataset:
            bands = dataset.read()
            if bands.shape[0] >= 3:
                rgb = bands[:3].transpose(1, 2, 0)
                low, high = np.percentile(rgb, (2, 98))
                rgb = np.clip((rgb - low) * 255 / max(high - low, 1), 0, 255)
                preview = Image.fromarray(rgb.astype("uint8"), "RGB")
            else:
                gray = bands[0]
                low, high = np.percentile(gray, (2, 98))
                gray = np.clip((gray - low) * 255 / max(high - low, 1), 0, 255)
                preview = Image.fromarray(gray.astype("uint8"), "L").convert("RGB")
            preview.save(preview_dir / f"{name}.png")
    print(f"Generated 5 synthetic rasters in {OUT}")


if __name__ == "__main__":
    main()
