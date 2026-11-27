"""Image preprocessing shared by Qwen2-VL fine-tuning and app inference.

Matches the project report:
* Optical: B04, B03, B02 as R, G, B; 2nd-98th percentile stretch; 448x448.
* SAR: VV as R, VH as G, VV-VH as B (in dB); same stretch and size.

Only numpy + Pillow are required here (rasterio only for ``render_raster``),
so the training scripts can import this file on a GPU notebook as-is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

VLM_SIZE = 448


def stretch(band: np.ndarray) -> np.ndarray:
    band = band.astype("float32")
    finite = band[np.isfinite(band)]
    if finite.size == 0:
        return np.zeros(band.shape, dtype=np.uint8)
    low, high = np.percentile(finite, (2, 98))
    if high <= low:
        high = low + 1.0
    out = (np.nan_to_num(band, nan=low) - low) * 255.0 / (high - low)
    return np.clip(out, 0, 255).astype(np.uint8)


def is_db(band: np.ndarray) -> bool:
    """True if SAR values are already in decibels.

    Linear backscatter (power) is never negative, while dB data always contains
    negative values (water and most land are below 0 dB). A previous rule
    ("99th percentile > 5 means linear") misread bright urban dB scenes, where
    corner reflectors exceed +5 dB, and converted them twice.
    """
    finite = band[np.isfinite(band)]
    return bool(finite.size) and bool((finite < 0).any())


def to_db(band: np.ndarray) -> np.ndarray:
    band = band.astype("float32")
    if is_db(band) or not np.isfinite(band).any():
        return band
    return 10 * np.log10(np.maximum(band, 1e-6))


def optical_image(red: np.ndarray, green: np.ndarray, blue: np.ndarray,
                  size: int = VLM_SIZE) -> Image.Image:
    rgb = np.stack([stretch(red), stretch(green), stretch(blue)], axis=-1)
    return Image.fromarray(rgb, "RGB").resize((size, size), Image.Resampling.BICUBIC)


def sar_image(vv: np.ndarray, vh: np.ndarray | None,
              size: int = VLM_SIZE) -> Image.Image:
    vv_db = to_db(vv)
    vh_db = to_db(vh) if vh is not None else vv_db - 6.0
    rgb = np.stack([stretch(vv_db), stretch(vh_db), stretch(vv_db - vh_db)], axis=-1)
    return Image.fromarray(rgb, "RGB").resize((size, size), Image.Resampling.BICUBIC)


def render_raster(path: str | Path, size: int = VLM_SIZE) -> tuple[Image.Image, str]:
    """Render an app GeoTIFF exactly as training images were rendered.

    Returns (image, modality). PNG/JPEG inputs are passed through resized.
    """
    path = Path(path)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        with Image.open(path) as image:
            return image.convert("RGB").resize((size, size)), "optical"
    import rasterio

    with rasterio.open(path) as dataset:
        data = dataset.read().astype("float32")
        nodata = dataset.nodata
        descriptions = [str(d or "").upper() for d in dataset.descriptions]
    if nodata is not None:
        data[data == nodata] = np.nan
    if data.shape[0] >= 3 and not {"VV", "VH"} & set(descriptions):
        return optical_image(data[0], data[1], data[2], size), "optical"
    vh = data[1] if data.shape[0] >= 2 else None
    return sar_image(data[0], vh, size), "sar"
