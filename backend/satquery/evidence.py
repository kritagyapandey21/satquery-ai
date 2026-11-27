"""Real PNG evidence layers generated from persisted rasters and masks."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image


def raster_bounds(path: Path) -> list[float]:
    with rasterio.open(path) as dataset:
        if dataset.crs and dataset.crs.to_epsg() != 4326:
            from rasterio.warp import transform_bounds

            bounds = transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds)
        else:
            bounds = dataset.bounds
    return [float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])]


def _stretch(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros(values.shape[:2], dtype=np.uint8)
    low, high = np.percentile(finite, (2, 98))
    if high <= low:
        high = low + 1.0
    scaled = np.clip((values - low) * 255.0 / (high - low), 0, 255)
    return scaled.astype(np.uint8)


def render_raster_png(path: Path, kind: str) -> bytes:
    with rasterio.open(path) as dataset:
        data = dataset.read().astype("float32")

    if kind == "sar":
        from .vlm_preprocess import to_db

        gray = _stretch(to_db(data[0]))
        image = Image.fromarray(gray, "L").convert("RGBA")
    else:
        if data.shape[0] >= 3:
            rgb = np.stack([_stretch(data[index]) for index in range(3)], axis=-1)
        else:
            gray = _stretch(data[0])
            rgb = np.repeat(gray[..., None], 3, axis=-1)
        image = Image.fromarray(rgb, "RGB").convert("RGBA")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render_mask_png(mask_path: Path, bounds_path: Path,
                    accent: tuple[int, int, int, int]) -> bytes:
    mask = np.asarray(Image.open(mask_path).convert("L"))
    if mask_path.suffix.lower() == ".png":
        pass

    with rasterio.open(bounds_path) as dataset:
        target_height, target_width = dataset.height, dataset.width
    if mask.shape != (target_height, target_width):
        mask_image = Image.fromarray(mask, "L").resize(
            (target_width, target_height), Image.Resampling.NEAREST
        )
        mask = np.asarray(mask_image)

    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    visible = mask > 0
    rgba[..., :3] = accent[:3]
    rgba[..., 3] = np.where(visible, accent[3], 0)
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
    return buffer.getvalue()
