"""Cloud / shadow masks shared by the cloud_check tool and the land-cover model.

A brightness + whiteness heuristic: cloud is bright and nearly colourless,
shadow is very dark. It is a baseline (no trained cloud model), so callers
flag results that depend on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

CLOUD_BRIGHTNESS = 0.78
CLOUD_MAX_SPREAD = 0.12
SHADOW_BRIGHTNESS = 0.18


def masks_from_array(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (cloud, shadow) boolean masks for a (bands, H, W) array."""
    data = data.astype("float32")
    if data.shape[0] >= 3:
        rgb = data[:3]
        scale = 1.0 if np.nanmax(rgb) <= 1.0 else 255.0
        norm = rgb / scale
        brightness = norm.mean(axis=0)
        spread = np.max(norm, axis=0) - np.min(norm, axis=0)
        cloud = (brightness > CLOUD_BRIGHTNESS) & (spread < CLOUD_MAX_SPREAD)
        shadow = brightness < SHADOW_BRIGHTNESS
    else:
        gray = data[0]
        scale = 1.0 if np.nanmax(gray) <= 1.0 else 255.0
        norm = gray / scale
        cloud = norm > CLOUD_BRIGHTNESS
        shadow = norm < SHADOW_BRIGHTNESS
    return cloud, shadow


def cloud_mask(path: str | Path) -> np.ndarray:
    with rasterio.open(path) as dataset:
        return masks_from_array(dataset.read())[0]
