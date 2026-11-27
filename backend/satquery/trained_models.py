"""Inference wrappers for the models trained in ``training/``.

* ``LandCoverClassifier``: ResNet-18 fine-tuned on EuroSAT (Sentinel-2 RGB).
  Rasters are split into 64x64 tiles (EuroSAT's patch size) so the model yields
  a per-tile land-cover map that supports presence, area and grounding answers.
* ``SarWaterSegmenter``: SmallUNet trained on Sen1Floods11 (Sentinel-1 VV/VH).

Both load lazily and are cached. If torch or the weight files are missing,
``available()`` returns False and the app falls back to the demo baselines.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio

TILE = 64
MAX_GRID = 32  # at most 32x32 tiles per image; larger rasters are downsampled

# Per-band colour statistics of EuroSAT RGB (2,000 images, 200 per class). Scenes from
# other sources (e.g. Sentinel-2 "visual" true colour over India) are brighter and
# lower-contrast; matching their statistics to these removes most of that domain gap
# (central Patna: 62% "permanent crop" -> 62% residential).
EUROSAT_MEAN = np.array([86.71, 96.54, 103.56])
EUROSAT_STD = np.array([50.83, 34.26, 29.22])
MATCH_MIN_TILES = 4  # only scene-sized images have meaningful scene statistics


def match_eurosat_colour(rgb: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray:
    """Match per-band mean/std of an (H, W, 3) uint8 image to EuroSAT's."""
    pixels = rgb.reshape(-1, 3).astype("float32")
    if exclude is not None and (~exclude).sum() > 100:
        pixels = pixels[~exclude.reshape(-1)]
    mean, std = pixels.mean(axis=0), np.maximum(pixels.std(axis=0), 1.0)
    out = (rgb.astype("float32") - mean) / std * EUROSAT_STD + EUROSAT_MEAN
    return np.clip(out, 0, 255).astype(np.uint8)

FRIENDLY = {
    "AnnualCrop": "annual cropland",
    "Forest": "forest",
    "HerbaceousVegetation": "herbaceous vegetation",
    "Highway": "highway / major road",
    "Industrial": "industrial buildings",
    "Pasture": "pasture",
    "PermanentCrop": "permanent crops (orchards, vineyards)",
    "Residential": "residential buildings",
    "River": "river",
    "SeaLake": "sea or lake water",
}

# Keyword -> EuroSAT classes; the first matching group wins (most specific first).
CLASS_GROUPS: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    ("river", ("river", "stream", "canal"), ("River",)),
    ("sea or lake", ("lake", "sea", "reservoir", "pond", "coast", "ocean"), ("SeaLake",)),
    ("water", ("water", "flood", "inundat", "wet"), ("River", "SeaLake")),
    ("industrial area", ("industrial", "factory", "warehouse"), ("Industrial",)),
    ("residential area", ("residential", "house", "housing", "settlement", "village"),
     ("Residential",)),
    ("built-up area", ("built", "urban", "city", "building", "town", "infrastructure"),
     ("Residential", "Industrial", "Highway")),
    ("road", ("road", "highway", "motorway", "street"), ("Highway",)),
    ("forest", ("forest", "tree", "wood", "jungle"), ("Forest",)),
    ("pasture", ("pasture", "meadow", "grazing"), ("Pasture",)),
    ("orchard / permanent crop", ("orchard", "vineyard", "plantation", "permanent crop"),
     ("PermanentCrop",)),
    ("cropland", ("crop", "agricultur", "farm", "field", "cultivat"),
     ("AnnualCrop", "PermanentCrop")),
    ("vegetation", ("vegetation", "grass", "green", "shrub"),
     ("HerbaceousVegetation", "Pasture", "Forest")),
]


def models_dir() -> Path:
    configured = os.getenv("SATQUERY_MODELS_DIR")
    if configured:
        return Path(configured).resolve()
    return Path(__file__).resolve().parents[2] / "models"


def match_group(text: str) -> tuple[str, tuple[str, ...]] | None:
    lowered = text.lower()
    for label, keywords, classes in CLASS_GROUPS:
        if any(word in lowered for word in keywords):
            return label, classes
    return None


def _stretch_band(band: np.ndarray) -> np.ndarray:
    finite = band[np.isfinite(band)]
    if finite.size == 0:
        return np.zeros(band.shape, dtype=np.uint8)
    low, high = np.percentile(finite, (2, 98))
    if high <= low:
        high = low + 1.0
    return np.clip((np.nan_to_num(band, nan=low) - low) * 255.0 / (high - low),
                   0, 255).astype(np.uint8)


def read_rgb(path: str | Path) -> np.ndarray:
    """Read the first three bands as an (H, W, 3) uint8 array.

    uint8 rasters are used as-is (matching EuroSAT's 8-bit RGB); other types get
    the same 2nd-98th percentile stretch as the evidence viewer.
    """
    with rasterio.open(path) as dataset:
        data = dataset.read()
        dtype = dataset.dtypes[0]
    if data.shape[0] >= 3:
        data = data[:3]
    else:
        data = np.repeat(data[:1], 3, axis=0)
    if dtype == "uint8":
        return np.transpose(data, (1, 2, 0)).astype(np.uint8)
    data = data.astype("float32")
    return np.stack([_stretch_band(b) for b in data], axis=-1)


@dataclass
class LandCoverResult:
    classes: list[str]
    tile_probs: np.ndarray            # (rows, cols, n_classes)
    tile_size_px: tuple[float, float]  # (height, width) of one tile in source pixels
    image_size: tuple[int, int]        # (width, height) of the source raster
    composition: dict[str, float] = field(default_factory=dict)  # over cloud-free tiles
    cloud_tiles: np.ndarray | None = None  # (rows, cols) bool, tiles >= 50% cloud
    cloud_share: float = 0.0               # fraction of pixels flagged as cloud

    @property
    def all_cloud(self) -> bool:
        return self.cloud_tiles is not None and bool(self.cloud_tiles.all())

    @property
    def dominant(self) -> tuple[str, float]:
        name = max(self.composition, key=self.composition.get)
        return name, self.composition[name]

    def group_share(self, classes: tuple[str, ...]) -> float:
        return float(sum(self.composition.get(c, 0.0) for c in classes))

    def group_tile_prob(self, classes: tuple[str, ...]) -> np.ndarray:
        idx = [self.classes.index(c) for c in classes]
        return self.tile_probs[..., idx].sum(axis=-1)


class LandCoverClassifier:
    def __init__(self, weights: Path) -> None:
        import torch
        from torchvision.models import resnet18

        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        self.classes: list[str] = checkpoint["classes"]
        self.mean = torch.tensor(checkpoint["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(checkpoint["std"]).view(1, 3, 1, 1)
        self.test_accuracy = float(checkpoint.get("test_accuracy", 0.0))
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(self.classes))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self.model = model
        self._lock = threading.Lock()

    def classify(self, path: str | Path, match_colour: bool | None = None) -> LandCoverResult:
        import torch
        from PIL import Image

        from .cloud import cloud_mask

        rgb = read_rgb(path)
        height, width = rgb.shape[:2]
        rows = max(1, min(MAX_GRID, height // TILE))
        cols = max(1, min(MAX_GRID, width // TILE))
        cloud_px = cloud_mask(path)
        if match_colour is None:
            match_colour = rows * cols >= MATCH_MIN_TILES
        if match_colour:
            rgb = match_eurosat_colour(rgb, exclude=cloud_px)
        resized = np.asarray(Image.fromarray(rgb).resize(
            (cols * TILE, rows * TILE), Image.Resampling.BILINEAR))
        tiles = resized.reshape(rows, TILE, cols, TILE, 3).transpose(0, 2, 1, 3, 4)
        tiles = np.array(tiles.reshape(-1, TILE, TILE, 3))

        # The model has no cloud class (EuroSAT is cloud-free), so bright cloud would be
        # read as water or bare land. Tiles that are mostly cloud are excluded; in partly
        # cloudy tiles the cloud pixels are filled with the median of the clear pixels.
        cloud = np.asarray(Image.fromarray(cloud_px.astype("uint8")).resize(
            (cols * TILE, rows * TILE), Image.Resampling.NEAREST)).astype(bool)
        cloud_t = cloud.reshape(rows, TILE, cols, TILE).transpose(0, 2, 1, 3)
        cloud_t = cloud_t.reshape(-1, TILE, TILE)
        cloud_frac = cloud_t.mean(axis=(1, 2))
        for i in np.flatnonzero((cloud_frac > 0) & (cloud_frac < 0.5)):
            tiles[i][cloud_t[i]] = np.median(tiles[i][~cloud_t[i]], axis=0)

        x = torch.from_numpy(np.ascontiguousarray(tiles)).permute(0, 3, 1, 2).float() / 255
        x = (x - self.mean) / self.std
        with self._lock, torch.no_grad():
            probs = torch.cat([torch.softmax(self.model(x[i:i + 256]), 1)
                               for i in range(0, len(x), 256)]).numpy()
        tile_probs = probs.reshape(rows, cols, -1)

        cloud_tiles = cloud_frac.reshape(rows, cols) >= 0.5
        clear = ~cloud_tiles
        tile_probs[cloud_tiles] = 0.0
        if clear.any():
            mean_probs = tile_probs[clear].mean(axis=0)
        else:
            mean_probs = np.zeros(len(self.classes))
        composition = {name: float(p) for name, p in zip(self.classes, mean_probs)}
        return LandCoverResult(self.classes, tile_probs,
                               (height / rows, width / cols), (width, height),
                               composition, cloud_tiles, float(cloud_px.mean()))


class SarWaterSegmenter:
    def __init__(self, weights: Path) -> None:
        import torch
        from .sar_model import SmallUNet

        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        model = SmallUNet()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self.model = model
        self.test_iou = float(checkpoint.get("test_water_iou", 0.0))
        self._lock = threading.Lock()

    @staticmethod
    def _to_db(band: np.ndarray) -> np.ndarray:
        from .vlm_preprocess import to_db

        return to_db(band)

    def segment(self, path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Return (mask uint8, probability float32) at the raster's resolution."""
        import torch
        from PIL import Image

        from .sar_model import normalise_sar

        with rasterio.open(path) as dataset:
            data = dataset.read().astype("float32")
            nodata = dataset.nodata
        if nodata is not None:
            data[data == nodata] = np.nan
        vv = self._to_db(data[0])
        vh = self._to_db(data[1]) if data.shape[0] >= 2 else None
        x = normalise_sar(vv, vh)
        height, width = vv.shape
        scale = min(1.0, 2048 / max(height, width))
        if scale < 1.0:
            size = (int(width * scale), int(height * scale))
            x = np.stack([np.asarray(Image.fromarray(c).resize(size)) for c in x])
        with self._lock, torch.no_grad():
            prob = torch.sigmoid(self.model(torch.from_numpy(x)[None]))[0, 0].numpy()
        if scale < 1.0:
            prob = np.asarray(Image.fromarray(prob).resize((width, height)))
        prob = np.where(np.isfinite(vv), prob, 0.0).astype("float32")
        return (prob > 0.5).astype(np.uint8), prob


def _torch_ok() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def get_landcover() -> LandCoverClassifier | None:
    weights = models_dir() / "landcover_resnet18.pt"
    if os.getenv("SATQUERY_DISABLE_TRAINED") == "1" or not weights.exists() or not _torch_ok():
        return None
    return LandCoverClassifier(weights)


@lru_cache(maxsize=1)
def get_sar_segmenter() -> SarWaterSegmenter | None:
    weights = models_dir() / "sar_water_unet.pt"
    if os.getenv("SATQUERY_DISABLE_TRAINED") == "1" or not weights.exists() or not _torch_ok():
        return None
    return SarWaterSegmenter(weights)
