"""Multi-year development analysis for a place (Landsat 1990-2015 + Sentinel-2 2017-now).

For each year the clearest dry-season scene (Nov-Apr, outside the monsoon) is read
onto one common 20 m UTM grid around the place, cloud/shadow is masked with each
sensor's quality band, and reflectance is put on one physical scale. Identical
spectral indices are then computed for every year, so Landsat and Sentinel-2
years are measured the same way:

  NDVI  = (NIR - Red) / (NIR + Red)          vegetation
  MNDWI = (Green - SWIR1) / (Green + SWIR1)  open water
  NDBI  = (SWIR1 - NIR) / (SWIR1 + NIR)      built-up / bare surfaces

Each valid pixel is labelled water, vegetation, built-up/bare, or other. On the
Sentinel-2 years the trained land-cover model also estimates built-up area
(residential + industrial + roads) from the true-colour frame, which separates
settlements from bare fields better than indices alone.

Landsat years are 30 m and labelled lower confidence. Everything is best effort:
a year without a usable scene is skipped and reported, never invented.
"""

from __future__ import annotations

import datetime as dt
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .live_imagery import STAC, _token

PIXEL_M = 20.0
HALF_DEG = 0.045               # ~10 km window, same as the rest of the app
LANDSAT_YEARS = (1990, 1995, 2000, 2005, 2010, 2015)
MAX_CLOUD = 20


@dataclass
class YearResult:
    year: int
    sensor: str                 # "Landsat 5" / "Sentinel-2" ...
    collection: str
    scene_dates: list[str]
    resolution_m: int
    valid_fraction: float
    shares: dict[str, float]    # index classes over valid pixels
    model_built_up: float | None = None
    frame: str | None = None    # path to true-colour PNG
    confidence: str = "normal"
    classes: np.ndarray | None = field(default=None, repr=False)
    items: list | None = field(default=None, repr=False)        # scenes used (for image chips)
    model_tiles: np.ndarray | None = field(default=None, repr=False)  # built-up prob per model tile

    def public(self) -> dict:
        return {"year": self.year, "sensor": self.sensor, "collection": self.collection,
                "scene_dates": self.scene_dates, "resolution_m": self.resolution_m,
                "valid_fraction": round(self.valid_fraction, 3),
                "shares": {k: round(v, 4) for k, v in self.shares.items()},
                "model_built_up": None if self.model_built_up is None else round(self.model_built_up, 4),
                "frame": self.frame, "confidence": self.confidence}


# ───────────────────────────── grid & reading ─────────────────────────────

def utm_grid(lat: float, lon: float):
    """A north-up 20 m grid in the local UTM zone covering the ~10 km window."""
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    zone = int((lon + 180) // 6) + 1
    crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
    xs, ys = transform("EPSG:4326", crs, [lon - HALF_DEG, lon + HALF_DEG], [lat - HALF_DEG, lat + HALF_DEG])
    left, right = min(xs), max(xs)
    bottom, top = min(ys), max(ys)
    width = int(math.ceil((right - left) / PIXEL_M))
    height = int(math.ceil((top - bottom) / PIXEL_M))
    return crs, from_origin(left, top, PIXEL_M, PIXEL_M), width, height


def read_onto(href: str, token: str, crs, transform, width: int, height: int,
              nearest: bool = False) -> np.ndarray:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "2",
           "GDAL_HTTP_TIMEOUT": "40"}
    with rasterio.Env(**env), rasterio.open(f"{href}?{token}") as src, WarpedVRT(
            src, crs=crs, transform=transform, width=width, height=height,
            resampling=Resampling.nearest if nearest else Resampling.bilinear,
            src_nodata=0, nodata=0) as vrt:
        return vrt.read(1).astype("float32")


def search(collection: str, bbox, start: dt.date, end: dt.date, extra: dict | None = None,
           limit: int = 12) -> list[dict]:
    import httpx

    body = {"collections": [collection], "bbox": list(bbox),
            "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            "limit": limit, "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
            "query": {"eo:cloud_cover": {"lt": MAX_CLOUD}, **(extra or {})}}
    response = httpx.post(STAC, json=body, timeout=30)
    response.raise_for_status()
    return response.json().get("features", [])


TARGET_DAY = (2, 15)  # mid-February: clear skies, winter (rabi) crop green, every year alike


def dry_window(year: int) -> tuple[dt.date, dt.date]:
    """Fallback window: Nov of the previous year to Apr (outside the monsoon)."""
    return dt.date(year - 1, 11, 1), dt.date(year, 4, 30)


def seasonal_items(collection: str, year: int, bbox) -> list[dict]:
    """Clear scenes ordered by closeness to mid-February, so every year shows the
    same crop stage (phenology), then by cloud cover. Widens the window if needed."""
    target = dt.date(year, *TARGET_DAY)
    items = search(collection, bbox, dt.date(year, 1, 1), dt.date(year, 3, 31), limit=30)
    if not items:
        items = search(collection, bbox, *dry_window(year), limit=30)
    def key(item: dict) -> tuple:
        day = dt.date.fromisoformat(item["properties"]["datetime"][:10])
        return (abs((day - target).days) // 10, item["properties"].get("eo:cloud_cover", 100))
    return sorted(items, key=key)


# ───────────────────────────── per-sensor loaders ─────────────────────────────

def _scene(item: dict) -> dict:
    """The parts of a STAC item needed to re-read a small chip later."""
    return {"assets": {k: {"href": v["href"]} for k, v in item["assets"].items() if "href" in v},
            "baseline": str(item["properties"].get("s2:processing_baseline", "00.00")),
            "date": item["properties"]["datetime"][:10]}


def _landsat_rank(item: dict, year: int) -> tuple:
    platform = item["properties"].get("platform", "")
    striped = platform == "landsat-7" and year >= 2003   # SLC-off stripes after May 2003
    preferred = {"landsat-8": 0, "landsat-9": 0, "landsat-5": 0}.get(platform, 1)
    return (striped, preferred, item["properties"].get("eo:cloud_cover", 100))


def load_landsat(year: int, bbox, grid) -> tuple[dict, list[str], str] | None:
    items = seasonal_items("landsat-c2-l2", year, bbox)
    items = [i for i in items if all(b in i["assets"] for b in ("red", "green", "blue", "nir08", "swir16", "qa_pixel"))]
    if not items:
        return None
    # Avoid striped Landsat 7 when another sensor has a scene; keep seasonal order otherwise.
    items.sort(key=lambda i: _landsat_rank(i, year)[:2])
    token = _token("landsat-c2-l2")
    crs, transform, width, height = grid
    stack, dates, platform, used = None, [], "", []
    for item in items[:6]:  # composite up to three scenes to fill cloud/stripe gaps
        bands = {name: read_onto(item["assets"][name]["href"], token, crs, transform, width, height)
                 for name in ("blue", "green", "red", "nir08", "swir16")}
        qa = read_onto(item["assets"]["qa_pixel"]["href"], token, crs, transform, width, height, nearest=True).astype(np.uint16)
        bad = (qa & (1 << 1)) | (qa & (1 << 3)) | (qa & (1 << 4)) | (qa & 1)  # dilated cloud, cloud, shadow, fill
        valid = (bad == 0) & (bands["red"] > 0)
        scaled = {k: np.where(valid, v * 0.0000275 - 0.2, np.nan) for k, v in bands.items()}
        if stack is None:
            stack = scaled
        else:
            stack = {k: np.where(np.isnan(stack[k]), scaled[k], stack[k]) for k in stack}
        dates.append(item["properties"]["datetime"][:10])
        used.append(_scene(item))
        platform = platform or item["properties"].get("platform", "landsat").replace("landsat-", "Landsat ")
        if np.isfinite(stack["red"]).mean() > 0.97:
            break
    renamed = {"B": stack["blue"], "G": stack["green"], "R": stack["red"], "N": stack["nir08"], "S": stack["swir16"]}
    return renamed, dates, platform, used


def load_sentinel2(year: int, bbox, grid) -> tuple[dict, list[str], str] | None:
    items = seasonal_items("sentinel-2-l2a", year, bbox)
    if not items:
        return None
    token = _token("sentinel-2-l2a")
    crs, transform, width, height = grid
    stack, dates, used = None, [], []
    for item in items[:6]:
        bands = {name: read_onto(item["assets"][name]["href"], token, crs, transform, width, height)
                 for name in ("B02", "B03", "B04", "B08", "B11")}
        scl = read_onto(item["assets"]["SCL"]["href"], token, crs, transform, width, height, nearest=True)
        # SCL: 0 nodata, 1 saturated, 3 shadow, 8/9 cloud, 10 cirrus, 11 snow
        valid = ~np.isin(scl, [0, 1, 3, 8, 9, 10, 11]) & (bands["B04"] > 0)
        baseline = str(item["properties"].get("s2:processing_baseline", "00.00"))
        offset = -1000.0 if baseline >= "04.00" else 0.0   # BOA_ADD_OFFSET since Jan 2022
        scaled = {k: np.where(valid, (v + offset) / 10000.0, np.nan) for k, v in bands.items()}
        stack = scaled if stack is None else {k: np.where(np.isnan(stack[k]), scaled[k], stack[k]) for k in stack}
        dates.append(item["properties"]["datetime"][:10])
        used.append(_scene(item))
        if np.isfinite(stack["B04"]).mean() > 0.97:
            break
    renamed = {"B": stack["B02"], "G": stack["B03"], "R": stack["B04"], "N": stack["B08"], "S": stack["B11"]}
    return renamed, dates, "Sentinel-2", used


# ───────────────────────────── analysis ─────────────────────────────

CLASS_NAMES = ("water", "vegetation", "built_bare", "other")


def classify(b: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return (class index map with -1 for invalid, valid mask) from reflectance bands."""
    with np.errstate(all="ignore"):
        ndvi = (b["N"] - b["R"]) / (b["N"] + b["R"])
        mndwi = (b["G"] - b["S"]) / (b["G"] + b["S"])
        ndbi = (b["S"] - b["N"]) / (b["S"] + b["N"])
    valid = np.isfinite(ndvi) & np.isfinite(mndwi) & np.isfinite(ndbi)
    cls = np.full(ndvi.shape, 3, dtype=np.int8)                     # other (sparse / mixed)
    cls[(ndbi > -0.05) & (ndvi < 0.25)] = 2                          # built-up / bare
    cls[ndvi >= 0.35] = 1                                            # vegetation
    cls[(mndwi > 0.05) & (ndvi < 0.15)] = 0                          # water
    cls[~valid] = -1
    return cls, valid


def true_colour(b: dict[str, np.ndarray]) -> np.ndarray:
    """Fixed-scale true colour so frames are comparable across years and sensors."""
    rgb = np.stack([b["R"], b["G"], b["B"]], axis=-1)
    rgb = np.clip(np.nan_to_num(rgb, nan=0.0) / 0.28, 0, 1) ** (1 / 1.6)
    return (rgb * 255).astype(np.uint8)


def _model_built_up(frame_path: Path, grid) -> tuple[float, np.ndarray] | None:
    """Built-up share from the trained land-cover model (Sentinel-2 years only)."""
    from .trained_models import get_landcover

    classifier = get_landcover()
    if classifier is None:
        return None
    import rasterio

    crs, transform, width, height = grid
    # The model was trained on 10 m EuroSAT tiles: upsample the 20 m frame x2 so a
    # 64 px tile covers the same ~640 m footprint it saw in training.
    img = Image.open(frame_path).convert("RGB")
    rgb = np.asarray(img.resize((img.width * 2, img.height * 2), Image.Resampling.BICUBIC))
    tif = frame_path.with_suffix(".tif")
    with rasterio.open(tif, "w", driver="GTiff", width=rgb.shape[1], height=rgb.shape[0], count=3,
                       dtype="uint8", crs=crs, transform=transform * transform.scale(0.5, 0.5)) as dst:
        dst.write(np.transpose(rgb, (2, 0, 1)))
    result = classifier.classify(tif)
    groups = ("Residential", "Industrial", "Highway")
    tiles = result.group_tile_prob(groups).astype("float32")
    if result.cloud_tiles is not None:
        tiles[result.cloud_tiles] = np.nan
    return result.group_share(groups), tiles


def analyse_year(year: int, sensor: str, bbox, grid, out_dir: Path) -> YearResult | None:
    loader = load_landsat if sensor == "landsat" else load_sentinel2
    try:
        loaded = loader(year, bbox, grid)
    except Exception:  # transient HTTP/GDAL error: one retry
        loaded = loader(year, bbox, grid)
    if loaded is None:
        return None
    bands, dates, platform, used = loaded
    cls, valid = classify(bands)
    valid_fraction = float(valid.mean())
    if valid_fraction < 0.5:
        return None
    n = max(int(valid.sum()), 1)
    shares = {name: float((cls == i).sum() / n) for i, name in enumerate(CLASS_NAMES)}
    frame = out_dir / f"{year}-{'landsat' if sensor == 'landsat' else 's2'}.png"
    Image.fromarray(true_colour(bands)).save(frame)
    model, tiles = None, None
    if sensor == "sentinel2":
        model, tiles = _model_built_up(frame, grid) or (None, None)
    return YearResult(year=year, sensor=platform, collection="landsat-c2-l2" if sensor == "landsat" else "sentinel-2-l2a",
                      scene_dates=dates, resolution_m=30 if sensor == "landsat" else 10,
                      valid_fraction=valid_fraction, shares=shares, model_built_up=model,
                      frame=str(frame), confidence="lower" if sensor == "landsat" else "normal",
                      classes=cls, items=used, model_tiles=tiles)


def _slope_per_year(points: list[tuple[int, float]]) -> float | None:
    fit = _fit(points)
    return fit[0] if fit else None


def _fit(points: list[tuple[int, float]]) -> tuple[float, float, float] | None:
    """Least-squares line through (year, share): (slope, value at first year, value at last year)."""
    if len(points) < 3:
        return None
    x = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    clip = lambda v: float(min(max(v, 0.0), 1.0))
    return float(slope), clip(slope * x[0] + intercept), clip(slope * x[-1] + intercept)


def _hotspot(first: YearResult, last: YearResult, path: Path) -> float:
    """Pixels that were vegetation (or other) in `first` and built-up/bare in `last`."""
    a, b = first.classes, last.classes
    new = (b == 2) & np.isin(a, [1, 3]) & (a >= 0) & (b >= 0)
    from scipy.ndimage import binary_opening

    new = binary_opening(new, iterations=1)  # drop single-pixel noise
    rgba = np.zeros((*new.shape, 4), np.uint8)
    rgba[new] = (255, 112, 32, 215)  # transparent overlay: orange = newly built-up
    Image.fromarray(rgba, "RGBA").save(path)
    return float(new.mean())


def summarise(years: list[YearResult]) -> tuple[str, dict]:
    s2 = [y for y in years if y.collection == "sentinel-2-l2a"]
    ls = [y for y in years if y.collection == "landsat-c2-l2"]
    stats: dict = {}
    parts: list[str] = []
    if len(s2) >= 2:
        f, l = s2[0], s2[-1]
        model_points = [(y.year, y.model_built_up) for y in s2 if y.model_built_up is not None]
        fit = _fit(model_points)
        if fit:
            slope, start, end = fit
            stats["built_up_model"] = {"from": start, "to": end, "slope_pp_per_year": slope,
                                     "from_year": f.year, "to_year": l.year}
            direction = "grew" if slope > 0.003 else "fell" if slope < -0.003 else "stayed roughly stable"
            parts.append(f"Built-up area (trained land-cover model, Sentinel-2 trend) {direction}: about "
                         f"{start:.0%} in {f.year} to {end:.0%} in {l.year} ({slope * 100:+.1f} points per year).")
        trend_text = []
        for key, label in (("built_bare", "built-up/bare"), ("vegetation", "vegetation"), ("water", "water")):
            kfit = _fit([(y.year, y.shares[key]) for y in s2])
            if kfit:
                stats[key] = {"from": kfit[1], "to": kfit[2], "slope_pp_per_year": kfit[0]}
                trend_text.append(f"{label} {kfit[1]:.0%}→{kfit[2]:.0%}")
        if trend_text:
            parts.append(f"Spectral-index trend {f.year}–{l.year}: " + ", ".join(trend_text) + ".")
    if len(ls) >= 2:
        # Long-term change measured with one sensor family (Landsat 30 m) only.
        first, latest = ls[0], ls[-1]
        bb = _fit([(y.year, y.shares["built_bare"]) for y in ls])
        veg = _fit([(y.year, y.shares["vegetation"]) for y in ls])
        bb_from, bb_to = (bb[1], bb[2]) if bb else (first.shares["built_bare"], latest.shares["built_bare"])
        v_from, v_to = (veg[1], veg[2]) if veg else (first.shares["vegetation"], latest.shares["vegetation"])
        stats["long_term"] = {"from_year": first.year, "to_year": latest.year, "sensor": "Landsat",
                              "built_bare_from": bb_from, "built_bare_to": bb_to,
                              "vegetation_from": v_from, "vegetation_to": v_to}
        parts.append(f"Long-term ({first.year}–{latest.year}, Landsat 30 m only, lower confidence): built-up/bare "
                     f"surfaces {bb_from:.0%}→{bb_to:.0%}, vegetation {v_from:.0%}→{v_to:.0%}.")
    if not parts:
        return "Not enough cloud-free imagery was found to measure change over time for this area.", stats
    return " ".join(parts), stats


def analyse_development(lat: float, lon: float, out_dir: Path,
                        on_progress: Callable[[str], None] | None = None,
                        landsat_years=LANDSAT_YEARS, s2_start: int = 2017,
                        workers: int = 6, focus: list[str] | None = None,
                        window: tuple[int, int] | None = None) -> dict:
    """Run the full time series. Returns a JSON-serialisable result dict."""
    progress = on_progress or (lambda _m: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    bbox = (lon - HALF_DEG, lat - HALF_DEG, lon + HALF_DEG, lat + HALF_DEG)
    grid = utm_grid(lat, lon)
    this_year = dt.date.today().year
    last_s2 = this_year if dt.date.today().month > 4 else this_year - 1
    # A recent Landsat 8/9 year bridges the sensor change, so the long-term figure is
    # Landsat-to-Landsat rather than mixing 30 m and 10 m measurements.
    if window and window[0] >= 2019:
        landsat_years = ()  # recent window: Sentinel-2 alone is sharper and faster
    bridge = [] if (last_s2 in landsat_years or not landsat_years) else [last_s2]
    jobs = ([(y, "landsat") for y in (*landsat_years, *bridge)]
            + [(y, "sentinel2") for y in range(s2_start, last_s2 + 1)])

    results: list[YearResult] = []
    skipped: list[str] = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(analyse_year, y, s, bbox, grid, out_dir): (y, s) for y, s in jobs}
        for future, (year, sensor) in futures.items():
            try:
                res = future.result()
            except Exception as exc:  # network / archive gaps: skip the year, never invent it
                res = None
                skipped.append(f"{year} ({sensor}): {type(exc).__name__}")
            else:
                if res is None:
                    skipped.append(f"{year} ({sensor}): no usable cloud-free scene")
            if res is not None:
                results.append(res)
            done += 1
            progress(f"Analysed {done}/{len(jobs)} years")
    results.sort(key=lambda r: (r.year, r.collection))

    hotspots: dict[str, dict] = {}
    s2 = [r for r in results if r.collection == "sentinel-2-l2a"]
    if len(s2) >= 2:
        path = out_dir / "new-built-since-s2.png"
        hotspots["since_s2"] = {"from": s2[0].year, "to": s2[-1].year, "path": str(path),
                                "fraction": _hotspot(s2[0], s2[-1], path)}
    ls = [r for r in results if r.collection == "landsat-c2-l2"]
    if len(ls) >= 2:
        path = out_dir / "new-built-since-landsat.png"
        hotspots["since_landsat"] = {"from": ls[0].year, "to": ls[-1].year, "path": str(path),
                                     "fraction": _hotspot(ls[0], ls[-1], path)}

    from rasterio.warp import transform_bounds

    crs, transform, width, height = grid
    bounds = transform_bounds(crs, "EPSG:4326", transform.c, transform.f - height * PIXEL_M,
                              transform.c + width * PIXEL_M, transform.f)
    statement, stats = summarise(results)
    from .changes import detect_changes

    try:
        changes = detect_changes(results, grid, out_dir, focus, progress, window=window)
    except Exception as exc:  # the trend still stands without the change map
        changes = {"statement": "", "events": [], "totals": {}, "error": f"{type(exc).__name__}: {exc}"}
    if changes.get("statement"):
        lead = focus or window
        statement = (changes["statement"] + " " + statement) if lead else (statement + " " + changes["statement"])
    return {"statement": statement, "changes": changes, "window": list(window) if window else None, "years": [r.public() for r in results], "skipped": skipped,
            "stats": stats, "hotspots": hotspots, "bounds": list(bounds),
            "grid": {"crs": str(crs), "pixel_m": PIXEL_M, "width": width, "height": height},
            "method": "Dry-season Landsat (30 m) + Sentinel-2 (10 m) composites on a 20 m grid; "
                      "NDVI/MNDWI/NDBI classes; EuroSAT ResNet-18 built-up share on Sentinel-2 years"}
