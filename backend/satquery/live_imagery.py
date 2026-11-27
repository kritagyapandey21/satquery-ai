"""Fetch the most recent Sentinel imagery for a place (Microsoft Planetary Computer).

Free, no account needed. Only a small window around the place is read (via
HTTP range requests on Cloud-Optimised GeoTIFFs), so a fetch takes seconds and
a few MB instead of downloading whole scenes.

* Sentinel-1 RTC (radar): VV and VH, written in dB, as the SAR U-Net expects.
* Sentinel-2 L2A (optical): the true-colour "visual" product, cloud cover filtered.

Every failure (offline, timeout, nothing recent) returns None, so the resolver
falls back to local imagery. Images are never "live": revisit is ~5-12 days,
so callers must report the acquisition date to the user.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"
HALF_SIZE_DEG = 0.045       # ~10 km x 10 km window around the place centre
MAX_PIXELS = 1024           # cap per side (~10 m pixels for a 10 km window)


@dataclass
class LiveImage:
    path: Path
    sensor: str          # "SAR" or "OPTICAL"
    collection: str
    item_id: str
    acquired: dt.date

    @property
    def age_days(self) -> int:
        return (dt.datetime.now(dt.timezone.utc).date() - self.acquired).days


def enabled() -> bool:
    return os.getenv("SATQUERY_LIVE_IMAGERY", "1") == "1"


def max_age_days() -> int:
    return int(os.getenv("SATQUERY_LIVE_MAX_AGE_DAYS", "30"))


def window_bbox(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Shrink a (possibly city-sized) bbox to a ~10 km window around its centre."""
    lon = (bbox[0] + bbox[2]) / 2
    lat = (bbox[1] + bbox[3]) / 2
    return (lon - HALF_SIZE_DEG, lat - HALF_SIZE_DEG, lon + HALF_SIZE_DEG, lat + HALF_SIZE_DEG)


def _search(collection: str, bbox, days: int, extra: dict | None = None,
            timeout: float = 15, start: dt.datetime | None = None,
            end: dt.datetime | None = None, limit: int = 5) -> list[dict]:
    import httpx

    end = end or dt.datetime.now(dt.timezone.utc)
    start = start or end - dt.timedelta(days=days)
    body = {
        "collections": [collection],
        "bbox": list(bbox),
        "datetime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
        "limit": limit,
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
        **(extra or {}),
    }
    response = httpx.post(STAC, json=body, timeout=timeout)
    response.raise_for_status()
    return response.json().get("features", [])


_TOKENS: dict[str, tuple[float, str]] = {}
_TOKEN_LOCK = __import__("threading").Lock()
TOKEN_TTL_S = 25 * 60  # SAS tokens last ~1 hour; refresh well before


def _token(collection: str, timeout: float = 15) -> str:
    """Cached SAS token per collection (the token endpoint rate-limits bursts)."""
    import time

    import httpx

    with _TOKEN_LOCK:
        cached = _TOKENS.get(collection)
        if cached and time.monotonic() - cached[0] < TOKEN_TTL_S:
            return cached[1]
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = httpx.get(SAS.format(collection=collection), timeout=timeout)
                if response.status_code == 429:
                    raise httpx.HTTPStatusError("rate limited", request=response.request, response=response)
                response.raise_for_status()
                token = response.json()["token"]
                _TOKENS[collection] = (time.monotonic(), token)
                return token
            except httpx.HTTPError as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise last_error  # type: ignore[misc]


def _read_window(href: str, token: str, bbox) -> tuple[np.ndarray, dict]:
    """Read only the bbox window of a remote COG, resampled to <= MAX_PIXELS per side."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "2",
           "GDAL_HTTP_TIMEOUT": "30"}
    with rasterio.Env(**env), rasterio.open(f"{href}?{token}") as src:
        left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox)
        window = from_bounds(left, bottom, right, top, transform=src.transform)
        window = window.round_offsets().round_lengths()
        scale = max(1.0, max(window.width, window.height) / MAX_PIXELS)
        out_h, out_w = int(window.height / scale), int(window.width / scale)
        data = src.read(window=window, out_shape=(src.count, out_h, out_w),
                        resampling=Resampling.average, boundless=True, fill_value=0)
        transform = src.window_transform(window) * rasterio.Affine.scale(
            window.width / out_w, window.height / out_h)
        profile = {"crs": src.crs, "transform": transform, "nodata": src.nodata}
    return data, profile


def _write(path: Path, data: np.ndarray, profile: dict, tags: dict,
           descriptions: list[str]) -> None:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2],
                       count=data.shape[0], dtype=data.dtype, crs=profile["crs"],
                       transform=profile["transform"], compress="deflate") as dst:
        dst.write(data)
        dst.update_tags(**tags)
        for i, desc in enumerate(descriptions, start=1):
            dst.set_band_description(i, desc)


def fetch_sentinel1(bbox, out_dir: Path) -> LiveImage | None:
    collection = "sentinel-1-rtc"
    items = _search(collection, bbox, max_age_days())
    if not items:
        return None
    item = items[0]
    token = _token(collection)
    bands = []
    profile = None
    for name in ("vv", "vh"):
        data, profile = _read_window(item["assets"][name]["href"], token, bbox)
        linear = data[0].astype("float32")
        db = np.where(linear > 0, 10 * np.log10(np.maximum(linear, 1e-6)), np.nan)
        bands.append(db.astype("float32"))
    stack = np.stack(bands)
    if np.isnan(stack).mean() > 0.5:
        return None  # window mostly outside the swath
    acquired = dt.date.fromisoformat(item["properties"]["datetime"][:10])
    path = out_dir / f"live-sar-s1-{acquired:%Y%m%d}-{item['id'][-12:]}.tif"
    _write(path, stack, profile,
           {"SATQUERY_KIND": "SAR", "SENSOR": "Sentinel-1 RTC (Planetary Computer)",
            "ACQUISITION_DATE": acquired.isoformat(), "STAC_ITEM": item["id"]},
           ["VV", "VH"])
    return LiveImage(path, "SAR", collection, item["id"], acquired)


def fetch_sentinel2(bbox, out_dir: Path, max_cloud: float = 30) -> LiveImage | None:
    collection = "sentinel-2-l2a"
    items = _search(collection, bbox, max_age_days(),
                    {"query": {"eo:cloud_cover": {"lt": max_cloud}}})
    if not items:
        return None
    token = _token(collection)
    for item in items:  # newest first; skip tiles that do not cover the window
        data, profile = _read_window(item["assets"]["visual"]["href"], token, bbox)
        if (data.max(axis=0) == 0).mean() > 0.3:
            continue
        acquired = dt.date.fromisoformat(item["properties"]["datetime"][:10])
        path = out_dir / f"live-optical-s2-{acquired:%Y%m%d}-{item['id'][-12:]}.tif"
        _write(path, data.astype("uint8"), profile,
               {"SATQUERY_KIND": "OPTICAL", "SENSOR": "Sentinel-2 L2A (Planetary Computer)",
                "ACQUISITION_DATE": acquired.isoformat(), "STAC_ITEM": item["id"],
                "CLOUD_COVER": str(item["properties"].get("eo:cloud_cover"))},
               ["Red", "Green", "Blue"])
        return LiveImage(path, "OPTICAL", collection, item["id"], acquired)
    return None


@dataclass
class DryReference:
    path: Path
    dates: list[dt.date]
    season: str  # e.g. "Jan-May 2026"


def dry_season_window(today: dt.date | None = None) -> tuple[dt.date, dt.date]:
    """Most recent completed dry season. Default Jan-May (pre-monsoon, South Asia).

    Override with SATQUERY_DRY_MONTHS="start-end", e.g. "11-2" wraps the year.
    """
    today = today or dt.datetime.now(dt.timezone.utc).date()
    first, last = (int(m) for m in os.getenv("SATQUERY_DRY_MONTHS", "1-5").split("-"))
    year = today.year
    end_year = year if (today.month > last) else year - 1
    start_year = end_year if first <= last else end_year - 1
    start = dt.date(start_year, first, 1)
    end_month_last_day = (dt.date(end_year + (last == 12), last % 12 + 1, 1)
                          - dt.timedelta(days=1))
    return start, end_month_last_day


def _read_onto_grid(href: str, token: str, crs, transform, width: int, height: int) -> np.ndarray:
    """Read a remote COG resampled onto an existing raster grid (pixel-aligned)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "2",
           "GDAL_HTTP_TIMEOUT": "30"}
    with rasterio.Env(**env), rasterio.open(f"{href}?{token}") as src, WarpedVRT(
            src, crs=crs, transform=transform, width=width, height=height,
            resampling=Resampling.average, src_nodata=0, nodata=0) as vrt:
        return vrt.read(1).astype("float32")


def fetch_dry_reference(target: Path, out_dir: Path, scenes: int = 3) -> tuple[
        DryReference | None, list[str]]:
    """Build a dry-season Sentinel-1 reference on the exact grid of `target`.

    Up to `scenes` dry-season acquisitions are median-composited (in dB) to
    suppress speckle. Never raises; returns (reference or None, notes).
    """
    import rasterio
    from rasterio.warp import transform_bounds

    notes: list[str] = []
    try:
        with rasterio.open(target) as ds:
            crs, transform, width, height = ds.crs, ds.transform, ds.width, ds.height
            bbox = transform_bounds(crs, "EPSG:4326", *ds.bounds) if crs else None
        if bbox is None:
            return None, ["Uploaded SAR has no coordinates; no dry-season reference."]
        start, end = dry_season_window()
        season = f"{start:%b %Y}-{end:%b %Y}" if start.year != end.year else \
            f"{start:%b}-{end:%b %Y}"
        items = _search("sentinel-1-rtc", bbox, 0, limit=20,
                        start=dt.datetime.combine(start, dt.time(), dt.timezone.utc),
                        end=dt.datetime.combine(end, dt.time(23, 59), dt.timezone.utc))
        if not items:
            return None, [f"No Sentinel-1 image found for the dry season ({season})."]
        # Spread candidates across the season, then keep scenes that cover the area.
        step = max(1, len(items) // (scenes * 2))
        candidates = items[::step]
        token = _token("sentinel-1-rtc")
        stacks = {"VV": [], "VH": []}
        dates = []
        for item in candidates:
            if len(dates) >= scenes:
                break
            vv = _read_onto_grid(item["assets"]["vv"]["href"], token, crs, transform, width, height)
            if (vv > 0).mean() < 0.9:
                continue  # scene edge / outside the swath
            vh = _read_onto_grid(item["assets"]["vh"]["href"], token, crs, transform, width, height)
            for band, linear in (("VV", vv), ("VH", vh)):
                stacks[band].append(np.where(
                    linear > 0, 10 * np.log10(np.maximum(linear, 1e-6)), np.nan))
            dates.append(dt.date.fromisoformat(item["properties"]["datetime"][:10]))
        if not dates:
            return None, [f"No dry-season Sentinel-1 scene fully covers this area ({season})."]
        with np.errstate(all="ignore"):
            ref = np.stack([np.nanmedian(np.stack(stacks["VV"]), axis=0),
                            np.nanmedian(np.stack(stacks["VH"]), axis=0)]).astype("float32")
        if np.isnan(ref[0]).mean() > 0.5:
            return None, ["Dry-season scenes do not cover this area."]
        path = out_dir / f"ref-sar-dry-{target.stem[:40]}.tif"
        _write(path, ref, {"crs": crs, "transform": transform},
               {"SATQUERY_KIND": "SAR", "SENSOR": "Sentinel-1 RTC dry-season median",
                "DRY_SEASON": season,
                "ACQUISITION_DATES": ",".join(d.isoformat() for d in dates)},
               ["VV", "VH"])
        notes.append(f"Dry-season reference: median of {len(dates)} Sentinel-1 scenes "
                     f"({', '.join(d.isoformat() for d in sorted(dates))}).")
        return DryReference(path, sorted(dates), season), notes
    except Exception as exc:  # network, auth, GDAL: flood mapping falls back to water-only
        return None, [f"Dry-season reference fetch failed ({type(exc).__name__})."]


def fetch_latest(bbox, task: str, out_dir: Path) -> tuple[list[LiveImage], list[str]]:
    """Fetch the newest imagery suited to the task. Never raises; returns (images, notes)."""
    window = window_bbox(bbox)
    wanted = ["SAR", "OPTICAL"] if task in {"cross_modal", "vqa"} else ["OPTICAL", "SAR"]
    if task in {"caption", "ground"}:
        wanted = ["OPTICAL"]
    images: list[LiveImage] = []
    notes: list[str] = []
    for sensor in wanted:
        try:
            image = (fetch_sentinel1 if sensor == "SAR" else fetch_sentinel2)(window, out_dir)
        except Exception as exc:  # network, auth, GDAL: always fall back gracefully
            notes.append(f"Recent {sensor} fetch failed ({type(exc).__name__}).")
            continue
        if image is None:
            notes.append(f"No {sensor} image in the last {max_age_days()} days.")
        else:
            images.append(image)
            notes.append(f"Fetched {image.collection} acquired {image.acquired} "
                         f"({image.age_days} days old), item {image.item_id}.")
    return images, notes
