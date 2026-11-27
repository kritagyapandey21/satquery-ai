"""Content and metadata profiles for satellite rasters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import rasterio


@dataclass
class RasterProfile:
    band_count: int
    dtype: str
    value_min: float | None
    value_max: float | None
    percentiles: dict[str, float]
    nodata: float | None
    crs: str | None
    resolution_m: float | None
    bounds: list[float]
    acquisition_date: str | None
    kind: str
    confidence: float
    evidence: str

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def _tag_value(dataset: rasterio.io.DatasetReader) -> str:
    names = (
        "SATQUERY_KIND", "SENSOR", "PLATFORM", "INSTRUMENT",
        "SATELLITE", "MISSION",
    )
    for name in names:
        value = dataset.tags().get(name) or dataset.tags(ns="IMAGE_STRUCTURE").get(name)
        if value:
            return str(value).upper()
    return ""


def _acquisition_date(path: Path, dataset: rasterio.io.DatasetReader) -> str | None:
    tags = {}
    tags.update(dataset.tags())
    tags.update(dataset.tags(ns="TIFF"))
    for name in ("ACQUISITION_DATE", "SENSING_TIME", "TIFFTAG_DATETIME",
                 "ACQUISITION_TIME", "DATE"):
        value = tags.get(name)
        if value:
            first = str(value).strip().replace("/", "-")[:10]
            try:
                return date.fromisoformat(first).isoformat()
            except ValueError:
                pass
    for token in path.stem.replace("_", "-").replace(".", "-").split("-"):
        if len(token) == 8 and token.isdigit():
            try:
                return date(int(token[:4]), int(token[4:6]), int(token[6:])).isoformat()
            except ValueError:
                pass
    return None


def profile_raster(path: str | Path) -> RasterProfile:
    target = Path(path)
    with rasterio.open(target) as dataset:
        data = dataset.read(masked=True).astype("float32")
        band_count = int(dataset.count)
        dtype = str(dataset.dtypes[0])
        nodata = dataset.nodata
        bounds = [float(dataset.bounds.left), float(dataset.bounds.bottom),
                  float(dataset.bounds.right), float(dataset.bounds.top)]
        finite = np.asarray(data.compressed() if hasattr(data, "compressed") else data,
                             dtype="float32")
        finite = finite[np.isfinite(finite)]
        if finite.size:
            percentiles = {
                "p2": float(np.percentile(finite, 2)),
                "p50": float(np.percentile(finite, 50)),
                "p98": float(np.percentile(finite, 98)),
            }
            value_min = float(finite.min())
            value_max = float(finite.max())
        else:
            percentiles = {"p2": 0.0, "p50": 0.0, "p98": 0.0}
            value_min = value_max = None

        crs = dataset.crs.to_string() if dataset.crs else None
        try:
            resolution = float(abs(dataset.res[0]) * 111320.0) if dataset.crs and dataset.crs.is_geographic else (
                float(abs(dataset.res[0])) if dataset.crs else None
            )
        except (AttributeError, rasterio.errors.RasterioError):
            resolution = None
        descriptions = [str(dataset.descriptions[index] or "").upper()
                        for index in range(dataset.count)]
        explicit = _tag_value(dataset)
        acquisition_date = _acquisition_date(target, dataset)

    evidence = ""
    kind = "Unknown"
    confidence = 0.0
    explicit_sar = explicit and any(token in explicit for token in ("SAR", "S1", "RISAT", "RADAR", "VV", "VH", "HH", "HV"))
    explicit_optical = explicit and any(token in explicit for token in ("OPTICAL", "S2", "CARTOSAT", "MULTISPECTRAL"))
    if explicit_sar:
        kind, confidence, evidence = "SAR", 0.99, f"GeoTIFF metadata tag identified {explicit}"
    elif explicit_optical:
        kind, confidence, evidence = "Optical", 0.99, f"GeoTIFF metadata tag identified {explicit}"
    elif descriptions:
        sar_bands = {name.strip() for name in descriptions} & {"VV", "VH", "HH", "HV"}
        optical_bands = {name.strip() for name in descriptions} & {"B02", "B03", "B04", "RED", "GREEN", "BLUE"}
        if sar_bands:
            kind, confidence, evidence = "SAR", 0.95, f"Band names include {', '.join(sorted(sar_bands))}"
        elif optical_bands:
            kind, confidence, evidence = "Optical", 0.95, f"Band names include {', '.join(sorted(optical_bands))}"
    if kind == "Unknown" and finite.size:
        negative_share = float(np.mean(finite < 0))
        db_like = (value_min is not None and value_min > -60 and
                   value_max is not None and value_max < 10)
        if negative_share > 0.05 or db_like:
            kind, confidence, evidence = "SAR", 0.80, (
                f"Statistics show negative/dB-like values (negative share {negative_share:.0%})"
            )
        elif 3 <= band_count <= 13 and dtype.lower() in {
            "uint8", "uint16", "int16", "float32", "float64",
        }:
            kind, confidence, evidence = "Optical", 0.72, (
                f"{band_count} bands with reflectance-like dtype {dtype}"
            )
    if kind == "Unknown":
        name = target.stem.lower()
        if any(token in name for token in ("sar", "radar", "vv", "vh", "hh", "hv")):
            kind, confidence, evidence = "SAR", 0.55, f"Filename fallback matched SAR tokens"
        elif any(token in name for token in ("before", "after", "optical", "rgb")):
            kind, confidence, evidence = "Optical", 0.55, f"Filename fallback matched optical tokens"
        else:
            kind, confidence, evidence = "Unknown", 0.20, "No metadata, band, statistic, or filename evidence"

    return RasterProfile(
        band_count=band_count,
        dtype=dtype,
        value_min=value_min,
        value_max=value_max,
        percentiles=percentiles,
        nodata=nodata,
        crs=crs,
        resolution_m=resolution,
        bounds=bounds,
        acquisition_date=acquisition_date,
        kind=kind,
        confidence=confidence,
        evidence=evidence,
    )


def infer_pair_type(profiles: list[RasterProfile]) -> tuple[str, str]:
    kinds = [profile.kind for profile in profiles]
    if len(kinds) >= 2 and "Optical" in kinds and "SAR" in kinds:
        return "cross_modal", "One optical and one SAR raster overlap"
    if len(kinds) >= 2 and len(set(kinds)) == 1:
        dates = [profile.acquisition_date for profile in profiles]
        if len(set(dates)) > 1:
            return "bi_temporal", "Same modality with different acquisition dates"
        return "ambiguous_pair", "Same modality but dates are equal or missing; before/after choice is required"
    if len(profiles) == 1:
        return f"single_{kinds[0].lower()}", "One raster supplied"
    return "unknown_pair", "Could not infer a pair type"
