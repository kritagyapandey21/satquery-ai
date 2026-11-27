"""Raster validation helpers for SatQuery AI."""

from __future__ import annotations

from pathlib import Path
from datetime import date
from typing import Iterable

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from pydantic import BaseModel, Field
from .raster_profile import infer_pair_type, profile_raster


class ValidationIssue(BaseModel):
    """A plain-language validation issue."""

    level: str = Field(description="green, amber, or red")
    code: str
    message: str
    fix: str | None = None


class RasterInfo(BaseModel):
    """Metadata and compatibility information for uploaded rasters."""

    file: str
    kind: str
    crs: str | None
    width: int
    height: int
    resolution_m: float | None
    bounds: list[float]
    date: str | None = None
    band_count: int
    driver: str


class ValidationResult(BaseModel):
    """Result returned by the input validator."""

    status: str
    pair_type: str
    rasters: list[RasterInfo]
    compatible: bool
    issues: list[ValidationIssue]
    profiles: list[dict] = Field(default_factory=list)
    pair_role: str = "Unknown"


def _estimated_resolution_m(dataset: rasterio.io.DatasetReader) -> float | None:
    if dataset.crs is None:
        return None
    try:
        return float(abs(dataset.res[0]) * 111320.0) if dataset.crs.is_geographic else float(abs(dataset.res[0]))
    except (AttributeError, rasterio.errors.RasterioError):
        return None


def _infer_kind(path: Path, dataset: rasterio.io.DatasetReader) -> str:
    name = path.stem.lower()
    if "sar" in name or "vv" in name or "vh" in name:
        return "SAR"
    if "before" in name or "after" in name:
        return "Optical"
    if dataset.count == 1:
        return "SAR"
    return "Optical"


def inspect_raster(path: str | Path) -> tuple[RasterInfo, rasterio.coords.BoundingBox]:
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path.name} could not be found.")
    if not path.is_file():
        raise ValueError(f"{path.name} is not a file.")

    try:
        with rasterio.open(path) as dataset:
            profile = profile_raster(path)
            kind = profile.kind if profile.kind != "Unknown" else _infer_kind(path, dataset)
            bounds = [float(v) for v in dataset.bounds]
            crs = dataset.crs.to_string() if dataset.crs else None
            info = RasterInfo(
                file=path.name,
                kind=kind,
                crs=crs,
                width=int(dataset.width),
                height=int(dataset.height),
                resolution_m=_estimated_resolution_m(dataset),
                bounds=bounds,
                date=_date_from_filename(path.name),
                band_count=int(dataset.count),
                driver=dataset.driver,
            )
            return info, dataset.bounds
    except rasterio.errors.RasterioIOError as exc:
        raise ValueError(
            f"{path.name} is not readable as a GeoTIFF or TIFF. "
            "Export a valid GeoTIFF and try again."
        ) from exc


def _date_from_filename(name: str) -> str | None:
    for token in name.replace("_", "-").replace(".", "-").split("-"):
        if len(token) == 8 and token.isdigit():
            try:
                return date(int(token[:4]), int(token[4:6]), int(token[6:])).isoformat()
            except ValueError:
                pass
    return None


def validate_files(files: Iterable[str | Path]) -> ValidationResult:
    """Validate uploaded rasters and optional paired compatibility."""

    paths = [Path(p) for p in files]
    if not paths:
        raise ValueError("Add at least one GeoTIFF or TIFF file.")

    rasters: list[RasterInfo] = []
    profiles: list[dict] = []
    bounds_by_crs: list[tuple[str | None, list[float]]] = []
    issues: list[ValidationIssue] = []

    for path in paths:
        try:
            info, bounds = inspect_raster(path)
        except ValueError as exc:
            issues.append(ValidationIssue(level="red", code="UNREADABLE", message=str(exc),
                                         fix="Upload a valid GeoTIFF or TIFF."))
            continue
        rasters.append(info)
        profiles.append(profile_raster(path).model_dump())
        bounds_by_crs.append((info.crs, list(bounds)))

    if not rasters:
        return ValidationResult(status="red", pair_type="None", rasters=[],
                                compatible=False, issues=issues,
                                profiles=profiles, pair_role="unknown_pair")

    kinds = {r.kind for r in rasters}
    if len(rasters) == 1:
        pair_type = "Single " + rasters[0].kind
    elif kinds == {"Optical", "SAR"}:
        pair_type = "Co-registered optical + SAR"
    elif kinds == {"Optical"}:
        pair_type = "Bi-temporal optical"
    else:
        pair_type = "Image pair"

    if len(rasters) == 1:
        issues.append(ValidationIssue(level="green", code="SINGLE", message="The image is readable.",
                                      fix=None))
    else:
        if len({r.crs for r in rasters}) > 1:
            issues.append(ValidationIssue(
                level="red", code="CRS_MISMATCH",
                message="The paired images use different coordinate systems.",
                fix="Reproject both images to the same CRS before uploading.",
            ))
        else:
            crs = rasters[0].crs
            overlap = _bounds_overlap(paths)
            if overlap is None:
                issues.append(ValidationIssue(
                    level="amber", code="OVERLAP_UNCHECKED",
                    message="Pair overlap could not be checked.",
                    fix="Use projected, georeferenced rasters where possible.",
                ))
            elif overlap < 0.5:
                issues.append(ValidationIssue(
                    level="red", code="PAIR_MISMATCH",
                    message=f"The pair overlap is only {overlap:.0%}; that is too small.",
                    fix="Upload images covering the same location and date range.",
                ))
            else:
                issues.append(ValidationIssue(
                    level="green", code="PAIR_COMPATIBLE",
                    message=f"The pair covers the same area ({overlap:.0%} overlap).",
                ))

    compatible = not any(i.level == "red" for i in issues)
    status = "red" if any(i.level == "red" for i in issues) else (
        "amber" if any(i.level == "amber" for i in issues) else "green"
    )
    profile_objects = []
    for path in paths:
        try:
            profile_objects.append(profile_raster(path))
        except (ValueError, rasterio.errors.RasterioIOError):
            continue
    pair_role, pair_role_reason = infer_pair_type(profile_objects)
    if pair_role == "ambiguous_pair":
        issues.append(ValidationIssue(
            level="amber",
            code="BEFORE_AFTER_REQUIRED",
            message="The pair is same-modality, but acquisition dates are missing or equal.",
            fix="Choose Before for the earlier image and After for the later image.",
        ))
        compatible = False
        status = "amber"
    return ValidationResult(status=status, pair_type=pair_type, rasters=rasters,
                            compatible=compatible, issues=issues,
                            profiles=profiles, pair_role=pair_role)


def _bounds_overlap(paths: list[Path]) -> float | None:
    if len(paths) < 2:
        return None
    try:
        with rasterio.open(paths[0]) as a, rasterio.open(paths[1]) as b:
            if a.crs != b.crs:
                if a.crs is None or b.crs is None:
                    return None
                b_bounds = transform_bounds(b.crs, a.crs, *b.bounds)
            else:
                b_bounds = (
                    b.bounds.left,
                    b.bounds.bottom,
                    b.bounds.right,
                    b.bounds.top,
                )
            width_a = float(a.bounds.right - a.bounds.left)
            height_a = float(a.bounds.top - a.bounds.bottom)
            width_b = float(b_bounds[2] - b_bounds[0])
            height_b = float(b_bounds[3] - b_bounds[1])
            if width_a <= 0 or height_a <= 0 or width_b <= 0 or height_b <= 0:
                return None
            intersection_width = max(
                0.0,
                min(float(a.bounds.right), float(b_bounds[2]))
                - max(float(a.bounds.left), float(b_bounds[0]))
            )
            intersection_height = max(
                0.0,
                min(float(a.bounds.top), float(b_bounds[3]))
                - max(float(a.bounds.bottom), float(b_bounds[1]))
            )
            intersection = intersection_width * intersection_height
            area_a = width_a * height_a
            area_b = width_b * height_b
            union = area_a + area_b - intersection
            if union <= 0:
                return None
            return float(intersection / union)
    except rasterio.errors.RasterioError:
        return None
