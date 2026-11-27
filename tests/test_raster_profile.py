from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from satquery.raster_profile import infer_pair_type, profile_raster


def write_raster(path: Path, data: np.ndarray, tags: dict | None = None,
                 descriptions: tuple[str, ...] | None = None) -> None:
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    with rasterio.open(
        path, "w", driver="GTiff", height=data.shape[1],
        width=data.shape[2], count=data.shape[0],
        dtype=str(data.dtype), crs="EPSG:4326",
        transform=from_origin(78.0, 23.0, 0.001, 0.001),
    ) as dst:
        dst.write(data)
        if tags:
            dst.update_tags(**tags)
        if descriptions:
            for index, description in enumerate(descriptions, start=1):
                dst.set_band_description(index, description)


def test_misleading_filename_is_detected_by_band_names(tmp_path: Path) -> None:
    data = np.full((3, 16, 16), 100, dtype="uint8")
    path = tmp_path / "sar_final.tif"
    write_raster(path, data, descriptions=("B04", "B03", "B02"))
    profile = profile_raster(path)
    assert profile.kind == "Optical"
    assert "Band names" in profile.evidence


def test_metadata_hint_has_priority_over_filename(tmp_path: Path) -> None:
    data = np.full((16, 16), -12.0, dtype="float32")
    path = tmp_path / "optical_final.tif"
    write_raster(path, data, tags={"SATQUERY_KIND": "SAR"})
    profile = profile_raster(path)
    assert profile.kind == "SAR"
    assert "metadata" in profile.evidence.lower()


def test_acquisition_date_from_geotiff_tag(tmp_path: Path) -> None:
    data = np.full((3, 16, 16), 100, dtype="uint8")
    path = tmp_path / "scene.tif"
    write_raster(path, data, tags={"ACQUISITION_DATE": "2025-04-12"})
    profile = profile_raster(path)
    assert profile.acquisition_date == "2025-04-12"


def test_pair_role_requires_before_after_when_dates_missing(tmp_path: Path) -> None:
    data = np.full((3, 16, 16), 100, dtype="uint8")
    before = tmp_path / "a.tif"
    after = tmp_path / "b.tif"
    write_raster(before, data)
    write_raster(after, data)
    profiles = [profile_raster(before), profile_raster(after)]
    pair_role, _ = infer_pair_type(profiles)
    assert pair_role == "ambiguous_pair"
