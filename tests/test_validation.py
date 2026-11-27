from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from satquery.validation import validate_files


def write_raster(path: Path, count: int = 1, crs: str = "EPSG:4326",
                 bounds_transform=None) -> None:
    transform = bounds_transform or from_origin(78.0, 23.0, 0.001, 0.001)
    data = np.ones((count, 32, 32), dtype="uint8") * 100
    with rasterio.open(
        path, "w", driver="GTiff", height=32, width=32, count=count,
        dtype="uint8", crs=crs, transform=transform,
    ) as dst:
        dst.write(data)


def test_good_single_raster(tmp_path: Path) -> None:
    path = tmp_path / "optical.tif"
    write_raster(path, count=3)
    result = validate_files([path])
    assert result.status == "green"
    assert result.compatible
    assert result.rasters[0].kind == "Optical"


def test_bad_raster(tmp_path: Path) -> None:
    path = tmp_path / "bad.tif"
    path.write_bytes(b"this is not a raster")
    result = validate_files([path])
    assert result.status == "red"
    assert not result.compatible
    assert result.issues[0].code == "UNREADABLE"


def test_mismatched_crs(tmp_path: Path) -> None:
    optical = tmp_path / "optical.tif"
    sar = tmp_path / "sar.tif"
    write_raster(optical, count=3, crs="EPSG:4326")
    write_raster(sar, count=1, crs="EPSG:3857",
                 bounds_transform=from_origin(8670000, 2600000, 100, 100))
    result = validate_files([optical, sar])
    assert not result.compatible
    assert any(issue.code == "CRS_MISMATCH" for issue in result.issues)


def test_good_pair_overlap(tmp_path: Path) -> None:
    optical = tmp_path / "optical.tif"
    sar = tmp_path / "sar.tif"
    write_raster(optical, count=3)
    write_raster(sar, count=1)
    result = validate_files([optical, sar])
    assert result.compatible
    assert any(issue.code == "PAIR_COMPATIBLE" for issue in result.issues)
