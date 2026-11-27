"""Tests for the trained EuroSAT land-cover and Sen1Floods11 SAR water models."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from satquery.trained_models import match_group, models_dir
from satquery.verifier import verify_cross_sensor
from satquery.vlm_preprocess import render_raster

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
HAS_LANDCOVER = (models_dir() / "landcover_resnet18.pt").exists()
HAS_SAR = (models_dir() / "sar_water_unet.pt").exists()


def _write(path: Path, data: np.ndarray, dtype: str, descriptions=None) -> Path:
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2],
                       count=data.shape[0], dtype=dtype, crs="EPSG:4326",
                       transform=from_origin(78.0, 23.0, 0.001, 0.001)) as dst:
        dst.write(data.astype(dtype))
        for i, desc in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, desc)
    return path


def test_question_keywords_map_to_eurosat_classes():
    assert match_group("Is there any water?")[1] == ("River", "SeaLake")
    assert match_group("How much of the image is forest?")[1] == ("Forest",)
    assert "Residential" in match_group("Has the built-up area grown?")[1]
    assert match_group("Is there a river here?")[1] == ("River",)
    assert match_group("what is this") is None


def test_verifier_prefers_structured_water_flag():
    # Text mentions water but the model's structured flag says absent.
    optical = {"answer": "No water was detected; the scene is mainly forest.",
               "water_present": False, "confidence": 0.9}
    result = verify_cross_sensor(optical, {"water_fraction": 0.0, "confidence": 0.9}, 0.0)
    assert result.verdict == "Optical and SAR agree"


def test_render_raster_matches_training_preprocessing(tmp_path):
    optical = _write(tmp_path / "opt.tif",
                     np.random.default_rng(0).integers(0, 3000, (3, 40, 50)), "uint16")
    sar = _write(tmp_path / "sar.tif",
                 -15 + np.random.default_rng(1).normal(0, 3, (2, 40, 50)), "float32",
                 ["VV", "VH"])
    image, kind = render_raster(optical)
    assert kind == "optical" and image.size == (448, 448)
    image, kind = render_raster(sar)
    assert kind == "sar" and image.mode == "RGB"


@pytest.mark.skipif(not HAS_LANDCOVER, reason="landcover weights not trained")
def test_trained_backend_answers_with_real_probabilities(tmp_path):
    from satquery.backends import TrainedRSBackend, get_model_backend
    from satquery.trained_models import get_landcover

    backend = get_model_backend()
    assert isinstance(backend, TrainedRSBackend)
    result = backend.vqa(SAMPLES / "real_mosaic_s2.tif", "Is there water?")
    assert result["demo_mode"] is False
    assert 0.0 < result["confidence"] <= 1.0
    assert result["water_present"] is True  # mosaic contains river and sea tiles
    assert abs(sum(result["land_cover"].values()) - 1.0) < 1e-3

    caption = backend.caption(SAMPLES / "urban_after_20261115.tif")
    assert caption["caption"].startswith("A satellite scene dominated by")

    # A larger, non-64px raster is tiled; the grounding box stays inside the image.
    big = _write(tmp_path / "big.tif",
                 np.random.default_rng(2).integers(0, 255, (3, 200, 300)), "uint8")
    ground = TrainedRSBackend(get_landcover()).ground(big, "forest")
    x0, y0, x1, y1 = ground["bbox"]
    assert 0 <= x0 < x1 <= 300 and 0 <= y0 < y1 <= 200
    assert ground["tiles"] == 12  # 3 rows x 4 cols of 64 px tiles


@pytest.mark.skipif(not HAS_LANDCOVER, reason="landcover weights not trained")
def test_cloud_is_not_counted_as_water(tmp_path):
    """Bright cloud over land must not inflate water (the model has no cloud class)."""
    from satquery.trained_models import get_landcover

    with rasterio.open(SAMPLES / "real_mosaic_s2.tif") as src:
        data, profile = src.read(), src.profile
    y, x = np.mgrid[0:256, 0:256]
    blob = ((x - 60) ** 2 / 70 ** 2 + (y - 50) ** 2 / 55 ** 2) < 1  # over forest tiles
    data[:, blob] = np.array([245, 245, 248])[:, None]
    cloudy = tmp_path / "cloudy.tif"
    with rasterio.open(cloudy, "w", **profile) as dst:
        dst.write(data)

    clear = get_landcover().classify(SAMPLES / "real_mosaic_s2.tif")
    result = get_landcover().classify(cloudy)
    water = ("River", "SeaLake")
    assert 0.1 < result.cloud_share < 0.3
    assert result.group_share(water) < clear.group_share(water) + 0.06
    assert result.dominant[0] != "SeaLake"


@pytest.mark.skipif(not (HAS_LANDCOVER and HAS_SAR), reason="weights not trained")
def test_caption_uses_sar_beneath_cloud():
    from satquery.pipeline import run_pipeline

    files = [SAMPLES / "flood_optical_20261123.tif", SAMPLES / "flood_sar_20261123.tif"]
    final, trace = run_pipeline("Describe this image", files)
    assert [s.tool for s in trace.steps] == ["vlm_caption", "sar_segment"]
    assert "SAR shows" in final["answer"]
    assert final["verifier"]["verdict"] == "SAR used for cloud-covered area"


@pytest.mark.skipif(not HAS_LANDCOVER, reason="landcover weights not trained")
def test_cloudy_optical_alone_suggests_sar():
    from satquery.pipeline import run_pipeline

    final, _ = run_pipeline("Describe this image", [SAMPLES / "cloudy_optical_20261123.tif"])
    assert "cloud-covered" in final["answer"] and "Add a SAR image" in final["answer"]


@pytest.mark.skipif(not HAS_LANDCOVER, reason="landcover weights not trained")
def test_trained_backend_refuses_sar_input(tmp_path):
    from satquery.backends import get_model_backend

    result = get_model_backend().vqa(SAMPLES / "flood_sar_20261123.tif", "Is there water?")
    assert result.get("unsupported_modality") == "sar"


@pytest.mark.skipif(not HAS_SAR, reason="SAR U-Net weights not trained")
def test_sar_segment_uses_trained_unet():
    from satquery.tools import sar_segment

    result = sar_segment(SAMPLES / "flood_sar_20261123.tif")
    assert "SmallUNet" in result.data["method"]
    assert result.demo_mode is False
    assert 0.0 <= result.data["water_fraction"] <= 1.0
    assert "otsu_water_fraction" in result.data


def test_bbox_projection_uses_raster_size(tmp_path):
    from satquery.app import _bbox_to_lonlat

    raster = _write(tmp_path / "r.tif", np.zeros((3, 100, 200)), "uint8")
    lon0, lat0, lon1, lat1 = _bbox_to_lonlat([0, 0, 200, 100], raster)
    assert lon0 == pytest.approx(78.0) and lon1 == pytest.approx(78.2)
    assert lat1 == pytest.approx(23.0) and lat0 == pytest.approx(22.9)
