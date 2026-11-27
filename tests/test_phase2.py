"""Phase 2 unit and end-to-end tests."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from satquery.models import TraceRecord
from satquery.pipeline import run_pipeline
from satquery.router import rule_based_route
from satquery.tools import cloud_check, sar_segment
from satquery.verifier import verify_cross_sensor
from satquery.trace import write_trace


def write_raster(path: Path, data: np.ndarray) -> None:
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    with rasterio.open(
        path, "w", driver="GTiff", height=data.shape[1],
        width=data.shape[2], count=data.shape[0],
        dtype=str(data.dtype), crs="EPSG:4326",
        transform=from_origin(78.0, 23.0, 0.001, 0.001),
    ) as dst:
        dst.write(data)


def test_sar_otsu_finds_dark_lake(tmp_path: Path) -> None:
    data = np.full((32, 32), -8.0, dtype="float32")
    data[20:, :12] = -18.0
    sar = tmp_path / "sar.tif"
    write_raster(sar, data)
    result = sar_segment(sar)
    assert result.data["water_fraction"] > 0.1
    assert "Water covers" in result.statement


def test_cloud_check_bright_scene(tmp_path: Path) -> None:
    rgb = np.full((3, 32, 32), 250, dtype="uint8")
    rgb[:, :16, :16] = 40
    optical = tmp_path / "optical.tif"
    write_raster(optical, rgb)
    result = cloud_check(optical)
    assert result.data["cloud_fraction"] >= 0.5


@pytest.mark.parametrize(
    ("optical_answer", "water_fraction", "cloud", "expected"),
    [
        ({"answer": "There is water", "confidence": 0.7}, 0.4, 0.1,
         "Optical and SAR agree"),
        ({"answer": "There is water", "confidence": 0.7}, 0.01, 0.5,
         "SAR trusted: optical covered by cloud"),
        ({"answer": "No flood visible", "confidence": 0.55}, 0.4, 0.1,
         "SAR trusted"),
        ({"answer": "No flood visible", "confidence": 0.65}, 0.4, 0.1,
         "Low confidence: sources disagree"),
    ],
)
def test_verifier_decision_table(
    optical_answer: dict, water_fraction: float, cloud: float, expected: str
) -> None:
    result = verify_cross_sensor(
        optical_answer,
        {"water_fraction": water_fraction, "statement": "SAR result"},
        cloud,
    )
    assert result.verdict.startswith(expected)


def test_router_fallback_rules() -> None:
    assert rule_based_route("Describe this image").task == "caption"
    assert rule_based_route("Where is the flooded area?").task == "ground"
    assert rule_based_route("Has built-up area increased?").task == "change"
    assert rule_based_route("Which areas are flooded?").task == "cross_modal"


def test_trace_schema_and_file(tmp_path: Path) -> None:
    trace = TraceRecord(
        query="Describe this image",
        task="caption",
        imagery={"source": "attached file", "files": ["demo.tif"]},
    )
    trace_path = tmp_path / "trace.json"
    write_trace(trace_path, trace)
    assert trace_path.exists()
    assert '"steps"' in trace_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("question", "filenames"),
    [
        ("Describe this image", ("cloudy_optical_20261123.tif",)),
        ("Where is the flooded area?", (
            "flood_optical_20261123.tif",
            "flood_sar_20261123.tif",
        )),
        ("Has built-up area increased?", (
            "urban_before_20240115.tif",
            "urban_after_20261115.tif",
        )),
        ("What is visible?", ("cloudy_optical_20261123.tif",)),
    ],
)
def test_end_to_end_task_types(question: str, filenames: tuple[str, ...]) -> None:
    sample_dir = Path(__file__).resolve().parents[1] / "samples"
    files = [sample_dir / name for name in filenames]
    final, trace = run_pipeline(question, files)
    assert final["answer"]
    assert 0.0 <= final["confidence"] <= 1.0
    assert trace.task
    assert trace.final == final
    assert all(step.duration_ms >= 1 for step in trace.steps)


def test_change_with_job_id_writes_mask() -> None:
    """Regression: a job_id makes change_analyse save its mask PNG (used to crash)."""
    sample_dir = Path(__file__).resolve().parents[1] / "samples"
    files = [sample_dir / "urban_before_20240115.tif", sample_dir / "urban_after_20261115.tif"]
    final, _ = run_pipeline("Has built-up area increased?", files, job_id="regression-change")
    mask = Path(final["artifacts"]["change_mask"])
    assert mask.exists() and mask.suffix == ".png"
