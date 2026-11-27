"""Flood vs permanent water using a dry-season Sentinel-1 reference."""

import datetime as dt
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from satquery.live_imagery import dry_season_window


def _sar(path: Path, vv: np.ndarray) -> Path:
    vh = vv - 7.0
    with rasterio.open(path, "w", driver="GTiff", height=vv.shape[0], width=vv.shape[1],
                       count=2, dtype="float32", crs="EPSG:32645",
                       transform=from_origin(700000, 2840000, 10, 10)) as dst:
        dst.write(np.stack([vv, vh]).astype("float32"))
        dst.descriptions = ("VV", "VH")
    return path


def _scenes(tmp_path: Path) -> tuple[Path, Path]:
    """200x200 px: a permanent river (rows 20-50) and a field flooded only now (rows 120-160)."""
    rng = np.random.default_rng(0)
    land = -8 + rng.normal(0, 1.0, (200, 200))
    dry = land.copy()
    dry[20:50] = -17 + rng.normal(0, 1.0, (30, 200))   # shallow dry-season river
    now = land.copy()
    now[20:50] = -21 + rng.normal(0, 1.0, (30, 200))   # same river, deeper
    now[120:160, 40:160] = -22 + rng.normal(0, 1.0, (40, 120))  # newly flooded field
    return _sar(tmp_path / "now.tif", now), _sar(tmp_path / "dry.tif", dry)


def test_flood_separated_from_permanent_water(tmp_path):
    from satquery.tools import flood_change

    now, dry = _scenes(tmp_path)
    result = flood_change(now, dry, "Jan-May 2026", job_id="flood-test")
    data = result.data
    field = 40 * 120 / (200 * 200)   # 12% of the scene
    river = 30 * 200 / (200 * 200)   # 15% of the scene
    assert abs(data["flood_fraction"] - field) < 0.03
    assert abs(data["permanent_water_fraction"] - river) < 0.04
    assert data["flood_present"] is True
    assert "lower" in data["dominant_quadrant"]
    assert "seasonal high water" in result.statement
    for key in ("flood_mask", "permanent_water"):
        assert Path(data["artifacts"][key]).exists()


def test_no_flood_when_only_permanent_water(tmp_path):
    from satquery.tools import flood_change

    rng = np.random.default_rng(1)
    vv = -8 + rng.normal(0, 1.0, (200, 200))
    vv[20:50] = -21 + rng.normal(0, 1.0, (30, 200))
    now = _sar(tmp_path / "now.tif", vv)
    dry = _sar(tmp_path / "dry.tif", vv + rng.normal(0, 0.5, vv.shape))
    result = flood_change(now, dry, "Jan-May 2026")
    assert result.data["flood_fraction"] < 0.01
    assert result.statement.startswith("No significant flooding")


def test_dry_season_window():
    assert dry_season_window(dt.date(2026, 11, 27)) == (dt.date(2026, 1, 1), dt.date(2026, 5, 31))
    assert dry_season_window(dt.date(2026, 3, 10)) == (dt.date(2025, 1, 1), dt.date(2025, 5, 31))


def test_pipeline_uses_reference_for_flood_question(tmp_path, monkeypatch):
    from satquery import live_imagery
    from satquery.pipeline import run_pipeline

    now, dry = _scenes(tmp_path)
    monkeypatch.setenv("SATQUERY_LIVE_IMAGERY", "1")
    ref = live_imagery.DryReference(dry, [dt.date(2026, 3, 1), dt.date(2026, 4, 1)],
                                    "Jan-May 2026")
    monkeypatch.setattr(live_imagery, "fetch_dry_reference", lambda *a, **k: (ref, ["ok"]))
    final, trace = run_pipeline("Which areas are flooded?", [now], job_id="flood-pipe")
    tools = [s.tool for s in trace.steps]
    assert tools[-2:] == ["dry_season_reference", "flood_change"]
    assert "seasonal high water" in final["answer"]
    assert {"flood_mask", "permanent_water"} <= set(final["artifacts"])
    assert trace.imagery["dry_season_reference"]["season"] == "Jan-May 2026"


def test_small_rasters_skip_reference(monkeypatch):
    """Synthetic 64 px samples are not real places: no real-world reference is fetched."""
    from satquery import live_imagery
    from satquery.pipeline import run_pipeline

    monkeypatch.setenv("SATQUERY_LIVE_IMAGERY", "1")
    called = []
    monkeypatch.setattr(live_imagery, "fetch_dry_reference",
                        lambda *a, **k: called.append(1) or (None, []))
    samples = Path(__file__).resolve().parents[1] / "samples"
    run_pipeline("Which areas are flooded?", [samples / "flood_optical_20261123.tif",
                                              samples / "flood_sar_20261123.tif"])
    assert called == []
