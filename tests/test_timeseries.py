"""Development-over-the-years (Landsat + Sentinel-2 time series) tests, all offline."""

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from satquery import timeseries
from satquery.app import app
from satquery.router import rule_based_route
from satquery.timeseries import YearResult, _fit, classify, summarise


def _bands(n, r, g, s):
    shape = (4, 4)
    return {"B": np.full(shape, 0.05), "G": np.full(shape, g), "R": np.full(shape, r),
            "N": np.full(shape, n), "S": np.full(shape, s)}


def test_classify_separates_vegetation_water_built():
    assert (classify(_bands(n=0.40, r=0.05, g=0.08, s=0.20))[0] == 1).all()   # vegetation
    assert (classify(_bands(n=0.03, r=0.04, g=0.08, s=0.02))[0] == 0).all()   # water
    assert (classify(_bands(n=0.22, r=0.18, g=0.15, s=0.28))[0] == 2).all()   # built / bare
    nan = _bands(n=np.nan, r=0.1, g=0.1, s=0.1)
    cls, valid = classify(nan)
    assert (cls == -1).all() and not valid.any()


def test_fit_is_robust_to_one_outlier():
    points = [(2017, 0.10), (2018, 0.11), (2019, 0.12), (2020, 0.40), (2021, 0.14), (2022, 0.15)]
    slope, start, end = _fit(points)
    assert slope > 0
    assert end < 0.35  # the single 40% year does not become the headline
    assert _fit(points[:2]) is None


def _year(year, collection, built, veg, model=None):
    sensor = "Sentinel-2" if collection == "sentinel-2-l2a" else "Landsat 5"
    return YearResult(year=year, sensor=sensor, collection=collection, scene_dates=[f"{year}-02-15"],
                      resolution_m=10 if sensor == "Sentinel-2" else 30, valid_fraction=0.95,
                      shares={"water": 0.04, "vegetation": veg, "built_bare": built, "other": 1 - built - veg - 0.04},
                      model_built_up=model)


def test_summarise_reports_growth_and_keeps_sensors_apart():
    years = [_year(y, "landsat-c2-l2", 0.20 + 0.01 * i, 0.50 - 0.01 * i) for i, y in enumerate(range(1990, 2016, 5))]
    years += [_year(y, "sentinel-2-l2a", 0.50 + 0.01 * i, 0.25, model=0.08 + 0.01 * i)
              for i, y in enumerate(range(2017, 2025))]
    statement, stats = summarise(years)
    assert "grew" in statement
    assert stats["built_up_model"]["to"] > stats["built_up_model"]["from"]
    assert stats["long_term"]["sensor"] == "Landsat"
    assert stats["long_term"]["to_year"] == 2015  # Landsat-only, not mixed with Sentinel-2


def test_router_sends_development_questions_to_trend():
    for q in ("How has this area developed over the years?", "How has Patna changed since 2005?",
              "Show the urbanisation trend of Pune"):
        assert rule_based_route(q).task == "trend", q
    assert rule_based_route("Has built-up area increased?").task == "change"


def test_trend_job_end_to_end(monkeypatch, tmp_path):
    def fake(lat, lon, out_dir, on_progress=None, **_):
        out_dir.mkdir(parents=True, exist_ok=True)
        frame = out_dir / "2020-s2.png"
        Image.new("RGB", (8, 8), (90, 120, 60)).save(frame)
        hot = out_dir / "new-built-since-s2.png"
        Image.new("RGBA", (8, 8)).save(hot)
        if on_progress:
            on_progress("Analysed 1/1 years")
        return {"statement": "Built-up area grew: about 8% in 2017 to 15% in 2025.",
                "years": [{"year": 2020, "sensor": "Sentinel-2", "collection": "sentinel-2-l2a",
                           "scene_dates": ["2020-02-10"], "resolution_m": 10, "valid_fraction": 0.98,
                           "shares": {"water": 0.04, "vegetation": 0.3, "built_bare": 0.5, "other": 0.16},
                           "model_built_up": 0.1, "frame": str(frame), "confidence": "normal"}],
                "skipped": [], "stats": {}, "bounds": [lon - 0.045, lat - 0.045, lon + 0.045, lat + 0.045],
                "hotspots": {"since_s2": {"from": 2017, "to": 2025, "path": str(hot), "fraction": 0.05}},
                "grid": {}, "method": "test"}

    monkeypatch.setattr(timeseries, "analyse_development", fake)
    client = TestClient(app)
    job = client.post("/api/query", json={"question": "How has this area developed over the years?",
                                          "file_ids": [], "location": {"lat": 25.6, "lon": 85.1, "label": "Patna"}})
    job_id = job.json()["job_id"]
    for _ in range(400):
        if client.get(f"/api/jobs/{job_id}").json()["status"] in {"done", "failed"}:
            break
        time.sleep(0.05)
    result = client.get(f"/api/results/{job_id}").json()
    assert result["trace"]["task"] == "trend"
    assert "grew" in result["answer"] and "Patna" in result["answer"]

    ts = client.get(f"/api/results/{job_id}/timeseries").json()
    assert ts["years"][0]["frame_url"].endswith("/frames/2020-s2.png")
    assert "frame" not in ts["years"][0]  # local paths are not exposed
    assert client.get(ts["years"][0]["frame_url"]).headers["content-type"] == "image/png"
    assert client.get(ts["hotspots"]["since_s2"]["url"]).status_code == 200
    assert client.get(f"/api/results/{job_id}/frames/..%2Fsecret.png").status_code == 404
    assert client.get(f"/api/results/{job_id}/frames/other.png").status_code == 404


def test_trend_without_location_asks_for_one(monkeypatch):
    from satquery import pipeline

    final, trace = pipeline.run_pipeline("How has this area developed over the years?", [])
    assert trace.task == "trend"
    assert "Pick a location" in final["answer"]


def test_change_detection_types_and_dates_patches():
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    from satquery.changes import find_events, focus_from_question

    h = w = 60
    grid = (CRS.from_epsg(32645), from_origin(500000, 2800000, 20, 20), w, h)
    years = []
    for i, year in enumerate(range(2017, 2025)):
        cls = np.full((h, w), 1, np.int8)                 # vegetation everywhere
        cls[:, 30:40] = 0                                 # a river
        if year >= 2021:
            cls[10:20, 5:15] = 2                          # a new estate from 2021
            cls[24:26, 30:40] = 2                         # a bridge across the river
        years.append(YearResult(year=year, sensor="Sentinel-2", collection="sentinel-2-l2a",
                                scene_dates=[f"{year}-02-15"], resolution_m=10, valid_fraction=1.0,
                                shares={}, classes=cls))
    events, cat_map = find_events(years, grid, "sentinel2", min_after=2, min_before=2)
    by_cat = {e["category"]: e for e in events}
    assert by_cat["new_built"]["year"] == 2021 and by_cat["new_built"]["before_year"] == 2020
    assert by_cat["new_built"]["area_ha"] == 4.0
    assert by_cat["bridge"]["year"] == 2021 and by_cat["bridge"]["length_m"] >= 150
    assert cat_map[15, 10] > 0 and cat_map[50, 50] == 0
    assert "bridge" in focus_from_question("How many new bridges were built?")


def test_time_windows_and_place_names_in_questions():
    from satquery.resolver import _place_name
    from satquery.window import time_window

    assert time_window("what changed in lucknow in last year", 2026) == (2025, 2026)
    assert time_window("How has Patna changed since 2015?", 2026) == (2015, 2026)
    assert time_window("new buildings between 2019 and 2023", 2026) == (2019, 2023)
    assert time_window("changes in the past 5 years", 2026) == (2021, 2026)
    assert time_window("How has this area developed over the years?", 2026) is None
    assert rule_based_route("what changed in lucknow in last year").task == "trend"
    assert _place_name("what changed in lucknow in last year") == "Lucknow"
    assert _place_name("how has gorakhpur developed over the years") == "Gorakhpur"
    assert _place_name("What changed in Navi Mumbai between 2019 and 2024") == "Navi Mumbai"
    assert _place_name("How has this area developed over the years?") is None


def test_change_question_without_files_uses_archive(monkeypatch):
    from satquery import pipeline

    final, trace = pipeline.run_pipeline("What changed here?", [])
    assert trace.task == "trend"  # not the before/after task, which needs two images


def test_select_handles_identical_looking_events():
    from satquery.changes import _select

    def ev():
        return {"category": "new_built", "era": "sentinel2", "year": 2026, "area_ha": 1.0,
                "px": (np.array([1, 2]), np.array([3, 4]))}
    events = [ev(), ev(), ev()]
    assert len(_select(events, [])) == 3
