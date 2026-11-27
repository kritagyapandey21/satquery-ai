from pathlib import Path

import httpx

from satquery.models import RouterResult
from satquery.resolver import resolve_imagery


def route(question: str) -> RouterResult:
    return RouterResult(task="cross_modal", normalized_question=question)


def test_attached_has_priority(tmp_path: Path) -> None:
    image = tmp_path / "attached.tif"
    image.write_bytes(b"raster")
    result = resolve_imagery(route("Describe this"), [str(image)])
    assert result.source == "attached"
    assert result.files == [image]


def test_local_library_resolves_flood_without_upload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SATQUERY_DATA_DIR", str(tmp_path))
    library = tmp_path / "library"
    library.mkdir()
    optical = tmp_path / "flood-optical.tif"
    sar = tmp_path / "flood-sar.tif"
    optical.write_bytes(b"x")
    sar.write_bytes(b"x")
    (library / "index.json").write_text(
        '{"items":[{"id":"o","name":"Flood optical","bbox":[78,22,79,23],"date":"2026-11-23","sensor":"OPTICAL","path":"'
        + str(optical).replace("\\", "/")
        + '"},{"id":"s","name":"Flood SAR","bbox":[78,22,79,23],"date":"2026-11-23","sensor":"SAR","path":"'
        + str(sar).replace("\\", "/")
        + '"}]}',
        encoding="utf-8",
    )
    result = resolve_imagery(route("Which areas are flooded?"))
    assert result.source == "local library"
    assert len(result.files) == 2


def test_recent_imagery_failure_falls_back(monkeypatch) -> None:
    """Offline: the recent-imagery fetch fails and the resolver continues gracefully."""
    monkeypatch.setenv("SATQUERY_LIVE_IMAGERY", "1")

    def fail(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "post", fail)
    monkeypatch.setattr(httpx, "get", fail)
    result = resolve_imagery(route("Which areas are flooded in Delhi?"))
    assert result.source in {"needs_input", "saved default region", "local library"}
    assert any("fetch failed" in note for note in result.notes)


def test_recent_imagery_used_when_available(tmp_path: Path, monkeypatch) -> None:
    import datetime as dt

    from satquery import live_imagery

    monkeypatch.setenv("SATQUERY_LIVE_IMAGERY", "1")
    image = tmp_path / "live-sar-s1.tif"
    image.write_bytes(b"x")
    today = dt.date.today()
    fake = live_imagery.LiveImage(image, "SAR", "sentinel-1-rtc", "item-1",
                                  today - dt.timedelta(days=3))
    seen = {}

    def fake_fetch(bbox, task, out_dir):
        seen["bbox"] = bbox
        return [fake], ["Fetched sentinel-1-rtc"]

    monkeypatch.setattr(live_imagery, "fetch_latest", fake_fetch)
    result = resolve_imagery(route("Which areas are flooded in Patna?"))
    assert result.source == "recent satellite imagery"
    assert result.files == [image]
    assert result.place == "Patna" and result.acquired == {"SAR": fake.acquired.isoformat()}
    assert 85.0 <= seen["bbox"][0] <= 85.3  # Patna's bounding box from the city list


def test_no_recent_imagery_falls_back_to_library(tmp_path: Path, monkeypatch) -> None:
    from satquery import live_imagery

    monkeypatch.setenv("SATQUERY_LIVE_IMAGERY", "1")
    monkeypatch.setenv("SATQUERY_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(live_imagery, "fetch_latest",
                        lambda *a: ([], ["No SAR image in the last 30 days."]))
    (tmp_path / "library").mkdir()
    img = tmp_path / "patna-optical.tif"
    img.write_bytes(b"x")
    (tmp_path / "library" / "index.json").write_text(
        '{"items":[{"id":"p","name":"Patna optical","bbox":[85.0,25.5,85.3,25.7],'
        '"date":"2026-01-01","sensor":"OPTICAL","path":"' + str(img).replace("\\", "/") + '"}]}',
        encoding="utf-8")
    result = resolve_imagery(RouterResult(task="caption",
                                          normalized_question="Describe Patna"))
    assert result.source == "local library" and result.files == [img]
    assert any("No SAR image" in note for note in result.notes)


def test_ask_back_when_nothing_available(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SATQUERY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SATQUERY_ENABLE_STAC", "0")
    result = resolve_imagery(route("What is visible?"))
    assert result.source == "needs_input"
    assert result.files == []


def test_map_location_takes_priority(tmp_path: Path, monkeypatch) -> None:
    from satquery import live_imagery

    monkeypatch.setenv("SATQUERY_LIVE_IMAGERY", "1")
    seen = {}

    def fake_fetch(bbox, task, out_dir):
        seen["bbox"] = bbox
        return [], ["No SAR image in the last 30 days."]

    monkeypatch.setattr(live_imagery, "fetch_latest", fake_fetch)
    # The question names Delhi, but the map pin (Kochi) wins.
    resolve_imagery(route("Which areas are flooded in Delhi?"), [],
                    location={"lat": 9.97, "lon": 76.28, "label": "Kochi, Kerala"})
    lon0, lat0, lon1, lat1 = seen["bbox"]
    assert lat0 < 9.97 < lat1 and lon0 < 76.28 < lon1
