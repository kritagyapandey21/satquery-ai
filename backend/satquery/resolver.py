"""Priority-based imagery resolver.

Order: attached files -> newest Sentinel imagery of the named place (if <= 30 days old)
-> local library -> saved default region -> ask the user.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import httpx

from .models import RouterResult


GAZETTEER: dict[str, tuple[float, float, float, float]] = {
    "delhi": (77.0, 28.4, 77.4, 28.8),
    "mumbai": (72.7, 18.8, 73.1, 19.3),
    "chennai": (80.1, 12.8, 80.4, 13.2),
    "kolkata": (88.2, 22.4, 88.5, 22.8),
    "bengaluru": (77.4, 12.8, 77.8, 13.2),
    "hyderabad": (78.2, 17.2, 78.7, 17.6),
    "pune": (73.7, 18.4, 74.1, 18.7),
    "ahmedabad": (72.4, 22.9, 72.8, 23.2),
    "jaipur": (75.7, 26.8, 76.0, 27.1),
    "lucknow": (80.8, 26.7, 81.1, 27.0),
    "kanpur": (80.2, 26.3, 80.5, 26.6),
    "bhopal": (77.2, 23.1, 77.5, 23.4),
    "chandigarh": (76.7, 30.6, 76.9, 30.9),
    "srinagar": (74.7, 34.0, 75.0, 34.2),
    "shimla": (77.0, 31.0, 77.2, 31.2),
    "patna": (85.0, 25.5, 85.3, 25.7),
    "ranchi": (85.2, 23.2, 85.4, 23.5),
    "bhubaneswar": (85.7, 20.2, 86.0, 20.5),
    "guwahati": (91.6, 26.1, 91.9, 26.3),
    "kochi": (76.1, 9.8, 76.4, 10.1),
}


@dataclass
class ResolverResult:
    source: str
    files: list[Path]
    notes: list[str]
    place: str | None = None
    acquired: dict[str, str] | None = None  # sensor -> ISO date, for recent imagery

    def model_dump(self) -> dict:
        return {"source": self.source,
                "files": [str(path) for path in self.files],
                "notes": self.notes, "place": self.place, "acquired": self.acquired}


PLACE_PATTERN = re.compile(
    r"\b(?:in|at|near|around|over|of|for)\s+([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){0,3})")
# Lower-case questions ("what changed in lucknow in last year"): a name after a preposition,
# ending before time words or punctuation.
LOWER_PLACE = re.compile(
    r"\b(?:in|at|near|around|of|for)\s+([a-z][a-z'-]+(?:\s+[a-z][a-z'-]+){0,2}?)"
    r"(?=\s+(?:in|over|during|since|between|from|last|past|this|the|after|before|and|area|city)\b|\s*[?.!,]|\s*$)")
# "how has gorakhpur developed", "has pune grown"
SUBJECT_PLACE = re.compile(
    r"\b(?:how\s+(?:has|have|did|is)|has|have|did)\s+([a-z][a-z'-]+(?:\s+[a-z][a-z'-]+){0,2}?)\s+"
    r"(?:changed?|developed?|grown|grow|evolved?|expanded?|urbani[sz]ed?|been\s+developing)\b")
NOT_PLACES = {"the", "this", "that", "here", "there", "last", "past", "this area", "the area", "the city",
              "years", "the years", "time", "recent", "it", "my area", "general"}


def _place_name(question: str) -> str | None:
    match = PLACE_PATTERN.search(question)
    if match:
        return match.group(1)
    lowered = question.lower()
    subject = SUBJECT_PLACE.search(lowered)
    candidates = ([subject] if subject else []) + list(LOWER_PLACE.finditer(lowered))
    for match in candidates:
        name = match.group(1).strip()
        if name not in NOT_PLACES and not name.startswith(("the ", "last ", "past ", "this ")):
            return name.title()
    return None


def _locate(router_result: RouterResult,
            location: dict | None = None) -> tuple[str | None, tuple | None]:
    """Find the place: a map-picked location first, then the city list, then geocoding."""
    if location and "lat" in location and "lon" in location:
        lat, lon = float(location["lat"]), float(location["lon"])
        name = location.get("label") or f"{lat:.3f}, {lon:.3f}"
        return name, (lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05)
    name = router_result.place or _place_name(router_result.normalized_question)
    place, bbox = _place_query(router_result)
    # "Navi Mumbai" must not resolve to the "Mumbai" list entry: a longer spoken name wins.
    if bbox and not (name and place and len(name) > len(place) and place in name.lower()):
        return place.title(), bbox
    if not name:
        return None, None
    point = _geocode(name)
    if not point:
        return name, None
    lon, lat = point
    return name, (lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05)


def _data_dir() -> Path:
    return Path(os.getenv("SATQUERY_DATA_DIR", "data")).resolve()


def _bbox_overlap(a: tuple[float, float, float, float],
                  b: tuple[float, float, float, float]) -> float:
    west = max(a[0], b[0])
    south = max(a[1], b[1])
    east = min(a[2], b[2])
    north = min(a[3], b[3])
    if east <= west or north <= south:
        return 0.0
    return ((east - west) * (north - south)) / (
        (a[2] - a[0]) * (a[3] - a[1])
    )


def _place_query(router_result: RouterResult) -> tuple[str | None, tuple[float, float, float, float] | None]:
    text = (router_result.normalized_question + " " + (router_result.place or "")).lower()
    for place, bbox in GAZETTEER.items():
        if place in text:
            return place, bbox
    return None, None


def _library_entries() -> list[dict]:
    index = _data_dir() / "library" / "index.json"
    if not index.exists():
        return []
    try:
        payload = json.loads(index.read_text(encoding="utf-8"))
        return payload.get("items", [])
    except (json.JSONDecodeError, OSError):
        return []


def _resolve_library(router_result: RouterResult,
                     bbox_override: tuple | None = None) -> list[Path]:
    place, bbox = _place_query(router_result)
    if bbox_override:
        bbox = bbox_override
    entries = _library_entries()
    if not entries:
        return []

    candidates = entries
    if bbox:
        candidates = [
            entry for entry in entries
            if _bbox_overlap(tuple(entry["bbox"]), bbox) > 0
        ]
    if not candidates:
        return []

    dates = router_result.dates
    if dates:
        target = dates[-1]
        candidates.sort(key=lambda entry: abs(
            (date.fromisoformat(entry.get("date") or "1970-01-01").toordinal()
             - date.fromisoformat(target[:10].replace("/", "-")).toordinal())
            if len(target) >= 10 else 999999
        ))

    selected = candidates[:]
    text = (router_result.normalized_question + " " + (router_result.place or "")).lower()
    preferred_terms: list[str] = []
    if "flood" in text or "water" in text:
        preferred_terms = ["flood"]
    elif "change" in text or "built" in text or "urban" in text:
        preferred_terms = ["urban", "before", "after"]
    elif "describe" in text or "caption" in text:
        preferred_terms = ["cloudy"]
    if preferred_terms:
        selected = [
            entry for entry in selected
            if any(term in str(entry.get("name", "")).lower() for term in preferred_terms)
        ] or selected
    def resolve_path(entry: dict) -> Path:
        path = Path(entry["path"])
        if path.is_absolute():
            return path
        candidates = [
            path,
            Path.cwd() / path,
            Path(__file__).resolve().parents[2] / path,
        ]
        return next((candidate for candidate in candidates if candidate.exists()), candidates[-1])

    if router_result.task in {"cross_modal", "vqa"}:
        pairs = [resolve_path(entry) for entry in selected
                 if entry.get("sensor", "").upper() in {"OPTICAL", "SAR"}]
        existing_pairs = [path for path in pairs if path.exists()]
        if len(existing_pairs) >= 2:
            return existing_pairs[-2:]
    for entry in selected:
        path = resolve_path(entry)
        if path.exists():
            return [path]
    return []


def _geocode(place: str) -> tuple[float, float] | None:
    try:
        response = httpx.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": place, "format": "json", "limit": 1},
            headers={"User-Agent": "SatQuery-AI/1.0"},
            timeout=8,
        )
        response.raise_for_status()
        items = response.json()
        if items:
            return float(items[0]["lon"]), float(items[0]["lat"])
    except (httpx.HTTPError, ValueError, KeyError, json.JSONDecodeError):
        return None
    return None


def resolve_imagery(router_result: RouterResult,
                    attached_ids: Iterable[str] = (),
                    location: dict | None = None) -> ResolverResult:
    attached = [item for item in attached_ids if item]
    if attached:
        # IDs are resolved to paths by jobs.py; this branch is retained for direct callers.
        paths = [Path(item) for item in attached if Path(item).exists()]
        if paths:
            return ResolverResult("attached", paths, ["User-attached imagery used first"])

    # Prefer the newest Sentinel imagery of the named place; fall back to local imagery.
    live_notes: list[str] = []
    place_name, place_bbox = _locate(router_result, location)
    from . import live_imagery

    if not live_imagery.enabled():
        live_notes.append("Recent-imagery lookup is disabled (SATQUERY_LIVE_IMAGERY=0).")
    elif router_result.task == "change":
        live_notes.append("Change questions need two dates; using local before/after imagery.")
    elif place_bbox is None:
        live_notes.append("No place named in the question, so no recent imagery was searched.")
    else:
        images, notes = live_imagery.fetch_latest(
            place_bbox, router_result.task, _data_dir() / "uploads")
        live_notes += notes
        if images:
            summary = ", ".join(
                f"{'Sentinel-1 radar' if im.sensor == 'SAR' else 'Sentinel-2 optical'} "
                f"from {im.acquired} ({im.age_days} days old)" for im in images)
            return ResolverResult(
                "recent satellite imagery", [im.path for im in images],
                [f"Place: {place_name}", f"Using {summary}", *notes],
                place=place_name,
                acquired={im.sensor: im.acquired.isoformat() for im in images},
            )

    library = _resolve_library(router_result, place_bbox if location else None)
    if library:
        return ResolverResult("local library", library,
                              [*live_notes, "Fell back to imagery from data/library/index.json"])
    online_note = " ".join(live_notes) or "No recent imagery was found"

    settings = _data_dir() / "settings.json"
    if settings.exists():
        try:
            payload = json.loads(settings.read_text(encoding="utf-8"))
            default_files = [Path(path) for path in payload.get("default_files", [])]
            existing = [path for path in default_files if path.exists()]
            if existing:
                return ResolverResult("saved default region", existing,
                                      [online_note, "Used data/settings.json"])
        except (json.JSONDecodeError, OSError):
            pass

    return ResolverResult(
        "needs_input",
        [],
        [online_note, "No attached, library, online, or saved-default imagery was available"],
    )
