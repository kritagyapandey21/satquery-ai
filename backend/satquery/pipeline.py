"""Small Phase 2 orchestration pipeline for tests and later API jobs."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable
import os

from .backends import get_model_backend
from .models import ToolResult, TraceRecord
from .router import anthropic_route
from .tools import (
    change_analyse,
    cloud_check,
    flood_change,
    sar_segment,
    vlm_caption,
    vlm_ground,
    vlm_vqa,
)
from .trace import timed_step
from .verifier import verify_cross_sensor
from .raster_profile import profile_raster
from .resolver import resolve_imagery


CLOUD_SUGGEST = 0.2  # suggest SAR when at least this much of the optical scene is cloud
FLOOD_WORDS = ("flood", "inundat", "submerg", "waterlog", "deluge")
FLOOD_MIN_PIXELS = 128  # smaller rasters (e.g. synthetic samples) are not real places


def _flood_vs_dry_season(question: str, sar: Path, trace: TraceRecord,
                         job_id: str | None,
                         stage: Callable[[str], None] = lambda _n: None) -> ToolResult | None:
    """For flood questions: compare current SAR water with a dry-season reference.

    Returns the flood_change result, or None (non-flood question, small/synthetic
    raster, lookup disabled, or no reference), in which case the caller keeps the
    plain water-extent answer. Every attempt is recorded in the trace.
    """
    import rasterio

    from . import live_imagery

    if not any(word in question.lower() for word in FLOOD_WORDS):
        return None
    notes = trace.imagery.setdefault("resolver_notes", [])
    with rasterio.open(sar) as dataset:
        small = min(dataset.width, dataset.height) < FLOOD_MIN_PIXELS
    if small or not live_imagery.enabled():
        notes.append("Flood extent not separated from permanent water: "
                     + ("raster too small for a real-world reference." if small
                        else "recent-imagery lookup is disabled."))
        return None
    out_dir = Path(os.getenv("SATQUERY_DATA_DIR", "data")).resolve() / "uploads"
    stage("Building dry-season reference")
    (reference, ref_notes), step = timed_step(
        "dry_season_reference", {"file": str(sar)},
        lambda: live_imagery.fetch_dry_reference(sar, out_dir),
    )
    step.result = {"data": {"reference": str(reference.path) if reference else None,
                            "season": reference.season if reference else None,
                            "dates": [d.isoformat() for d in reference.dates] if reference else [],
                            "notes": ref_notes}}
    trace.steps.append(step)
    notes.extend(ref_notes)
    if reference is None:
        notes.append("Showing total water extent only (it includes permanent rivers/lakes).")
        return None
    stage("Separating flood from permanent water")
    result, flood_step = timed_step(
        "flood_change",
        {"current": str(sar), "reference": str(reference.path), "season": reference.season},
        lambda: flood_change(sar, reference.path, reference.season, job_id),
    )
    trace.steps.append(flood_step)
    trace.imagery["dry_season_reference"] = {
        "file": str(reference.path), "season": reference.season,
        "dates": [d.isoformat() for d in reference.dates]}
    return result


def _fill_cloud_gap(result: ToolResult, sar: Path | None, answer: str, confidence: float,
                    demo_mode: bool, trace: TraceRecord, job_id: str | None):
    """Use SAR to see beneath cloud in single-image optical answers.

    Returns (answer, confidence, demo_mode, verifier-or-None). The land-cover model
    reports the optical cloud share; with a SAR image the water map covers the
    whole scene, without one the user is told to add SAR.
    """
    from .models import VerificationResult

    cloud_share = float(result.data.get("cloud_share", 0.0))
    if cloud_share < 0.05:
        return answer, confidence, demo_mode, None
    if sar is None:
        if cloud_share >= CLOUD_SUGGEST:
            answer += (" Add a SAR image of the same area to see beneath the cloud: "
                       "radar is not blocked by cloud.")
        return answer, confidence, demo_mode, None
    sar_result, sar_step = timed_step(
        "sar_segment", {"file": str(sar), "reason": "optical cloud gap"},
        lambda: sar_segment(sar, job_id),
    )
    trace.steps.append(sar_step)
    answer += f" Beneath the cloud, SAR shows: {sar_result.statement}"
    sar_conf = float(sar_result.data.get("confidence", 0.5))
    confidence = max(confidence, sar_conf * 0.9)
    verifier = VerificationResult(
        verdict="SAR used for cloud-covered area",
        trusted_source="optical for clear areas, SAR under cloud",
        reason=(f"About {cloud_share:.0%} of the optical image is cloud; SAR sees through "
                "cloud, so the water map for those areas comes from SAR."),
        confidence=round(confidence, 3),
    )
    return answer, confidence, demo_mode or bool(sar_result.demo_mode), verifier


def _run_trend(question: str, route, job_id: str | None, location: dict | None,
               stage: Callable[[str], None]) -> tuple[dict, TraceRecord]:
    """Multi-year development analysis (Landsat 1990-2015 + Sentinel-2 2017-now)."""
    from .resolver import _data_dir, _locate
    from .changes import focus_from_question
    from .timeseries import analyse_development
    from .window import latest_analysis_year, time_window

    stage("Finding imagery")
    place, bbox = _locate(route, location)
    trace = TraceRecord(query=question, task="trend",
                        imagery={"source": "Microsoft Planetary Computer (Landsat C2 L2 + Sentinel-2 L2A)",
                                 "files": [], "resolver_notes": [], "place": place, "acquired": None})
    if not bbox:
        trace.steps = []
        trace.final = {
            "answer": ("Pick a location on the map (or name a city in the question) so the "
                       "multi-year analysis knows which area to study."),
            "confidence": 0.0, "demo_mode": False, "models": [],
            "verifier": {"verdict": "No imagery supplied", "trusted_source": "none",
                         "reason": "No location was given for the time series.", "confidence": 0.0},
        }
        return trace.final, trace
    lon = (bbox[0] + bbox[2]) / 2
    lat = (bbox[1] + bbox[3]) / 2
    out_dir = _data_dir() / "outputs" / (job_id or "adhoc") / "timeseries"
    window = time_window(question, latest_analysis_year())
    stage("Building multi-year time series")
    result, step = timed_step(
        "development_timeseries", {"lat": round(lat, 5), "lon": round(lon, 5), "place": place},
        lambda: analyse_development(lat, lon, out_dir, on_progress=stage,
                                    focus=focus_from_question(question), window=window),
    )
    # Keep the trace small: the per-year detail is served by /timeseries.
    step.result = {"statement": result["statement"], "stats": result["stats"],
                   "changes": result.get("changes", {}).get("totals", {}),
                   "skipped": result["skipped"], "years": len(result["years"]),
                   "data": {"method": result["method"]}}
    trace.steps.append(step)
    trace.imagery["timeseries"] = result
    years = result["years"]
    s2 = [y for y in years if y["collection"] == "sentinel-2-l2a"]
    if not years:
        answer, confidence = "No cloud-free Landsat or Sentinel-2 scenes were found for this area.", 0.0
    else:
        answer = result["statement"]
        confidence = 0.8 if len(s2) >= 5 else 0.6 if s2 else 0.45
    where = f" for {place}" if place else ""
    span = f"{years[0]['year']}–{years[-1]['year']}" if years else ""
    if window and years:
        span = f"{window[0]}–{window[1]}"
    final = {
        "answer": (f"{'Changes' if window else 'Development'}{where} ({span}): {answer}") if years else answer,
        "confidence": confidence,
        "demo_mode": False,
        "models": ["ResNet-18 land-cover model (EuroSAT, trained)",
                   "Spectral indices NDVI / MNDWI / NDBI", "Linear trend fit",
                   "Per-pixel change dating and patch typing"],
        "artifacts": {},
        "verifier": {"verdict": "Multi-year, multi-sensor" if years else "No imagery supplied",
                     "trusted_source": "Sentinel-2 (2017+); Landsat lower confidence",
                     "reason": ("Trends are fitted across all years so one hazy or unusual scene cannot "
                                "dominate. Landsat (30 m) years are compared only with Landsat."),
                     "confidence": confidence},
    }
    trace.final = final
    return final, trace


def run_pipeline(question: str, files: Iterable[str | Path],
                 job_id: str | None = None,
                 overrides: dict[str, str] | None = None,
                 attached_ids: Iterable[str] | None = None,
                 location: dict | None = None,
                 on_stage: Callable[[str], None] | None = None) -> tuple[dict, TraceRecord]:
    """Run the SatQuery pipeline.

    `location` is a map-picked place ({"lat", "lon", "label"?}); `on_stage` receives
    human-readable progress stages for the UI.
    """

    stage = on_stage or (lambda _name: None)
    paths = [Path(path) for path in files]
    stage("Understanding question")
    route = anthropic_route(question)
    if route.task == "change" and not paths:
        # No before/after images attached: measure the change from the satellite archive.
        route = route.model_copy(update={"task": "trend"})
    if route.task == "trend":
        if not paths:
            return _run_trend(question, route, job_id, location, stage)
        route = route.model_copy(update={"task": "change"})  # attached files: before/after
    resolver_result = None
    if not paths:
        stage("Finding imagery")
        resolver_result = resolve_imagery(route, attached_ids or [], location=location)
        paths = resolver_result.files
    stage("Running models")
    trace = TraceRecord(
        query=question,
        task=route.task,
        imagery={
            "source": (
                resolver_result.source if resolver_result
                else ("attached file" if paths else "none")
            ),
            "files": [str(path) for path in paths],
            "resolver_notes": resolver_result.notes if resolver_result else [],
            "place": resolver_result.place if resolver_result else None,
            "acquired": resolver_result.acquired if resolver_result else None,
        },
    )
    if not paths:
        trace.steps = []
        trace.final = {
            "answer": "Please attach a satellite image or choose a sample first.",
            "confidence": 0.0,
            "demo_mode": False,
            "verifier": {
                "verdict": "No imagery supplied",
                "trusted_source": "none",
                "reason": "The analysis stopped before using an image.",
                "confidence": 0.0,
            },
        }
        return trace.final, trace
    if route.clarification:
        trace.final = {"answer": route.clarification,
                       "confidence": 0.0,
                       "clarification": True}
        return trace.final, trace

    backend = get_model_backend()
    overrides = overrides or {}
    profiles = {}
    roles = {}
    for path in paths:
        override = overrides.get(str(path)) or overrides.get(path.name)
        profile = profile_raster(path)
        role = override.lower() if override else profile.kind.lower()
        roles[str(path)] = role
        profiles[str(path)] = profile

    trace.imagery["profiles"] = [
        {"file": str(path), "detected_kind": profiles[str(path)].kind,
         "confidence": profiles[str(path)].confidence,
         "evidence": profiles[str(path)].evidence,
         "override": overrides.get(str(path)) or overrides.get(path.name)}
        for path in paths
    ]

    optical = next((p for p in paths if roles[str(p)] == "optical"), None)
    sar = next((p for p in paths if roles[str(p)] == "sar"), None)

    demo_mode = False
    answer = "The analysis could not run because no image was provided."
    confidence = 0.0
    verifier = None

    if route.task == "change":
        before = next((p for p in paths if roles[str(p)] == "before"), paths[0] if paths else None)
        after = next((p for p in paths if roles[str(p)] == "after"),
                     paths[1] if len(paths) > 1 else before)
        if before and after:
            result, step = timed_step(
                "change_analyse",
                {"before": str(before), "after": str(after)},
                lambda: change_analyse(before, after, job_id),
            )
            trace.steps.append(step)
            answer = result.statement
            confidence = 0.65
            demo_mode = bool(result.demo_mode)
    elif route.task == "caption" and optical:
        result, step = timed_step(
            "vlm_caption", {"file": str(optical)},
            lambda: vlm_caption(backend, optical),
        )
        trace.steps.append(step)
        answer = result.statement
        confidence = result.data["confidence"]
        demo_mode = bool(result.demo_mode)
        answer, confidence, demo_mode, verifier = _fill_cloud_gap(
            result, sar, answer, confidence, demo_mode, trace, job_id)
    elif route.task == "ground" and optical:
        result, step = timed_step(
            "vlm_ground", {"prompt": route.normalized_question, "file": str(optical)},
            lambda: vlm_ground(backend, optical, route.normalized_question),
        )
        trace.steps.append(step)
        answer = result.statement
        confidence = result.data["confidence"]
        demo_mode = bool(result.demo_mode)
    elif optical and sar:
        vlm_result, vlm_step = timed_step(
            "vlm_vqa", {"question": route.normalized_question, "file": str(optical)},
            lambda: vlm_vqa(backend, optical, route.normalized_question),
        )
        trace.steps.append(vlm_step)
        sar_result, sar_step = timed_step(
            "sar_segment", {"file": str(sar)},
            lambda: sar_segment(sar, job_id),
        )
        trace.steps.append(sar_step)
        cloud_result, cloud_step = timed_step(
            "cloud_check", {"file": str(optical)},
            lambda: cloud_check(optical),
        )
        trace.steps.append(cloud_step)
        stage("Cross-checking sensors")
        verifier, verify_step = timed_step(
            "cross_modal_verifier",
            {"cloud_fraction": cloud_result.data["cloud_fraction"]},
            lambda: verify_cross_sensor(
                vlm_result.data,
                {"statement": sar_result.statement,
                 "water_fraction": sar_result.data["water_fraction"],
                 "confidence": sar_result.data.get("confidence", 0.7)},
                cloud_result.data["cloud_fraction"],
            ),
        )
        trace.steps.append(verify_step)
        cloud_threshold = float(os.getenv("SATQUERY_CLOUD_THRESHOLD", "0.4"))
        flood_question = any(word in route.normalized_question.lower()
                             for word in ("flood", "water"))
        if flood_question and cloud_result.data["cloud_fraction"] >= cloud_threshold:
            answer = sar_result.statement
            confidence = max(0.76, verifier.confidence)
            trace.imagery["resolver_notes"].append(
                f"Optical cloud fraction {cloud_result.data['cloud_fraction']:.0%} "
                f"exceeded threshold {cloud_threshold:.0%}; SAR was preferred for flood/water analysis."
            )
        else:
            answer = vlm_result.statement
            confidence = verifier.confidence
        demo_mode = vlm_result.demo_mode or sar_result.demo_mode
        flood = _flood_vs_dry_season(route.normalized_question, sar, trace, job_id, stage)
        if flood is not None:
            answer = flood.statement
            demo_mode = demo_mode or flood.demo_mode
    elif route.task == "cross_modal" and (optical or sar):
        if sar:
            result, step = timed_step(
                "sar_segment", {"file": str(sar)}, lambda: sar_segment(sar, job_id),
            )
        else:
            result, step = timed_step(
                "vlm_vqa",
                {"question": route.normalized_question, "file": str(optical)},
                lambda: vlm_vqa(backend, optical, route.normalized_question),
            )
        trace.steps.append(step)
        answer = result.statement
        confidence = result.data.get("confidence", 0.65)
        demo_mode = bool(result.demo_mode)
        if sar:
            flood = _flood_vs_dry_season(route.normalized_question, sar, trace, job_id, stage)
            if flood is not None:
                answer = flood.statement
                demo_mode = demo_mode or flood.demo_mode
    elif optical:
        result, step = timed_step(
            "vlm_vqa",
            {"question": route.normalized_question, "file": str(optical)},
            lambda: vlm_vqa(backend, optical, route.normalized_question),
        )
        trace.steps.append(step)
        answer = result.statement
        confidence = result.data["confidence"]
        demo_mode = bool(result.demo_mode)
        answer, confidence, demo_mode, verifier = _fill_cloud_gap(
            result, None, answer, confidence, demo_mode, trace, job_id)

    artifacts: dict[str, str] = {}
    for step in trace.steps:
        artifacts.update(step.result.get("data", {}).get("artifacts", {}))
    for step in trace.steps:
        if step.tool == "vlm_ground":
            artifacts["bbox"] = "trace-bbox"

    if resolver_result and resolver_result.acquired:
        # Fetched imagery is recent, not live: always say how old it is.
        import datetime as dt

        today = dt.date.today()
        parts = []
        for sensor, day in sorted(resolver_result.acquired.items(), reverse=True):
            age = (today - dt.date.fromisoformat(day)).days
            name = "Sentinel-1 radar" if sensor == "SAR" else "Sentinel-2 optical"
            parts.append(f"{name} from {day} ({age} day{'s' if age != 1 else ''} old)")
        where = f" of {resolver_result.place}" if resolver_result.place else ""
        answer = f"Based on {' and '.join(parts)}{where}: {answer}"

    models: list[str] = []
    for step in trace.steps:
        data = step.result.get("data", {})
        used = data.get("backend") or data.get("method")
        if used and used not in models:
            models.append(used)

    final = {
        "answer": answer,
        "confidence": confidence,
        "demo_mode": demo_mode,
        "models": models,
        "artifacts": artifacts,
        "verifier": verifier.model_dump() if verifier else {
            "verdict": "Single-sensor input",
            "trusted_source": "available image",
            "reason": "No cross-sensor check was possible because only one sensor was supplied.",
            "confidence": confidence,
        },
    }
    trace.final = final
    return final, trace
