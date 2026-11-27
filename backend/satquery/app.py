"""FastAPI entry point for SatQuery AI."""

from pathlib import Path
import io
import os
import zipfile

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .jobs import (
    create_job,
    get_job,
    get_result,
    get_trace,
    list_history,
    save_upload,
    delete_job,
    clear_history,
    TRACE_DIR,
    get_file_record,
)
from .report import build_pdf
from .validation import validate_files
from .evidence import raster_bounds, render_raster_png, render_mask_png

app = FastAPI(title="SatQuery AI", version="0.6.0")


@app.on_event("startup")
def _warm_trained_models() -> None:
    """Load trained weights once at startup so the first query is not slow."""
    import threading

    def load() -> None:
        try:
            from .trained_models import get_landcover, get_sar_segmenter

            get_landcover()
            get_sar_segmenter()
        except Exception:  # never block startup; the pipeline falls back to baselines
            pass

    threading.Thread(target=load, daemon=True).start()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _optical_and_sar(trace, paths: list[Path]) -> tuple[Path | None, Path | None]:
    """Pick the optical and SAR rasters using the profiler's verdict (or user override)."""
    kinds = {}
    for profile in trace.imagery.get("profiles", []) or []:
        kind = (profile.get("override") or profile.get("detected_kind") or "").lower()
        kinds[profile.get("file")] = kind
    if kinds:
        optical = next((p for p in paths if kinds.get(str(p)) in {"optical", "before", "after"}), None)
        sar = next((p for p in paths if kinds.get(str(p)) == "sar"), None)
        if optical or sar:
            return optical, sar
    optical = next((path for path in paths if "sar" not in path.stem.lower()), None)
    sar = next((path for path in paths if "sar" in path.stem.lower()), None)
    return optical, sar


SAR_MASKS = {"water_mask", "permanent_water", "flood_mask"}


def _bbox_to_lonlat(bbox: list[float], raster: Path) -> tuple[float, float, float, float]:
    """Project a pixel box [x0, y0, x1, y1] onto the raster's lon/lat bounds."""
    import rasterio

    with rasterio.open(raster) as dataset:
        width, height = dataset.width, dataset.height
    west, south, east, north = raster_bounds(raster)
    x0, y0, x1, y1 = bbox
    return (west + (x0 / width) * (east - west),
            north - (y1 / height) * (north - south),
            west + (x1 / width) * (east - west),
            north - (y0 / height) * (north - south))


class Location(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    label: str | None = Field(default=None, max_length=200)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    file_ids: list[str] = Field(default_factory=list)
    overrides: dict[str, str] = Field(default_factory=dict)
    location: Location | None = None


NOMINATIM = "https://nominatim.openstreetmap.org"
GEOCODE_HEADERS = {"User-Agent": "SatQuery-AI/1.0"}


@app.get("/api/geocode")
def geocode(q: str) -> dict:
    """Place search for the map (proxied so the browser never calls Nominatim directly)."""
    import httpx

    q = q.strip()[:120]
    if len(q) < 2:
        return {"results": []}
    try:
        response = httpx.get(f"{NOMINATIM}/search", headers=GEOCODE_HEADERS, timeout=8,
                             params={"q": q, "format": "json", "limit": 5})
        response.raise_for_status()
        items = response.json()
    except (httpx.HTTPError, ValueError):
        return {"results": [], "error": "Place search is unavailable (offline?)."}
    return {"results": [
        {"label": item.get("display_name", ""), "lat": float(item["lat"]),
         "lon": float(item["lon"])}
        for item in items if "lat" in item and "lon" in item
    ]}


@app.get("/api/reverse")
def reverse_geocode(lat: float, lon: float) -> dict:
    """Short name for a clicked map point; falls back to coordinates."""
    import httpx

    fallback = {"label": f"{lat:.3f}, {lon:.3f}"}
    try:
        response = httpx.get(f"{NOMINATIM}/reverse", headers=GEOCODE_HEADERS, timeout=8,
                             params={"lat": lat, "lon": lon, "format": "json", "zoom": 10})
        response.raise_for_status()
        address = response.json().get("address", {})
    except (httpx.HTTPError, ValueError):
        return fallback
    name = (address.get("city") or address.get("town") or address.get("village")
            or address.get("county") or address.get("state_district"))
    region = address.get("state") or address.get("country")
    if not name and not region:
        return fallback
    return {"label": ", ".join(part for part in (name, region) if part)}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "phase": "6"}


@app.post("/api/validate")
async def validate(files: list[UploadFile] = File(...)):
    max_files = int(os.getenv("SATQUERY_MAX_FILES", "10"))
    max_bytes = int(os.getenv("SATQUERY_MAX_UPLOAD_MB", "25")) * 1024 * 1024
    if len(files) > max_files:
        raise HTTPException(status_code=413, detail=f"Upload at most {max_files} files.")
    stored_paths: list[Path] = []
    file_ids: list[str] = []
    original_names: dict[str, str] = {}
    for upload in files:
        content = await upload.read()
        filename = upload.filename or "upload.bin"
        if len(content) > max_bytes:
            raise HTTPException(status_code=413, detail=f"{filename} exceeds the {max_bytes // (1024*1024)} MB limit.")
        if filename.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    members = [
                        member for member in archive.infolist()
                        if not member.is_dir()
                        and Path(member.filename).suffix.lower() in {".tif", ".tiff"}
                    ]
                    if len(members) > max_files:
                        raise HTTPException(status_code=413, detail=f"ZIP contains more than {max_files} rasters.")
                    extracted_bytes = 0
                    for member in members:
                        member_path = Path(member.filename)
                        if member_path.is_absolute() or ".." in member_path.parts:
                            raise HTTPException(status_code=400, detail="ZIP contains an unsafe path.")
                        if member.file_size > max_bytes:
                            raise HTTPException(status_code=413, detail=f"{member.filename} exceeds the raster size limit.")
                        extracted_bytes += member.file_size
                        if extracted_bytes > max_bytes * max_files:
                            raise HTTPException(status_code=413, detail="Extracted ZIP exceeds the size limit.")
                        with archive.open(member) as source:
                            member_content = source.read()
                        file_id = save_upload(member.filename, member_content)
                        record = get_file_record(file_id)
                        if record:
                            stored_paths.append(Path(record["path"]))
                        file_ids.append(file_id)
                        original_names[file_id] = member.filename
            except zipfile.BadZipFile:
                raise HTTPException(status_code=400, detail="The uploaded ZIP is not readable.")
            continue
        if Path(filename).suffix.lower() not in {".tif", ".tiff"}:
            raise HTTPException(status_code=400, detail="Only GeoTIFF/TIFF files or ZIP archives are supported.")
        file_id = save_upload(filename, content)
        record = get_file_record(file_id)
        if record:
            stored_paths.append(Path(record["path"]))
        file_ids.append(file_id)
        original_names[file_id] = filename

    validation = validate_files(stored_paths)
    return {
        "file_ids": file_ids,
        "filenames": original_names,
        "validation": validation.model_dump(),
    }


@app.post("/api/query")
def query(request: QueryRequest) -> dict[str, str]:
    job_id = create_job(request.question.strip(), request.file_ids, request.overrides,
                        request.location.model_dump() if request.location else None)
    return {"job_id": job_id}


@app.post("/api/samples/{kind}")
def use_sample(kind: str, question: str = "") -> dict[str, str | list[str]]:
    """Attach bundled synthetic rasters and create a demo analysis job."""

    samples = Path(__file__).resolve().parents[2] / "samples"
    mappings = {
        "flood": (
            "Which areas are flooded?",
            ["flood_optical_20261123.tif", "flood_sar_20261123.tif"],
        ),
        "change": (
            "Has built-up area increased?",
            ["urban_before_20240115.tif", "urban_after_20261115.tif"],
        ),
        "describe": (
            "Describe this image",
            ["cloudy_optical_20261123.tif"],
        ),
        "real": (
            "Where is the residential area?",
            ["real_mosaic_s2.tif"],
        ),
    }
    if kind not in mappings:
        return JSONResponse(
            status_code=404,
            content={"detail": "That sample could not be found."},
        )
    normalized_question, names = mappings[kind]
    file_ids: list[str] = []
    for name in names:
        path = samples / name
        if path.exists():
            file_ids.append(save_upload(name, path.read_bytes()))
    if not file_ids:
        return JSONResponse(
            status_code=404,
            content={"detail": "The bundled sample is missing. Run the sample generator."},
        )
    job_id = create_job(question.strip() or normalized_question, file_ids)
    return {"job_id": job_id, "file_ids": file_ids}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = get_job(job_id)
    if job is None:
        return JSONResponse(
            status_code=404,
            content={"detail": "That analysis job could not be found."},
        )
    return job


@app.get("/api/results/{job_id}")
def get_job_result(job_id: str):
    result = get_result(job_id)
    if result is None:
        job = get_job(job_id)
        if job is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "That analysis result could not be found."},
            )
        return JSONResponse(
            status_code=202,
            content={"status": job["status"], "detail": "The result is not ready yet."},
        )
    return result


@app.get("/api/results/{job_id}/trace.json")
def download_trace(job_id: str):
    trace = get_trace(job_id)
    if trace is None:
        return JSONResponse(
            status_code=404,
            content={"detail": "The execution trace could not be found."},
        )
    return PlainTextResponse(
        trace.model_dump_json(indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition":
            f'attachment; filename="satquery-{job_id}-trace.json"',
        },
    )


@app.get("/api/results/{job_id}/report.pdf")
def report_placeholder(job_id: str):
    trace = get_trace(job_id)
    result = get_result(job_id)
    if trace is None or result is None:
        return JSONResponse(
            status_code=404,
            content={"detail": "A complete report could not be found."},
        )
    pdf = build_pdf(trace, result)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
            f'attachment; filename="satquery-{job_id}-report.pdf"',
        },
    )


@app.get("/api/history")
def history(limit: int = 20, offset: int = 0):
    items = list_history(limit=limit, offset=offset)
    return {"items": items, "limit": limit, "offset": offset}


@app.delete("/api/results/{job_id}")
def delete_result(job_id: str):
    if not delete_job(job_id):
        return JSONResponse(status_code=404, content={"detail": "That result could not be found."})
    trace_path = TRACE_DIR / f"{job_id}.json"
    if trace_path.exists():
        trace_path.unlink()
    return {"deleted": True, "id": job_id}


@app.delete("/api/history")
def clear_job_history():
    count = clear_history()
    return {"deleted": count}


FRAME_NAME = __import__("re").compile(r"^[A-Za-z0-9_-]{1,64}\.png$")


def _timeseries(job_id: str) -> dict | None:
    trace = get_trace(job_id)
    if trace is None:
        return None
    return trace.imagery.get("timeseries")


@app.get("/api/results/{job_id}/timeseries")
def timeseries_summary(job_id: str):
    ts = _timeseries(job_id)
    if not ts:
        return JSONResponse(status_code=404, content={"detail": "This result has no time series."})
    base = f"/api/results/{job_id}/frames"
    years = [{**{k: v for k, v in y.items() if k != "frame"},
              "frame_url": f"{base}/{Path(y['frame']).name}" if y.get("frame") else None}
             for y in ts["years"]]
    hotspots = {key: {**{k: v for k, v in h.items() if k != "path"},
                      "url": f"{base}/{Path(h['path']).name}"}
                for key, h in ts.get("hotspots", {}).items()}
    changes = dict(ts.get("changes") or {})
    if changes:
        changes.pop("map", None)
        events = []
        for ev in changes.get("events", []):
            ev = dict(ev)
            chips = {}
            for role, chip in (ev.get("chips") or {}).items():
                if isinstance(chip, dict) and chip.get("path"):
                    chips[role] = {**{k: v for k, v in chip.items() if k != "path"},
                                   "url": f"{base}/{Path(chip['path']).name}"}
            ev["chips"] = chips
            events.append(ev)
        changes["events"] = events
        if (ts.get("changes") or {}).get("map"):
            changes["map_url"] = f"{base}/{Path(ts['changes']['map']).name}"
    return {"statement": ts["statement"], "changes": changes, "years": years, "skipped": ts.get("skipped", []),
            "stats": ts.get("stats", {}), "hotspots": hotspots, "bounds": ts.get("bounds"),
            "method": ts.get("method")}


@app.get("/api/results/{job_id}/frames/{name}")
def timeseries_frame(job_id: str, name: str):
    ts = _timeseries(job_id)
    if not ts or not FRAME_NAME.match(name):
        return Response(status_code=404)
    allowed = {Path(y["frame"]) for y in ts["years"] if y.get("frame")}
    allowed |= {Path(h["path"]) for h in ts.get("hotspots", {}).values()}
    changes = ts.get("changes") or {}
    if changes.get("map"):
        allowed.add(Path(changes["map"]))
    for ev in changes.get("events", []):
        allowed |= {Path(c["path"]) for c in (ev.get("chips") or {}).values()
                    if isinstance(c, dict) and c.get("path")}
    target = next((path for path in allowed if path.name == name), None)
    if target is None or not target.exists():
        return Response(status_code=404)
    return Response(content=target.read_bytes(), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/results/{job_id}/thumbnail.png")
def evidence_thumbnail(job_id: str):
    trace = get_trace(job_id)
    if trace is None:
        return Response(status_code=404)
    paths = [Path(file) for file in trace.imagery.get("files", []) if Path(file).exists()]
    target = next((path for path in paths if "sar" not in path.stem.lower()), paths[0] if paths else None)
    if not target:
        return Response(status_code=404)
    kind = "sar" if "sar" in target.stem.lower() else "optical"
    return Response(content=render_raster_png(target, kind), media_type="image/png")


@app.get("/api/results/{job_id}/layers")
def evidence_layers(job_id: str):
    trace = get_trace(job_id)
    result = get_result(job_id)
    if trace is None or result is None:
        return JSONResponse(status_code=404, content={"detail": "Evidence layers could not be found."})

    paths = [Path(file) for file in trace.imagery.get("files", []) if Path(file).exists()]
    layers: list[dict] = []
    optical, sar = _optical_and_sar(trace, paths)
    before = next((path for path in paths if "before" in path.stem.lower()), None)
    after = next((path for path in paths if "after" in path.stem.lower()), None)

    def add_raster(layer_id: str, label: str, kind: str, path: Path):
        layers.append({
            "id": layer_id,
            "label": label,
            "kind": kind,
            "url": f"/api/results/{job_id}/layers/{layer_id}.png",
            "bounds": raster_bounds(path),
            "default_visible": kind in {"optical", "sar", "before", "after"},
        })

    if before:
        add_raster("before", "Before", "before", before)
    if after:
        add_raster("after", "After", "after", after)
    if optical:
        add_raster("optical", "Optical", "optical", optical)
    if sar:
        add_raster("sar", "SAR", "sar", sar)

    artifacts = result.get("artifacts", {})
    flood_mode = "flood_mask" in artifacts
    for artifact_id, artifact_kind, label, accent in (
        ("water_mask", "mask", "All water (now)", "#38bdf8"),
        ("permanent_water", "mask", "Permanent water (dry season)", "#1d4ed8"),
        ("flood_mask", "mask", "Water beyond dry season (flood)", "#ef4444"),
        ("change_mask", "mask", "Noticeable change", "#f97316"),
    ):
        artifact = artifacts.get(artifact_id)
        if artifact and Path(artifact).exists():
            on_sar = artifact_id in SAR_MASKS
            target = sar if on_sar else (after or optical)
            if target:
                layers.append({
                    "id": artifact_id,
                    "label": label,
                    "kind": artifact_kind,
                    "url": f"/api/results/{job_id}/layers/{artifact_id}.png",
                    "bounds": raster_bounds(target),
                    # In flood mode show flood + permanent water; total water stays toggleable.
                    "default_visible": not (flood_mode and artifact_id == "water_mask"),
                })

    ground_step = next((step for step in trace.steps if step.tool == "vlm_ground"), None)
    if ground_step:
        bbox = ground_step.result.get("data", {}).get("bbox")
        if bbox:
            target = optical or sar
            if target:
                lon0, lat0, lon1, lat1 = _bbox_to_lonlat(bbox, target)
                layers.append({
                    "id": "grounding-box",
                    "label": "Grounding box",
                    "kind": "box",
                    "url": f"/api/results/{job_id}/bbox",
                    "bounds": [lon0, lat0, lon1, lat1],
                    "default_visible": True,
                })

    return {"layers": layers}


@app.get("/api/results/{job_id}/layers/{layer_id}.png")
def evidence_layer_png(job_id: str, layer_id: str):
    trace = get_trace(job_id)
    result = get_result(job_id)
    if trace is None or result is None:
        return Response(status_code=404)

    paths = [Path(file) for file in trace.imagery.get("files", []) if Path(file).exists()]
    optical, sar = _optical_and_sar(trace, paths)
    before = next((path for path in paths if "before" in path.stem.lower()), None)
    after = next((path for path in paths if "after" in path.stem.lower()), None)

    raster_map = {
        "optical": (optical, "optical"),
        "sar": (sar, "sar"),
        "before": (before, "optical"),
        "after": (after, "optical"),
    }
    if layer_id in raster_map:
        path, kind = raster_map[layer_id]
        if path:
            return Response(content=render_raster_png(path, kind), media_type="image/png")

    artifact_map = {
        "water_mask": ("water_mask", sar or optical, (56, 189, 248, 180)),
        "permanent_water": ("permanent_water", sar or optical, (29, 78, 216, 190)),
        "flood_mask": ("flood_mask", sar or optical, (239, 68, 68, 200)),
        "change_mask": ("change_mask", after or optical, (249, 115, 22, 180)),
    }
    if layer_id in artifact_map:
        artifact_key, target, accent = artifact_map[layer_id]
        artifact = result.get("artifacts", {}).get(artifact_key)
        if artifact and target and Path(artifact).exists():
            png = render_mask_png(Path(artifact), target, accent)
            return Response(content=png, media_type="image/png")
    return Response(status_code=404)


@app.get("/api/results/{job_id}/bbox")
def evidence_bbox(job_id: str):
    trace = get_trace(job_id)
    if trace is None:
        return JSONResponse(status_code=404, content={"detail": "Bounding box could not be found."})
    step = next((item for item in trace.steps if item.tool == "vlm_ground"), None)
    if not step:
        return JSONResponse(status_code=404, content={"detail": "No grounding box was produced."})
    bbox = step.result.get("data", {}).get("bbox")
    if not bbox:
        return JSONResponse(status_code=404, content={"detail": "No bounding box was produced."})
    target = next((Path(file) for file in trace.imagery.get("files", []) if Path(file).exists()), None)
    if not target:
        return JSONResponse(status_code=404, content={"detail": "Imagery could not be found."})
    lon0, lat0, lon1, lat1 = _bbox_to_lonlat(bbox, target)
    return {"x0": lon0, "y0": lat0, "x1": lon1, "y1": lat1}
