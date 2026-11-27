"""In-memory background job state and persistent upload storage."""

from __future__ import annotations

import os
import threading
import uuid
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .models import TraceRecord
from .pipeline import run_pipeline
from .trace import write_trace


DATA_DIR = Path(os.getenv("SATQUERY_DATA_DIR", "data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
TRACE_DIR = DATA_DIR / "traces"
DB_PATH = DATA_DIR / "satquery.db"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
TRACE_DIR.mkdir(parents=True, exist_ok=True)

_lock = threading.RLock()
_jobs: dict[str, dict[str, Any]] = {}
_files: dict[str, dict[str, str]] = {}
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="satquery")


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _init_db() -> None:
    with _connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS file_records (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                file_ids TEXT NOT NULL DEFAULT '[]',
                overrides TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                partial_trace TEXT NOT NULL DEFAULT '{}',
                result TEXT,
                error TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def rehydrate_state() -> None:
    """Reload file and job metadata into memory after process restart."""
    _init_db()
    with _lock, _connect() as db:
        for row in db.execute("SELECT id, filename, path FROM file_records"):
            if Path(row["path"]).exists():
                _files[row["id"]] = {
                    "filename": row["filename"],
                    "path": row["path"],
                }
        for row in db.execute("SELECT * FROM jobs"):
            file_ids = json.loads(row["file_ids"])
            partial = json.loads(row["partial_trace"])
            result = json.loads(row["result"]) if row["result"] else None
            _jobs[row["id"]] = {
                "id": row["id"],
                "status": row["status"],
                "stage": row["stage"],
                "question": row["question"],
                "file_ids": file_ids,
                "overrides": json.loads(row["overrides"]),
                "partial_trace": partial,
                "result": result,
                "error": row["error"],
            }


rehydrate_state()


def save_upload(filename: str, content: bytes) -> str:
    """Persist an uploaded raster and return its opaque file ID."""

    file_id = uuid.uuid4().hex
    suffix = Path(filename).suffix.lower()
    original_stem = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in Path(filename).stem
    )
    target = UPLOAD_DIR / f"{file_id}_{original_stem}{suffix}"
    target.write_bytes(content)
    with _lock:
        _files[file_id] = {"filename": filename, "path": str(target)}
    with _connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO file_records(id, filename, path) VALUES (?, ?, ?)",
            (file_id, filename, str(target)),
        )
    return file_id


def get_files(file_ids: list[str] | None) -> list[Path]:
    """Resolve known file IDs to stored paths."""

    paths: list[Path] = []
    with _lock:
        for file_id in file_ids or []:
            record = _files.get(file_id)
            if record:
                paths.append(Path(record["path"]))
    return paths


def create_job(question: str, file_ids: list[str],
               overrides: dict[str, str] | None = None,
               location: dict | None = None) -> str:
    """Create and submit a background query job.

    `location` ({"lat", "lon", "label"?}) comes from a place picked on the map and
    tells the imagery resolver where to look when no files are attached.
    """

    job_id = uuid.uuid4().hex
    with _lock:
        _jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "stage": "Queued",
            "question": question,
            "file_ids": file_ids,
            "overrides": overrides or {},
            "location": location,
            "partial_trace": {
                "query": question,
                "task": None,
                "imagery": {
                    "source": "attached file" if file_ids else "none",
                    "files": [str(path) for path in get_files(file_ids)],
                },
                "steps": [],
                "final": {},
            },
            "result": None,
            "error": None,
        }
    with _connect() as db:
        db.execute(
            """INSERT INTO jobs
               (id, question, file_ids, overrides, status, stage, partial_trace)
               VALUES (?, ?, ?, ?, 'queued', 'Queued', ?)""",
            (job_id, question, json.dumps(file_ids),
             json.dumps(overrides or {}),
             json.dumps(_jobs[job_id]["partial_trace"])),
        )
    _executor.submit(_run_job, job_id)
    return job_id


def _run_job(job_id: str) -> None:
    with _lock:
        job = _jobs[job_id]
        job["status"] = "running"
        job["stage"] = "Validating"
    with _connect() as db:
        db.execute(
            "UPDATE jobs SET status='running', stage='Validating', updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (job_id,),
        )

    try:
        paths = get_files(job["file_ids"])
        with _lock:
            job["stage"] = "Finding imagery"
        with _connect() as db:
            db.execute(
                "UPDATE jobs SET stage='Finding imagery', updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (job_id,),
            )
        override_by_path = {}
        for file_id, role in job["overrides"].items():
            record = get_file_record(file_id)
            if record:
                override_by_path[record["path"]] = role
        def on_stage(stage: str) -> None:
            with _lock:
                job["stage"] = stage
            with _connect() as db:
                db.execute(
                    "UPDATE jobs SET stage=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                    (stage, job_id),
                )

        final, trace = run_pipeline(
            job["question"], paths, job_id, override_by_path, job["file_ids"],
            location=job.get("location"), on_stage=on_stage,
        )
        _publish_partial(job_id, trace)

        trace_path = TRACE_DIR / f"{job_id}.json"
        write_trace(trace_path, trace)
        with _lock:
            job["status"] = "done"
            job["stage"] = "Complete"
            job["result"] = {
                "answer": final["answer"],
                "confidence": final["confidence"],
                "demo_mode": final["demo_mode"],
                "models": final.get("models", []),
                "verifier": final["verifier"],
                "artifacts": final.get("artifacts", {}),
                "trace": trace.model_dump(),
                "trace_url": f"/api/results/{job_id}/trace.json",
            }
        with _connect() as db:
            db.execute(
                """UPDATE jobs SET status='done', stage='Complete', partial_trace=?, result=?,
                   error=NULL, updated_at=CURRENT_TIMESTAMP WHERE id=?""",
                (json.dumps(trace.model_dump()), json.dumps(job["result"]), job_id),
            )
    except Exception as exc:
        with _lock:
            job["status"] = "failed"
            job["stage"] = "Failed"
            job["error"] = str(exc)
        with _connect() as db:
            db.execute(
                """UPDATE jobs SET status='failed', stage='Failed', error=?,
                   updated_at=CURRENT_TIMESTAMP WHERE id=?""",
                (str(exc), job_id),
            )


def _publish_partial(job_id: str, trace: TraceRecord) -> None:
    with _lock:
        job = _jobs[job_id]
        job["partial_trace"] = trace.model_dump()
    with _connect() as db:
        db.execute(
            "UPDATE jobs SET partial_trace=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (json.dumps(trace.model_dump()), job_id),
        )


def get_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            rehydrate_state()
            job = _jobs.get(job_id)
        if job is None:
            return None
        return {
            "id": job["id"],
            "status": job["status"],
            "stage": job["stage"],
            "question": job["question"],
            "partial_trace": job["partial_trace"],
            "error": job["error"],
        }


def get_result(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            rehydrate_state()
            job = _jobs.get(job_id)
        if job is None or job["status"] != "done":
            return None
        return job["result"]


def get_trace(job_id: str) -> TraceRecord | None:
    path = TRACE_DIR / f"{job_id}.json"
    if not path.exists():
        return None
    import json

    try:
        return TraceRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, ValueError):
        return None


def get_file_record(file_id: str) -> dict[str, str] | None:
    with _lock:
        return _files.get(file_id)


def list_history(limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
    """Return completed jobs from SQLite, newest first."""
    rehydrate_state()
    completed: list[dict[str, Any]] = []
    with _connect() as db:
        rows = db.execute(
            """SELECT id, question, result FROM jobs
               WHERE status='done' AND result IS NOT NULL
               ORDER BY updated_at DESC, created_at DESC LIMIT ? OFFSET ?""",
            (max(1, limit), max(0, offset)),
        )
        for row in rows:
            result = json.loads(row["result"])
            completed.append({
                "id": row["id"],
                "question": row["question"],
                "answer": result["answer"],
                "confidence": result["confidence"],
                "demo_mode": result["demo_mode"],
                "thumbnail_url": f"/api/results/{row['id']}/thumbnail.png",
            })
    return completed


def delete_job(job_id: str) -> bool:
    with _lock:
        _jobs.pop(job_id, None)
    with _connect() as db:
        cursor = db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    return cursor.rowcount > 0


def clear_history() -> int:
    with _lock:
        count = len(_jobs)
        _jobs.clear()
    with _connect() as db:
        cursor = db.execute("DELETE FROM jobs")
    return cursor.rowcount
