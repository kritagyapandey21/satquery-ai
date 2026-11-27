"""Phase 3 API and background-job tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from satquery.app import app


client = TestClient(app)


def test_health_and_job_lifecycle(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parents[1] / "samples" / "cloudy_optical_20261123.tif"
    with sample.open("rb") as handle:
        upload = client.post(
            "/api/validate",
            files={"files": (sample.name, handle, "image/tiff")},
        )
    assert upload.status_code == 200
    file_id = upload.json()["file_ids"][0]

    query = client.post(
        "/api/query",
        json={"question": "Describe this image", "file_ids": [file_id]},
    )
    assert query.status_code == 200
    job_id = query.json()["job_id"]

    status = client.get(f"/api/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["status"] in {"queued", "running", "done"}

    import time
    for _ in range(600):  # first job loads the trained model weights
        status = client.get(f"/api/jobs/{job_id}")
        if status.json()["status"] in {"done", "failed"}:
            break
        time.sleep(0.05)

    assert status.json()["status"] == "done"
    result = client.get(f"/api/results/{job_id}")
    assert result.status_code == 200
    assert "answer" in result.json()

    trace = client.get(f"/api/results/{job_id}/trace.json")
    assert trace.status_code == 200
    assert trace.headers["content-type"].startswith("application/json")


def test_unknown_job_is_friendly() -> None:
    response = client.get("/api/jobs/not-a-real-job")
    assert response.status_code == 404
    assert "could not be found" in response.json()["detail"]


def test_sqlite_rehydrates_completed_job_after_memory_reset() -> None:
    import satquery.jobs as jobs

    sample = Path(__file__).resolve().parents[1] / "samples" / "cloudy_optical_20261123.tif"
    file_id = jobs.save_upload(sample.name, sample.read_bytes())
    job_id = jobs.create_job("Describe this image", [file_id])

    import time
    for _ in range(600):  # first job loads the trained model weights
        status = jobs.get_job(job_id)
        if status and status["status"] in {"done", "failed"}:
            break
        time.sleep(0.05)

    assert jobs.get_job(job_id)["status"] == "done"
    jobs._jobs.clear()
    jobs._files.clear()
    jobs.rehydrate_state()
    assert jobs.get_job(job_id)["status"] == "done"
    assert jobs.get_result(job_id) is not None


def test_zip_upload_extracts_safe_tiffs() -> None:
    import io
    import zipfile

    sample = Path(__file__).resolve().parents[1] / "samples" / "cloudy_optical_20261123.tif"
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w") as archive:
        archive.writestr("pair/cloudy.tif", sample.read_bytes())
        archive.writestr("../unsafe.tif", sample.read_bytes())
    response = client.post(
        "/api/validate",
        files={"files": ("pair.zip", archive_bytes.getvalue(), "application/zip")},
    )
    assert response.status_code == 400
