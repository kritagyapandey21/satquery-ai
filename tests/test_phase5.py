"""Phase 5 report and history tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from satquery.app import app
from satquery.models import TraceRecord
from satquery.report import build_pdf


client = TestClient(app)


def test_pdf_generation(tmp_path: Path) -> None:
    trace = TraceRecord(
        query="Describe this image",
        task="caption",
        imagery={"source": "attached file", "files": ["demo.tif"]},
        final={"answer": "A demo scene", "confidence": 0.61},
    )
    pdf = build_pdf(
        trace,
        {
            "answer": "A demo scene",
            "confidence": 0.61,
            "demo_mode": True,
            "verifier": {
                "verdict": "Single-sensor input",
                "trusted_source": "demo",
                "reason": "No pair was supplied.",
            },
        },
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 500


def test_pdf_endpoint_for_unknown_job() -> None:
    response = client.get("/api/results/not-a-job/report.pdf")
    assert response.status_code == 404
    assert "could not be found" in response.json()["detail"]


def test_history_endpoint() -> None:
    response = client.get("/api/history")
    assert response.status_code == 200
    assert isinstance(response.json()["items"], list)
