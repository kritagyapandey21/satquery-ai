"""PDF report generation for completed SatQuery analyses."""

from __future__ import annotations

from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from PIL import Image
from pathlib import Path
from io import BytesIO as PILBytesIO

from .models import TraceRecord


def build_pdf(trace: TraceRecord, result: dict) -> bytes:
    """Build a self-contained PDF report with answer and audit trace."""

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="SatQuery AI Analysis Report",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("SatQuery AI — Analysis Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"<b>Query:</b> {trace.query}", styles["Normal"]),
        Paragraph(f"<b>Task:</b> {trace.task}", styles["Normal"]),
        Spacer(1, 8),
        Paragraph("Answer", styles["Heading2"]),
        Paragraph(str(result.get("answer", "")), styles["Normal"]),
        Spacer(1, 6),
        Paragraph(
            f"<b>Confidence:</b> {round(float(result.get('confidence', 0.0)) * 100)}%",
            styles["Normal"],
        ),
    ]

    verifier = result.get("verifier", {})
    story.extend([
        Paragraph("Cross-sensor verification", styles["Heading2"]),
        Paragraph(
            f"<b>Verdict:</b> {verifier.get('verdict', 'Not available')}",
            styles["Normal"],
        ),
        Paragraph(
            f"<b>Trusted source:</b> {verifier.get('trusted_source', 'Not available')}",
            styles["Normal"],
        ),
        Paragraph(
            f"<b>Reason:</b> {verifier.get('reason', 'Not available')}",
            styles["Normal"],
        ),
    ])

    if result.get("models"):
        from xml.sax.saxutils import escape

        story.append(Paragraph(
            "<b>Models used:</b> " + escape("; ".join(result["models"])),
            styles["Normal"],
        ))
    if result.get("demo_mode"):
        story.append(Paragraph(
            "<b>Demo mode:</b> Placeholder MockBackend or baseline tools produced part of this result.",
            styles["Normal"],
        ))

    evidence_images: list[tuple[str, Path]] = []
    artifacts = result.get("artifacts", {})
    for key, label in (
        ("water_mask", "Water / flood mask"),
        ("change_mask", "Change mask"),
    ):
        path = artifacts.get(key)
        if path and Path(path).exists():
            evidence_images.append((label, Path(path)))
    for file_name in trace.imagery.get("files", [])[:2]:
        path = Path(file_name)
        if path.exists():
            evidence_images.append((path.name, path))

    if evidence_images:
        story.extend([Spacer(1, 10), Paragraph("Evidence", styles["Heading2"])])
        evidence_row = []
        from reportlab.platypus import Image as RLImage
        for label, path in evidence_images[:4]:
            try:
                if path.suffix.lower() == ".png":
                    image = Image.open(path).convert("RGBA")
                else:
                    from .evidence import render_raster_png
                    kind = "sar" if "sar" in path.stem.lower() else "optical"
                    image = Image.open(PILBytesIO(render_raster_png(path, kind))).convert("RGBA")
                image.thumbnail((90 * mm / 1.0, 55 * mm))
                encoded = PILBytesIO()
                image.save(encoded, "PNG")
                encoded.seek(0)
                evidence_row.append([
                    RLImage(encoded, width=55 * mm, height=55 * mm),
                    Paragraph(label, styles["Caption"]),
                ])
            except Exception:
                continue
        if evidence_row:
            story.append(Table(evidence_row, colWidths=[60 * mm, 60 * mm]))

    story.extend([
        Spacer(1, 10),
        Paragraph("Imagery source", styles["Heading2"]),
        Paragraph(
            f"<b>Source:</b> {trace.imagery.get('source', 'Not recorded')}",
            styles["Normal"],
        ),
    ])
    files = trace.imagery.get("files", [])
    if files:
        story.append(Paragraph(
            "<b>Files:</b> " + ", ".join(str(path) for path in files),
            styles["Normal"],
        ))
    for note in trace.imagery.get("resolver_notes", []):
        story.append(Paragraph(f"<b>Resolver:</b> {note}", styles["Normal"]))
    for profile in trace.imagery.get("profiles", []):
        story.append(Paragraph(
            f"<b>Modality:</b> {profile.get('detected_kind', 'Unknown')} "
            f"(confidence {round(float(profile.get('confidence', 0)) * 100)}%) "
            f"- {profile.get('evidence', 'No evidence recorded')}",
            styles["Normal"],
        ))

    story.extend([
        Spacer(1, 10),
        Paragraph("Execution trace", styles["Heading2"]),
    ])
    table_data = [["Tool", "Duration", "Result"]]
    for step in trace.steps:
        summary = str(step.result)
        if len(summary) > 180:
            summary = summary[:177] + "..."
        table_data.append([
            step.tool,
            f"{step.duration_ms} ms",
            summary,
        ])
    table = Table(table_data, colWidths=[35 * mm, 20 * mm, 112 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8c7c2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f3f7f6")]),
    ]))
    story.append(table)
    document.build(story)
    return buffer.getvalue()
