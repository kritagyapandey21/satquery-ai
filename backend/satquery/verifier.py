"""Cross-sensor decision logic."""

from __future__ import annotations

from typing import Any

from .models import VerificationResult


def verify_cross_sensor(
    optical_answer: dict[str, Any],
    sar_data: dict[str, Any],
    cloud_fraction: float,
) -> VerificationResult:
    """Compare optical and SAR evidence using the stated decision table."""

    optical_text = str(
        optical_answer.get("answer", optical_answer.get("caption", ""))
    ).lower()
    negative = any(
        phrase in optical_text
        for phrase in ("no flood", "no water", "not flooded", "not visible")
    )
    if "water_present" in optical_answer:
        # Structured output from the trained land-cover model.
        optical_water = bool(optical_answer["water_present"])
    else:
        optical_water = (
            ("water" in optical_text or "flood" in optical_text)
            and not negative
        )
    sar_water = float(sar_data.get("water_fraction", 0.0)) >= 0.05

    agree = optical_water == sar_water
    if agree:
        return VerificationResult(
            verdict="Optical and SAR agree",
            trusted_source="optical and SAR",
            reason="Both evidence sources indicate the same broad result.",
            confidence=0.82,
        )
    if cloud_fraction >= 0.20:
        return VerificationResult(
            verdict="SAR trusted: optical covered by cloud",
            trusted_source="SAR",
            reason="The optical image is heavily cloud covered, so the SAR mask is trusted.",
            confidence=0.76,
        )
    optical_confidence = float(optical_answer.get("confidence", 0.5))
    sar_confidence = float(sar_data.get("confidence", 0.7))
    if optical_confidence > sar_confidence + 0.1:
        return VerificationResult(
            verdict="Optical trusted",
            trusted_source="optical",
            reason="The sources disagree under clear skies and optical confidence is stronger.",
            confidence=min(0.85, optical_confidence),
        )
    if sar_confidence > optical_confidence + 0.1:
        return VerificationResult(
            verdict="SAR trusted",
            trusted_source="SAR",
            reason="The sources disagree under clear skies and SAR confidence is stronger.",
            confidence=sar_confidence,
        )
    return VerificationResult(
        verdict="Low confidence: sources disagree",
        trusted_source="no single source",
        reason="The sources disagree under clear skies and confidence is too close to choose.",
        confidence=0.35,
    )
