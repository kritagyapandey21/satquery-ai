"""Pydantic data structures shared by SatQuery tools and API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """Structured result plus a one-sentence plain-language statement."""

    data: dict[str, Any]
    statement: str
    demo_mode: bool = False


class RouterResult(BaseModel):
    """Question-routing decision."""

    task: Literal["vqa", "caption", "ground", "change", "cross_modal", "trend"]
    place: str | None = None
    dates: list[str] = Field(default_factory=list)
    normalized_question: str
    clarification: str | None = None


class TraceStep(BaseModel):
    """One auditable tool or orchestration step."""

    tool: str
    params: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int


class VerificationResult(BaseModel):
    """Cross-sensor verification decision."""

    verdict: str
    trusted_source: str
    reason: str
    confidence: float


class TraceRecord(BaseModel):
    """Execution trace written for every query."""

    query: str
    task: str
    imagery: dict[str, Any]
    steps: list[TraceStep] = Field(default_factory=list)
    final: dict[str, Any] = Field(default_factory=dict)
