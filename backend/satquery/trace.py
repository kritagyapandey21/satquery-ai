"""Execution trace creation and JSON validation."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Callable, Any

from .models import TraceRecord, TraceStep


def timed_step(tool: str, params: dict[str, Any],
               operation: Callable[[], Any]) -> tuple[Any, TraceStep]:
    """Run an operation and record duration and structured output."""

    start = perf_counter()
    result = operation()
    duration_ms = max(1, round((perf_counter() - start) * 1000))
    if hasattr(result, "model_dump"):
        result_dump = result.model_dump()
    elif isinstance(result, dict):
        result_dump = result
    else:
        result_dump = {"value": str(result)}
    return result, TraceStep(
        tool=tool,
        params=params,
        result=result_dump,
        duration_ms=duration_ms,
    )


def write_trace(path: str | Path, trace: TraceRecord) -> None:
    """Write a complete trace JSON file."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
