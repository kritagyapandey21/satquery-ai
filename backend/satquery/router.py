"""Rule-based and optional Anthropic question router."""

from __future__ import annotations

import json
import os
import re
from datetime import date

import httpx

from .models import RouterResult
from .window import CHANGE_PERIOD


FALLBACK_TOOLS = [
    {
        "name": "route_satquery",
        "description": "Choose the satellite-image analysis task.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string",
                         "enum": ["vqa", "caption", "ground", "change", "cross_modal", "trend"]},
                "place": {"type": ["string", "null"]},
                "dates": {"type": "array", "items": {"type": "string"}},
                "normalized_question": {"type": "string"},
            },
            "required": ["task", "normalized_question"],
        },
    }
]


# Multi-year development questions ("how has this area developed over the years?").
TREND_WORDS = ("over the years", "over time", "over the decade", "past decade", "decades",
               "develop", "urbaniz", "urbanis", "trend", "time series", "timeline",
               "year by year", "evolv", "history of", "historical")


def rule_based_route(question: str) -> RouterResult:
    """Route a question locally with explicit, auditable keyword rules."""

    text = question.strip().lower()
    if (any(word in text for word in TREND_WORDS) or CHANGE_PERIOD.search(text) or re.search(r"since (19|20)\d{2}", text)
            or re.search(r"\b(bridges?|flyovers?|roads?|highways?|buildings?|deforest\w*)\b", text)
            and re.search(r"\b(new|built|constructed|construction|how many|over|years?|between|from)\b", text)):
        task = "trend"
    elif any(word in text for word in ("sar", "radar", "cross-modal", "both")):
        task = "cross_modal"
    elif any(word in text for word in ("before", "after", "changed", "change",
                                     "increased", "decreased", "grew", "shrank")):
        task = "change"
    elif "flood" in text and "which areas" in text:
        task = "cross_modal"
    elif any(word in text for word in ("which area", "where", "locate", "show",
                                       "outline", "region")):
        task = "ground"
    elif any(word in text for word in ("describe", "caption", "summarize",
                                       "summary")):
        task = "caption"
    elif text:
        task = "vqa"
    else:
        task = "vqa"

    dates = re.findall(r"\b(?:19|20)\d{2}(?:[-/]\d{1,2}[-/]\d{1,2})?\b",
                       question)
    clarification = None
    if len(text) < 8:
        clarification = "Could you say a little more about what you want to know?"
    return RouterResult(
        task=task,
        place=None,
        dates=dates,
        normalized_question=question.strip(),
        clarification=clarification,
    )


def anthropic_route(question: str) -> RouterResult:
    """Use Anthropic function calling when ANTHROPIC_API_KEY is configured."""

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return rule_based_route(question)

    payload = {
        "model": "claude-3-5-haiku-latest",
        "max_tokens": 300,
        "tools": FALLBACK_TOOLS,
        "messages": [{"role": "user", "content": (
            "Route this satellite-image question. "
            "If ambiguous, still choose the closest task and normalize the question.\n"
            + question
        )}],
    }
    try:
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=20,
        )
        response.raise_for_status()
        blocks = response.json().get("content", [])
        for block in blocks:
            if block.get("type") == "tool_use":
                args = block.get("input", {})
                return RouterResult(
                    task=args.get("task", "vqa"),
                    place=args.get("place"),
                    dates=args.get("dates", []),
                    normalized_question=args.get("normalized_question", question),
                )
    except (httpx.HTTPError, json.JSONDecodeError, ValueError):
        pass
    return rule_based_route(question)
