"""Lightweight observability: append-only JSONL event log.

Only metadata is stored (timings, token counts, verdicts). Never prompts,
answers or personal data: the dashboard is visible to every app visitor.
On Streamlit Cloud the disk is temporary, so history resets on reboot.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from typing import Any

LOG_PATH = os.getenv("TELEMETRY_PATH") or os.path.join(tempfile.gettempdir(), "ci_studio_events.jsonl")
MAX_EVENTS = 5000
_lock = threading.Lock()

# USD per 1M tokens (input, output). Estimates: check current OpenAI pricing.
PRICES = {"gpt-4.1-mini": (0.40, 1.60), "gpt-4o-mini": (0.15, 0.60), "gpt-4.1": (2.00, 8.00)}


def record(kind: str, **fields: Any) -> None:
    """Append one event. Telemetry must never break the app."""
    try:
        line = json.dumps({"ts": time.time(), "kind": kind, **fields}, default=str)
        with _lock, open(LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def load(kind: str | None = None) -> list[dict[str, Any]]:
    try:
        with open(LOG_PATH, encoding="utf-8") as handle:
            lines = handle.readlines()[-MAX_EVENTS:]
    except OSError:
        return []
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if kind is None or event.get("kind") == kind:
            events.append(event)
    return events


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICES.get(model)
    if not price:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
