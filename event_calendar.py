"""Deterministic Scheduled Event Caution Flag (Counterfactual Research Only).

Checks curated FOMC / CPI / maintenance timestamps against a decision timestamp
so counterfactual attribution can compare event-window trades vs. normal regimes
without touching live F09/F10 rules or relying on noisy LLM news predictions.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_EVENT_CALENDAR_PATH = Path(__file__).resolve().parent / "research" / "event_calendar.json"


def _parse_iso_ms(ts_utc: str) -> int:
    dt = datetime.fromisoformat(str(ts_utc).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def evaluate_scheduled_event_window(
    bar_ts_ms: int,
    *,
    calendar_path: Path | str | None = None,
    pre_hours: float = 4.0,
    post_hours: float = 2.0,
    half_size_mult: float = 0.5,
) -> dict[str, Any]:
    """Return counterfactual event_caution flag and half-size tag around known macro timestamps."""
    path = Path(calendar_path) if calendar_path else DEFAULT_EVENT_CALENDAR_PATH
    events: list[dict[str, Any]] = []
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        events = list(raw.get("events") or [])

    pre_ms = int(float(pre_hours) * 3600 * 1000)
    post_ms = int(float(post_hours) * 3600 * 1000)
    active: list[dict[str, Any]] = []
    for ev in events:
        ev_ms = _parse_iso_ms(str(ev.get("ts_utc") or ""))
        if (ev_ms - pre_ms) <= int(bar_ts_ms) <= (ev_ms + post_ms):
            active.append({
                "id": str(ev.get("id") or ""),
                "type": str(ev.get("type") or ""),
                "ts_utc": str(ev.get("ts_utc") or ""),
                "delta_hours": round((int(bar_ts_ms) - ev_ms) / 3_600_000.0, 2),
            })

    caution = len(active) > 0
    return {
        "mode": "COUNTERFACTUAL_FLAG_ONLY",
        "event_caution": caution,
        "suggested_size_mult": float(half_size_mult) if caution else 1.0,
        "active_events": active,
    }
