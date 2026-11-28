"""Metrics derived from a run's trace events: what happened before verification, and waiting.

Recorded traces and metrics.json files are historical records and are never rewritten; these
values are computed from the events whenever a run is scored or shown.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from scout.events import Event
from scout.schemas import RunMetrics

# Runs recorded before the commit that added rate_limited events (4f4c7d1) carry no wait data.
# That commit also added "git_commit" to run_finished metrics, so its presence marks a run whose
# waits were recorded.
WAIT_MARKER = "git_commit"


def derive_metrics(
    events: Iterable[Event], latency_s: float, waits_recorded: bool
) -> dict[str, Any]:
    """coverage_pre_verify, claims_flagged, wait_s and active_s from a run's events.

    ``waits_recorded`` says whether the code that produced the trace emitted rate_limited events;
    when it did not, wait_s and active_s are None (unknown), never 0.
    """
    synthesis: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    waits: list[float] = []
    for event in events:
        if event.type == "synthesis" and synthesis is None:
            synthesis = event.payload
        elif event.type == "verification" and verification is None:
            verification = event.payload
        elif event.type == "rate_limited":
            waits.append(float(event.payload.get("wait_s") or 0.0))
    claims = int((synthesis or {}).get("claims") or 0)
    cited = int((synthesis or {}).get("cited_claims") or 0)
    known = waits_recorded or bool(waits)
    wait_s = round(sum(waits), 1) if known else None
    return {
        "coverage_pre_verify": round(100.0 * cited / claims, 1) if claims else None,
        "claims_flagged": int((verification or {}).get("flagged") or 0),
        "wait_s": wait_s,
        "active_s": round(max(latency_s - wait_s, 0.0), 1) if wait_s is not None else None,
    }


def synthesis_counts(events: Iterable[Event]) -> tuple[int, int]:
    """(cited_claims, claims) from the first synthesis event, or (0, 0) if there is none."""
    payload = next((e.payload for e in events if e.type == "synthesis"), {})
    return int(payload.get("cited_claims") or 0), int(payload.get("claims") or 0)


def metrics_from_trace(events: Sequence[Event]) -> RunMetrics | None:
    """RunMetrics of a recorded run with the derived fields filled in, or None if unfinished."""
    finished = next((e.payload for e in events if e.type == "run_finished"), None)
    if finished is None:
        return None
    recorded = dict(finished.get("metrics") or {})
    base = RunMetrics.model_validate({"run_id": events[0].run_id, **recorded})
    derived = derive_metrics(events, base.latency_s, WAIT_MARKER in recorded)
    return base.model_copy(update=derived)
