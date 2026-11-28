"""Eval harness: score recorded runs (no LLM calls) or run a small task set live.

``python -m scout eval --from-runs`` reads the committed ``examples/`` and ``examples/dev-runs/``,
keeps runs whose trace shows the verifier stage, and prints ``evals/results.md`` to stdout
(``--out PATH`` writes a file). The output is deterministic: rows sorted by run id, UTC dates,
fixed float formatting and no generation timestamp, so the committed file can be regenerated
byte for byte.
``python -m scout eval --live evals/tasks.yaml`` runs each task through the orchestrator first
(real LLM and search calls), then scores those runs the same way.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Iterable
from datetime import UTC
from pathlib import Path
from typing import Any

import yaml

from scout.config import REPO_ROOT
from scout.events import load_trace
from scout.metrics import WAIT_MARKER, metrics_from_trace, synthesis_counts

NOT_RECORDED = "not recorded"
COLUMNS = (
    "run",
    "purpose",
    "date (UTC)",
    "commit",
    "tool calls",
    "LLM calls",
    "tokens",
    "seconds",
    "wait s",
    "active s",
    "claims",
    "cited",
    "pre-verify coverage %",
    "coverage %",
    "flagged",
    "to Unknowns",
    "facts reused",
    "retries",
    "replans",
    "memory steps",
    "switches",
    "budget stop",
)


def _source_label(directory: Path) -> str:
    """A run directory as shown in the results: relative to the repo when inside it."""
    try:
        return directory.resolve().relative_to(REPO_ROOT).as_posix() + "/"
    except ValueError:
        return directory.name + "/"


def score_run(run_dir: Path) -> dict[str, Any] | None:
    """Metrics row for one recorded run, or None if it has no verifier stage or is unreadable."""
    trace = run_dir / "trace.jsonl"
    try:
        events = load_trace(trace)
    except (OSError, ValueError):
        return None
    if not events:
        return None
    verification = next((e.payload for e in events if e.type == "verification"), None)
    finished = next((e.payload for e in events if e.type == "run_finished"), None)
    metrics = metrics_from_trace(events)
    if verification is None or finished is None or metrics is None:
        return None
    recorded = finished.get("metrics") or {}
    task = finished.get("task") or {}
    purpose = task.get("purpose_type") or next(
        (e.payload.get("purpose_type") for e in events if e.type == "plan_created"), "?"
    )
    cited, claims = synthesis_counts(events)
    commit = recorded.get(WAIT_MARKER) if WAIT_MARKER in recorded else None
    return {
        "run": run_dir.name,
        "source": _source_label(run_dir.parent),
        "purpose": purpose,
        "date (UTC)": events[0].ts.astimezone(UTC).strftime("%Y-%m-%d %H:%M"),
        "commit": commit or NOT_RECORDED,
        "tool calls": metrics.tool_calls,
        "LLM calls": metrics.llm_calls,
        "tokens": metrics.total_tokens,
        "seconds": metrics.latency_s,
        "wait s": metrics.wait_s,
        "active s": metrics.active_s,
        "claims": claims,
        "cited": cited,
        "pre-verify coverage %": metrics.coverage_pre_verify,
        "coverage %": metrics.citation_coverage,
        "flagged": metrics.claims_flagged,
        "to Unknowns": len(verification.get("moved_to_unknowns") or []),
        "facts reused": metrics.facts_reused,
        "retries": metrics.retries,
        "replans": metrics.replans,
        "memory steps": metrics.memory_steps,
        "switches": metrics.provider_switches,
        "budget stop": "yes" if metrics.budget_exhausted else "no",
    }


def collect(dirs: Iterable[Path]) -> list[dict[str, Any]]:
    """Scored runs from every directory (first occurrence of a run id wins), sorted by run id."""
    rows: dict[str, dict[str, Any]] = {}
    for directory in dirs:
        if not directory.is_dir():
            continue
        for run_dir in sorted(directory.iterdir()):
            if run_dir.is_dir() and run_dir.name not in rows:
                row = score_run(run_dir)
                if row:
                    rows[run_dir.name] = row
    return sorted(rows.values(), key=lambda r: r["run"])


def pooled_coverage(rows: list[dict[str, Any]]) -> float | None:
    """Pre-verify coverage over all claims of all runs (sum cited / sum claims), not a mean."""
    claims = sum(r["claims"] for r in rows)
    return round(100.0 * sum(r["cited"] for r in rows) / claims, 1) if claims else None


def _median(values: Iterable[float | None]) -> float | None:
    """Median of the known values, rounded to 0.1; None if none is known."""
    known = [v for v in values if v is not None]
    return round(statistics.median(known), 1) if known else None


def aggregates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per purpose plus an 'all' row: medians, pooled pre-verify coverage and claim totals."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["purpose"], []).append(row)
    out = []
    for purpose, items in sorted(groups.items()) + ([("all", rows)] if rows else []):
        per_run = [
            r["pre-verify coverage %"] for r in items if r["pre-verify coverage %"] is not None
        ]
        out.append(
            {
                "purpose": purpose,
                "runs": len(items),
                "median tokens": int(statistics.median(r["tokens"] for r in items)),
                "median seconds": _median(r["seconds"] for r in items),
                "median active s": _median(r["active s"] for r in items),
                "runs with wait data": sum(r["wait s"] is not None for r in items),
                "pre-verify coverage % (pooled)": pooled_coverage(items),
                "min pre-verify coverage %": min(per_run) if per_run else None,
                "mean coverage %": round(statistics.fmean(r["coverage %"] for r in items), 1),
                "flagged": sum(r["flagged"] for r in items),
                "to Unknowns": sum(r["to Unknowns"] for r in items),
                "budget stops": sum(r["budget stop"] == "yes" for r in items),
            }
        )
    return out


def _cell(value: Any) -> str:
    """Fixed formatting for a table cell: floats to one decimal, None as n/a."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def _table(rows: list[dict[str, Any]], columns: Iterable[str]) -> list[str]:
    """Markdown table lines."""
    cols = list(columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_cell(r.get(c)) for c in cols) + " |" for r in rows]
    return lines


def _tally(values: Iterable[str], last: str | None = None) -> str:
    """'a (2 runs), b (1 run)': sorted by name, with ``last`` moved to the end."""
    counts = Counter(values)
    names = sorted(counts, key=lambda n: (n == last, n))
    return ", ".join(f"{n} ({counts[n]} run{'s' if counts[n] != 1 else ''})" for n in names)


def render(rows: list[dict[str, Any]]) -> str:
    """The evals/results.md document (deterministic for a given set of runs)."""
    agg = aggregates(rows)
    sources = ", ".join(f"`{s}`" for s in sorted({r["source"] for r in rows})) or "no directories"
    lines = [
        "# Scout eval results",
        "",
        f"Generated by `python -m scout eval --from-runs` from {len(rows)} recorded runs in "
        f"{sources}.",
        "These are real development runs (only runs whose trace contains the verifier stage are "
        "included), not a curated benchmark. Budgets and code changed between runs; each row's "
        "trace is in one of those directories.",
        "",
        f"Recorded with: {_tally((r['commit'] for r in rows), last=NOT_RECORDED) or 'none'}.",
        "",
        "## Summary by purpose",
        "",
        *_table(agg, agg[0].keys() if agg else ["purpose"]),
        "",
        "`pre-verify coverage % (pooled)` = cited claims / all claims in the synthesized brief, "
        "summed over runs, before the verifier ran; `coverage %` is after verification. "
        "`active s` = seconds minus rate-limit waits; medians use only runs with wait data.",
        "",
        "## Per run",
        "",
        "`flagged` = claims the verifier flagged (missing citation or a number not in the cited "
        "snippet); `to Unknowns` = claims still unsupported after one revision. `wait s` and "
        "`active s` are `n/a` for runs recorded before rate-limit waits were traced.",
        "",
        *_table(rows, COLUMNS),
        "",
    ]
    return "\n".join(lines)


def write_results(rows: list[dict[str, Any]], out: Path, force: bool = False) -> None:
    """Write the rendered results to ``out``; refuses to replace an existing file unless forced."""
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; pass --force to overwrite it")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(render(rows))


def load_tasks(path: Path) -> list[dict[str, str]]:
    """Tasks from YAML: ``tasks: [{id, purpose, goal}, ...]``."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tasks = data.get("tasks", [])
    if not isinstance(tasks, list) or not all(isinstance(t, dict) and t.get("goal") for t in tasks):
        raise ValueError(f"{path}: expected 'tasks' as a list of mappings with a 'goal'")
    return tasks
