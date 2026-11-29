"""Deterministic Markdown report of an eval suite (``scout eval report <suite-dir>``). No scoring.

Built from the suite's ``manifest.json`` and each committed run's ``trace.jsonl`` (metrics are
derived the same way as ``scout eval --from-runs``). Rows follow the suite's schedule order,
numbers have fixed formatting, and there are no timestamps or absolute paths, so the same
suite directory always renders to the same bytes.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from scout.events import load_trace
from scout.metrics import metrics_from_trace, synthesis_counts
from scout.suite import MANIFEST_FILE, Manifest, ManifestEntry, RunKey, SuiteError, load_manifest

# Per-run metrics shown per config x task, in this order (label, RunStats attribute).
CELL_METRICS = (
    ("LLM calls", "llm_calls"),
    ("tool calls", "tool_calls"),
    ("tokens", "tokens"),
    ("cache hits", "cache_hits"),
    ("facts reused", "facts_reused"),
    ("lessons injected", "lessons_injected"),
    ("claims", "claims"),
    ("pre-verify coverage %", "coverage_pre_verify"),
    ("coverage %", "coverage"),
    ("seconds", "seconds"),
    ("active s", "active_s"),
    ("wait s", "wait_s"),
)
# Warm-minus-cold deltas: cache-independent first, then times (cache hits make warm runs faster).
PAIR_METRICS = (
    ("LLM calls", "llm_calls"),
    ("tool calls", "tool_calls"),
    ("tokens", "tokens"),
    ("facts reused", "facts_reused"),
    ("lessons injected", "lessons_injected"),
    ("pre-verify coverage %", "coverage_pre_verify"),
    ("cache hits", "cache_hits"),
    ("seconds (cache-affected)", "seconds"),
    ("active s (cache-affected)", "active_s"),
)


@dataclass(frozen=True)
class RunStats:
    """The numbers the report uses for one committed run."""

    key: RunKey
    entry: ManifestEntry
    llm_calls: int
    tool_calls: int
    tokens: int
    cache_hits: int
    facts_reused: int
    lessons_injected: int
    claims: int
    coverage_pre_verify: float | None
    coverage: float
    seconds: float
    active_s: float | None
    wait_s: float | None
    budget_stop: bool
    calls_by_model: dict[str, int]

    def value(self, name: str) -> float | None:
        """A metric by attribute name (None when unknown)."""
        value = getattr(self, name)
        return None if value is None else float(value)


def load_stats(suite_dir: Path, key: RunKey, entry: ManifestEntry) -> RunStats | None:
    """Stats of a committed run, or None (withheld, or its trace is missing or unfinished)."""
    trace = suite_dir / key.key / "trace.jsonl"
    if entry.status == "withheld" or not trace.is_file():
        return None
    events = load_trace(trace)
    metrics = metrics_from_trace(events) if events else None
    if metrics is None:
        return None
    _cited, claims = synthesis_counts(events)
    return RunStats(
        key=key,
        entry=entry,
        llm_calls=metrics.llm_calls,
        tool_calls=metrics.tool_calls,
        tokens=metrics.total_tokens,
        cache_hits=metrics.cache_hits,
        facts_reused=metrics.facts_reused,
        lessons_injected=metrics.lessons_injected,
        claims=claims,
        coverage_pre_verify=metrics.coverage_pre_verify,
        coverage=metrics.citation_coverage,
        seconds=metrics.latency_s,
        active_s=metrics.active_s,
        wait_s=metrics.wait_s,
        budget_stop=metrics.budget_exhausted,
        calls_by_model=dict(metrics.calls_by_model),
    )


# --- formatting ----------------------------------------------------------------------------------


def number(value: float | None) -> str:
    """Integers as integers, other values to one decimal, unknown as n/a."""
    if value is None:
        return "n/a"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def signed(value: float) -> str:
    """A delta with its sign (+3, -8, 0)."""
    text = number(value)
    return f"+{text}" if value > 0 else text


def spread(values: Iterable[float | None]) -> str:
    """``median (min–max)`` of the known values (``min to max`` if one is negative), or n/a."""
    known = sorted(v for v in values if v is not None)
    if not known:
        return "n/a"
    middle = number(round(statistics.median(known), 1))
    if len(known) == 1:
        return middle
    dash = " to " if known[0] < 0 else "–"
    return f"{middle} ({number(known[0])}{dash}{number(known[-1])})"


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """Markdown table lines."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


# --- sections ------------------------------------------------------------------------------------


def _header(manifest: Manifest, stats: list[RunStats], missing: list[RunKey]) -> list[str]:
    spec = manifest.spec
    total = len(spec.schedule())
    withheld = sum(e.status == "withheld" for e in manifest.runs.values())
    failed = sum(e.status == "failed" for e in manifest.runs.values())
    commits = Counter(e.git_commit or "unknown" for e in manifest.runs.values())
    discarded = sum(manifest.discarded_for_quota.values())
    discard_keys = ", ".join(f"`{k}` ×{n}" for k, n in sorted(manifest.discarded_for_quota.items()))
    temperature = manifest.run_settings.get("llm_temperature")
    return [
        f"# Eval suite `{spec.id}`",
        "",
        f"Generated by `python -m scout eval report examples/evals/{spec.id}` from the suite "
        "manifest and each committed run's trace. No scoring: these are run measurements only.",
        "",
        f"- Runs: {len(manifest.runs)} of {total} scheduled finished ({len(stats)} committed, "
        f"{withheld} withheld, {failed} without a brief); {len(missing)} not run yet.",
        f"- Generation models: {', '.join(f'`{m}`' for m in spec.generation_models)}.",
        f"- Temperature {number(temperature)}; frozen cache: "
        f"{'yes' if manifest.frozen_cache else 'no'}.",
        "- Recorded with: "
        + (", ".join(f"`{c}` ({n})" for c, n in sorted(commits.items())) or "none")
        + ".",
        f"- Discarded for quota (stopped mid-run, re-run later): {discarded}"
        + (f" ({discard_keys})." if discard_keys else "."),
        "",
        "Cells are `median (min–max)` over the cell's `n` committed runs; `n/a` = no data.",
        "",
    ]


def _cells(manifest: Manifest, stats: list[RunStats]) -> list[str]:
    spec = manifest.spec
    rows = []
    for config in spec.configs:
        for task in spec.tasks:
            cell = [s for s in stats if s.key.config == config and s.key.task == task.id]
            rows.append(
                [
                    config,
                    task.id,
                    str(len(cell)),
                    *(spread(s.value(attr) for s in cell) for _, attr in CELL_METRICS),
                    str(sum(s.budget_stop for s in cell)),
                ]
            )
    header = ["config", "task", "n", *(label for label, _ in CELL_METRICS), "budget stops"]
    return [
        "## Config × task",
        "",
        *table(header, rows),
        "",
        "`active s` = seconds minus rate-limit waits (`wait s`). `cache hits` count search and "
        "fetch results served from the cache instead of the web.",
        "",
    ]


def _delta(cold: RunStats, warm: RunStats, attr: str) -> str:
    before, after = cold.value(attr), warm.value(attr)
    if before is None or after is None:
        return "n/a"
    return f"{number(before)} → {number(after)} ({signed(round(after - before, 1))})"


def _pairs(manifest: Manifest, stats: list[RunStats]) -> list[str]:
    by_key = {s.key.key: s for s in stats}
    pairs = [
        (by_key[s.key.parent.key], s)
        for s in stats
        if s.key.parent is not None and s.key.parent.key in by_key
    ]
    rows = [
        [
            warm.key.task,
            str(warm.key.rep),
            warm.key.config,
            f"`{cold.entry.run_id}` → `{warm.entry.run_id}`",
            *(_delta(cold, warm, attr) for _, attr in PAIR_METRICS),
        ]
        for cold, warm in pairs
    ]
    summary = []
    for config in manifest.spec.configs:
        mine = [(c, w) for c, w in pairs if w.key.config == config]
        if not mine:
            continue
        deltas = []
        for _, attr in PAIR_METRICS:
            known = [
                (w.value(attr) or 0.0) - (c.value(attr) or 0.0)
                for c, w in mine
                if c.value(attr) is not None and w.value(attr) is not None
            ]
            deltas.append(spread(round(d, 1) for d in known))
        summary.append([config, str(len(mine)), *deltas])
    labels = [label for label, _ in PAIR_METRICS]
    return [
        "## Warm runs vs their cold parent",
        "",
        "Each warm run starts from a copy of its cold parent's memory database (same task and "
        "repeat). Cells read `cold → warm (warm − cold)`. Columns up to `cache hits` do not "
        "depend on the cache; times are affected by cache hits (a warm run reuses the pages its "
        "cold parent fetched), so they are not a clean learning signal.",
        "",
        *(table(["task", "rep", "config", "runs", *labels], rows) if rows else ["No pairs yet."]),
        "",
        "Median (min–max) of `warm − cold` per warm config:",
        "",
        *(table(["config", "pairs", *labels], summary) if summary else ["No pairs yet."]),
        "",
    ]


def _model_mix(manifest: Manifest, stats: list[RunStats]) -> list[str]:
    rows = []
    for config in manifest.spec.configs:
        mine = [s for s in stats if s.key.config == config]
        calls: Counter[str] = Counter()
        for s in mine:
            calls.update(s.calls_by_model)
        total = sum(calls.values())
        mix = ", ".join(
            f"`{model}` {n} ({100.0 * n / total:.1f}%)" for model, n in sorted(calls.items())
        )
        rows.append([config, str(len(mine)), str(total), mix or "n/a"])
    return [
        "## Model mix",
        "",
        *table(["config", "runs", "LLM calls", "calls per model (share)"], rows),
        "",
    ]


def _leftovers(manifest: Manifest, missing: list[RunKey]) -> list[str]:
    withheld = [(k, e) for k, e in manifest.runs.items() if e.status == "withheld"]
    lines = ["## Withheld runs", ""]
    if withheld:
        lines += [
            "Kept local only: the privacy gate found a key-shaped string or a profile URL.",
            "",
            *(f"- `{k}` (`{e.run_id}`): {e.withheld_reason}" for k, e in sorted(withheld)),
        ]
    else:
        lines.append("None.")
    lines += ["", "## Not run yet", ""]
    lines += [f"- `{k.key}`" for k in missing] or ["None."]
    return [*lines, ""]


def render_suite_report(suite_dir: Path) -> str:
    """The report for the suite whose results (and manifest) are in ``suite_dir``."""
    manifest = load_manifest(suite_dir / MANIFEST_FILE)
    if manifest is None:
        raise SuiteError(f"no {MANIFEST_FILE} in {suite_dir}")
    schedule = manifest.spec.schedule()
    stats = []
    for key in schedule:
        entry = manifest.runs.get(key.key)
        loaded = load_stats(suite_dir, key, entry) if entry else None
        if loaded is not None:
            stats.append(loaded)
    missing = [k for k in schedule if k.key not in manifest.runs]
    lines = [
        *_header(manifest, stats, missing),
        *_cells(manifest, stats),
        *_pairs(manifest, stats),
        *_model_mix(manifest, stats),
        *_leftovers(manifest, missing),
    ]
    return "\n".join(lines)


def write_report(text: str, out: Path, force: bool = False) -> None:
    """Write the report to ``out``; refuses to replace an existing file unless forced."""
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; pass --force to overwrite it")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
