"""Showcase logic for the run view: which run to open first, why a claim can be trusted, and the
grouped metrics. Pure Python over ``RunView`` and trace events, so it is tested without Streamlit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from scout.agent.synthesizer import presentable
from scout.events import Event
from scout.metrics import WAIT_MARKER, derive_metrics
from scout.ui.chips import Tone
from scout.ui.runs import SavedRun
from scout.ui.viewmodel import RunView

PROVENANCE_COMMIT = "17e8102"
# Traces written after the provenance check carry this metric; older ones never serialised it.
PROVENANCE_MARKER = "snippets_rejected"


# --- run selection -------------------------------------------------------------------------------


HONEST_FAILURE_UNKNOWNS = 3  # a brief that lists this many Unknowns is labelled, never hidden


@dataclass(frozen=True)
class RunSummary:
    """What the picker needs to know about a finished run."""

    steps_done: int  # plan steps whose evidence the published brief cites
    steps_total: int
    brief_unknowns: int

    @property
    def honest_failure(self) -> bool:
        """Many Unknowns, or under half the plan answered: shown and labelled, never hidden."""
        thin = self.steps_total > 0 and 2 * self.steps_done < self.steps_total
        return thin or self.brief_unknowns >= HONEST_FAILURE_UNKNOWNS


def summarize_view(view: RunView) -> RunSummary:
    """Outcome of a finished run, judged by its published brief.

    A step counts as done when the brief cites evidence it produced (from research or memory).
    Step chips are not used: a step whose retry the budget refused shows "unknown" even when
    its findings made it into the brief.
    """
    ready = presentable({"brief": view.brief, "evidence": view.evidence}) if view.brief else None
    if ready is None:
        return RunSummary(0, len(view.steps), 0)
    brief, ledger = ready
    known = ledger.by_id()
    claims = [*brief.summary, *(c for s in brief.sections for c in s.claims)]
    cited_steps = {
        e.step_id for c in claims for i in c.evidence_ids if (e := known.get(i)) and e.step_id
    }
    return RunSummary(
        steps_done=len(cited_steps),
        steps_total=max(len(view.steps), len(cited_steps)),
        brief_unknowns=len(brief.unknowns),
    )


def hero_run(
    runs: Sequence[SavedRun], summary: Callable[[SavedRun], RunSummary | None]
) -> SavedRun | None:
    """The run to open first: the finished example with the most steps done.

    Ties go to fewer Unknowns, then the most recent. Recorded runs outside ``examples/`` are
    used only when there are no examples; failed and unfinished runs never lead.
    """
    finished = [r for r in runs if r.status not in ("incomplete", "failed")]
    pool = [r for r in finished if r.source == "example"] or finished
    scored = [(s, r) for r in pool if (s := summary(r)) is not None]
    if not scored:
        return None
    _, best = max(scored, key=lambda sr: (sr[0].steps_done, -sr[0].brief_unknowns, sr[1].recorded))
    return best


# --- trust panel ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Badge:
    """A trust badge: words, tone, glyph and a tooltip that says exactly what was checked."""

    text: str
    tone: Tone
    glyph: str
    detail: str


FOUND = Badge(
    "found in source",
    "success",
    "✓",
    "The snippet was found in the text Scout retrieved for this URL (the fetched page or its "
    f"search result) by the provenance check ({PROVENANCE_COMMIT}).",
)
FROM_MEMORY = Badge(
    "from memory",
    "memory",
    "◆",
    "Reused from an earlier run's memory; not re-checked against the source in this run.",
)
NOT_CHECKED = Badge(
    "recorded before provenance check",
    "neutral",
    "–",
    f"This run predates the provenance check ({PROVENANCE_COMMIT}); its snippets were not "
    "checked against the source text.",
)


@dataclass(frozen=True)
class Citation:
    """One piece of evidence a claim cites."""

    evidence_id: str
    snippet: str
    url: str
    domain: str
    badge: Badge


@dataclass(frozen=True)
class ClaimTrust:
    """A published claim with the evidence behind it."""

    section: str
    text: str
    citations: tuple[Citation, ...]


def provenance_checked(view: RunView) -> bool:
    """True if the run was recorded after the snippet provenance check."""
    return PROVENANCE_MARKER in view.metrics


def domain_of(url: str) -> str:
    """Host of ``url`` without ``www.`` (the URL itself if it has none)."""
    host = urlparse(url).netloc.lower()
    return host.removeprefix("www.") or url


def badge_for(checked: bool, from_memory: bool) -> Badge:
    """The trust badge of one piece of evidence."""
    if not checked:
        return NOT_CHECKED
    return FROM_MEMORY if from_memory else FOUND


def trust_rows(view: RunView) -> list[ClaimTrust]:
    """Every published claim (takeaways first, then sections) with its cited evidence."""
    ready = presentable({"brief": view.brief, "evidence": view.evidence}) if view.brief else None
    if ready is None:
        return []
    brief, ledger = ready
    known = ledger.by_id()
    checked = provenance_checked(view)
    groups = [("Key takeaways", brief.summary)] + [(s.title, s.claims) for s in brief.sections]
    rows = []
    for title, claims in groups:
        for claim in claims:
            cites = tuple(
                Citation(
                    evidence_id=e.id,
                    snippet=e.snippet,
                    url=e.source_url,
                    domain=domain_of(e.source_url),
                    badge=badge_for(checked, e.from_memory),
                )
                for eid in claim.evidence_ids
                if (e := known.get(eid)) is not None
            )
            rows.append(ClaimTrust(title, claim.text, cites))
    return rows


def claim_badge(row: ClaimTrust) -> Badge | None:
    """The weakest badge among a claim's citations (None if it cites nothing)."""
    order = (NOT_CHECKED, FROM_MEMORY, FOUND)
    present = {c.badge for c in row.citations}
    return next((b for b in order if b in present), None)


# --- metrics -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricCell:
    """One metric tile: a label, the formatted value and a help line."""

    label: str
    value: str
    help: str


NOT_RECORDED = "not recorded for this run"


def fmt_value(value: Any, unit: str = "") -> str:
    """29,723 · 56.4 s · 96.7% · – for unknown."""
    if value is None:
        return "–"
    if unit == "s":
        return f"{float(value):,.1f} s"
    if unit == "%":
        pct = float(value)
        return f"{pct:.0f}%" if pct == int(pct) else f"{pct:.1f}%"
    return f"{int(value):,}"


def run_metrics(view: RunView, events: Iterable[Event]) -> dict[str, Any]:
    """The run's recorded metrics plus the trace-derived ones (as ``scout eval`` computes them)."""
    recorded = dict(view.metrics)
    latency = float(recorded.get("latency_s") or 0.0)
    return recorded | derive_metrics(events, latency, WAIT_MARKER in recorded)


def metric_groups(metrics: dict[str, Any]) -> dict[str, list[MetricCell]]:
    """Cost, Time and Trust tiles; unknown values show "–" and say so, never 0."""

    def cell(label: str, key: str, unit: str, help_text: str) -> MetricCell:
        value = metrics.get(key)
        return MetricCell(
            label, fmt_value(value, unit), help_text if value is not None else NOT_RECORDED
        )

    rejected_help = (
        "Snippets rejected: findings whose snippet was not in the cited source text, kept out "
        "of the brief."
        if PROVENANCE_MARKER in metrics
        else f"Snippets rejected: not recorded, this run predates the provenance check "
        f"({PROVENANCE_COMMIT})."
    )
    return {
        "Cost": [
            cell("Tokens", "total_tokens", "", "Prompt plus completion tokens, all models."),
            cell("LLM calls", "llm_calls", "", "Every model request, including repairs."),
            cell("Tool calls", "tool_calls", "", "Searches, page fetches and memory lookups."),
        ],
        "Time": [
            cell("Active", "active_s", "s", "Wall clock minus rate-limit waits."),
            cell("Waiting", "wait_s", "s", "Time spent waiting out free-tier rate limits."),
        ],
        "Trust": [
            cell(
                "Pre-verify",
                "coverage_pre_verify",
                "%",
                "Citation coverage before verification: the share of synthesized claims that "
                "cited evidence before the verifier ran.",
            ),
            cell("Flagged", "claims_flagged", "", "Claims the verifier flagged for review."),
            MetricCell(
                "Rejected",
                fmt_value(metrics.get(PROVENANCE_MARKER)),
                rejected_help,
            ),
        ],
    }
