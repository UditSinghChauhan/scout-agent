"""Scout UI: live runs, replays of recorded runs, insights and a how-it-works page.

Launch with ``scout ui`` (Streamlit Cloud uses the app/streamlit_app.py shim).
Replay mode is the default and makes no LLM or network calls.
"""

from __future__ import annotations

import html
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from scout.agent.orchestrator import Orchestrator
from scout.agent.synthesizer import escape_md, presentable, render_parts
from scout.config import (
    PROVIDERS,
    ROUTES,
    Settings,
    llm_configured,
    load_settings,
    provider_key,
    router_enabled,
)
from scout.events import Event, RunRecorder, load_trace
from scout.insights import apply_feedback
from scout.memory.store import MemoryStore, reset_memory, score
from scout.playbooks import purpose_label
from scout.ui.chips import chip_html, status_chip, style_for, stylesheet
from scout.ui.recorded import (
    RecordedRun,
    recorded_dev_runs,
    recorded_lessons,
    recorded_runs,
    recorded_sources,
)
from scout.ui.runs import SavedRun, list_runs, load_events
from scout.ui.showcase import (
    PROVENANCE_COMMIT,
    PROVENANCE_MARKER,
    Citation,
    RunSummary,
    claim_badge,
    hero_run,
    metric_groups,
    provenance_checked,
    run_metrics,
    summarize_view,
    trust_rows,
)
from scout.ui.viewmodel import (
    RunView,
    StepView,
    TraceEntry,
    build_view,
    reduce,
    wait_line,
)

logger = logging.getLogger("scout.ui")

_PITCH = (
    "We sell a campus hiring-challenge platform. "
    "Research {} as a prospect and tell us how to pitch."
)
HERO_GOALS = (
    _PITCH.format("Zoho"),
    "Prep me for an SDE intern interview at Zoho.",
    _PITCH.format("Freshworks"),
)
ENTRY_ICONS = {
    "thought": "💭",
    "tool": "🔧",
    "result": "👁",
    "rejected": "🚫",
    "critique": "⚖️",
    "retry": "🔁",
    "switch": "🔀",
    "error": "⚠️",
    "memory": "🧠",
    "wait": "⏳",
}
NO_KEYS_MESSAGE = (
    "Live research needs free Groq/Gemini API keys, so this public demo replays real recorded "
    "runs. Run it live locally; see the README."
)
REPLAY_GUIDE = (
    "▶ This is a real recorded run, replaying step by step. Use **Replay speed** in the sidebar "
    "to slow it down or show it instantly, or pick another run under **Recorded run**."
)
QUIET_EVENTS = {"llm_call"}  # not worth a re-render during streaming
WORKFLOW_DOT = """
digraph scout {
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
  node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica", fontsize=18];
  edge [fontname="Helvetica", fontsize=14, color="#667085", fontcolor="#667085"];
  Intake -> Recall -> Plan -> Execute -> Critique;
  Critique -> Execute [label="next step / retry"];
  Critique -> Plan [label="follow-up (replan)"];
  Critique -> Synthesize [label="done or budget"];
  Synthesize -> Verify;
  Verify -> Synthesize [label="1 revision"];
  Verify -> Reflect;
  Memory [shape=cylinder, fillcolor="#f3eefb", label="Memory\\nfacts · sources · lessons"];
  Memory -> Recall [style=dashed]; Reflect -> Memory [style=dashed];
  Tools [shape=component, fillcolor="#eefbf1", label="Tools\\nsearch · fetch · memory"];
  Execute -> Tools [dir=both, style=dashed];
  Router [shape=hexagon, fillcolor="#fbf6ee", label="Model router\\nGroq ×3 → Gemini"];
  subgraph router_links {
    edge [style=dotted, arrowhead=none, color="#b08a4a", fontcolor="#b08a4a"];
    Router -> Plan [label="LLM calls"]; Router -> Execute; Router -> Synthesize;
  }
}
"""


# --- helpers ---------------------------------------------------------------------------------


def settings() -> Settings:
    """Current settings (read on every rerun so .env changes are picked up)."""
    return load_settings()


def open_store(cfg: Settings) -> MemoryStore:
    """A fresh store connection for this rerun."""
    return MemoryStore(cfg.db_path)


def citation_linker(tail_md: str) -> Callable[[str], str]:
    """A function that turns [n] citations into links, using the Sources list in ``tail_md``."""
    sources = dict(re.findall(r"^(\d+)\. <(.+)>$", tail_md, re.M))

    def link(text: str) -> str:
        def one(match: re.Match[str]) -> str:
            num = match.group(1)
            return f"[[{num}]]({sources[num]})" if num in sources else match.group(0)

        return re.sub(r"(?<!\[)\[(\d+)\](?!\()", one, text)

    return link


def linkify(report_md: str) -> str:
    """Turn numbered citations [n] into links to the matching source URL."""
    body, sep, tail = report_md.partition("\n## Sources")
    return citation_linker(tail)(body) + sep + tail


def demote(markdown: str) -> str:
    """Demote report headings so the brief sits inside the page (H1 -> H3, H2 -> H4)."""
    return re.sub(r"^(#{1,2}) ", lambda m: "#" * (len(m.group(1)) + 2) + " ", markdown, flags=re.M)


def provider_lines(cfg: Settings) -> list[str]:
    """Configured providers and models (never keys)."""
    if router_enabled(cfg):
        lines = []
        for tier, candidates in ROUTES.items():
            usable = [c for c in candidates if provider_key(cfg, PROVIDERS[c.provider])]
            items = "\n".join(f"{i}. {c.model} ({c.provider})" for i, c in enumerate(usable, 1))
            lines.append(f"**{tier} tier** (in failover order)\n\n{items or 'none configured'}")
        return lines
    host = cfg.llm_base_url.split("://", 1)[-1].split("/", 1)[0] or "not configured"
    return [
        f"**single provider** {host}",
        f"models: {cfg.scout_model or '?'} / {cfg.fast_model or '?'}",
    ]


def inject_styles() -> None:
    """Load the scoped stylesheet once per rerun (pinned to the viewer's chosen theme if known)."""
    try:
        scheme = st.context.theme.type
    except Exception:  # noqa: BLE001 - no browser context (tests, bare mode)
        scheme = None
    st.html(f"<style>{stylesheet(scheme)}</style>")


def friendly_error(where: str, exc: Exception) -> None:
    """Log the details, show a short message (never a stack trace)."""
    logger.exception("UI error in %s", where)
    st.error(
        f"Something went wrong while {where}. The details were logged; try another run or reload."
    )


# --- run view --------------------------------------------------------------------------------


def render_badge(badge: str | None) -> None:
    """Always-visible banner: is this a replay or a live run? A replay also says how to use it."""
    if badge:
        replay = badge.startswith("Replay")
        st.info(badge, icon="🔁" if replay else "🟢")
        if replay:
            st.caption(REPLAY_GUIDE)


def render_recall(view: RunView) -> None:
    """The recall banner: what Scout remembered before planning."""
    who = ", ".join(view.targets or view.recalled_entities) or "this company"
    if view.recalled_facts:
        st.success(f"🧠 Recalled {view.recalled_facts} facts about {who} from earlier runs")
    elif view.stages.get("recall") != "pending":
        st.caption(f"Cold start: no stored facts about {who} yet.")
    if view.lessons_injected:
        lessons = "\n".join(f"- {escape_md(lesson['text'])}" for lesson in view.lessons_injected)
        st.success(
            f"📚 Using {len(view.lessons_injected)} lessons learned from earlier runs\n\n{lessons}"
        )


def stepper_html(stages: dict[str, str]) -> str:
    """The workflow as one connected stepper: a node, the stage name and its status in words."""
    items = []
    for name, status in stages.items():
        style = style_for(status)
        current = ' aria-current="step"' if status == "running" else ""
        glyph = html.escape(style.glyph)
        items.append(
            f'<li class="scout-stepper__stage scout-stepper__stage--{style.tone}"{current}>'
            f'<span class="scout-stepper__node" aria-hidden="true">{glyph}</span>'
            f'<span class="scout-stepper__name">{html.escape(name.capitalize())}</span>'
            f'<span class="scout-stepper__status">{html.escape(style.text)}</span></li>'
        )
    return f'<ol class="scout-stepper" aria-label="Workflow stages">{"".join(items)}</ol>'


def render_stages(view: RunView) -> None:
    """The stage stepper."""
    st.markdown(stepper_html(view.stages), unsafe_allow_html=True)


def render_honesty(view: RunView) -> None:
    """Say plainly when a run answered little: these runs are kept, labelled, never hidden."""
    if not view.finished:
        return
    summary = summarize_view(view)
    if summary.honest_failure:
        label = chip_html("honest failure", "warn", "!")
        st.markdown(
            f"{label} Scout answered {summary.steps_done} of {summary.steps_total} planned steps "
            f"and listed {summary.brief_unknowns} Unknowns instead of guessing. "
            "Shown exactly as recorded.",
            unsafe_allow_html=True,
        )


def render_plan(view: RunView) -> None:
    """Plan panel with a status chip per step; replanned steps highlighted."""
    st.subheader(f"Plan · {purpose_label(view.purpose)}" if view.purpose else "Plan")
    if not view.steps:
        st.caption("Waiting for the plan…")
    for step in view.steps:
        st.markdown(step_row(step), unsafe_allow_html=True)


def step_row(step: StepView) -> str:
    """One plan row: an accessible status chip, then the step text (all trace text escaped)."""
    tag = status_chip(step.status_path)
    if step.replanned:
        tag += " " + chip_html("added by replan", "info", "+")
    facts = f" · facts {step.fact_ids}" if step.status == "from memory" and step.fact_ids else ""
    text = f"<strong>{step.id}.</strong> {html.escape(step.question)}{html.escape(facts)}"
    return (
        f'<div class="scout-step"><span class="scout-step__chip">{tag}</span>'
        f'<span class="scout-step__text">{text}</span></div>'
    )


def render_entries(entries: list[TraceEntry]) -> None:
    """A step's compact timeline: 💭 thought → 🔧 tool call → 👁 result → ⚖️ critic."""
    for entry in entries:
        icon = ENTRY_ICONS.get(entry.kind, "•")
        text = entry.text if len(entry.text) <= 400 else entry.text[:400] + "…"
        text = escape_md(text)
        if entry.kind == "recovered_error":
            st.caption("↻ Model returned malformed JSON; retried.")
        elif entry.kind == "error":
            st.error(f"{icon} {text}")
        elif entry.kind in ("wait", "switch"):
            st.caption(f"{icon} {text}")
        elif entry.kind == "tool":
            st.markdown(f"{icon} `{entry.text[:300]}`")
        else:
            st.markdown(f"{icon} {text}")


def render_trace(view: RunView) -> None:
    """One expander per step titled with its one-line summary, plus run-level events.

    While a run streams (or a replay animates) the active step is open; afterwards, steps with a
    retry, replan, memory hit or unknown verdict are open.
    """
    st.subheader("Trace")
    for step in view.steps:
        if not step.entries:
            continue
        expanded = step.notable if view.finished else step.id == view._current
        with st.expander(step.summary, expanded=expanded):
            st.caption(escape_md(step.question))
            render_entries(step.entries)
    if view.run_entries:
        with st.expander(f"Run events ({len(view.run_entries)})"):
            render_entries(view.run_entries)


def render_metrics(view: RunView, events: Sequence[Event]) -> None:
    """Cost, Time and Trust: one bordered group each, values as ``scout eval`` derives them."""
    groups = metric_groups(run_metrics(view, events))
    for col, (title, cells) in zip(st.columns(len(groups)), groups.items(), strict=True):
        with col.container(border=True):
            st.markdown(
                f'<p class="scout-group__title">{html.escape(title)}</p>', unsafe_allow_html=True
            )
            for sub, cell in zip(st.columns(len(cells)), cells, strict=True):
                sub.metric(cell.label, cell.value, help=cell.help)
    total = view.metrics.get("latency_s")
    if total is not None:
        st.caption(f"Wall clock {float(total):,.1f} s in total.")


def _feedback_changed(
    cfg: Settings, run_id: str, key: str, title: str, final: dict[str, Any]
) -> None:
    """st.feedback callback: store a thumbs up/down for one section."""
    value = st.session_state.get(key)
    if value is None:
        return
    store = open_store(cfg)
    try:
        result = apply_feedback(store, run_id, final, title, value == 1)
    finally:
        store.close()
    if result:
        _, domains, lessons = result
        st.session_state["feedback_toast"] = (
            f"Saved: {len(domains)} sources and {len(lessons)} lessons updated"
        )


def render_brief(view: RunView, cfg: Settings, interactive: bool) -> None:
    """The brief with clickable citations and a 👍/👎 pair beside each section heading."""
    st.subheader("Brief")
    final = {"brief": view.brief, "evidence": view.evidence}
    ready = presentable(final) if view.brief else None
    if view.status == "failed" or (ready is None and not view.report_md):
        st.warning("No brief was produced for this run.")
        return
    if ready is None:  # very old traces: only the rendered report exists
        st.markdown(demote(linkify(escape_md(view.report_md))))
        return
    brief, _ = ready
    parts = render_parts(*ready, view.run_id)
    link = citation_linker(parts.tail)
    st.markdown(demote(link(parts.header)))
    render_verdict(view.score, brief.score_reasons, link(parts.takeaways))
    for i, (title, body) in enumerate(parts.sections):
        if interactive:
            thumbs, heading = st.columns([0.55, 9.45], vertical_alignment="center", gap="small")
            heading.markdown(f"#### {escape_md(title)}")
            key = f"fb-{view.run_id}-{i}"
            with thumbs:
                st.feedback(
                    "thumbs",
                    key=key,
                    on_change=_feedback_changed,
                    args=(cfg, view.run_id, key, title, final),
                )
        else:
            st.markdown(f"#### {escape_md(title)}")
        st.markdown(link(body))
    st.markdown(demote(parts.tail))
    message = st.session_state.pop("feedback_toast", None)
    if message:
        st.toast(message)


def render_verdict(score: str | None, reasons: Sequence[str], takeaways_md: str) -> None:
    """The score, its reasons and the key takeaways, shown once, at the top of the brief."""
    if not score and not takeaways_md:
        return
    with st.container(border=True):
        st.markdown('<p class="scout-card__eyebrow">Verdict</p>', unsafe_allow_html=True)
        if score:
            st.markdown(
                f'<div class="scout-card__score">{html.escape(score)}</div>',
                unsafe_allow_html=True,
            )
            if reasons:
                st.markdown("\n".join(f"- {escape_md(r)}" for r in reasons))
        if takeaways_md:
            st.markdown(takeaways_md)


def safe_href(url: str) -> str | None:
    """``url`` escaped for an href, or None unless it is http(s) (no ``javascript:`` links)."""
    return html.escape(url, quote=True) if url.lower().startswith(("http://", "https://")) else None


def citation_html(cite: Citation) -> str:
    """One cited snippet with its source domain, link and trust badge (all escaped)."""
    badge = chip_html(cite.badge.text, cite.badge.tone, cite.badge.glyph, cite.badge.detail)
    href = safe_href(cite.url)
    source = (
        f'<a href="{href}" target="_blank" rel="noopener noreferrer">{html.escape(cite.domain)}</a>'
        if href
        else html.escape(cite.domain)
    )
    snippet = html.escape(cite.snippet) or "<em>no snippet stored</em>"
    return (
        f'<blockquote class="scout-snippet">{snippet}</blockquote>'
        f'<div class="scout-meta">{badge} · {source} · evidence {html.escape(cite.evidence_id)}'
        "</div>"
    )


def provenance_line(view: RunView) -> str:
    """One sentence on what was checked for this run."""
    if provenance_checked(view):
        rejected = int(view.metrics.get(PROVENANCE_MARKER) or 0)
        return (
            "Every snippet below was found in the source text Scout retrieved for the cited URL; "
            f"{rejected} finding{'s' if rejected != 1 else ''} failed that check during the run "
            "and never reached the brief."
        )
    return (
        f"Recorded before the provenance check ({PROVENANCE_COMMIT}): these snippets were written "
        "by the model and not checked against the source text. The verifier still required every "
        "claim to cite evidence and every number to appear in a cited snippet."
    )


def render_trust(view: RunView) -> None:
    """Why the brief can be trusted: every claim expands to the evidence it cites."""
    rows = trust_rows(view)
    if not rows:
        return
    st.subheader("Why you can trust this")
    st.caption(provenance_line(view))
    for row in rows:
        badge = claim_badge(row)
        mark = f"{badge.glyph} " if badge else "• "
        text = row.text if len(row.text) <= 110 else row.text[:107] + "…"
        tag = f" · {badge.text}" if badge else " · no citation"
        with st.expander(f"{mark}{escape_md(text)}{tag}"):
            st.caption(f"{escape_md(row.section)} · full claim: {escape_md(row.text)}")
            if not row.citations:
                st.markdown("_This claim cites no evidence._")
            for cite in row.citations:
                st.markdown(citation_html(cite), unsafe_allow_html=True)


def render_view(
    view: RunView,
    cfg: Settings,
    badge: str | None,
    interactive: bool,
    events: Sequence[Event] = (),
) -> None:
    """Draw a whole run (used while streaming and for the final view)."""
    render_badge(badge)
    st.markdown(f"**Goal:** {escape_md(view.goal) if view.goal else '…'}")
    render_honesty(view)
    render_recall(view)
    render_stages(view)
    left, right = st.columns([2, 3])
    with left:
        render_plan(view)
    with right:
        render_trace(view)
    if view.finished:
        render_metrics(view, events)
        render_brief(view, cfg, interactive)
        render_trust(view)


def replay_badge(run: SavedRun) -> str:
    """The replay label (a replay must never pass as a live run)."""
    recorded = run.recorded.replace("T", " ")
    return f"Replay of recorded run {run.run_id}, recorded {recorded}"


def show_replay(run: SavedRun, delay: float, cfg: Settings) -> None:
    """Replay a saved run: animate once when a delay is set, then show the final view."""
    try:
        with st.spinner("Loading the recorded run…"):
            events = load_events(run)
    except (OSError, ValueError, ValidationError):
        logger.exception("Could not read the trace of %s", run.run_id)
        st.error(
            f"The trace of run {run.run_id} could not be read (missing or damaged). "
            "Pick another run in the sidebar; nothing was changed.",
            icon="⚠️",
        )
        return
    badge = replay_badge(run)
    animated = st.session_state.setdefault("animated", set())
    # One placeholder for every frame and for the final view: nothing from a previously shown
    # run lingers (faded) below the animation.
    placeholder = st.empty()
    if delay > 0 and run.run_id not in animated:
        view = RunView()
        for event in events:
            reduce(view, event)
            if event.type in QUIET_EVENTS:
                continue
            with placeholder.container():
                render_view(view, cfg, badge, interactive=False)
            time.sleep(delay)
        animated.add(run.run_id)
    with placeholder.container():
        render_view(build_view(events), cfg, badge, interactive=True, events=events)


EMPTY_REPLAY = (
    "**No recorded runs to replay yet.** Recorded runs live in `examples/` (committed) and "
    '`runs/` (yours). Record one with `scout run "<goal>"`, or switch to Live run if API keys '
    "are configured."
)
EMPTY_LIVE = (
    "Type a goal (who to research, and why) or pick an example goal in the sidebar. "
    "The run streams here stage by stage and is saved to `runs/` for replay."
)


def run_live(goal: str, cfg: Settings) -> str | None:
    """Stream a live run into the page; returns its run id."""
    status = st.empty()

    def on_wait(kind: str, payload: dict[str, Any]) -> None:
        if kind == "rate_limited":
            status.info(f"⏳ {wait_line(payload)}")

    status.info("Starting Scout: reading the goal…", icon="⏳")
    orchestrator = Orchestrator(cfg, listener=on_wait)
    recorder = RunRecorder(cfg.runs_dir, orchestrator.run_id)
    badge = f"Live run {orchestrator.run_id} (streaming now)"
    placeholder = st.empty()
    view = RunView()
    for event in recorder.record(orchestrator.run(goal)):
        reduce(view, event)
        if event.type in QUIET_EVENTS:
            continue
        status.empty()
        with placeholder.container():
            render_view(view, cfg, badge, interactive=False)
    placeholder.empty()
    status.empty()
    return orchestrator.run_id


# --- tabs ------------------------------------------------------------------------------------


def run_tab(cfg: Settings, mode: str, picked: SavedRun | None, delay: float) -> None:
    """The Run tab for either mode."""
    if mode == "Replay saved run":
        if picked is None:
            st.info(EMPTY_REPLAY, icon="🗂️")
            return
        show_replay(picked, delay, cfg)
        return
    goal = st.text_area(
        "Goal", key="goal", height=80, placeholder="Who should Scout research, and why?"
    )
    if st.button("Run Scout", type="primary", disabled=not goal.strip()):
        try:
            st.session_state["live_run_id"] = run_live(goal.strip(), cfg)
        except Exception:  # noqa: BLE001 - the partial view stays on screen above
            logger.exception("Live run failed")
            st.error(
                "The live run stopped with an error. What it streamed so far is shown above and "
                "its trace is saved in `runs/`; the details were logged.",
                icon="⚠️",
            )
            return
    run_id = st.session_state.get("live_run_id")
    if not run_id:
        st.caption(EMPTY_LIVE)
        return
    try:
        events = load_events(SavedRun(run_id, goal, "", "", "", cfg.runs_dir / run_id))
    except (OSError, ValueError, ValidationError):
        logger.exception("Could not read the trace of live run %s", run_id)
        st.error(f"The trace of live run {run_id} could not be read.", icon="⚠️")
        return
    badge = f"Live run {run_id} (finished; shown from its trace)"
    render_view(build_view(events), cfg, badge, True, events=events)


def runs_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Runs (memory-store rows or recorded runs) as a table."""
    rows = []
    for r in runs:
        m = r["metrics"]
        rows.append(
            {
                "run": r["id"],
                "purpose": purpose_label(r["purpose_type"]),
                "target": ", ".join(r["targets"]),
                "tool calls": m.get("tool_calls", 0),
                "cache hits": m.get("cache_hits", 0),
                "memory steps": m.get("memory_steps", 0),
                "LLM calls": m.get("llm_calls", 0),
                "tokens": m.get("total_tokens", 0),
                "seconds": m.get("latency_s", 0),
                "wait s": m.get("wait_s"),
                "active s": m.get("active_s"),
                "pre-verify coverage %": m.get("coverage_pre_verify"),
                "flagged": m.get("claims_flagged"),
                "coverage %": m.get("citation_coverage", 0),
            }
        )
    return pd.DataFrame(rows)


COMPARE_KEYS = (
    ("tool calls", "tool_calls"),
    ("LLM calls", "llm_calls"),
    ("tokens", "total_tokens"),
    ("seconds", "latency_s"),
    ("wait s", "wait_s"),
    ("active s", "active_s"),
    ("memory steps", "memory_steps"),
    ("facts reused", "facts_reused"),
    ("cache hits", "cache_hits"),
    ("pre-verify coverage %", "coverage_pre_verify"),
    ("flagged claims", "claims_flagged"),
    ("citation coverage %", "citation_coverage"),
    ("provider switches", "provider_switches"),
)
UNKNOWN_WHEN_MISSING = {"wait_s", "active_s", "coverage_pre_verify", "claims_flagged"}


def run_option(r: dict[str, Any]) -> str:
    """Picker label for a run row."""
    return f"{r['id']} · {purpose_label(r['purpose_type'])} · {', '.join(r['targets'])}"


def compare_runs(runs: list[dict[str, Any]]) -> None:
    """Pick two runs and show their metrics side by side with the difference."""
    st.subheader("Compare two runs")
    if len(runs) < 2:
        st.caption("Needs at least two runs.")
        return
    labels = {run_option(r): r for r in runs}
    names = list(labels)
    left, right = st.columns(2)
    a = labels[left.selectbox("Run A", names, index=0, key="cmp-a")]
    b = labels[right.selectbox("Run B", names, index=len(names) - 1, key="cmp-b")]
    rows = []
    for label, key in COMPARE_KEYS:
        va, vb = a["metrics"].get(key), b["metrics"].get(key)
        if key not in UNKNOWN_WHEN_MISSING:  # unknown derived values stay empty, not 0
            va, vb = va or 0, vb or 0
        change = round(vb - va, 1) if va is not None and vb is not None else None
        rows.append({"metric": label, "Run A": va, "Run B": vb, "change (B − A)": change})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def plan_markdown(run: RecordedRun) -> str:
    """A run's goal, purpose, plan (memory and replanned steps marked) and injected lessons."""
    lines = [
        f"**{purpose_label(run.purpose_type)}** · {escape_md(', '.join(run.targets))}",
        "",
        f"_{escape_md(run.goal)}_",
        "",
    ]
    for step in run.steps:
        marks = ""
        if step.get("answered_from_memory"):
            marks += " 🧠 _from memory_"
        if step.get("is_followup"):
            marks += " ➕ _added by replan_"
        lines.append(f"{step.get('id', '?')}. {escape_md(str(step.get('question', '')))}{marks}")
    if run.lessons_injected:
        lines += ["", "**Lessons injected:**"]
        lines += [f"- 📚 {escape_md(t)}" for t in run.lessons_injected]
    return "\n".join(lines)


def compare_plans(recorded: list[RecordedRun]) -> None:
    """Two runs' plans side by side: same company, different purpose -> different plan."""
    st.subheader("Compare plans")
    with_plans = [r for r in recorded if r.steps]
    if len(with_plans) < 2:
        st.caption("Needs at least two recorded runs with a plan.")
        return
    labels = {run_option(r.as_row()): r for r in with_plans}
    names = list(labels)
    left, right = st.columns(2)
    a = labels[left.selectbox("Plan A", names, index=0, key="plan-a")]
    b = labels[right.selectbox("Plan B", names, index=len(names) - 1, key="plan-b")]
    left.markdown(plan_markdown(a))
    right.markdown(plan_markdown(b))


def sources_tables(sources: list[dict[str, Any]]) -> None:
    """Top and bottom 5 sources."""
    top, bottom = st.columns(2)
    worst = sorted(sources, key=lambda s: (s["score"], -s["useless"]))[:5]
    for col, title, rows in (
        (top, "Top 5 sources", sources[:5]),
        (bottom, "Bottom 5 sources", worst),
    ):
        col.markdown(f"**{title}**")
        if rows:
            table = pd.DataFrame(rows).set_index("domain")
            col.table(table.assign(score=table["score"].map(lambda v: f"{v:.2f}")))
        else:
            col.caption("None yet.")


def store_lessons(store: MemoryStore) -> list[dict[str, Any]]:
    """Lessons from the memory database."""
    uses = store.lesson_uses()
    return [
        {
            "purpose": purpose_label(lesson.purpose_type),
            "lesson": lesson.text,
            "votes": f"+{lesson.votes_up}/-{lesson.votes_down}",
            "score": f"{score(lesson.votes_up, lesson.votes_down):.2f}",
            "uses": uses.get(lesson.id or 0, 0),
        }
        for lesson in store.lessons()
    ]


INSIGHT_SOURCES = ("Recorded runs (runs/ + examples/)", "Memory database")


def insights_tab(cfg: Settings) -> None:
    """Runs, charts, lessons, sources, run comparison and plan comparison."""
    recorded = recorded_runs(cfg.runs_dir, cfg.examples_dir)
    dev = recorded_dev_runs(cfg.dev_runs_dir, exclude={r.id for r in recorded})
    store = open_store(cfg)
    try:
        db_runs = store.runs()
        default = 1 if len(db_runs) >= 2 else 0
        source = st.radio(
            "Source", INSIGHT_SOURCES, index=default, horizontal=True, key="insights-source"
        )
        if source == "Memory database":
            runs, sources = db_runs, store.sources()
            lessons = store_lessons(store)
        else:
            # Dev runs join the runs table and comparison; lessons and sources stay curated.
            runs = [r.as_row() for r in sorted(recorded + dev, key=lambda r: r.started_at)]
            sources = recorded_sources(recorded)
            lessons = [
                {k: r[k] for k in ("purpose", "lesson", "votes", "score", "uses", "learned in")}
                | {"purpose": purpose_label(r["purpose"])}
                for r in recorded_lessons(recorded)
            ]
    finally:
        store.close()
    frame = runs_frame(runs)
    st.subheader("Runs")
    if frame.empty:
        st.caption("No runs yet.")
    else:
        st.dataframe(frame, hide_index=True, width="stretch")
        chart = frame.assign(
            run=[
                f"{r[-4:]} · {p.split()[0].lower()}"
                for r, p in zip(frame["run"], frame["purpose"], strict=True)
            ]
        ).set_index("run")
        c1, c2 = st.columns(2)
        c1.markdown("**Tokens per run**")
        c1.bar_chart(chart[["tokens"]])
        c2.markdown("**Tool calls per run**")
        c2.bar_chart(chart[["tool calls"]])
    st.subheader("Lessons")
    if lessons:
        st.table(pd.DataFrame(lessons))
    else:
        st.caption("No lessons yet.")
    sources_tables(sources)
    compare_runs(runs)
    compare_plans(recorded)


def how_it_works_tab() -> None:
    """Workflow diagram and a short explanation."""
    st.graphviz_chart(WORKFLOW_DOT)
    st.markdown(
        "- **Intake → Plan:** the goal becomes a task with a purpose; the planner writes a "
        "purpose-shaped plan guided by a playbook and by lessons from earlier runs.\n"
        "- **Execute (ReAct):** each step thinks, calls a tool (search, fetch, memory), observes, "
        "and finishes with cited findings.\n"
        "- **Critique:** after each step a critic routes the run: next step, retry with a new "
        "approach, add a follow-up step, or mark it unknown.\n"
        "- **Synthesize → Verify:** the brief cites evidence ids; a deterministic verifier checks "
        "citations and numbers, revises once, and moves anything unsupported to Unknowns.\n"
        "- **Learns with use:** (1) fact memory skips steps already answered, (2) source scores "
        "re-rank search results, (3) Reflexion-style lessons shape future plans.\n"
        "- **Budgets and router:** tool, LLM and wall-clock budgets end runs gracefully; a "
        "provider router fails over between free-tier models."
    )


# --- sidebar and page ------------------------------------------------------------------------


def trace_mtime(run: SavedRun) -> float:
    """Modification time of a run's trace (cache key; 0 if it vanished)."""
    try:
        return (run.path / "trace.jsonl").stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False, max_entries=256)
def cached_summary(run_path: str, mtime: float) -> RunSummary | None:
    """Outcome of a recorded run, cached per trace version; None if the trace can't be read."""
    del mtime  # part of the cache key only
    try:
        return summarize_view(build_view(load_trace(Path(run_path) / "trace.jsonl")))
    except (OSError, ValueError, ValidationError):
        logger.info("Skipping summary of %s", run_path, exc_info=True)
        return None


REPLAY_SPEEDS = tuple(round(i * 0.05, 2) for i in range(11))  # seconds per event, 0 to 0.5
DEFAULT_REPLAY_SPEED = 0.15  # the first visit visibly replays the run (~10-20 s)


def replay_again(run_id: str) -> None:
    """Button callback: forget that ``run_id`` was animated, so the rerun replays it again."""
    st.session_state.setdefault("animated", set()).discard(run_id)


def speed_label(seconds: float) -> str:
    """Replay-speed slider label: no delay reads "Instant", otherwise seconds per event."""
    return "Instant" if seconds == 0 else f"{seconds:.2f} s"


def picker_label(run: SavedRun, summary: RunSummary | None) -> str:
    """Sidebar label: the run's own label, marked when it is an honest failure."""
    return run.label + (" · honest failure" if summary and summary.honest_failure else "")


def sidebar(cfg: Settings) -> tuple[str, SavedRun | None, float]:
    """Mode, replay picker, live options, providers, reset. Returns (mode, run, delay)."""
    live_ok = llm_configured(cfg)
    modes = ["Replay saved run", "Live run"] if live_ok else ["Replay saved run"]
    mode = st.sidebar.radio("Mode", modes, key="mode")
    if not live_ok:
        st.sidebar.info(NO_KEYS_MESSAGE)
    picked: SavedRun | None = None
    delay = 0.0
    if mode == "Replay saved run":
        runs = list_runs(cfg.runs_dir, cfg.examples_dir)
        if runs:
            summaries = {r.run_id: cached_summary(str(r.path), trace_mtime(r)) for r in runs}
            hero = hero_run(runs, lambda r: summaries[r.run_id])
            picked = st.sidebar.selectbox(
                "Recorded run",
                runs,
                index=runs.index(hero) if hero else 0,
                format_func=lambda r: picker_label(r, summaries[r.run_id]),
                key="run",
            )
            st.sidebar.caption(picked.caption)
            st.sidebar.button(
                "↻ Replay this run",
                key="replay-again",  # styled as an info chip in theme.css
                help=f"Play run {picked.run_id} again from the start, at the replay speed below.",
                on_click=replay_again,
                args=(picked.run_id,),
            )
        delay = st.sidebar.select_slider(
            "Replay speed (seconds per event)",
            options=REPLAY_SPEEDS,
            value=DEFAULT_REPLAY_SPEED,
            format_func=speed_label,
            key="delay",
        )
    else:
        st.sidebar.markdown("**Example goals**")
        for i, goal in enumerate(HERO_GOALS):
            if st.sidebar.button(goal[:60] + "…", key=f"hero-{i}"):
                st.session_state["goal"] = goal
        st.session_state["max_tool_calls"] = st.sidebar.slider(
            "Max tool calls", 3, 30, 12, key="tools"
        )
        st.session_state["max_steps"] = st.sidebar.slider("Max planned steps", 1, 5, 5, key="steps")
    with st.sidebar.expander("Providers (read-only)"):
        for line in provider_lines(cfg):
            st.markdown(line)
    with st.sidebar.expander("Reset memory"):
        confirm = st.checkbox(
            "I understand this deletes all facts, sources and lessons", key="confirm"
        )
        if st.button("Reset memory", disabled=not confirm, key="reset"):
            removed = reset_memory(cfg.db_path)
            st.toast(f"Memory reset ({len(removed)} files removed)")
    return mode, picked, delay


def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="Scout", page_icon="🔭", layout="wide")
    inject_styles()
    try:
        cfg = settings()
        mode, picked, delay = sidebar(cfg)
        if mode == "Live run":
            cfg = cfg.with_overrides(
                max_tool_calls=st.session_state.get("max_tool_calls", cfg.max_tool_calls),
                max_planned_steps=st.session_state.get("max_steps", cfg.max_planned_steps),
            )
    except Exception as exc:  # noqa: BLE001 - never show a stack trace
        friendly_error("loading settings", exc)
        return
    st.markdown("### 🔭 Scout")
    st.caption("Purpose-aware company research that cites its sources and learns with use.")
    run_t, insights_t, how_t = st.tabs(["Run", "Insights", "How it works"])
    with run_t:
        try:
            run_tab(cfg, mode, picked, delay)
        except Exception as exc:  # noqa: BLE001
            friendly_error("showing this run", exc)
    with insights_t:
        try:
            insights_tab(cfg)
        except Exception as exc:  # noqa: BLE001
            friendly_error("loading insights", exc)
    with how_t:
        how_it_works_tab()


if __name__ == "__main__":
    main()
