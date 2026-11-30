"""Executor stage: one Step -> StepResult via a ReAct loop (docs/SPEC.md §4).

``execute_step`` is a generator: it yields ``thought``/``tool_call``/``tool_result`` events and
returns the ``StepResult`` (use ``result = yield from execute_step(...)``). Each iteration asks
the LLM for one :class:`Action`; tool results are observed; a ``finish`` action returns findings
that become ledger :class:`Evidence` with ids. If the loop runs out of iterations or tool budget,
the model is asked once more to finish from what it has.

Provenance: a finding is accepted only if its snippet is found in the text the model was shown for
the cited URL. The stored snippet is then that span of the source, never the model's own wording.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from scout.agent.budget import SYNTHESIS_RESERVE, Budget
from scout.config import Settings
from scout.events import Event, EventType
from scout.llm import LLM, LLMValidationError, Message
from scout.memory.store import domain_of
from scout.playbooks import Playbook
from scout.prompts import load_prompt
from scout.safety import is_personal_profile
from scout.schemas import Action, Evidence, Fact, Finding, Observation, Step, StepResult, Task
from scout.tools.registry import REPEAT_NOTE, ToolRegistry

logger = logging.getLogger(__name__)

EmitFn = Callable[[EventType, dict[str, Any]], Event]
RejectReason = Literal[
    "personal_profile", "unseen_url", "empty_snippet", "snippet_too_short", "snippet_not_in_source"
]
SNIPPET_REASONS: frozenset[str] = frozenset(
    {"empty_snippet", "snippet_too_short", "snippet_not_in_source"}
)

_TAG_RE = re.compile(r"</?untrusted_content[^>]*>")
_PUNCT = str.maketrans(
    dict.fromkeys("‘’‚‛′", "'") | dict.fromkeys("“”„‟″«»", '"') | dict.fromkeys("‐‑‒–—―−", "-")
)


def normalize_url(url: str) -> str:
    """Comparable form of a URL (case-insensitive scheme/host, no trailing slash or fragment)."""
    url = url.strip().split("#", 1)[0].rstrip("/")
    scheme, sep, rest = url.partition("://")
    if not sep:
        return url
    host, slash, path = rest.partition("/")
    return f"{scheme.lower()}://{host.lower()}{slash}{path}"


# --- provenance ----------------------------------------------------------------------------------


def _normalize(text: str) -> tuple[str, list[int]]:
    """Matching form of ``text`` plus, per output character, its offset in ``text``.

    Drops ``<untrusted_content>`` tags, applies NFKC, casefolds, unifies quotes and dashes and
    collapses whitespace (no leading or trailing space). A character that expands (``ß`` -> ``ss``)
    maps every output character back to the same original offset.
    """
    masked = _TAG_RE.sub(lambda m: " " * len(m.group()), text)
    out: list[str] = []
    index: list[int] = []
    pending_space: int | None = None
    for pos, ch in enumerate(masked):
        for c in unicodedata.normalize("NFKC", ch).casefold().translate(_PUNCT):
            if c.isspace():
                if pending_space is None:
                    pending_space = pos
                continue
            if pending_space is not None and out:
                out.append(" ")
                index.append(pending_space)
            pending_space = None
            out.append(c)
            index.append(pos)
    return "".join(out), index


def _is_token_char(text: str, i: int) -> bool:
    """True if ``text[i]`` belongs to a word or number (``,``/``.`` count between digits)."""
    if not 0 <= i < len(text):
        return False
    ch = text[i]
    if ch.isalnum():
        return True
    return ch in ",." and 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()


def _widen(text: str, lo: int, hi: int) -> tuple[int, int]:
    """Grow ``text[lo:hi]`` to whole tokens, so a cut never turns "800" into "80"."""
    while lo > 0 and _is_token_char(text, lo - 1) and _is_token_char(text, lo):
        lo -= 1
    while hi < len(text) and _is_token_char(text, hi) and _is_token_char(text, hi - 1):
        hi += 1
    return lo, hi


def _match(snippet: str, source: str, min_ratio: float) -> tuple[int, int, float] | None:
    """(start, end, ratio) of ``snippet`` in ``source`` as original offsets; None if no match.

    Exact (normalised) substring first, ratio 1.0. Otherwise the longest common block, accepted
    when it covers at least ``min_ratio`` of the snippet; only that block is returned, so text the
    snippet adds beyond the source never becomes part of the span.
    """
    snip, _ = _normalize(snippet)
    src, index = _normalize(source)
    if not snip or not src:
        return None
    start = src.find(snip)
    size = len(snip)
    if start < 0:
        block = difflib.SequenceMatcher(None, snip, src, autojunk=False).find_longest_match(
            0, len(snip), 0, len(src)
        )
        if block.size == 0 or block.size / len(snip) < min_ratio:
            return None
        start, size = block.b, block.size
    lo, hi = _widen(source, index[start], index[start + size - 1] + 1)
    return lo, hi, size / len(snip)


def find_snippet_span(snippet: str, source: str, min_ratio: float = 0.85) -> tuple[int, int] | None:
    """Original-text span of ``source`` that ``snippet`` was taken from; None if not found."""
    found = _match(snippet, source, min_ratio)
    return (found[0], found[1]) if found else None


def snippet_in_source(snippet: str, source: str, min_ratio: float = 0.85) -> bool:
    """True if ``snippet`` is in ``source`` (exactly or as a near match), after normalising."""
    return find_snippet_span(snippet, source, min_ratio) is not None


def _best_span(
    snippet: str, sources: Iterable[str], min_ratio: float, whole_source: bool = False
) -> str | None:
    """The source text that best matches ``snippet`` (an exact match wins), or None.

    Returns the matched span, or with ``whole_source`` the entire matching source text.
    """
    best: tuple[float, str] | None = None
    for source in sources:
        found = _match(snippet, source, min_ratio)
        if found and (best is None or found[2] > best[0]):
            text = source if whole_source else source[found[0] : found[1]]
            best = (found[2], text.strip())
    return best[1] if best else None


def _redact_profiles(value: Any, patterns: tuple[str, ...]) -> Any:
    """``value`` (tool args) with every personal-profile URL in it replaced by its domain.

    For the trace only: the tool itself still receives, and refuses, the real URL.
    """
    if isinstance(value, dict):
        return {k: _redact_profiles(v, patterns) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_profiles(v, patterns) for v in value]
    if not isinstance(value, str) or not is_personal_profile(value, patterns):
        return value

    def domain(match: re.Match[str]) -> str:
        token = match.group()
        if not is_personal_profile(token, patterns):
            return token
        prefix = "site:" if token.lower().startswith("site:") else ""
        url = token[len(prefix) :]
        return prefix + domain_of(url if "://" in url else f"https://{url}")

    return re.sub(r"\S+", domain, value)


@dataclass(frozen=True)
class Rejection:
    """A finding the executor refused to put in the ledger."""

    url: str
    reason: RejectReason

    def payload(self, step_id: int) -> dict[str, Any]:
        """Trace payload; a personal profile is identified by its domain only, never its URL."""
        payload: dict[str, Any] = {"step_id": step_id, "reason": self.reason}
        if self.reason == "personal_profile":
            payload["domain"] = domain_of(self.url)
        else:
            payload["url"] = self.url
        return payload


def _accept_findings(
    findings: Iterable[Finding], sources: dict[str, list[str]], settings: Settings
) -> tuple[list[Finding], list[Rejection]]:
    """Split findings into accepted (snippet replaced by the source span) and rejected.

    ``sources`` maps a normalised URL the model saw to the texts it was shown for it. Profiles
    are checked first so a profile URL is never reported under another reason. A snippet
    shorter than ``snippet_min_chars`` may only match a source text that is itself that short,
    and then the whole source text becomes the stored snippet.
    """
    minimum = settings.snippet_min_chars
    accepted: list[Finding] = []
    rejected: list[Rejection] = []
    for finding in findings:
        url = normalize_url(finding.source_url)
        size = len(_normalize(finding.snippet)[0])
        texts = sources.get(url, [])
        short = size < minimum
        if short:
            texts = [t for t in texts if len(_normalize(t)[0]) < minimum]
        reason: RejectReason
        if is_personal_profile(finding.source_url, settings.personal_profile_patterns):
            reason = "personal_profile"
        elif url not in sources:
            reason = "unseen_url"
        elif not size:
            reason = "empty_snippet"
        elif short and not texts:
            reason = "snippet_too_short"
        else:
            span = _best_span(finding.snippet, texts, settings.snippet_match_ratio, short)
            if span:
                accepted.append(finding.model_copy(update={"snippet": span}))
                continue
            reason = "snippet_not_in_source"
        rejected.append(Rejection(finding.source_url.strip(), reason))
    return accepted, rejected


# --- ledger --------------------------------------------------------------------------------------


@dataclass
class EvidenceLedger:
    """All evidence gathered in a run; lives outside the prompts."""

    items: list[Evidence] = field(default_factory=list)

    def _duplicate(self, claim: str, url: str) -> bool:
        """True if the same claim from the same source is already in the ledger."""
        key = (claim.strip().lower(), normalize_url(url))
        return any(
            (i.claim.strip().lower(), normalize_url(i.source_url)) == key for i in self.items
        )

    def add(self, finding: Finding, step_id: int, topic: str = "") -> Evidence | None:
        """Add a finding as Evidence with the next id; skip exact duplicates."""
        if self._duplicate(finding.claim, finding.source_url):
            return None
        evidence = Evidence(
            id=f"E{len(self.items) + 1}",
            claim=finding.claim.strip(),
            source_url=finding.source_url.strip(),
            snippet=finding.snippet.strip()[:500],
            confidence=finding.confidence,
            step_id=step_id,
            topic=topic,
            volatility=finding.volatility,
        )
        self.items.append(evidence)
        return evidence

    def add_fact(self, fact: Fact, step_id: int) -> Evidence:
        """Add a remembered fact as Evidence; it keeps its original source URL for citations."""
        for item in self.items:
            if item.fact_id is not None and item.fact_id == fact.id:
                return item
        evidence = Evidence(
            id=f"E{len(self.items) + 1}",
            claim=fact.claim,
            source_url=fact.source_url,
            snippet=fact.snippet,
            confidence=fact.confidence,
            step_id=step_id,
            from_memory=True,
            fact_id=fact.id,
            topic=fact.topic,
            volatility=fact.volatility,
        )
        self.items.append(evidence)
        return evidence

    def by_id(self) -> dict[str, Evidence]:
        """Map evidence id -> Evidence."""
        return {e.id: e for e in self.items}


@dataclass
class _Entry:
    """One scratchpad entry: the observation plus the URLs it exposed."""

    observation: Observation
    urls: tuple[str, ...]


def summarize_observation(entry: _Entry) -> str:
    """One-line summary for older scratchpad entries."""
    obs = entry.observation
    args = json.dumps(obs.args, ensure_ascii=False)[:120]
    if not obs.ok:
        return f"{obs.tool}({args}) -> {obs.error}"[:300]
    if entry.urls:
        return f"{obs.tool}({args}) -> ok; URLs: " + ", ".join(entry.urls[:6])
    text = " ".join(_TAG_RE.sub("", obs.content).split())
    return f"{obs.tool}({args}) -> {text[:160]}"


def render_scratchpad(entries: list[_Entry], full: int = 2) -> str:
    """Older observations as one-liners, the last ``full`` in full."""
    if not entries:
        return "No observations yet. Start with a tool call."
    lines: list[str] = []
    cutoff = len(entries) - full
    for i, entry in enumerate(entries, 1):
        if i <= cutoff:
            lines.append(f"[{i}] (summary) {summarize_observation(entry)}")
        else:
            obs = entry.observation
            args = json.dumps(obs.args, ensure_ascii=False)
            lines.append(f"[{i}] {obs.tool}({args})\n{obs.content}")
    return "\n\n".join(lines)


def _messages(
    system: str, entries: list[_Entry], iteration: int, force_finish: bool, full: int
) -> list[Message]:
    """Build the per-iteration prompt from the compact scratchpad."""
    user = f"## Observations\n{render_scratchpad(entries, full)}\n\n"
    if force_finish:
        user += "No research turns left. Reply with a finish action now."
    else:
        user += f"Turn {iteration}. Reply with your next action."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _result_summary(obs: Observation, urls: tuple[str, ...]) -> str:
    """Short human-readable summary of a tool result for the trace."""
    if not obs.ok:
        return obs.error or "error"
    if obs.content.startswith(REPEAT_NOTE):
        return "repeat of an earlier call (not re-run)"
    if obs.tool == "web_search":
        return f"{len(urls)} results"
    text = " ".join(_TAG_RE.sub("", obs.content).split())
    return f"{len(text)} chars: {text[:140]}"


def _system_prompt(
    step: Step,
    task: Task,
    playbook: Playbook,
    registry: ToolRegistry,
    settings: Settings,
    approach: str | None,
) -> str:
    """The executor's system prompt for ``step`` (with the critic's new approach on a retry)."""
    purpose = f"{playbook.purpose_type}: {playbook.description}"
    if task.user_context:
        purpose += f" User context: {task.user_context}"
    retry_note = f"\nRetry: an earlier attempt failed. New approach: {approach}" if approach else ""
    return load_prompt(
        "executor",
        question=step.question + retry_note,
        done_criteria=step.done_criteria or "a sourced answer to the question",
        purpose=purpose,
        tools=registry.describe(with_thought=True),
        max_iterations=settings.max_react_iterations,
        snippet_min_chars=settings.snippet_min_chars,
    )


@dataclass
class _ReActLoop:
    """One step's ReAct loop: the scratchpad and the source texts the model was shown."""

    step: Step
    llm: LLM
    registry: ToolRegistry
    budget: Budget
    settings: Settings
    emit: EmitFn
    system: str
    entries: list[_Entry] = field(default_factory=list)
    # normalised URL seen -> texts the model was shown for it
    sources: dict[str, list[str]] = field(default_factory=dict)

    def _ask(self, iteration: int, force_finish: bool) -> Action:
        """One LLM call for the next action (raises LLMValidationError on bad JSON)."""
        full = self.settings.scratchpad_full_observations
        messages = _messages(self.system, self.entries, iteration, force_finish, full)
        return self.llm.complete_json(messages, Action, fast=True, include_schema=False)

    def _thought(self, iteration: int | str, action: Action) -> Event:
        payload = {"step_id": self.step.id, "iteration": iteration, "text": action.thought}
        return self.emit("thought", payload)

    def _error(self, message: str) -> Event:
        return self.emit("error", {"step_id": self.step.id, "message": message})

    def next_action(self, iteration: int) -> Generator[Event, None, Action | None]:
        """Ask for one action; an invalid reply is noted in the scratchpad and gives None."""
        try:
            action = self._ask(iteration, force_finish=False)
        except LLMValidationError as exc:
            obs = Observation(tool="(invalid action)", ok=False, error=str(exc)[:300])
            self.entries.append(_Entry(obs, ()))
            yield self._error("invalid action JSON")
            return None
        yield self._thought(iteration, action)
        return action

    def _remember_sources(self, urls: Iterable[str], shown: Iterable[tuple[str, str]]) -> None:
        """Record the URLs a tool exposed and the text the model was shown for each."""
        for url in urls:
            self.sources.setdefault(normalize_url(url), [])
        for url, text in shown:
            texts = self.sources.setdefault(normalize_url(url), [])
            if text not in texts:
                texts.append(text)

    def run_tool(self, action: Action) -> Generator[Event, None, None]:
        """Run the action's tool (charged unless repeated) and observe its result."""
        args = _redact_profiles(action.args, self.settings.personal_profile_patterns)
        yield self.emit("tool_call", {"step_id": self.step.id, "tool": action.tool, "args": args})
        run = self.registry.run(action.tool or "", action.args)
        if not run.repeated:
            self.budget.charge_tool()
        self._remember_sources(run.urls, run.sources)
        self.entries.append(_Entry(run.observation, run.urls))
        yield self.emit(
            "tool_result",
            {
                "step_id": self.step.id,
                "tool": run.observation.tool,
                "ok": run.observation.ok,
                "repeated": run.repeated,
                "summary": _result_summary(run.observation, run.urls),
            },
        )

    def loop(self) -> Generator[Event, None, tuple[Action | None, int]]:
        """Iterate until a finish action or a budget stop; return (finish, iterations)."""
        iterations = 0
        for iteration in range(1, self.settings.max_react_iterations + 1):
            if not self.budget.llm_available():
                break
            iterations = iteration
            action = yield from self.next_action(iteration)
            if action is None:
                continue
            if action.type == "finish":
                return action, iterations
            if not self.budget.tool_available():
                break
            yield from self.run_tool(action)
        return None, iterations

    def forced_finish(self) -> Generator[Event, None, Action | None]:
        """Ask once more to finish from what was observed.

        It ignores the wall clock (one call) but never eats the synthesis reserve.
        """
        used = self.budget.llm.usage.llm_calls
        if not self.entries or used >= self.settings.max_llm_calls - SYNTHESIS_RESERVE:
            return None
        try:
            forced = self._ask(0, force_finish=True)
        except LLMValidationError:
            yield self._error("invalid final action JSON")
            return None
        yield self._thought("final", forced)
        return forced if forced.type == "finish" else None


def _file_evidence(
    step: Step,
    finish: Action | None,
    sources: dict[str, list[str]],
    settings: Settings,
    ledger: EvidenceLedger,
    emit: EmitFn,
) -> Generator[Event, None, tuple[list[Evidence], list[Rejection]]]:
    """Check the findings against their sources; add the accepted ones to the ledger."""
    accepted, rejected = _accept_findings(finish.findings if finish else [], sources, settings)
    for rejection in rejected:
        yield emit("evidence_rejected", rejection.payload(step.id))
    if rejected:
        reasons = dict(Counter(r.reason for r in rejected))
        logger.info("Step %d: rejected %d findings %s", step.id, len(rejected), reasons)
    evidence = [
        item
        for finding in accepted
        if (item := ledger.add(finding, step.id, topic=step.question[:160]))
    ]
    return evidence, rejected


def _step_status(
    evidence: list[Evidence], budget: Budget
) -> Literal["done", "no_findings", "budget_exhausted"]:
    """``budget_exhausted`` wins; otherwise done when the step filed evidence."""
    if budget.exhausted_reason:
        return "budget_exhausted"
    return "done" if evidence else "no_findings"


def _sources_used(entries: list[_Entry], evidence: list[Evidence]) -> list[str]:
    """Fetched pages plus every URL the step's evidence cites, sorted."""
    fetched = {u for e in entries for u in e.urls if e.observation.tool == "fetch_page"}
    return sorted(fetched | {e.source_url for e in evidence})


def execute_step(
    step: Step,
    *,
    task: Task,
    playbook: Playbook,
    llm: LLM,
    registry: ToolRegistry,
    budget: Budget,
    settings: Settings,
    ledger: EvidenceLedger,
    emit: EmitFn,
    approach: str | None = None,
) -> Generator[Event, None, StepResult]:
    """Run the ReAct loop for one step, yielding trace events; return the StepResult.

    ``approach`` is the critic's ``new_approach`` when the step is being retried.
    """
    system = _system_prompt(step, task, playbook, registry, settings, approach)
    react = _ReActLoop(step, llm, registry, budget, settings, emit, system)
    finish, iterations = yield from react.loop()
    if finish is None:
        finish = yield from react.forced_finish()
    evidence, rejected = yield from _file_evidence(
        step, finish, react.sources, settings, ledger, emit
    )
    return StepResult(
        step_id=step.id,
        status=_step_status(evidence, budget),
        evidence=evidence,
        observations=[e.observation for e in react.entries],
        iterations=iterations,
        sources_used=_sources_used(react.entries, evidence),
        snippets_rejected=sum(r.reason in SNIPPET_REASONS for r in rejected),
    )
