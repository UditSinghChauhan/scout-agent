"""LLM judge for a suite's saved briefs (``scout eval judge``): claim support and pairwise purpose.

- Claim support: one call per brief. The judge gets every claim with the snippets it cites and
  returns ``supported`` | ``partial`` | ``unsupported`` per claim id.
- Pairwise purpose: for each task x repeat, the ``purpose_aware`` brief against the ``generic``
  one, judged twice with the positions swapped. A win counts only when both orders agree
  (:func:`combine`); anything else is a tie.

The judge is blind: prompts hold the goal, claims, snippets and source domains, never a config
name, an ablation switch or a run id. Calls go through the router restricted to the suite's
judge model (which must not be a generation model), count against the quota ledger, and are
recorded to a local cassette under ``runs/evals/<suite-id>/judge/``. Results are appended to
``<suite-dir>/scores/{judgements,pairwise}.jsonl``, one line per finished call, so a re-run skips
what is done and works on a partial suite. Before each call a pre-flight check makes sure the
judge model has the quota left for it; otherwise the run pauses and says when the quota resets.
A per-minute rate-limit cooldown of up to ``JUDGE_MAX_COOLDOWN_WAIT_S`` is waited out instead;
a longer one pauses with its own reset time, and only a daily quota pauses until the next day.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from pydantic import BaseModel, model_validator

from scout.cassette import Cassette, CassetteBackend, canonical_json
from scout.config import (
    JUDGE_MAX_COOLDOWN_WAIT_S,
    JUDGE_MAX_COOLDOWN_WAITS,
    JUDGE_MAX_PROMPT_TOKENS,
    JUDGE_OUTPUT_TOKENS,
    JUDGE_SNIPPET_CHARS,
    JUDGE_TEMPERATURE,
    PAIRWISE_CONFIGS,
    QUOTA_SKIP_RATIO,
    Settings,
    git_commit,
    route_labels,
)
from scout.llm import (
    LLM,
    CooldownError,
    DailyCapReachedError,
    LLMError,
    LLMValidationError,
    estimate_tokens,
)
from scout.memory.store import now_utc
from scout.prompts import load_prompt, prompt_source
from scout.quota import QuotaLedger
from scout.router import DAILY_COOLDOWN_S
from scout.schemas import Brief
from scout.suite import BackendFactory, Manifest, router_backend, suite_lock
from scout.suite_briefs import SavedBrief, domain, open_suite, saved_briefs, text_sha

logger = logging.getLogger(__name__)

SCORES_DIR = "scores"
JUDGEMENTS_FILE = "judgements.jsonl"
PAIRWISE_FILE = "pairwise.jsonl"
SUPPORT_PROMPT = "judge_support"
PAIRWISE_PROMPT = "judge_pairwise"
VERDICTS = ("supported", "partial", "unsupported")
Verdict = Literal["supported", "partial", "unsupported"]
Outcome = Literal["win", "tie", "loss"]
_MARKER_RE = re.compile(r"\s*\[(?:E?\d+)\]")
_URL_RE = re.compile(r"https?://\S+")


class JudgeError(Exception):
    """The judge cannot run (bad judge model, suite mismatch)."""


# --- reply schemas -------------------------------------------------------------------------------


class ClaimVerdict(BaseModel):
    """The judge's verdict on one claim."""

    id: str
    verdict: Verdict
    reason: str = ""


class SupportVerdicts(BaseModel):
    """One verdict per claim id that was sent, no more and no fewer."""

    verdicts: list[ClaimVerdict]
    expected_ids: ClassVar[frozenset[str]] = frozenset()

    @model_validator(mode="after")
    def _exact_ids(self) -> SupportVerdicts:
        got = [v.id for v in self.verdicts]
        missing = sorted(self.expected_ids - set(got))
        unexpected = sorted(set(got) - self.expected_ids)
        repeated = sorted({i for i in got if got.count(i) > 1})
        if missing or unexpected or repeated:
            raise ValueError(
                f"verdict ids must be exactly the claim ids sent: missing {missing}, "
                f"unexpected {unexpected}, repeated {repeated}"
            )
        return self


def support_schema(claim_ids: Sequence[str]) -> type[SupportVerdicts]:
    """A SupportVerdicts schema that accepts exactly these claim ids (a mismatch is repaired)."""
    namespace = {
        "__annotations__": {"expected_ids": ClassVar[frozenset[str]]},
        "expected_ids": frozenset(claim_ids),
        "__module__": __name__,
    }
    return cast(type[SupportVerdicts], type("SupportVerdicts", (SupportVerdicts,), namespace))


class PairVerdict(BaseModel):
    """Which brief serves the goal better."""

    winner: Literal["A", "B", "tie"]
    reason: str = ""


# --- prompts -------------------------------------------------------------------------------------


def prompt_sha(name: str) -> str:
    """Fingerprint of a judge prompt template: a changed prompt is judged again."""
    return text_sha(prompt_source(name))


def clip(text: str, limit: int = JUDGE_SNIPPET_CHARS) -> str:
    """Whitespace collapsed and cut to ``limit`` characters (with an ellipsis)."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def support_prompt(saved: SavedBrief) -> str:
    """The claim-support prompt: cited snippets once each, then every claim with its citations."""
    claims = saved.claims()
    cited = dict.fromkeys(e.id for c in claims for e in saved.cited(c))
    evidence = "\n".join(
        f"{eid} ({domain(saved.evidence[eid].source_url)}): {clip(saved.evidence[eid].snippet)}"
        for eid in cited
    )
    lines = []
    for claim in claims:
        ids = [e.id for e in saved.cited(claim)]
        text = " ".join(claim.text.split())
        lines.append(f"{claim.id} [{', '.join(ids) or 'no evidence'}]: {text}")
    return load_prompt(SUPPORT_PROMPT, evidence=evidence or "(none)", claims="\n".join(lines))


def _clean(text: str) -> str:
    """A brief line without citation markers or URLs."""
    return " ".join(_URL_RE.sub("[link]", _MARKER_RE.sub("", text)).split())


def blind_render(brief: Brief) -> str:
    """The brief as plain text for the pairwise judge: no run id, purpose label or sources."""
    lines = [f"Title: {_clean(brief.title)}"]
    if brief.score:
        lines.append(f"Score: {_clean(brief.score)}")
        lines += [f"- {_clean(r)}" for r in brief.score_reasons]
    if brief.summary:
        lines.append("Key takeaways:")
        lines += [f"- {_clean(c.text)}" for c in brief.summary]
    for section in brief.sections:
        lines.append(f"## {_clean(section.title)}")
        lines += [f"- {_clean(c.text)}" for c in section.claims] or ["(nothing verified)"]
    if brief.unknowns:
        lines.append("Unknowns:")
        lines += [f"- {_clean(u)}" for u in brief.unknowns]
    return "\n".join(lines)


def pairwise_prompt(goal: str, brief_a: Brief, brief_b: Brief) -> str:
    """The pairwise prompt for one order (A, B)."""
    return load_prompt(
        PAIRWISE_PROMPT, goal=goal, brief_a=blind_render(brief_a), brief_b=blind_render(brief_b)
    )


def combine(purpose_first: str, purpose_second: str) -> Outcome:
    """Purpose-aware result of a swapped pair.

    ``purpose_first`` is the winner when the purpose-aware brief was A, ``purpose_second`` when
    it was B. Only two agreeing orders make a win or a loss; everything else is a tie.
    """
    if purpose_first == "A" and purpose_second == "B":
        return "win"
    if purpose_first == "B" and purpose_second == "A":
        return "loss"
    return "tie"


# --- score files ---------------------------------------------------------------------------------


def scores_dir(suite_dir: Path) -> Path:
    """Where judge results of a suite are saved."""
    return suite_dir / SCORES_DIR


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Records of a JSONL file (none if missing); an unreadable line is logged and skipped."""
    if not path.is_file():
        return []
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            logger.warning("%s:%d is not valid JSON; skipped", path.name, number)
    return out


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one record as a line, starting on a fresh line if a crash left a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if path.is_file() and path.stat().st_size:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            prefix = "" if fh.read(1) == b"\n" else "\n"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(prefix + canonical_json(record) + "\n")
        fh.flush()


def support_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """What makes a claim-support judgement done: the run, the judge and its prompt."""
    return (record["run_id"], record["judge_model"], record["prompt_sha"])


def pair_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """What makes one order of a pairwise comparison done."""
    return (
        record["task"],
        record["rep"],
        record["order"],
        record["purpose_aware_run_id"],
        record["generic_run_id"],
        record["judge_model"],
        record["prompt_sha"],
    )


# --- jobs ----------------------------------------------------------------------------------------


@dataclass
class Job:
    """One judge call: its prompt, reply schema and how to turn the reply into a record."""

    label: str
    file: str
    done_key: tuple[Any, ...]
    prompt: str
    schema: type[BaseModel]
    to_record: Callable[[BaseModel], dict[str, Any]]


def pairs(manifest: Manifest) -> list[tuple[str, int]]:
    """Scheduled (task, repeat) pairs of purpose_aware vs generic (none if a config is absent)."""
    spec = manifest.spec
    if not all(name in spec.configs for name in PAIRWISE_CONFIGS):
        return []
    repeats = min(spec.repeats_of(name) for name in PAIRWISE_CONFIGS)
    return [(t.id, rep) for t in spec.tasks for rep in range(1, repeats + 1)]


PauseKind = Literal["daily", "rate_limit", "error"]


@dataclass(frozen=True)
class Pause:
    """Why a judge run stops early, and when the judge model can be used again (if known)."""

    reason: str
    kind: PauseKind
    resets_at: datetime | None


@dataclass
class JudgeOutcome:
    """What one ``eval judge`` invocation did."""

    judged: list[str] = field(default_factory=list)
    already: int = 0
    skipped: list[str] = field(default_factory=list)  # "<item>: <why>", not saved
    paused: str | None = None
    pause_kind: PauseKind | None = None
    resets: dict[str, datetime] = field(default_factory=dict)


class JudgeRunner:
    """Judges every saved brief and pair a suite has not had judged yet."""

    def __init__(
        self,
        suite_dir: Path,
        judge_model: str,
        settings: Settings,
        *,
        ledger: QuotaLedger | None = None,
        backend_factory: BackendFactory | None = None,
        notify: Callable[[str], None] = logger.info,
        now: Callable[[], datetime] = now_utc,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.suite_dir = suite_dir
        self.manifest = open_suite(suite_dir)
        if judge_model not in route_labels():
            raise JudgeError(f"unknown judge model {judge_model!r}")
        if judge_model in self.manifest.spec.generation_models:
            raise JudgeError(
                f"judge model {judge_model!r} generated briefs in suite {self.manifest.suite!r}; "
                "a judge must not score its own output"
            )
        self.judge_model = judge_model
        self.settings = settings.with_overrides(llm_temperature=JUDGE_TEMPERATURE)
        self.ledger = ledger if ledger is not None else QuotaLedger.open(settings.db_path)
        self.backend_factory = backend_factory or router_backend
        self.notify = notify
        self.now = now
        self.sleep = sleep
        self.provider = judge_model.partition("/")[0]
        self.work = settings.runs_dir / "evals" / self.manifest.suite
        self.scores = scores_dir(suite_dir)
        self._llm: LLM | None = None
        self._cassette: Cassette | None = None

    # --- jobs ------------------------------------------------------------------------------

    def jobs(self) -> Iterator[Job]:
        """Claim-support jobs in schedule order, then both orders of every available pair."""
        briefs = saved_briefs(self.suite_dir, self.manifest)
        support_sha, pair_sha = prompt_sha(SUPPORT_PROMPT), prompt_sha(PAIRWISE_PROMPT)
        for saved in briefs.values():
            yield self._support_job(saved, support_sha)
        pa, gen = PAIRWISE_CONFIGS
        for task, rep in pairs(self.manifest):
            first, second = briefs.get(f"{pa}/{task}/{rep}"), briefs.get(f"{gen}/{task}/{rep}")
            if first is None or second is None:
                continue
            for order in (1, 2):
                yield self._pair_job(first, second, order, pair_sha)

    def _support_job(self, saved: SavedBrief, sha: str) -> Job:
        claims = saved.claims()
        base = {
            "kind": "support",
            "key": saved.key.key,
            "run_id": saved.run_id,
            "judge_model": self.judge_model,
            "prompt_sha": sha,
        }

        def to_record(reply: BaseModel) -> dict[str, Any]:
            by_id = {v.id: v for v in cast(SupportVerdicts, reply).verdicts}
            verdicts = [
                {
                    "id": c.id,
                    "claim_sha": c.sha,
                    "verdict": by_id[c.id].verdict,
                    "reason": by_id[c.id].reason,
                }
                for c in claims
            ]
            return {**base, "verdicts": verdicts}

        return Job(
            f"support {saved.key.key}",
            JUDGEMENTS_FILE,
            support_key(base),
            support_prompt(saved) if claims else "",
            support_schema([c.id for c in claims]),
            to_record,
        )

    def _pair_job(self, pa: SavedBrief, gen: SavedBrief, order: int, sha: str) -> Job:
        a, b = (pa, gen) if order == 1 else (gen, pa)
        base = {
            "kind": "pairwise",
            "task": pa.key.task,
            "rep": pa.key.rep,
            "order": order,
            "purpose_aware_run_id": pa.run_id,
            "generic_run_id": gen.run_id,
            "purpose_aware_position": "A" if order == 1 else "B",
            "judge_model": self.judge_model,
            "prompt_sha": sha,
        }

        def to_record(reply: BaseModel) -> dict[str, Any]:
            verdict = cast(PairVerdict, reply)
            return {**base, "winner": verdict.winner, "reason": verdict.reason}

        return Job(
            f"pairwise {pa.key.task}/{pa.key.rep} order {order}",
            PAIRWISE_FILE,
            pair_key(base),
            pairwise_prompt(pa.goal, a.brief, b.brief),
            PairVerdict,
            to_record,
        )

    # --- running ---------------------------------------------------------------------------

    def run(self) -> JudgeOutcome:
        """Judge everything not judged yet, until done or out of quota (holds a lock)."""
        with suite_lock(self.work / ".judge-lock", self.manifest.suite):
            try:
                return self._run()
            finally:
                if self._cassette is not None:
                    self._cassette.close()

    def _done(self) -> set[tuple[Any, ...]]:
        done = {support_key(r) for r in read_jsonl(self.scores / JUDGEMENTS_FILE)}
        return done | {pair_key(r) for r in read_jsonl(self.scores / PAIRWISE_FILE)}

    def _run(self) -> JudgeOutcome:
        outcome = JudgeOutcome()
        done = self._done()
        for job in self.jobs():
            if job.done_key in done:
                outcome.already += 1
                continue
            if not job.prompt:  # a brief without claims: nothing to ask
                append_jsonl(self.scores / job.file, job.to_record(job.schema(verdicts=[])))
                outcome.judged.append(job.label)
                continue
            if estimate_tokens(job.prompt) > JUDGE_MAX_PROMPT_TOKENS:
                outcome.skipped.append(
                    f"{job.label}: prompt of ~{estimate_tokens(job.prompt)} tokens is over "
                    f"JUDGE_MAX_PROMPT_TOKENS ({JUDGE_MAX_PROMPT_TOKENS})"
                )
                continue
            pause = self._preflight(job) or self._call(job, outcome)
            if pause is not None:
                outcome.paused, outcome.pause_kind = pause.reason, pause.kind
                if pause.resets_at is not None:
                    outcome.resets = {self.provider: pause.resets_at}
                break
        return outcome

    def _preflight(self, job: Job) -> Pause | None:
        """None if the judge model has quota left today for this call, else a daily pause."""
        need = estimate_tokens(job.prompt) + JUDGE_OUTPUT_TOKENS
        requests, tokens = self.ledger.headroom([self.judge_model], QUOTA_SKIP_RATIO)
        if requests >= 1 and tokens >= need:
            return None
        return self._daily_pause(
            f"pre-flight: {job.label} needs 1 request and ~{need} tokens; {self.judge_model} has "
            f"{requests} requests and {tokens} tokens left today below {QUOTA_SKIP_RATIO:.0%} "
            "of its daily caps"
        )

    def _call(self, job: Job, outcome: JudgeOutcome) -> Pause | None:
        """Make one judge call and save it; returns why the run must pause, if it must.

        A per-minute cooldown of up to ``JUDGE_MAX_COOLDOWN_WAIT_S`` is waited out and the call
        retried (at most ``JUDGE_MAX_COOLDOWN_WAITS`` times); a daily quota pauses at once.
        """
        messages = [
            {"role": "system", "content": job.prompt},
            {"role": "user", "content": "Judge now. JSON only."},
        ]
        for waits in range(JUDGE_MAX_COOLDOWN_WAITS + 1):
            try:
                reply = self.llm().complete_json(messages, job.schema, include_schema=False)
            except DailyCapReachedError as exc:
                return self._daily_pause(
                    f"{job.label}: the judge model reached its daily cap ({exc})"
                )
            except CooldownError as exc:
                wait = self._cooldown_wait(exc, waits)
                if wait is None:
                    return self._cooldown_pause(job, exc, waits)
                self.notify(
                    f"{self.judge_model} is rate limited (per-minute cooldown of "
                    f"{exc.retry_after:.0f} s): waiting {wait:.0f} s"
                )
                self.sleep(wait)
                continue
            except LLMValidationError as exc:
                outcome.skipped.append(f"{job.label}: invalid reply after one repair ({exc})")
                self.notify(f"skipped {job.label}: invalid reply after one repair")
                return None
            except LLMError as exc:
                return Pause(f"{job.label}: {exc}", "error", None)
            append_jsonl(self.scores / job.file, job.to_record(reply))
            outcome.judged.append(job.label)
            self.notify(f"judged {job.label}")
            return None
        raise AssertionError("unreachable")  # pragma: no cover - the last wait always pauses

    @staticmethod
    def _cooldown_wait(exc: CooldownError, waits: int) -> float | None:
        """Seconds to wait out a cooldown before retrying, or None if the run must pause."""
        if exc.daily or exc.retry_after > JUDGE_MAX_COOLDOWN_WAIT_S:
            return None
        if waits >= JUDGE_MAX_COOLDOWN_WAITS:
            return None
        return math.ceil(exc.retry_after) + 1.0  # a second of margin past the cooldown's end

    def _cooldown_pause(self, job: Job, exc: CooldownError, waits: int) -> Pause:
        """The pause for a cooldown the judge does not wait out, with its real reset time."""
        if exc.daily:
            reported = exc.retry_after < DAILY_COOLDOWN_S  # else the provider gave no reset time
            return Pause(
                f"{job.label}: {self.judge_model} used up its daily quota ({exc})",
                "daily",
                self.now() + timedelta(seconds=exc.retry_after)
                if reported
                else self.ledger.next_reset(self.provider),
            )
        reason = (
            f"{job.label}: {self.judge_model} is rate limited "
            f"(per-minute cooldown of {exc.retry_after:.0f} s)"
        )
        if waits:
            reason += f", still after waiting {waits} times"
        return Pause(reason, "rate_limit", self.now() + timedelta(seconds=exc.retry_after))

    def _daily_pause(self, reason: str) -> Pause:
        """A pause until the judge provider's next quota day (from the quota ledger)."""
        return Pause(reason, "daily", self.ledger.next_reset(self.provider))

    def llm(self) -> LLM:
        """The judge's LLM client, created (with its cassette) on the first call."""
        if self._llm is None:
            started = self.now()
            stem = f"{started:%Y%m%d-%H%M%S}-{os.getpid()}"
            path = self.work / "judge" / f"{stem}.jsonl"
            for n in range(2, 1000):  # two invocations in the same second: never overwrite
                if not path.exists():
                    break
                path = path.with_name(f"{stem}-{n}.jsonl")
            header = {
                "suite": self.manifest.suite,
                "judge_model": self.judge_model,
                "started_at": started.isoformat(),
                "git_commit": git_commit(),
            }
            self._cassette = Cassette.record(path, header)
            inner = self.backend_factory(self.settings, [self.judge_model], self.ledger)
            backend = CassetteBackend(self._cassette, inner)
            self._llm = LLM(settings=self.settings, backend=backend)
        return self._llm
