"""A small, fully deterministic suite results directory for the scoring tests (no agent runs).

Two tasks, two repeats, configs purpose_aware, warm_purpose_aware and generic. Every committed run
gets a manifest entry and a trace holding only its ``run_finished`` event (fixed timestamps), so
the directory is byte-identical on every build. ``FakeJudge`` answers judge prompts from their
text: verdicts by claim id, pairwise winners by content (or always "A" for a position bias).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scout.config import Settings
from scout.events import Event
from scout.llm import ChatBackend
from scout.memory.store import MemoryStore
from scout.quota import QuotaLedger
from scout.router import RouterBackend
from scout.suite import Manifest, ManifestEntry, SuiteSpec
from tests.fakes import FakeLLM, FakeRequest, ScriptItem

JUDGE = "groq/qwen/qwen3.8-27b"
GENERATION = ["groq/openai/gpt-oss-120b", "gemini/gemini-3.8-flash"]
TS = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
SPEC = SuiteSpec.model_validate(
    {
        "id": "score-suite",
        "repeats": 2,
        "generation_models": GENERATION,
        "tasks": [
            {"id": "sales-zoho", "purpose": "sales_prospect", "goal": "Pitch Zoho our platform."},
            {"id": "competitor-unstop", "purpose": "competitor", "goal": "Analyse Unstop."},
        ],
        "configs": {
            "purpose_aware": {"memory": "fresh"},
            "warm_purpose_aware": {"memory": {"warm_from": "purpose_aware"}},
            "generic": {"memory": "fresh", "ablations": {"playbook": "generic"}},
        },
    }
)
EVIDENCE = [
    {
        "id": "E1",
        "claim": "headcount",
        "source_url": "https://www.zoho.com/about/",
        "snippet": "Zoho has 18,000 employees and is headquartered in Chennai.",
    },
    {
        "id": "E2",
        "claim": "pricing",
        "source_url": "https://unstop.com/pricing",
        "snippet": "Unstop charges employers per hiring challenge.",
    },
]


def run_id(config: str, task: str, rep: int) -> str:
    """A fixed run id per run (the real ones carry a timestamp)."""
    index = list(SPEC.configs).index(config) * 10 + [t.id for t in SPEC.tasks].index(task) * 3
    return f"20261129-12{index + rep:02d}00-{config[:4]}"


def brief_for(config: str, task: str, rep: int) -> dict[str, Any]:
    """A brief whose shape depends on the config (purpose sections vs generic ones)."""
    takeaway = {"text": "Zoho has 18k employees.", "evidence_ids": ["E1"]}
    if config == "generic":
        sections = [
            {"title": "Overview", "claims": [{"text": "HQ in Chennai.", "evidence_ids": ["E1"]}]},
            {"title": "Details", "claims": [{"text": f"Run {rep} notes.", "evidence_ids": []}]},
        ]
    else:
        sections = [
            {"title": "Snapshot", "claims": [{"text": "HQ in Chennai.", "evidence_ids": ["E1"]}]},
            {
                "title": "Pitch angle",
                "claims": [{"text": "Unstop charges per challenge.", "evidence_ids": ["E2"]}],
            },
        ]
    return {
        "title": f"{task} brief",
        "purpose_type": "general" if config == "generic" else "sales_prospect",
        "summary": [takeaway],
        "sections": sections,
        "score": None if config == "generic" else "Fit 70/100",
        "unknowns": ["Not found: hiring volume"],
    }


def write_suite(
    root: Path, skip: Sequence[str] = (), statuses: dict[str, str] | None = None
) -> Path:
    """Write the suite directory under ``root``; ``skip`` lists run keys not run yet."""
    suite_dir = root / "examples" / "evals" / SPEC.id
    manifest = Manifest(
        suite=SPEC.id,
        spec_hash="0" * 16,
        frozen_cache=True,
        spec=SPEC,
        run_settings={"llm_temperature": 0.2},
    )
    for key in SPEC.schedule():
        if key.key in skip:
            continue
        status = (statuses or {}).get(key.key, "ok")
        rid = run_id(key.config, key.task, key.rep)
        manifest.runs[key.key] = ManifestEntry(
            run_id=rid, config=key.config, task=key.task, rep=key.rep, status=status
        )
        if status == "withheld":
            continue
        payload = {
            "status": status,
            "brief": brief_for(key.config, key.task, key.rep) if status == "ok" else None,
            "evidence": EVIDENCE,
            "metrics": {},
        }
        event = Event(run_id=rid, ts=TS, stage="finish", type="run_finished", payload=payload)
        out = suite_dir / key.key
        out.mkdir(parents=True, exist_ok=True)
        (out / "trace.jsonl").write_text(event.model_dump_json() + "\n", encoding="utf-8")
    manifest.save(suite_dir / "manifest.json")
    return suite_dir


# --- fake judge ----------------------------------------------------------------------------------

_CLAIM_LINE = re.compile(r"^(T\d+|S\d+C\d+) \[", re.MULTILINE)


def support_verdict(claim_id: str) -> str:
    """The fake judge's verdict for a claim id."""
    if claim_id.startswith("T"):
        return "supported"
    return "partial" if claim_id.startswith("S1") else "unsupported"


class FakeJudge:
    """Answers judge prompts; ``biased_tasks`` always get "A" (an order-dependent judge)."""

    def __init__(self, biased_goals: Sequence[str] = ()) -> None:
        self.biased_goals = tuple(biased_goals)
        self.fake = FakeLLM(responder=self.reply)

    def reply(self, request: FakeRequest) -> ScriptItem:
        prompt = request.messages[0]["content"]
        ids = _CLAIM_LINE.findall(prompt)
        if ids:
            return {"verdicts": [{"id": i, "verdict": support_verdict(i)} for i in ids]}
        if any(f"Goal: {goal}" in prompt for goal in self.biased_goals):
            return {"winner": "A", "reason": "first"}
        a_part = prompt.split("Brief A:", 1)[1].split("Brief B:", 1)[0]
        return {"winner": "A" if "Pitch angle" in a_part else "B", "reason": "purpose"}

    def prompts(self) -> list[str]:
        return [r.messages[0]["content"] for r in self.fake.requests]


def judge_settings(tmp_path: Path) -> Settings:
    """Settings whose router has a (never used) Groq key; all paths under ``tmp_path``."""
    return Settings(
        groq_api_key="test-groq",
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        examples_dir=tmp_path / "examples",
    )


def ledger(tmp_path: Path, caps: dict[str, tuple[int | None, int | None]] | None = None) -> Any:
    """A quota ledger in a temporary database."""
    return QuotaLedger(MemoryStore(tmp_path / "ledger.db").conn, caps=caps)


class RouterFactory:
    """The real router restricted to the models it is given, each answered by ``fake``."""

    def __init__(self, fake: FakeLLM) -> None:
        self.fake = fake
        self.offered: list[list[str]] = []

    def __call__(
        self, settings: Settings, models: Sequence[str], quota: QuotaLedger | None
    ) -> ChatBackend:
        self.offered.append(list(models))
        router = RouterBackend.from_settings(settings, ledger=quota, models=models)
        router.backends = {label: self.fake for label in router.backends}
        return router
