"""Eval suite runner: schedule, resume, pre-flight, ablations, warm pairs, frozen cache, gate.

Fakes only: a stage-aware FakeLLM behind the real router (restricted to the generation models),
FakeSearch, a fake fetcher and a quota ledger in a temporary database. No network, no quota.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from scout.config import REPO_ROOT, Settings
from scout.events import Event, load_trace
from scout.llm import ChatBackend, DailyCapReachedError
from scout.memory.store import MemoryStore
from scout.quota import QuotaLedger
from scout.router import RouterBackend
from scout.suite import (
    RESULT_FILES,
    Manifest,
    SuiteError,
    SuiteOutcome,
    SuiteRunner,
    SuiteSpec,
    load_manifest,
    load_suite,
    privacy_findings,
    spec_hash,
)
from tests.fakes import FakeLLM, FakeRequest, FakeSearch, ScriptItem
from tests.test_agent_core import (
    COMPLETE,
    PAGE_URL,
    fake_fetch,
    fetch_action,
    finish_action,
    intake_reply,
    plan_reply,
)

QWEN = "groq/qwen/qwen3.8-27b"
MODELS = ["groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b", "gemini/gemini-3.8-flash"]
OPENINGS = {
    "You are the intake": "intake",
    "You are the planner": "planner",
    "You are Scout's executor": "executor",
    "You are Scout's critic": "critic",
    "You are Scout's synthesizer": "synthesizer",
    "You are Scout's verifier": "verifier",
    "You are Scout's reflector": "reflector",
}
LESSON = "Read the careers page before searching the news."
BRIEF = {
    "title": "Zoho",
    "sections": [
        {
            "title": "Summary",
            "claims": [{"text": "Zoho hires 800 freshers a year.", "evidence_ids": ["E1"]}],
        }
    ],
    "unknowns": [],
}


def stage_of(request: FakeRequest) -> str:
    content = request.messages[0]["content"]
    return next(stage for opening, stage in OPENINGS.items() if content.startswith(opening))


class Agent:
    """A stage-aware fake model: every run fetches PAGE_URL, cites it and learns one lesson."""

    def __init__(self, **overrides: Callable[[FakeRequest], ScriptItem]) -> None:
        self.overrides = overrides
        self.fake = FakeLLM(responder=self.reply)

    def reply(self, request: FakeRequest) -> ScriptItem:
        stage = stage_of(request)
        if stage in self.overrides:
            return self.overrides[stage](request)
        if stage == "executor":
            turn_one = "Turn 1." in request.messages[-1]["content"]
            return fetch_action() if turn_one else finish_action(PAGE_URL)
        return {
            "intake": intake_reply,
            "planner": lambda: plan_reply(1),
            "critic": lambda: COMPLETE,
            "synthesizer": lambda: BRIEF,
            "verifier": lambda: {"revisions": []},
            "reflector": lambda: {"lessons": [LESSON]},
        }[stage]()

    def stages(self) -> list[str]:
        return [stage_of(r) for r in self.fake.requests]


class Fetcher:
    """Counts fetches (the network) so cache sharing is visible."""

    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(self, url: str) -> str:
        self.urls.append(url)
        return fake_fetch(url)


def spec(configs: dict[str, Any], **extra: Any) -> SuiteSpec:
    data = {
        "id": "test-suite",
        "repeats": 1,
        "generation_models": MODELS,
        "tasks": [{"id": "sales-zoho", "purpose": "sales_prospect", "goal": "Research Zoho"}],
        "configs": configs,
        **extra,
    }
    return SuiteSpec.model_validate(data)


PAIRED = {
    "purpose_aware": {"memory": "fresh"},
    "warm_purpose_aware": {"memory": {"warm_from": "purpose_aware"}},
    "warm_no_lessons": {"memory": {"warm_from": "purpose_aware"}, "ablations": {"lessons": "off"}},
}


def base_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        groq_api_key="test-groq",  # never sent anywhere: the router's backends are fakes
        gemini_api_key="test-gemini",
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        examples_dir=tmp_path / "examples",
        cache_enabled=False,
        max_wall_clock_s=10_000,
    ).with_overrides(**overrides)


def make_ledger(
    tmp_path: Path, caps: dict[str, tuple[int | None, int | None]] | None = None
) -> Any:
    return QuotaLedger(MemoryStore(tmp_path / "ledger.db").conn, caps=caps)


class Harness:
    """A SuiteRunner wired to fakes, remembering which models each run was offered."""

    def __init__(self, tmp_path: Path, agent: Agent | None = None, **settings: Any) -> None:
        self.tmp_path = tmp_path
        self.agent = agent or Agent()
        self.settings = base_settings(tmp_path, **settings)
        self.ledger = make_ledger(tmp_path)
        self.search = FakeSearch()
        self.fetcher = Fetcher()
        self.offered: list[list[str]] = []
        self.notes: list[str] = []

    def backend(
        self, settings: Settings, models: Sequence[str], ledger: QuotaLedger | None
    ) -> ChatBackend:
        """The real router, restricted to ``models``, with each candidate answered by the fake."""
        self.offered.append(list(models))
        router = RouterBackend.from_settings(settings, ledger=ledger, models=models)
        router.backends = {label: self.agent.fake for label in router.backends}
        return router

    def runner(self, suite: SuiteSpec, **kwargs: Any) -> SuiteRunner:
        kwargs.setdefault("ledger", self.ledger)
        return SuiteRunner(
            suite,
            self.settings,
            backend_factory=self.backend,
            search_providers=[self.search.provider()],
            fetcher=self.fetcher,
            notify=self.notes.append,
            **kwargs,
        )

    def run(self, suite: SuiteSpec, **kwargs: Any) -> SuiteOutcome:
        return self.runner(suite, **kwargs).run()

    def results(self, suite: SuiteSpec) -> Path:
        return self.settings.examples_dir / "evals" / suite.id

    def work(self, suite: SuiteSpec) -> Path:
        return self.settings.runs_dir / "evals" / suite.id

    def manifest(self, suite: SuiteSpec) -> Manifest:
        manifest = load_manifest(self.results(suite) / "manifest.json")
        assert manifest is not None
        return manifest

    def events(self, suite: SuiteSpec, key: str) -> list[Event]:
        return load_trace(self.results(suite) / key / "trace.jsonl")

    def metrics(self, suite: SuiteSpec, key: str) -> dict[str, Any]:
        return json.loads((self.results(suite) / key / "metrics.json").read_text())


def test_scoring_is_validated_and_left_out_of_the_definition_hash() -> None:
    plain = spec({"purpose_aware": {}})
    scored = spec({"purpose_aware": {}}, scoring={"judge_model": QWEN})
    settings = Settings()
    assert spec_hash(scored, settings) == spec_hash(plain, settings)
    assert spec_hash(spec({"purpose_aware": {}}, repeats=2), settings) != spec_hash(plain, settings)
    with pytest.raises(ValueError, match="also a generation model"):
        spec({"purpose_aware": {}}, scoring={"judge_model": MODELS[0]})
    with pytest.raises(ValueError, match="unknown judge model"):
        spec({"purpose_aware": {}}, scoring={"judge_model": "groq/llama-9"})
    committed = load_suite(REPO_ROOT / "evals" / "suite.yaml")
    assert committed.scoring is not None and committed.scoring.judge_model == QWEN


def recall_of(events: list[Event]) -> dict[str, Any]:
    return next(e.payload for e in events if e.type == "stage_started" and e.stage == "recall")


# --- suite file and schedule ---------------------------------------------------------------------


def test_committed_suite_is_the_42_run_paired_design() -> None:
    suite = load_suite(REPO_ROOT / "evals" / "suite.yaml")
    keys = suite.schedule()
    assert len(keys) == 42 and len({k.key for k in keys}) == 42
    counts: dict[str, int] = {}
    for key in keys:
        counts[key.config] = counts.get(key.config, 0) + 1
    assert counts == {
        "purpose_aware": 9,
        "warm_purpose_aware": 9,
        "warm_no_lessons": 9,
        "generic": 9,
        "no_critic": 6,
    }
    assert QWEN not in suite.generation_models
    assert [k.key for k in keys[:3]] == [
        "purpose_aware/sales-zoho/1",
        "warm_purpose_aware/sales-zoho/1",
        "warm_no_lessons/sales-zoho/1",
    ]
    for i, key in enumerate(keys):  # every warm run follows its cold parent's triple directly
        if key.parent is not None:
            assert key.parent.key in {k.key for k in keys[max(0, i - 2) : i]}
            assert (key.parent.task, key.parent.rep) == (key.task, key.rep)
    reps = [k.rep for k in keys]
    assert reps == sorted(reps)  # repeat by repeat: partial progress covers every config
    ablations = {name: c.ablations for name, c in suite.configs.items()}
    assert ablations["generic"] == {"playbook": "generic"}
    assert ablations["no_critic"] == {"critic": "off"}
    assert ablations["warm_no_lessons"] == {"lessons": "off"}


@pytest.mark.parametrize(
    "configs, extra, message",
    [
        ({"a": {"memory": {"warm_from": "missing"}}}, {}, "must name a fresh config"),
        (
            {"a": {}, "b": {"memory": {"warm_from": "a"}}, "c": {"memory": {"warm_from": "b"}}},
            {},
            "must name a fresh config",
        ),
        ({"a": {}, "b": {"memory": {"warm_from": "a"}, "repeats": 2}}, {}, "repeats with"),
        ({"a": {"ablations": {"critic": "of"}}}, {}, "expected one of"),
        ({"a": {"ablations": {"verifier": "off"}}}, {}, "unknown ablation"),
        ({"a": {}}, {"generation_models": ["groq/llama-9"]}, "unknown generation models"),
    ],
)
def test_bad_suite_specs_are_rejected(
    tmp_path: Path, configs: dict[str, Any], extra: dict[str, Any], message: str
) -> None:
    path = tmp_path / "suite.yaml"
    data = {
        "id": "s",
        "repeats": 1,
        "generation_models": MODELS,
        "tasks": [{"id": "t", "purpose": "general", "goal": "g"}],
        "configs": configs,
        **extra,
    }
    path.write_text(json.dumps(data), encoding="utf-8")  # JSON is valid YAML
    with pytest.raises(SuiteError, match=message):
        load_suite(path)


# --- resume --------------------------------------------------------------------------------------


def test_finished_runs_are_saved_and_skipped_on_resume(tmp_path: Path) -> None:
    suite = spec({**PAIRED, "no_critic": {"ablations": {"critic": "off"}}})
    h = Harness(tmp_path)
    first = h.run(suite)
    assert (first.done, first.total, first.paused) == (4, 4, None)
    manifest_path = h.results(suite) / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    for key in first.ran:  # committed: trace, report, metrics only
        assert sorted(p.name for p in (h.results(suite) / key).iterdir()) == sorted(RESULT_FILES)
    run_ids = [e.run_id for e in h.manifest(suite).runs.values()]
    for run_id in run_ids:  # the cassette and memory snapshot stay local
        assert (h.work(suite) / "runs" / run_id / "cassette.jsonl").is_file()
    assert not list(h.results(suite).rglob("cassette.jsonl"))
    assert not (h.work(suite) / "scratch").exists() or not any(
        (h.work(suite) / "scratch").iterdir()
    )

    calls = h.agent.fake.calls
    second = h.run(suite)
    assert (second.done, second.ran, second.paused) == (4, [], None)
    assert h.agent.fake.calls == calls  # nothing ran again
    assert manifest_path.read_bytes() == manifest_bytes


def test_an_interrupted_suite_resumes_with_the_missing_runs(tmp_path: Path) -> None:
    suite = spec({**PAIRED, "no_critic": {"ablations": {"critic": "off"}}})
    plans = 0

    def plan_then_interrupt(_request: FakeRequest) -> ScriptItem:
        nonlocal plans
        plans += 1
        if plans == 2:  # Ctrl-C during the second run
            raise KeyboardInterrupt
        return plan_reply(1)

    h = Harness(tmp_path, Agent(planner=plan_then_interrupt))
    with pytest.raises(KeyboardInterrupt):
        h.run(suite)
    assert list(h.manifest(suite).runs) == ["purpose_aware/sales-zoho/1"]
    assert not any((h.work(suite) / "scratch").iterdir())  # the interrupted run left nothing

    resumed = h.run(suite)
    assert resumed.ran == [
        "warm_purpose_aware/sales-zoho/1",
        "warm_no_lessons/sales-zoho/1",
        "no_critic/sales-zoho/1",
    ]
    assert resumed.done == 4 and resumed.paused is None


def test_resume_refuses_a_changed_definition(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}})
    h = Harness(tmp_path)
    h.run(suite)
    changed = spec({"purpose_aware": {}, "generic": {"ablations": {"playbook": "generic"}}})
    with pytest.raises(SuiteError, match="new id"):
        h.run(changed)
    with pytest.raises(SuiteError, match="frozen-cache"):
        h.run(suite, frozen_cache=True)
    hotter = Harness(tmp_path, llm_temperature=0.7)
    with pytest.raises(SuiteError, match="temperature"):
        hotter.run(suite)


def test_only_runs_one_config_and_skips_warm_runs_without_their_cold_run(tmp_path: Path) -> None:
    suite = spec({**PAIRED, "generic": {"ablations": {"playbook": "generic"}}})
    h = Harness(tmp_path)
    warm = h.run(suite, only="warm_purpose_aware")
    assert warm.ran == [] and warm.skipped == ["warm_purpose_aware/sales-zoho/1"]
    generic = h.run(suite, only="generic")
    assert generic.ran == ["generic/sales-zoho/1"]
    with pytest.raises(SuiteError, match="unknown config"):
        h.runner(suite, only="nope")


# --- pre-flight and quota ------------------------------------------------------------------------


def test_preflight_stops_before_a_run_the_quota_cannot_cover(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}, "generic": {"ablations": {"playbook": "generic"}}})
    h = Harness(tmp_path)
    caps = {MODELS[0]: (40, 100_000), MODELS[1]: (None, None), MODELS[2]: (None, None)}
    h.ledger = make_ledger(tmp_path, caps)
    for _ in range(30):  # 36 usable (90% of 40), 30 used: 6 left, a run needs ~30 (default)
        h.ledger.record("groq", "openai/gpt-oss-120b", 100)
    outcome = h.run(suite)
    assert outcome.ran == [] and outcome.done == 0
    assert outcome.paused is not None and "pre-flight" in outcome.paused
    assert "needs ~30 requests" in outcome.paused and "6 requests" in outcome.paused
    assert set(outcome.resets) == {"groq", "gemini"}
    assert h.agent.fake.calls == 0  # never started
    assert load_manifest(h.results(suite) / "manifest.json") is None

    h.ledger = make_ledger(tmp_path / "next-day")  # the quota reset
    resumed = h.run(suite)
    assert resumed.done == 2 and resumed.paused is None


def test_preflight_estimates_from_past_runs_of_the_same_config(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}}, repeats=2)
    h = Harness(tmp_path)
    runner = h.runner(suite)
    runner.run()
    entries = list(h.manifest(suite).runs.values())
    assert all(e.llm_calls > 0 and e.total_tokens > 0 for e in entries)
    from scout.suite import estimate_cost

    cost = estimate_cost(h.manifest(suite), "purpose_aware", h.settings.examples_dir)
    assert cost.requests == entries[0].llm_calls and "2 purpose_aware runs" in cost.source
    fallback = estimate_cost(h.manifest(suite), "generic", REPO_ROOT / "examples")
    assert "suite runs" in fallback.source  # no generic run yet: the suite's median


def test_a_run_stopped_by_the_quota_is_discarded_and_counted(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}})
    h = Harness(tmp_path, Agent(planner=lambda _r: DailyCapReachedError("every model at cap")))
    outcome = h.run(suite)
    key = "purpose_aware/sales-zoho/1"
    assert outcome.paused is not None and "mid-run" in outcome.paused
    manifest = h.manifest(suite)
    assert manifest.runs == {} and manifest.discarded_for_quota == {key: 1}
    assert not (h.results(suite) / key).exists()

    h.agent.overrides.clear()
    resumed = h.run(suite)
    assert resumed.ran == [key]
    assert h.manifest(suite).discarded_for_quota == {key: 1}


# --- ablations and warm pairs --------------------------------------------------------------------


def test_each_config_runs_with_its_own_switches(tmp_path: Path) -> None:
    suite = spec(
        {
            "purpose_aware": {},
            "generic": {"ablations": {"playbook": "generic"}},
            "no_critic": {"ablations": {"critic": "off"}},
        }
    )
    # An ablation set in the environment (here critic=off) must not leak into other configs.
    h = Harness(tmp_path, critic="off")
    h.run(suite)
    base = h.metrics(suite, "purpose_aware/sales-zoho/1")
    assert base["ablations"] == {"playbook": "purpose", "critic": "on", "lessons": "on"}
    assert base["critique_verdicts"] == {"complete": 1}
    generic = h.events(suite, "generic/sales-zoho/1")
    plan = next(e.payload for e in generic if e.type == "plan_created")
    assert (plan["purpose_type"], plan["playbook"]) == ("sales_prospect", "general")
    final = generic[-1].payload
    assert [s["title"] for s in final["brief"]["sections"]] == ["Summary"]
    assert final["brief"]["score"] is None
    no_critic = h.events(suite, "no_critic/sales-zoho/1")
    assert "critique" not in [e.type for e in no_critic]
    assert h.metrics(suite, "no_critic/sales-zoho/1")["ablations"]["critic"] == "off"


def _table(db: Path, sql: str) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(db)
    try:
        return [tuple(row) for row in conn.execute(sql)]
    finally:
        conn.close()


def test_warm_runs_start_from_copies_of_their_cold_parents_database(tmp_path: Path) -> None:
    suite = spec(PAIRED)
    h = Harness(tmp_path)
    parent_db = h.work(suite) / "parents" / "sales-zoho" / "1.db"
    digests: list[str] = []

    def note(message: str) -> None:
        h.notes.append(message)
        if message.startswith("done purpose_aware/"):
            digests.append(hashlib.sha256(parent_db.read_bytes()).hexdigest())

    runner = h.runner(suite)
    runner.notify = note
    runner.run()
    assert digests and hashlib.sha256(parent_db.read_bytes()).hexdigest() == digests[0]

    manifest = h.manifest(suite)
    cold = manifest.runs["purpose_aware/sales-zoho/1"]
    facts = "SELECT entity, claim, source_url FROM facts ORDER BY id"
    lessons = "SELECT purpose_type, text FROM lessons ORDER BY id"
    expected = (_table(parent_db, facts), _table(parent_db, lessons))
    assert expected[0] and expected[1] == [("sales_prospect", LESSON)]
    for config in ("warm_purpose_aware", "warm_no_lessons"):
        entry = manifest.runs[f"{config}/sales-zoho/1"]
        assert (entry.parent, entry.parent_run_id) == ("purpose_aware/sales-zoho/1", cold.run_id)
        snapshot = h.work(suite) / "runs" / entry.run_id / "memory.db"  # memory as the run found it
        assert (_table(snapshot, facts), _table(snapshot, lessons)) == expected

    warm = recall_of(h.events(suite, "warm_purpose_aware/sales-zoho/1"))
    no_lessons = recall_of(h.events(suite, "warm_no_lessons/sales-zoho/1"))
    assert warm["fresh_facts"] > 0 and [x["text"] for x in warm["lessons"]] == [LESSON]
    assert no_lessons["fresh_facts"] == warm["fresh_facts"] and no_lessons["lessons"] == []
    assert recall_of(h.events(suite, "purpose_aware/sales-zoho/1"))["fresh_facts"] == 0


# --- cache, models, temperature ------------------------------------------------------------------


def test_frozen_cache_shares_web_content_across_configs(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}, "generic": {"ablations": {"playbook": "generic"}}})
    h = Harness(tmp_path)
    h.run(suite, frozen_cache=True)
    assert h.fetcher.urls == [PAGE_URL]  # fetched once, for the whole suite
    assert h.metrics(suite, "purpose_aware/sales-zoho/1")["cache_hits"] == 0
    assert h.metrics(suite, "generic/sales-zoho/1")["cache_hits"] == 1
    assert (h.work(suite) / "cache" / "fetch").is_dir()
    assert h.manifest(suite).frozen_cache is True

    unfrozen = Harness(tmp_path / "unfrozen")  # the default cache is off in these settings
    unfrozen.run(suite)
    assert unfrozen.fetcher.urls == [PAGE_URL, PAGE_URL]


def test_generation_models_restrict_the_router(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}, "no_critic": {"ablations": {"critic": "off"}}})
    h = Harness(tmp_path)
    h.run(suite)
    assert h.offered == [MODELS, MODELS]
    for key in ("purpose_aware/sales-zoho/1", "no_critic/sales-zoho/1"):
        mix = h.metrics(suite, key)["calls_by_model"]  # the model mix of the run
        assert mix and set(mix) <= set(MODELS) and QWEN not in mix
        assert sum(mix.values()) == h.metrics(suite, key)["llm_calls"]


def test_the_suite_runs_at_the_configured_temperature(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}})
    h = Harness(tmp_path)
    h.run(suite)
    assert h.settings.llm_temperature == 0.2
    assert {r.temperature for r in h.agent.fake.requests} == {0.2}
    assert h.manifest(suite).run_settings["llm_temperature"] == 0.2

    hot = Harness(tmp_path / "hot", llm_temperature=0.7)
    hot.run(suite)
    assert {r.temperature for r in hot.agent.fake.requests} == {0.7}
    assert hot.manifest(suite).spec_hash != h.manifest(suite).spec_hash


# --- privacy gate --------------------------------------------------------------------------------

# Built from parts so the repository's own secret scan never sees a key-shaped literal.
FAKE_GROQ_KEY = "gsk" + "_" + "A1b2C3d4" * 4
FAKE_GOOGLE_KEY_NEW = "AQ" + "." + "Ab3_dE-f" * 5  # the newer Google API key format


def test_new_format_google_keys_are_found_but_ordinary_text_is_not(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text(f'{{"text": "key={FAKE_GOOGLE_KEY_NEW}"}}\n', encoding="utf-8")
    report = tmp_path / "report.md"
    report.write_text(
        "Rated AQ. score 7. AQ.short and QAQ." + "x" * 40 + " stay unflagged.", encoding="utf-8"
    )
    assert privacy_findings([trace, report], ()) == ["trace.jsonl: Google API key (new format)"]


def test_a_run_whose_trace_holds_a_new_format_google_key_is_withheld(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}})

    def leaky_executor(request: FakeRequest) -> ScriptItem:
        if "Turn 1." in request.messages[-1]["content"]:  # the thought lands in the trace only
            return {**fetch_action(), "thought": f"call it with {FAKE_GOOGLE_KEY_NEW}"}
        return finish_action(PAGE_URL)

    h = Harness(tmp_path, Agent(executor=leaky_executor))
    h.run(suite)
    entry = h.manifest(suite).runs["purpose_aware/sales-zoho/1"]
    assert entry.status == "withheld"
    assert entry.withheld_reason == "trace.jsonl: Google API key (new format)"
    assert not (h.results(suite) / "purpose_aware").exists()
    assert FAKE_GOOGLE_KEY_NEW not in (h.results(suite) / "manifest.json").read_text()


def test_privacy_findings_name_the_kind_never_the_text(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    report.write_text(
        f"- risk-free trial, task-force, desk-based [1]\nkey {FAKE_GROQ_KEY}\n", encoding="utf-8"
    )
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"url": "https://www.LinkedIn.com/in/jane-doe"}\n', encoding="utf-8")
    clean = tmp_path / "metrics.json"
    clean.write_text('{"note": "risk-adjusted, sk-short"}', encoding="utf-8")
    found = privacy_findings([report, trace, clean], ("linkedin.com/in/",))
    assert found == [
        "report.md: Groq API key",
        "trace.jsonl: personal profile URL (linkedin.com/in/)",
    ]
    assert not any(FAKE_GROQ_KEY in line or "jane-doe" in line for line in found)


def test_a_run_with_a_profile_url_is_withheld_not_committed(tmp_path: Path) -> None:
    suite = spec({"purpose_aware": {}, "warm_purpose_aware": PAIRED["warm_purpose_aware"]})
    leaky = {**BRIEF, "unknowns": ["Who leads hiring? See https://www.linkedin.com/in/jane-doe"]}
    agent = Agent(synthesizer=lambda _r: leaky)
    h = Harness(tmp_path, agent)
    outcome = h.run(suite)
    assert outcome.done == 2  # withheld counts as done: it is not re-run
    entry = h.manifest(suite).runs["purpose_aware/sales-zoho/1"]
    assert entry.status == "withheld"
    assert (
        entry.withheld_reason is not None
        and "report.md: personal profile URL" in entry.withheld_reason
    )
    assert "jane-doe" not in entry.withheld_reason
    assert not (h.results(suite) / "purpose_aware").exists()
    assert (h.work(suite) / "runs" / entry.run_id / "report.md").is_file()  # kept local only
    # The withheld cold run still seeds its warm pair; the warm run is gated on its own.
    assert h.manifest(suite).runs["warm_purpose_aware/sales-zoho/1"].status == "withheld"
    assert "jane-doe" not in (h.results(suite) / "manifest.json").read_text()


# --- CLI -----------------------------------------------------------------------------------------


def _cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, h: Harness) -> tuple[Any, Path]:
    """The CLI wired to the harness's fakes, with settings from env vars pointing at tmp_path."""
    import functools

    import scout.__main__ as cli

    for name, value in {
        "SCOUT_ENV_FILE": "none",
        "SCOUT_DATA_DIR": str(tmp_path / "data"),
        "SCOUT_RUNS_DIR": str(tmp_path / "runs"),
        "SCOUT_EXAMPLES_DIR": str(tmp_path / "examples"),
        "SCOUT_CACHE_ENABLED": "false",
        "GROQ_API_KEY": "test-groq",  # the backends are fakes: nothing is sent
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(cli.console, "width", 200)
    runner = functools.partial(
        SuiteRunner,
        ledger=h.ledger,
        backend_factory=h.backend,
        search_providers=[h.search.provider()],
        fetcher=h.fetcher,
    )
    monkeypatch.setattr("scout.suite.SuiteRunner", runner)  # the CLI imports it per command
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(json.dumps(spec({"purpose_aware": {}}).model_dump()), encoding="utf-8")
    return cli, suite_file


def test_eval_suite_cli_runs_then_skips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    cli, suite_file = _cli(tmp_path, monkeypatch, Harness(tmp_path))
    first = CliRunner().invoke(cli.app, ["eval", "suite", str(suite_file)])
    assert first.exit_code == 0, first.output
    assert "1/1 runs done (1 this time)" in first.output and "Paused" not in first.output
    assert re.search(r"run 1/1 purpose_aware/\S+ \(\S+\)", first.output)  # the counter
    summary = r"done purpose_aware/\S+: \w+ · [\d,]+ tokens · active \d+s · waiting \d+s \(\S+\)"
    assert re.search(summary, first.output), first.output
    again = CliRunner().invoke(cli.app, ["eval", "suite", str(suite_file)])
    assert "1/1 runs done (0 this time)" in again.output
    bad = CliRunner().invoke(cli.app, ["eval", "suite", str(suite_file), "--only", "nope"])
    assert bad.exit_code == 1 and "unknown config" in bad.output


def test_eval_suite_cli_pauses_and_says_when_quota_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    h = Harness(tmp_path)
    h.ledger = make_ledger(tmp_path, {m: (None, None) for m in MODELS})  # no known headroom
    cli, suite_file = _cli(tmp_path, monkeypatch, h)
    result = CliRunner().invoke(cli.app, ["eval", "suite", str(suite_file)])
    assert result.exit_code == 0, result.output  # a clean stop, not an error
    assert "0/1 runs done" in result.output and "Paused: pre-flight" in result.output
    assert "groq quota resets" in result.output and "gemini quota resets" in result.output
    assert "Re-run the same command" in result.output
    assert h.agent.fake.calls == 0


def test_a_second_invocation_fails_while_the_suite_holds_its_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    from typer.testing import CliRunner

    h = Harness(tmp_path)
    suite = spec({"purpose_aware": {}})
    lock = h.work(suite) / ".lock"
    lock.parent.mkdir(parents=True)
    with lock.open("w", encoding="utf-8") as holder:  # another invocation, mid-run
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        holder.write("4242")
        holder.flush()
        with pytest.raises(SuiteError, match=r"^suite test-suite is already running \(pid 4242\)$"):
            h.run(suite)
        cli, suite_file = _cli(tmp_path, monkeypatch, h)
        result = CliRunner().invoke(cli.app, ["eval", "suite", str(suite_file)])
        assert result.exit_code == 1
        assert "suite test-suite is already running (pid 4242)" in result.output
        assert h.agent.fake.calls == 0
        assert load_manifest(h.results(suite) / "manifest.json") is None
    # Released (here by closing; on exit or a crash the OS does it): the next invocation runs.
    assert h.run(suite).done == 1
    assert lock.read_text(encoding="utf-8").strip().isdigit()  # the runner's own pid
