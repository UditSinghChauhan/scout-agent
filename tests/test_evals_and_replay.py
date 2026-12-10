from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from scout.agent.orchestrator import Orchestrator
from scout.config import Settings
from scout.eval import aggregates, collect, load_tasks, pooled_coverage, render, write_results
from scout.events import Event, load_trace
from scout.llm import TransientLLMError
from scout.metrics import derive_metrics, metrics_from_trace
from scout.schemas import RunMetrics
from scout.scoring import normalize_score
from scout.tools.registry import build_registry
from scout.ui.recorded import recorded_dev_runs
from scout.ui.runs import list_runs
from scout.ui.viewmodel import build_view, wait_line
from tests.fakes import FakeLLM, FakeSearch

FIXTURES = Path(__file__).parent / "fixtures"
DEMO_ID = "20260101-120000-demo"
REPO = Path(__file__).parent.parent


# --- fixed score formats -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("purpose", "raw", "reasons", "expected"),
    [
        ("sales_prospect", "75", [], "Fit 75/100"),
        ("sales_prospect", "Fit score: 82/100", [], "Fit 82/100"),
        ("sales_prospect", "Fit 75/100", [], "Fit 75/100"),
        ("sales_prospect", "high fit", [], None),
        ("sales_prospect", "140", [], None),
        ("sales_prospect", "between 60 and 70", [], None),
        ("competitor", "medium", [], "Threat: Medium"),
        ("competitor", "Threat: HIGH", [], "Threat: High"),
        ("competitor", "moderate threat", [], "Threat: Medium"),
        ("competitor", "unclear", [], None),
        ("interview_prep", "Readiness 4/6", [], "Readiness 4/6"),
        ("interview_prep", "4 of 6", [], "Readiness 4/6"),
        (
            "interview_prep",
            "Pass",
            ["ready: stack", "todo: stipend", "ready: process"],
            "Readiness 2/3",
        ),
        ("interview_prep", "Readiness checklist", ["free text reason"], None),
        ("interview_prep", "7/6", [], None),
        ("general", "90", [], None),
    ],
)
def test_score_format(purpose: str, raw: str, reasons: list[str], expected: str | None) -> None:
    assert normalize_score(purpose, raw, reasons) == expected


def test_synthesis_score_is_validated(tmp_path: Path) -> None:
    settings = Settings(scout_model="m", runs_dir=tmp_path, data_dir=tmp_path, cache_enabled=False)
    fake = FakeLLM(
        [
            {"targets": ["Zoho"], "purpose_type": "sales_prospect"},
            {"steps": [{"id": 1, "question": "q?"}]},
            {"thought": "s", "type": "tool", "tool": "web_search", "args": {"query": "zoho"}},
            {
                "thought": "f",
                "type": "finish",
                "findings": [
                    {"claim": "c", "source_url": "https://example.com/zoho/1", "snippet": "c"}
                ],
            },
            {"verdict": "complete"},
            {
                "title": "t",
                "score": "seventy-ish, maybe 70",
                "sections": [
                    {"title": "Snapshot", "claims": [{"text": "c", "evidence_ids": ["E1"]}]}
                ],
            },
            {"lessons": ["Search the careers page first."]},
        ]
    )
    reg = build_registry(settings, [FakeSearch().provider()], lambda u: "t", cache=None)
    events = list(Orchestrator(settings, llm=fake.llm(settings), registry=reg).run("goal"))
    final = events[-1].payload
    assert final["brief"]["score"] == "Fit 70/100"
    assert "**Score:** Fit 70/100" in final["report_md"]
    assert final["metrics"]["git_commit"]
    m = final["metrics"]  # derived fields are filled for new runs, matching the trace
    synthesis = next(e.payload for e in events if e.type == "synthesis")
    verification = next(e.payload for e in events if e.type == "verification")
    expected = round(100.0 * synthesis["cited_claims"] / synthesis["claims"], 1)
    assert m["coverage_pre_verify"] == expected
    assert m["claims_flagged"] == verification["flagged"]
    assert m["wait_s"] == 0.0 and m["active_s"] == m["latency_s"]
    assert metrics_from_trace(events) == RunMetrics.model_validate(m)


# --- rate_limited ------------------------------------------------------------------------------


def test_rate_limited_event_and_listener() -> None:
    heard: list[tuple[str, dict]] = []
    fake = FakeLLM([TransientLLMError("429", retry_after=12, model="groq/qwen/qwen3.8-27b"), "ok"])
    llm = fake.llm()
    llm.listener = lambda kind, payload: heard.append((kind, payload))
    assert llm.complete([{"role": "user", "content": "x"}], fast=True) == "ok"
    assert heard == [
        ("rate_limited", {"model": "groq/qwen/qwen3.8-27b", "tier": "fast", "wait_s": 12.0})
    ]
    assert ("rate_limited", heard[0][1]) in llm.drain_notices()
    assert wait_line(heard[0][1]) == "Waiting 12 s: rate limit on qwen3.8-27b"


def test_listener_errors_never_break_a_run() -> None:
    fake = FakeLLM([TransientLLMError("429", retry_after=1), "ok"])
    llm = fake.llm()

    def boom(kind: str, payload: dict) -> None:
        raise RuntimeError("ui gone")

    llm.listener = boom
    assert llm.complete([{"role": "user", "content": "x"}]) == "ok"


def test_rate_limited_shows_in_trace() -> None:
    view = build_view(load_trace(FIXTURES / "runs" / DEMO_ID / "trace.jsonl"))
    waits = [e for s in view.steps for e in s.entries if e.kind == "wait"]
    waits += [e for e in view.run_entries if e.kind == "wait"]
    assert [e.text for e in waits] == ["Waiting 2 s: rate limit on qwen3.8-27b"]


# --- examples and keyless UI -------------------------------------------------------------------


def test_examples_appear_in_picker(tmp_path: Path) -> None:
    runs, examples = tmp_path / "runs", tmp_path / "examples"
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, examples / DEMO_ID)
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, runs / DEMO_ID)  # same run in both places
    listed = list_runs(runs, examples)
    assert len(listed) == 1 and listed[0].source == "example"
    assert listed[0].label.startswith("example · ")
    assert list_runs(runs, None)[0].source == "run"


def test_repo_examples_are_replayable() -> None:
    listed = list_runs(REPO / "no-such-runs-dir", REPO / "examples")
    assert len(listed) >= 4 and all(r.source == "example" for r in listed)
    for run in listed:
        assert build_view(load_trace(run.path / "trace.jsonl")).finished


def test_live_mode_hidden_without_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    examples = tmp_path / "examples"
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, examples / DEMO_ID)
    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    for key in ("LLM_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("SCOUT_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SCOUT_EXAMPLES_DIR", str(examples))
    monkeypatch.setenv("SCOUT_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(REPO / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert list(at.sidebar.radio(key="mode").options) == ["Replay saved run"]
    assert any("Live research needs free Groq/Gemini API keys" in i.value for i in at.sidebar.info)
    assert any(i.value.startswith(f"Replay of recorded run {DEMO_ID}") for i in at.info)


# --- eval harness ------------------------------------------------------------------------------


def test_eval_harness_on_fixture_runs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, runs / DEMO_ID)
    (runs / "old").mkdir()
    shutil.copy(FIXTURES / "old_trace.jsonl", runs / "old" / "trace.jsonl")  # no verifier
    rows = collect([runs])
    assert [r["run"] for r in rows] == [DEMO_ID]
    row = rows[0]
    assert row["purpose"] == "interview_prep" and row["retries"] == 1 and row["replans"] == 1
    assert row["memory steps"] == 1 and row["coverage %"] == 100.0 and row["budget stop"] == "no"
    agg = aggregates(rows)
    assert agg[-1]["purpose"] == "all" and agg[-1]["mean coverage %"] == 100.0
    out = tmp_path / "evals" / "results.md"
    write_results(rows, out)
    text = out.read_text()
    assert "only runs whose trace contains the verifier" in text and DEMO_ID in text
    assert render([]).startswith("# Scout eval results")


def test_write_results_never_overwrites_silently(tmp_path: Path) -> None:
    out = tmp_path / "results.md"
    out.write_text("committed", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_results([], out)
    assert out.read_text(encoding="utf-8") == "committed"
    write_results([], out, force=True)
    assert out.read_text(encoding="utf-8").startswith("# Scout eval results")


def test_eval_cli_prints_to_stdout_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from scout.__main__ import app

    examples = tmp_path / "examples"
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, examples / "dev-runs" / DEMO_ID)
    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    monkeypatch.setenv("SCOUT_EXAMPLES_DIR", str(examples))
    runner = CliRunner()
    shown = runner.invoke(app, ["eval", "--from-runs"])
    assert shown.exit_code == 0 and shown.stdout.startswith("# Scout eval results")
    assert DEMO_ID in shown.stdout and "from 1 recorded runs" in shown.stdout
    out = tmp_path / "results.md"
    out.write_text("committed", encoding="utf-8")
    refused = runner.invoke(app, ["eval", "--from-runs", "--out", str(out)])
    assert refused.exit_code == 1 and out.read_text(encoding="utf-8") == "committed"
    forced = runner.invoke(app, ["eval", "--from-runs", "--out", str(out), "--force"])
    assert forced.exit_code == 0 and out.read_text(encoding="utf-8") == shown.stdout


def _ev(type_: str, payload: dict | None = None) -> Event:
    """A trace event for derived-metric tests."""
    return Event(run_id="r1", stage="s", type=type_, payload=payload or {})  # type: ignore[arg-type]


def test_derive_metrics_from_events() -> None:
    events = [
        _ev("rate_limited", {"wait_s": 12.0}),
        _ev("synthesis", {"claims": 8, "cited_claims": 6}),
        _ev("rate_limited", {"wait_s": 3.5}),
        _ev("verification", {"flagged": 3}),
    ]
    derived = derive_metrics(events, latency_s=100.0, waits_recorded=True)
    assert derived == {
        "coverage_pre_verify": 75.0,
        "claims_flagged": 3,
        "wait_s": 15.5,
        "active_s": 84.5,
    }


def test_derive_metrics_unknown_waits_and_no_claims() -> None:
    events = [_ev("synthesis", {"claims": 0, "cited_claims": 0}), _ev("verification")]
    derived = derive_metrics(events, latency_s=50.0, waits_recorded=False)
    assert derived["wait_s"] is None and derived["active_s"] is None  # unknown, never 0
    assert derived["coverage_pre_verify"] is None and derived["claims_flagged"] == 0
    recorded = derive_metrics(events, latency_s=50.0, waits_recorded=True)
    assert recorded["wait_s"] == 0.0 and recorded["active_s"] == 50.0


def test_metrics_from_trace_reads_old_runs() -> None:
    old = REPO / "examples" / "20260927-091106-7ac2" / "trace.jsonl"  # before wait recording
    metrics = metrics_from_trace(load_trace(old))
    assert metrics is not None and metrics.wait_s is None and metrics.active_s is None
    assert metrics.coverage_pre_verify == 100.0
    new = REPO / "examples" / "20260927-163916-c8fa" / "trace.jsonl"
    metrics = metrics_from_trace(load_trace(new))
    assert metrics is not None
    assert (metrics.coverage_pre_verify, metrics.wait_s, metrics.active_s) == (88.9, 66.0, 137.7)


def test_old_metrics_json_still_loads() -> None:
    path = REPO / "examples" / "20260927-091106-7ac2" / "metrics.json"
    metrics = RunMetrics.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert metrics.coverage_pre_verify is None and metrics.wait_s is None
    assert metrics.claims_flagged == 0 and metrics.active_s is None


def _row(claims: int, cited: int) -> dict:
    """Minimal eval row for aggregate tests."""
    return {
        "purpose": "general",
        "tokens": 1,
        "seconds": 1.0,
        "active s": None,
        "wait s": None,
        "claims": claims,
        "cited": cited,
        "pre-verify coverage %": round(100.0 * cited / claims, 1),
        "coverage %": 100.0,
        "flagged": 0,
        "to Unknowns": 0,
        "budget stop": "no",
    }


def test_pre_verify_coverage_is_pooled_not_averaged() -> None:
    rows = [_row(claims=2, cited=1), _row(claims=10, cited=9)]  # 50% and 90%: mean would be 70
    assert pooled_coverage(rows) == 83.3  # 10 cited / 12 claims
    total = aggregates(rows)[-1]
    assert total["pre-verify coverage % (pooled)"] == 83.3
    assert total["min pre-verify coverage %"] == 50.0


def test_dev_runs_in_insights_but_not_in_replay_picker() -> None:
    examples = REPO / "examples"
    picker = {r.run_id for r in list_runs(REPO / "no-such-runs-dir", examples)}
    dev_ids = {d.name for d in (examples / "dev-runs").iterdir() if d.is_dir()}
    assert dev_ids and not dev_ids & picker
    assert all((examples / "dev-runs" / i / "trace.jsonl").is_file() for i in dev_ids)
    dev = recorded_dev_runs(examples / "dev-runs", exclude=picker)
    assert {r.id for r in dev} == dev_ids
    assert all("coverage_pre_verify" in r.metrics for r in dev)


@pytest.fixture
def foreign_tz(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the test in a non-UTC, non-IST local timezone, then restore the original."""
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.usefixtures("foreign_tz")
def test_results_md_regenerates_byte_for_byte() -> None:
    """evals/results.md is exactly what `eval --from-runs` renders from the committed runs."""
    rows = collect([REPO / "examples", REPO / "examples" / "dev-runs"])
    committed = (REPO / "evals" / "results.md").read_bytes()
    assert render(rows).encode("utf-8") == committed


def test_tasks_yaml_loads() -> None:
    tasks = load_tasks(REPO / "evals" / "tasks.yaml")
    assert {t["purpose"] for t in tasks} == {"sales_prospect", "competitor", "interview_prep"}


def test_bad_tasks_file(tmp_path: Path) -> None:
    bad = tmp_path / "t.yaml"
    bad.write_text("tasks:\n  - id: x\n")
    with pytest.raises(ValueError):
        load_tasks(bad)
