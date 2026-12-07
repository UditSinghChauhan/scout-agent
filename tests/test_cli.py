"""CLI commands through typer's CliRunner, with fakes only (no network, no keys)."""

from __future__ import annotations

import io
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

import scout.__main__ as cli
from scout.config import Settings, route_labels
from scout.events import Event
from scout.llm import LLM, TransientLLMError
from tests.fakes import FakeLLM
from tests.test_agent_core import registry
from tests.test_cassette import happy_script

FIXTURES = Path(__file__).parent / "fixtures"
DEMO_ID = "20260101-120000-demo"
GOLDEN_EVENTS = FIXTURES / "cli" / "render_events.txt"
runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _usage_error(args: list[str]) -> tuple[int, str]:
    """Exit code and plain-text output of a usage error.

    typer renders errors in a Rich panel; on CI (GITHUB_ACTIONS) it forces a terminal, so the
    text gets colour codes and is cut at 80 columns. A wide, colourless terminal keeps it whole.
    """
    result = runner.invoke(cli.app, args, env={"COLUMNS": "240", "NO_COLOR": "1"})
    return result.exit_code, _ANSI.sub("", result.output)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings from env vars pointing at tmp_path; a wide, colourless console."""
    for name, value in {
        "SCOUT_ENV_FILE": "none",
        "SCOUT_DATA_DIR": str(tmp_path / "data"),
        "SCOUT_RUNS_DIR": str(tmp_path / "runs"),
        "SCOUT_EXAMPLES_DIR": str(tmp_path / "examples"),
        "SCOUT_CACHE_ENABLED": "false",
        "SCOUT_MODEL": "fake-model",  # the backends are fakes: nothing is sent
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("SCOUT_CASSETTE", raising=False)
    # Writes to whatever sys.stdout is at print time (CliRunner's capture); no colour codes
    # even when the environment forces a terminal (FORCE_COLOR, CI).
    monkeypatch.setattr(cli, "console", Console(width=120, color_system=None))


def _fake_orchestrators(monkeypatch: pytest.MonkeyPatch) -> list[FakeLLM]:
    """Make every Orchestrator the CLI builds run on a scripted FakeLLM and fake tools."""
    import scout.agent.orchestrator as orchestrator

    real = orchestrator.Orchestrator
    fakes: list[FakeLLM] = []

    def build(settings: Settings, listener: Any = None, **_: Any) -> Any:
        fake = FakeLLM(happy_script())
        fakes.append(fake)
        llm = fake.llm(settings)
        return real(settings, llm=llm, registry=registry(settings), listener=listener)

    monkeypatch.setattr(orchestrator, "Orchestrator", build)
    return fakes


# --- startup -------------------------------------------------------------------------------------


def test_help_lists_every_command() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for command in ("run", "replay-run", "quota", "feedback", "insights", "reset", "ui", "eval"):
        assert command in result.output


def test_importing_the_cli_loads_no_agent_code() -> None:
    """`scout --help` must stay fast: the agent, trafilatura and streamlit load per command."""
    heavy = ("scout.agent.orchestrator", "trafilatura", "streamlit", "scout.suite", "openai")
    code = f"import sys, scout.__main__; print([m for m in {heavy!r} if m in sys.modules])"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"


# --- run -----------------------------------------------------------------------------------------


def test_run_streams_the_trace_and_writes_the_brief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = _fake_orchestrators(monkeypatch)
    args = ["run", "Research Zoho as a prospect", "--max-steps", "2", "--max-tool-calls", "12"]
    args += ["--max-llm-calls", "40", "--user-context", "we sell hiring software"]
    args += ["--playbook", "purpose", "--critic", "on", "--lessons", "on"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert fakes and fakes[0].calls > 0
    assert "Step 1:" in result.output and "Brief" in result.output
    assert re.search(r"run \S+ status=\w+ tool_calls=\d+", result.output)
    [run_dir] = (tmp_path / "runs").iterdir()
    assert (run_dir / "report.md").is_file() and (run_dir / "trace.jsonl").is_file()


def test_run_rejects_a_bad_cassette_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUT_CASSETTE", "sideways")
    result = runner.invoke(cli.app, ["run", "Research Zoho"])
    assert result.exit_code == 2


def test_eval_live_runs_each_task_then_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = _fake_orchestrators(monkeypatch)
    tasks = tmp_path / "tasks.yaml"
    tasks.write_text("tasks:\n  - id: t1\n    goal: Research Zoho as a prospect\n")
    result = runner.invoke(cli.app, ["eval", "--live", str(tasks)])
    assert result.exit_code == 0, result.output
    assert len(fakes) == 1 and "eval task t1" in result.output
    assert result.stdout.rstrip().endswith("|") or "Scout eval results" in result.stdout


def test_eval_needs_a_source() -> None:
    code, output = _usage_error(["eval"])
    assert code == 2 and "--from-runs" in output


# --- trace rendering -----------------------------------------------------------------------------


def _event(stage: str, type_: str, payload: dict[str, Any]) -> Event:
    return Event(run_id="r1", stage=stage, type=type_, payload=payload)  # type: ignore[arg-type]


def all_events() -> list[Event]:
    """One event of every type the CLI renders (and one it ignores)."""
    plan = {
        "purpose_type": "sales_prospect",
        "steps": [
            {"id": 1, "question": "Hiring volume?", "suggested_tools": ["web_search"]},
            {
                "id": 2,
                "question": "HQ?",
                "suggested_tools": [],
                "answered_from_memory": True,
                "memory_fact_ids": [3, 4],
            },
        ],
        "lessons": [{"id": 7, "text": "Read the careers page first."}],
    }
    metrics = {
        "tool_calls": 3,
        "llm_calls": 9,
        "total_tokens": 1234,
        "latency_s": 12.5,
        "citation_coverage": 100.0,
        "budget_reason": None,
        "tokens_by_model": {"m": 1234},
        "provider_switches": 1,
        "critique_verdicts": {"complete": 2},
        "retries": 0,
        "replans": 1,
        "flagged_numeric_claims": 0,
        "unsupported_claims": 0,
        "memory_steps": 1,
        "facts_reused": 2,
        "cache_hits": 0,
        "coverage_pre_verify": 87.5,
        "claims_flagged": 1,
        "wait_s": 4.0,
        "active_s": 8.5,
    }
    return [
        _event("recall", "stage_started", {"fresh_facts": 2, "stale_facts": 1, "lessons": [1]}),
        _event("plan", "stage_started", {}),
        _event("plan", "plan_created", plan),
        _event(
            "execute",
            "memory_hit",
            {"step_id": 2, "question": "HQ?", "fact_ids": [3], "evidence_ids": ["E1"]},
        ),
        _event("execute", "step_started", {"id": 1, "question": "Hiring volume?"}),
        _event("execute", "thought", {"text": "Search the careers page."}),
        _event("execute", "tool_call", {"tool": "web_search", "args": {"query": "zoho"}}),
        _event("execute", "tool_result", {"ok": True, "summary": "5 results"}),
        _event("execute", "tool_result", {"ok": False, "summary": "HTTP 404"}),
        _event("execute", "evidence_rejected", {"reason": "unseen_url", "url": "https://x.io"}),
        _event("execute", "evidence_rejected", {"reason": "personal_profile", "domain": "in.com"}),
        _event("execute", "critique", {"step_id": 1, "verdict": "complete", "reason": "sourced"}),
        _event("execute", "retry", {"step_id": 1, "new_approach": "try news"}),
        _event("execute", "replan", {"added_step": {"question": "Funding?"}}),
        _event(
            "execute",
            "provider_switched",
            {"tier": "smart", "from": "a", "to": "b", "reason": "quota"},
        ),
        _event(
            "verify",
            "verification",
            {"flagged": 1, "flagged_numeric": [1], "revised": 1, "moved_to_unknowns": []},
        ),
        _event("synthesize", "synthesis", {"claims": 8, "cited_claims": 8}),
        _event("execute", "error", {"message": "invalid action JSON"}),
        _event("reflect", "lesson_learned", {"lesson_id": 7, "text": "Lesson", "merged": True}),
        _event("reflect", "lesson_learned", {"lesson_id": 8, "text": "New one"}),
        _event("execute", "llm_call", {"model": "m"}),  # not rendered
        _event(
            "done",
            "run_finished",
            {"status": "done", "report_md": "# Brief\n\nZoho hires 800.", "metrics": metrics},
        ),
        _event("done", "run_finished", {"status": "error", "metrics": {}}),
    ]


def render_all(events: list[Event]) -> str:
    """Render ``events`` with the CLI renderer on a fixed-width, colourless console."""
    buffer = io.StringIO()
    original = cli.console
    cli.console = Console(file=buffer, width=100, color_system=None, force_terminal=False)
    try:
        for event in events:
            cli.render_event(event)
    finally:
        cli.console = original
    return buffer.getvalue()


def test_render_event_output_is_unchanged() -> None:
    """Golden output for every event type (captured from the pre-dispatch-table renderer)."""
    assert render_all(all_events()) == GOLDEN_EVENTS.read_text(encoding="utf-8")


def test_a_rate_limit_wait_prints_one_quiet_line_and_no_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    buffer = io.StringIO()
    original = cli.console
    cli.console = Console(file=buffer, width=100, color_system=None)
    try:
        fake = FakeLLM([TransientLLMError("429", retry_after=3, model="groq/m"), "ok"])
        llm: LLM = fake.llm(Settings(scout_model="m", data_dir=tmp_path))
        llm.listener = cli._print_wait
        llm._sleep = lambda _s: None
        with caplog.at_level(logging.WARNING):
            assert llm.complete([{"role": "user", "content": "hi"}]) == "ok"
    finally:
        cli.console = original
    assert buffer.getvalue().splitlines() == ["  ⏳ Waiting 3 s: rate limit on m"]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --- quota, feedback, insights, reset, ui ---------------------------------------------------------


def test_quota_shows_full_model_names_at_80_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.console, "width", 80)
    result = runner.invoke(cli.app, ["quota"])
    assert result.exit_code == 0, result.output
    for label in route_labels():
        assert label in result.output
    assert "Quota day" not in result.output and "Resets" in result.output


def _with_demo_run(tmp_path: Path) -> None:
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, tmp_path / "runs" / DEMO_ID)


def test_feedback_validates_then_records(tmp_path: Path) -> None:
    bad = runner.invoke(cli.app, ["feedback", DEMO_ID, "Likely", "sideways"])
    assert bad.exit_code == 2
    missing = runner.invoke(cli.app, ["feedback", DEMO_ID, "Likely", "up"])
    assert missing.exit_code == 1 and "No finished run" in missing.output
    _with_demo_run(tmp_path)
    unknown = runner.invoke(cli.app, ["feedback", DEMO_ID, "Nope", "up"])
    assert unknown.exit_code == 1 and "Likely topics" in unknown.output
    ok = runner.invoke(cli.app, ["feedback", DEMO_ID, "likely", "up"])
    assert ok.exit_code == 0, ok.output
    assert "Recorded up for Likely topics" in ok.output


def test_insights_on_an_empty_memory() -> None:
    result = runner.invoke(cli.app, ["insights"])
    assert result.exit_code == 0, result.output


def test_reset_needs_yes(tmp_path: Path) -> None:
    refused = runner.invoke(cli.app, ["reset"])
    assert refused.exit_code == 1 and "Refusing" in refused.output
    (tmp_path / "data" / "cache").mkdir(parents=True)
    done = runner.invoke(cli.app, ["reset", "--yes", "--cache"])
    assert done.exit_code == 0 and "Removed:" in done.output


def test_ui_launches_the_packaged_app(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def call(cmd: list[str], env: dict[str, str]) -> int:
        seen["cmd"], seen["env"] = cmd, env
        return 3

    monkeypatch.setattr(subprocess, "call", call)
    result = runner.invoke(cli.app, ["ui", "--port", "8600"])
    assert result.exit_code == 3
    app_path = Path(seen["cmd"][4])
    assert app_path.name == "streamlit_app.py" and app_path.parent.name == "ui"
    assert app_path.is_file() and seen["cmd"][-2:] == ["--server.port", "8600"]
    package_parent = str(Path(cli.__file__).resolve().parent.parent)
    assert seen["env"]["PYTHONPATH"].split(":")[0] == package_parent


# --- eval subcommands: errors and output ---------------------------------------------------------


def test_eval_subcommands_fail_cleanly_on_a_missing_suite(tmp_path: Path) -> None:
    missing = str(tmp_path / "nope")
    for args in (
        ["eval", "report", missing],
        ["eval", "score", missing],
        ["eval", "label", missing],
        ["eval", "judge", missing, "--suite", missing],
        ["eval", "truth", "--check", "--suite", missing],
    ):
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 1, (args, result.output)


def test_eval_truth_needs_check() -> None:
    code, output = _usage_error(["eval", "truth"])
    assert code == 2 and "--check" in output


def test_print_outcome_says_when_to_resume(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from scout.suite import SuiteOutcome

    outcome = SuiteOutcome(total=4, done=1, ran=["a"], skipped=["b"], paused="pre-flight: x")
    outcome.resets = {"groq": datetime(2026, 1, 1, tzinfo=UTC)}
    buffer = io.StringIO()
    original = cli.console
    cli.console = Console(file=buffer, width=200, color_system=None)
    try:
        cli._print_outcome(outcome, tmp_path)
    finally:
        cli.console = original
    text = buffer.getvalue()
    assert "1/4 runs done (1 this time)" in text and "Skipped (cold run missing): b" in text
    assert "Paused: pre-flight: x" in text and "groq quota resets" in text


@pytest.mark.parametrize(
    "kind, expected, absent",
    [
        ("rate_limit", "groq rate limit clears", "quota resets"),
        ("daily", "groq daily quota resets", "rate limit clears"),
    ],
)
def test_judge_pause_names_its_reason_and_reset(kind: str, expected: str, absent: str) -> None:
    from datetime import UTC, datetime

    from scout.judge import JudgeOutcome

    outcome = JudgeOutcome(judged=["a"], paused="support x: why", pause_kind=kind)  # type: ignore[arg-type]
    outcome.resets = {"groq": datetime(2026, 1, 1, tzinfo=UTC)}
    buffer = io.StringIO()
    original = cli.console
    cli.console = Console(file=buffer, width=200, color_system=None)
    try:
        cli._print_judge_outcome(outcome)
    finally:
        cli.console = original
    text = buffer.getvalue()
    assert "Judged 1 (0 already done, 0 skipped)" in text and "Paused: support x: why" in text
    assert expected in text and absent not in text
    assert "Re-run the same command after the reset to continue." in text


def test_judge_error_pause_has_no_reset_time() -> None:
    from scout.judge import JudgeOutcome

    outcome = JudgeOutcome(paused="support x: HTTP 401", pause_kind="error")
    buffer = io.StringIO()
    original = cli.console
    cli.console = Console(file=buffer, width=200, color_system=None)
    try:
        cli._print_judge_outcome(outcome)
    finally:
        cli.console = original
    text = buffer.getvalue()
    assert "Paused: support x: HTTP 401" in text and "resets" not in text
    assert "Fix the cause above, then re-run the same command to continue." in text
