"""CLI: ``scout replay-run`` and ``scout quota`` (fakes only, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from scout.__main__ import app
from scout.__main__ import console as cli_console
from tests.fakes import FakeLLM
from tests.test_cassette import (
    FIRST_LLM_ENTRY,
    _drop_llm_entry,
    happy_script,
    record,
    record_routed,
)


def test_replay_run_reproduces_and_detects_a_changed_brief(tmp_path: Path) -> None:
    rec = record_routed(tmp_path)
    runner = CliRunner()
    ok = runner.invoke(app, ["replay-run", str(rec.run_dir)])
    assert ok.exit_code == 0, ok.output
    assert "reproduced byte for byte" in ok.output
    report = rec.run_dir / "report.md"
    report.write_text(report.read_text() + "edited\n")
    changed = runner.invoke(app, ["replay-run", str(rec.run_dir)])
    assert changed.exit_code == 1 and "differs" in changed.output


def test_replay_run_reports_a_miss(tmp_path: Path) -> None:
    fake = FakeLLM(happy_script())
    rec = record(tmp_path, fake, [fake])
    _drop_llm_entry(rec.run_dir, FIRST_LLM_ENTRY["plan"])
    result = CliRunner().invoke(app, ["replay-run", str(rec.run_dir)])
    assert result.exit_code == 1 and "cassette miss" in result.output


def test_replay_run_without_a_cassette_fails_clearly(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["replay-run", str(tmp_path)])
    assert result.exit_code == 1 and "record with" in result.output


def test_run_refuses_replay_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    monkeypatch.setenv("SCOUT_CASSETTE", "replay")
    result = CliRunner().invoke(app, ["run", "Research Zoho"])
    assert result.exit_code == 1 and "replay-run" in result.output


def test_quota_prints_todays_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    monkeypatch.setenv("SCOUT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli_console, "width", 200)  # Rich would truncate model names at 80
    result = CliRunner().invoke(app, ["quota"])
    assert result.exit_code == 0, result.output
    assert "gpt-oss-120b" in result.output and "0/1000" in result.output
