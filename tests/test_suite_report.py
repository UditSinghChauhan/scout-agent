"""`scout eval report`: a deterministic Markdown report of a suite directory (fakes only)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from scout.suite import SuiteError
from scout.suite_report import number, render_suite_report, spread
from tests.test_suite import BRIEF, PAIRED, Agent, Harness, spec

SUITE = spec({**PAIRED, "generic": {"ablations": {"playbook": "generic"}}}, repeats=2)


def _copy_shuffled(src: Path, dst: Path) -> None:
    """Copy a directory tree creating entries in reverse order (different listing order)."""
    dst.mkdir(parents=True)
    for path in sorted(src.iterdir(), reverse=True):
        if path.is_dir():
            _copy_shuffled(path, dst / path.name)
        else:
            shutil.copyfile(path, dst / path.name)


def test_formatting_helpers() -> None:
    assert (number(None), number(3.0), number(2.25), number(7)) == ("n/a", "3", "2.2", "7")
    assert spread([]) == "n/a" and spread([None]) == "n/a"
    assert spread([4]) == "4"
    assert spread([10, 1, 2, None]) == "2 (1–10)"
    assert spread([1.0, 2.0]) == "1.5 (1–2)"
    assert spread([-3, -1, 2]) == "-1 (-3 to 2)"


def test_report_is_byte_stable_and_path_independent(tmp_path: Path) -> None:
    h = Harness(tmp_path / "a")
    h.run(SUITE)
    results = h.results(SUITE)
    first = render_suite_report(results)
    assert render_suite_report(results) == first
    moved = tmp_path / "elsewhere" / "copy"
    _copy_shuffled(results, moved)
    assert render_suite_report(moved) == first
    assert str(tmp_path) not in first  # no absolute paths


def test_report_covers_cells_pairs_model_mix_and_progress(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.run(SUITE)
    report = render_suite_report(h.results(SUITE))
    manifest = h.manifest(SUITE)

    assert report.startswith("# Eval suite `test-suite`")
    assert "- Runs: 8 of 8 scheduled finished (8 committed, 0 withheld" in report
    assert "Temperature 0.2; frozen cache: no." in report
    assert "Discarded for quota (stopped mid-run, re-run later): 0." in report
    assert "| purpose_aware | sales-zoho | 2 |" in report  # n per cell
    assert "| generic | sales-zoho | 2 |" in report
    # Warm rows name their cold parent; cache-independent deltas come before the times.
    for rep in (1, 2):
        cold = manifest.runs[f"purpose_aware/sales-zoho/{rep}"].run_id
        warm = manifest.runs[f"warm_no_lessons/sales-zoho/{rep}"].run_id
        assert f"`{cold}` → `{warm}`" in report
    pair_header = next(line for line in report.splitlines() if line.startswith("| task | rep |"))
    columns = [c.strip() for c in pair_header.strip("|").split("|")]
    assert columns.index("LLM calls") < columns.index("seconds (cache-affected)")
    assert columns.index("facts reused") < columns.index("active s (cache-affected)")
    assert "cache hits" in columns
    assert "| warm_purpose_aware | 2 |" in report  # per-config pair summary
    assert "## Model mix" in report and "`groq/openai/gpt-oss-120b`" in report
    assert "## Not run yet\n\nNone." in report
    # Rows follow the suite's config order (the schedule), not the alphabet.
    cell_configs = [
        line.split("|")[1].strip() for line in report.splitlines() if "| sales-zoho |" in line
    ]
    assert cell_configs[:4] == ["purpose_aware", "warm_purpose_aware", "warm_no_lessons", "generic"]


def test_report_lists_withheld_discarded_and_missing_runs(tmp_path: Path) -> None:
    leaky = {**BRIEF, "unknowns": ["See https://www.linkedin.com/in/jane-doe"]}
    calls = 0

    def synthesizer(_request: object) -> dict:
        nonlocal calls
        calls += 1
        return leaky if calls == 1 else BRIEF

    h = Harness(tmp_path, Agent(synthesizer=synthesizer))
    suite = spec({"purpose_aware": {}, "generic": {"ablations": {"playbook": "generic"}}})
    h.run(suite, only="purpose_aware")
    manifest = h.manifest(suite)
    manifest.discarded_for_quota["generic/sales-zoho/1"] = 2
    manifest.save(h.results(suite) / "manifest.json")

    report = render_suite_report(h.results(suite))
    assert "(0 committed, 1 withheld" in report and "1 not run yet" in report
    assert (
        "Discarded for quota (stopped mid-run, re-run later): 2 (`generic/sales-zoho/1` ×2)."
        in report
    )
    assert "- `purpose_aware/sales-zoho/1`" in report and "personal profile URL" in report
    assert "jane-doe" not in report
    assert "## Not run yet\n\n- `generic/sales-zoho/1`" in report
    assert "| purpose_aware | sales-zoho | 0 | n/a |" in report


def test_report_without_a_manifest_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(SuiteError, match="manifest.json"):
        render_suite_report(tmp_path)


def test_eval_report_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from scout.__main__ import app

    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    h = Harness(tmp_path)
    suite = spec({"purpose_aware": {}})
    h.run(suite)
    results = h.results(suite)
    runner = CliRunner()
    shown = runner.invoke(app, ["eval", "report", str(results)])
    assert shown.exit_code == 0 and shown.stdout == render_suite_report(results)
    out = tmp_path / "report.md"
    out.write_text("kept", encoding="utf-8")
    refused = runner.invoke(app, ["eval", "report", str(results), "--out", str(out)])
    assert refused.exit_code == 1 and out.read_text(encoding="utf-8") == "kept"
    forced = runner.invoke(app, ["eval", "report", str(results), "--out", str(out), "--force"])
    assert forced.exit_code == 0 and out.read_text(encoding="utf-8") == shown.stdout
    missing = runner.invoke(app, ["eval", "report", str(tmp_path / "nope")])
    assert missing.exit_code == 1 and "manifest.json" in missing.output
