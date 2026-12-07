"""`scout eval score`: kappa, completeness, byte-stable and golden report (fakes only)."""

from __future__ import annotations

import os
import shutil
from datetime import date
from pathlib import Path

import pytest
import yaml

from scout.judge import JudgeRunner, append_jsonl
from scout.labels import labels_path, sample_claims
from scout.score_report import cohen_kappa, render_score_report
from scout.suite_briefs import open_suite
from tests.scoring_fixtures import (
    JUDGE,
    SPEC,
    FakeJudge,
    RouterFactory,
    judge_settings,
    ledger,
    support_verdict,
    write_suite,
)

GOLDEN = Path(__file__).parent / "fixtures" / "scoring" / "score_report.md"
TRUTH = {
    "company": "Zoho",
    "checked_on": date(2026, 11, 20),
    "facts": [
        {
            "id": "employees",
            "statement": "Zoho has about 18,000 employees.",
            "kind": "number",
            "match": {"value": 18000, "unit": "employees", "tolerance_pct": 10},
            "source_url": "https://example.com/zoho",
            "key": True,
        },
        {
            "id": "hq",
            "statement": "Zoho is headquartered in Chennai.",
            "kind": "text",
            "match": {"all_of": ["Chennai"]},
            "source_url": "https://example.com/zoho",
            "key": True,
        },
        {
            "id": "recruit",
            "statement": "Zoho sells Zoho Recruit.",
            "kind": "text",
            "match": {"all_of": ["Zoho Recruit"]},
            "source_url": "https://example.com/zoho",
            "key": True,
        },
    ],
}


# --- kappa ---------------------------------------------------------------------------------------


def test_kappa_matches_a_hand_computed_example() -> None:
    # 10 claims: 7 agreements. Human s/p/u = 5/3/2, judge s/p/u = 5/3/2.
    # p_o = 0.7; p_e = .5*.5 + .3*.3 + .2*.2 = 0.38; kappa = (0.7 - 0.38) / 0.62 = 0.516129...
    pairs = [("supported", "supported")] * 4 + [("partial", "partial")] * 2
    pairs += [("unsupported", "unsupported"), ("supported", "partial")]
    pairs += [("partial", "unsupported"), ("unsupported", "supported")]
    assert cohen_kappa(pairs) == pytest.approx(0.32 / 0.62)


def test_kappa_edge_cases() -> None:
    assert cohen_kappa([]) is None
    assert cohen_kappa([("supported", "supported")] * 3) is None  # chance agreement is 1
    assert cohen_kappa([("supported", "unsupported"), ("unsupported", "supported")]) == -1.0
    assert cohen_kappa([("supported", "supported"), ("partial", "partial")]) == 1.0


# --- report --------------------------------------------------------------------------------------


def build(root: Path) -> tuple[Path, Path, Path]:
    """A judged, partly labelled suite with one run missing; returns (suite, truth, labels)."""
    suite_dir = write_suite(
        root,
        skip=["generic/competitor-unstop/2"],
        statuses={"warm_purpose_aware/competitor-unstop/2": "failed"},
    )
    JudgeRunner(
        suite_dir,
        JUDGE,
        judge_settings(root),
        ledger=ledger(root),
        backend_factory=RouterFactory(FakeJudge(biased_goals=["Analyse Unstop."]).fake),
    ).run()
    truth_dir = root / "truth"
    truth_dir.mkdir()
    (truth_dir / "sales-zoho.yaml").write_text(yaml.safe_dump(TRUTH), encoding="utf-8")
    labels_dir = root / "labels"
    items = sample_claims(suite_dir, open_suite(suite_dir), 8, 7)
    for i, item in enumerate(items[:6]):
        verdict = support_verdict(item.claim_id)
        disagree = "supported" if verdict != "supported" else "unsupported"
        label = "skip" if i == 5 else (disagree if i == 0 else verdict)  # one disagreement
        record = {
            "run_id": item.run_id,
            "claim_id": item.claim_id,
            "claim_sha": item.claim_sha,
            "label": label,
            "seed": 7,
            "n": 8,
        }
        append_jsonl(labels_path(labels_dir, SPEC.id), record)
    return suite_dir, truth_dir, labels_dir


def _copy_shuffled(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True)
    for path in sorted(src.iterdir(), reverse=True):
        if path.is_dir():
            _copy_shuffled(path, dst / path.name)
        else:
            shutil.copyfile(path, dst / path.name)


def test_score_report_is_byte_stable_and_path_independent(tmp_path: Path) -> None:
    suite_dir, truth_dir, labels_dir = build(tmp_path / "a")
    first = render_score_report(suite_dir, truth_dir, labels_dir)
    assert render_score_report(suite_dir, truth_dir, labels_dir) == first
    moved = tmp_path / "elsewhere"
    _copy_shuffled(tmp_path / "a", moved)
    again = render_score_report(
        moved / suite_dir.relative_to(tmp_path / "a"), moved / "truth", moved / "labels"
    )
    assert again == first and str(tmp_path) not in first


def test_score_report_matches_the_golden_file(tmp_path: Path) -> None:
    suite_dir, truth_dir, labels_dir = build(tmp_path)
    text = render_score_report(suite_dir, truth_dir, labels_dir)
    if os.environ.get("SCOUT_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(text, encoding="utf-8", newline="\n")
    assert text == GOLDEN.read_text(encoding="utf-8")


def test_score_report_states_completeness_and_lists_missing_items(tmp_path: Path) -> None:
    suite_dir, truth_dir, labels_dir = build(tmp_path)
    report = render_score_report(suite_dir, truth_dir, labels_dir)
    assert "- Briefs: 10 saved of 11 runs finished (12 scheduled)." in report
    assert "- Claim support: 10 of 10 briefs judged." in report
    assert "6 of 8 orders judged; 3 of 4 scheduled pairs complete" in report
    labels = "- Human labels: 5 labelled of 8 sampled (seed 7), 1 skipped; 5 have a judge verdict."
    assert labels in report
    assert "- support `generic/competitor-unstop/2`: not run yet" in report
    assert "- support `warm_purpose_aware/competitor-unstop/2`: no brief (failed)" in report
    assert "- pairwise `competitor-unstop/2`: no brief for generic" in report
    assert "- recall `competitor-unstop`: no ground-truth file" in report
    assert "- labels: 2 of 8 sampled not answered" in report
    # Recall: 2 of 3 key facts (18k employees, Chennai; never "Zoho Recruit"). Support: T1
    # supported, S1C1 partial, S2C1 unsupported -> 33.3 % supported, 66.7 % with partial.
    row = "66.7 (66.7–66.7) | 33.3 (33.3–33.3) | 66.7 (66.7–66.7) | 2 |"
    assert f"| purpose_aware | sales-zoho | 2 | {row}" in report
    assert f"| generic | sales-zoho | 2 | {row}" in report
    assert "| purpose_aware | competitor-unstop | 2 | n/a | 33.3 (33.3–33.3)" in report
    # Pairwise: sales-zoho wins twice (both orders agree); Unstop's judge always says A -> ties.
    assert "| sales-zoho | 2 | 2 | 0 | 0 |" in report
    assert "| competitor-unstop | 1 | 0 | 1 | 0 |" in report
    assert "| all | 3 | 2 | 1 | 0 |" in report
    assert "| all | 5 | 80 |" in report


def test_score_report_totals_each_config_over_its_briefs(tmp_path: Path) -> None:
    suite_dir, truth_dir, labels_dir = build(tmp_path)
    report = render_score_report(suite_dir, truth_dir, labels_dir)
    # Every brief has three judged claims: T1 supported, S1C1 partial, S2C1 unsupported. Recall
    # is known for sales-zoho only (2 of 3 key facts); competitor-unstop has no ground truth.
    assert (
        "| purpose_aware | 4 | 66.7 (66.7–66.7) | 12 | 4 (33.3%) | 4 (33.3%) | 4 (33.3%) |"
        in report
    )
    assert "| generic | 3 | 66.7 (66.7–66.7) | 9 | 3 (33.3%) | 3 (33.3%) | 3 (33.3%) |" in report
    assert "| all | 10 | 66.7 (66.7–66.7) | 30 | 10 (33.3%) | 10 (33.3%) | 10 (33.3%) |" in report


def test_scores_of_a_suite_with_nothing_judged_yet(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    report = render_score_report(suite_dir, tmp_path / "no-truth", tmp_path / "no-labels")
    assert "- Claim support: 0 of 12 briefs judged." in report
    assert "- Judge: none yet." in report and "- labels: none collected yet" in report
    assert "| all | 0 | n/a | n/a |" in report
    assert "| purpose_aware | 4 | n/a | 0 | n/a | n/a | n/a |" in report


def test_eval_score_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from scout.__main__ import app

    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    suite_dir, truth_dir, labels_dir = build(tmp_path)
    base = ["eval", "score", str(suite_dir), "--truth-dir", str(truth_dir)]
    base += ["--labels-dir", str(labels_dir)]
    runner = CliRunner()
    shown = runner.invoke(app, base)
    assert shown.exit_code == 0 and shown.stdout == render_score_report(
        suite_dir, truth_dir, labels_dir
    )
    out = tmp_path / "scores.md"
    out.write_text("kept", encoding="utf-8")
    refused = runner.invoke(app, [*base, "--out", str(out)])
    assert refused.exit_code == 1 and out.read_text(encoding="utf-8") == "kept"
    forced = runner.invoke(app, [*base, "--out", str(out), "--force"])
    assert forced.exit_code == 0 and out.read_text(encoding="utf-8") == shown.stdout
    (truth_dir / "sales-zoho.yaml").write_text("company: [", encoding="utf-8")
    broken = runner.invoke(app, base)
    assert broken.exit_code == 1 and "sales-zoho.yaml" in broken.output
    missing = runner.invoke(app, ["eval", "score", str(tmp_path / "nope")])
    assert missing.exit_code == 1 and "manifest.json" in missing.output
