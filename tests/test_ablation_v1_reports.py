"""The committed ablation-v1 reports are exactly what the committed suite files regenerate."""

from __future__ import annotations

from scout.config import REPO_ROOT
from scout.score_report import render_score_report
from scout.suite_report import render_suite_report

SUITE = REPO_ROOT / "examples" / "evals" / "ablation-v1"
EVALS = REPO_ROOT / "evals"


def test_ablation_v1_report_regenerates_byte_for_byte() -> None:
    """evals/ablation-v1-report.md is what `eval report` renders from the committed runs."""
    committed = (EVALS / "ablation-v1-report.md").read_bytes()
    assert render_suite_report(SUITE).encode("utf-8") == committed


def test_ablation_v1_scores_regenerate_byte_for_byte() -> None:
    """evals/ablation-v1-scores.md is what `eval score` renders from runs, scores, truth, labels."""
    text = render_score_report(SUITE, EVALS / "ground_truth", EVALS / "labels")
    assert text.encode("utf-8") == (EVALS / "ablation-v1-scores.md").read_bytes()


def test_ablation_v1_is_complete_for_reps_1_and_2() -> None:
    """The release publishes all 30 rep-1/2 runs, every one judged and the label sample full."""
    scores = (EVALS / "ablation-v1-scores.md").read_text(encoding="utf-8")
    assert "- Briefs: 30 saved of 30 runs finished (42 scheduled)." in scores
    assert "- Claim support: 30 of 30 briefs judged." in scores
    assert "12 of 18 orders judged; 6 of 9 scheduled pairs complete (both orders)." in scores
    assert "- Human labels: 40 labelled of 40 sampled (seed 7), 0 skipped" in scores
