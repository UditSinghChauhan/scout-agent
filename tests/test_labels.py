"""Human labels: deterministic stratified sample, blind display, resume, skip and quit."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from scout.judge import read_jsonl
from scout.labels import label_loop, labels_path, render_item, sample_claims
from scout.suite_briefs import open_suite
from tests.scoring_fixtures import SPEC, run_id, write_suite


def _sample(tmp_path: Path, n: int, seed: int) -> list:
    suite_dir = write_suite(tmp_path)
    return sample_claims(suite_dir, open_suite(suite_dir), n, seed)


def test_sampling_is_deterministic_and_seeded(tmp_path: Path) -> None:
    first = _sample(tmp_path / "a", 9, 7)
    assert [i.key for i in first] == [i.key for i in _sample(tmp_path / "b", 9, 7)]
    assert [i.key for i in first] != [i.key for i in _sample(tmp_path / "c", 9, 8)]
    assert len({i.key for i in first}) == 9


def test_sampling_is_stratified_across_configs(tmp_path: Path) -> None:
    items = _sample(tmp_path, 9, 7)
    assert Counter(i.config for i in items) == {c: 3 for c in SPEC.configs}
    # More than the configs share: the round robin takes every claim before repeating none.
    everything = _sample(tmp_path / "all", 1_000, 7)
    assert len(everything) == 36 and len({i.key for i in everything}) == 36
    # A config with fewer claims leaves its share to the others.
    suite_dir = write_suite(
        tmp_path / "few", skip=[k.key for k in SPEC.schedule() if k.config == "generic"][1:]
    )
    few = sample_claims(suite_dir, open_suite(suite_dir), 12, 7)
    counts = Counter(i.config for i in few)
    assert counts["generic"] == 3 and len(few) == 12


def test_display_is_blind(tmp_path: Path) -> None:
    for item in _sample(tmp_path, 36, 7):
        shown = render_item(item, 1, 36)
        assert item.text in shown
        assert item.run_id not in shown and item.claim_id not in shown
        assert not any(config in shown for config in SPEC.configs)
        assert "supported" not in shown.replace("unsupported", "")  # no verdict
        for source_domain, _snippet in item.sources:
            assert source_domain in shown and "https://" not in shown


def _answers(*values: str) -> Iterator[str]:
    yield from values
    raise EOFError


def test_labels_are_saved_resumed_skipped_and_quit(tmp_path: Path) -> None:
    items = _sample(tmp_path, 5, 7)
    path = labels_path(tmp_path / "labels", SPEC.id)
    shown: list[str] = []
    answers = _answers("s", "x", "p", "q")
    saved = label_loop(items, path, lambda _p: next(answers), shown.append, seed=7)
    assert saved == 2 and "Please type s, p, u, k or q." in shown
    records = read_jsonl(path)
    assert [r["label"] for r in records] == ["supported", "partial"]
    assert records[0]["run_id"] == items[0].run_id and records[0]["n"] == 5
    # Resume: the two labelled claims are not shown again; skip is saved, EOF stops cleanly.
    shown.clear()
    answers = _answers("k", "u")
    assert label_loop(items, path, lambda _p: next(answers), shown.append, seed=7) == 2
    assert not any(items[0].text in s and "Claim 1 of" in s for s in shown)
    assert [r["label"] for r in read_jsonl(path)] == ["supported", "partial", "skip", "unsupported"]
    answers = _answers("s", "s", "s")
    assert label_loop(items, path, lambda _p: next(answers), shown.append, seed=7) == 1
    assert label_loop(items, path, lambda _p: pytest.fail("all done"), shown.append, seed=7) == 0


def test_eval_label_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from scout.__main__ import app

    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    suite_dir = write_suite(tmp_path)
    labels = tmp_path / "labels"
    args = ["eval", "label", str(suite_dir), "--n", "4", "--seed", "7", "--labels-dir", str(labels)]
    result = CliRunner().invoke(app, args, input="s\nu\nq\n")
    assert result.exit_code == 0, result.output
    assert "Saved 2 labels" in result.output
    assert run_id("purpose_aware", "sales-zoho", 1) not in result.output
    assert not any(config in result.output for config in SPEC.configs)
    assert len(read_jsonl(labels / SPEC.id / "labels.jsonl")) == 2
