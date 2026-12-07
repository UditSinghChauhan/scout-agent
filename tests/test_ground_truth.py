"""Ground truth: strict schema, `eval truth --check`, number and text matching, recall."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from scout.agent.verifier import numbers_in
from scout.config import REPO_ROOT
from scout.ground_truth import (
    Fact,
    GroundTruth,
    TruthError,
    check_truth,
    fact_matches,
    load_truth,
    recall,
)
from scout.suite import load_suite
from scout.textutil import Quantity, fold, has_phrase, quantities

TRUTH_DIR = REPO_ROOT / "evals" / "ground_truth"


def number_fact(value: float, unit: str | None = None, tol: float = 0.0, key: bool = True) -> Fact:
    return Fact.model_validate(
        {
            "id": "n",
            "statement": "s",
            "kind": "number",
            "match": {"value": value, "unit": unit, "tolerance_pct": tol},
            "source_url": "https://example.com/a",
            "key": key,
        }
    )


def text_fact(*keywords: str, fact_id: str = "t", key: bool = True) -> Fact:
    return Fact.model_validate(
        {
            "id": fact_id,
            "statement": "s",
            "kind": "text",
            "match": {"all_of": list(keywords)},
            "source_url": "https://example.com/a",
            "key": key,
        }
    )


# --- quantities ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Zoho has 18,000 employees.", [Quantity(18000)]),
        ("about 18k staff", [Quantity(18000)]),
        ("over 18 thousand people", [Quantity(18000)]),
        ("0.18 lakh", [Quantity(18000)]),
        ("1.8 lakh", [Quantity(180000)]),
        ("₹500 crore round", [Quantity(5e9, "inr")]),
        ("Rs. 500 cr", [Quantity(5e9, "inr")]),
        ("revenue of $1.2bn", [Quantity(1.2e9, "usd")]),
        ("USD 596 million", [Quantity(596e6, "usd")]),
        ("596 million dollars", [Quantity(596e6, "usd")]),
        ("grew 40%", [Quantity(40, "%")]),
        ("grew 40 per cent", [Quantity(40, "%")]),
        ("cites E12 and E3 only", []),
        ("in Q3 of FY2024", []),
        ("5 months later", [Quantity(5)]),
        ("3.5 and 2026", [Quantity(3.5), Quantity(2026)]),
    ],
)
def test_quantities_read_scales_units_and_separators(text: str, expected: list[Quantity]) -> None:
    got = quantities(text)
    assert [q.unit for q in got] == [q.unit for q in expected]
    assert [q.value for q in got] == pytest.approx([q.value for q in expected])


def _plain(q: Quantity) -> str:
    return str(int(q.value)) if q.value.is_integer() else repr(q.value)


@pytest.mark.parametrize("text", ["1,200", "3.5", "2026", "18,000", "40%", "1,200 and 3.5 in 2026"])
def test_quantities_agree_with_the_verifier_on_plain_numbers(text: str) -> None:
    assert {_plain(q) for q in quantities(text)} == numbers_in(text)


def test_fold_and_phrases_ignore_case_accents_and_plurals() -> None:
    assert fold("Zoho CAFÉ Señor") == "zoho cafe senor"
    assert has_phrase("Runs a hiring challenges platform", "hiring challenge")
    assert has_phrase("Headquartered in Chennai, India", "chennai")
    assert not has_phrase("Chennai-based", "chen")  # whole words only
    assert not has_phrase("anything", "  ")


# --- matching ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "claim",
    ["Zoho employs 18,000 people.", "Zoho has 18k employees.", "18 thousand staff work at Zoho."],
)
def test_number_facts_accept_every_spelling(claim: str) -> None:
    assert fact_matches(number_fact(18000), claim)


@pytest.mark.parametrize(
    "claim",
    [
        "Zoho employs 1,800 people.",  # a separator in the wrong place
        "Zoho employs 180,000 people.",
        "Zoho was founded in 2018.",  # a year is not 18k
        "Zoho has 18 offices.",
        "No numbers here.",
    ],
)
def test_number_near_misses_fail(claim: str) -> None:
    assert not fact_matches(number_fact(18000), claim)


def test_number_tolerance_edges() -> None:
    fact = number_fact(18000, tol=10)
    assert fact_matches(fact, "about 16,200 people") and fact_matches(fact, "about 19,800 people")
    assert not fact_matches(fact, "about 16,100 people")
    assert not fact_matches(fact, "about 19,900 people")


def test_units_must_be_carried() -> None:
    assert fact_matches(number_fact(18000, "employees"), "Zoho has 18k employees")
    assert fact_matches(number_fact(18000, "employee"), "Zoho has 18k employees")
    assert not fact_matches(number_fact(18000, "employees"), "Zoho has 18k customers")
    revenue = number_fact(1.2e9, "usd")
    assert fact_matches(revenue, "revenue was $1.2bn")
    assert fact_matches(number_fact(1.2e9, "$"), "revenue was USD 1.2 billion")
    assert not fact_matches(revenue, "revenue was ₹1.2bn")  # a currency mismatch
    assert not fact_matches(revenue, "revenue was 1.2bn")  # no currency on the number
    assert fact_matches(number_fact(40, "%"), "grew 40% last year")
    assert not fact_matches(number_fact(40, "%"), "grew by 40 customers")


def fact_with(kind: str, match: dict[str, Any]) -> Fact:
    return Fact.model_validate(
        {
            "id": "f",
            "statement": "s",
            "kind": kind,
            "match": match,
            "source_url": "https://example.com/a",
            "key": True,
        }
    )


def test_any_of_alone_needs_one_keyword() -> None:
    fact = fact_with("text", {"any_of": ["Chennai", "Tamil Nadu"]})
    assert fact_matches(fact, "Its HQ is in Chennai.")
    assert fact_matches(fact, "Based in TAMIL NADU, India.")
    assert not fact_matches(fact, "Based in Austin.")
    assert not fact_matches(fact, "Based in Tamil country.")  # a phrase is matched whole


def test_all_of_and_any_of_together() -> None:
    fact = fact_with("text", {"all_of": ["headquarters"], "any_of": ["Chennai", "Tamil Nadu"]})
    assert fact_matches(fact, "Headquarters: Chennai.")
    assert fact_matches(fact, "Its headquarters are in Tamil Nadu.")
    assert not fact_matches(fact, "An office in Chennai.")  # all_of missing
    assert not fact_matches(fact, "Its headquarters are in Austin.")  # no any_of keyword


def test_values_match_on_any_listed_item() -> None:
    fact = fact_with("number", {"values": [15000, 18000], "unit": "employees"})
    assert fact_matches(fact, "Zoho has 18k employees.")  # the second value
    assert fact_matches(fact, "Zoho has 15,000 employees.")
    assert not fact_matches(fact, "Zoho has 16,500 employees.")
    tolerant = fact_with("number", {"values": [15000, 18000], "tolerance_pct": 5})
    assert fact_matches(tolerant, "about 18,800 staff")  # within 5% of the second value only
    assert not fact_matches(tolerant, "about 19,000 staff")


@pytest.mark.parametrize(
    "kind, match, message",
    [
        ("text", {}, "needs all_of, any_of or both"),
        ("text", {"any_of": ["ok", "  "]}, "must not be blank"),
        ("text", {"any_of": []}, "any_of"),
        ("number", {"value": 1, "values": [1, 2]}, "exactly one of value or values"),
        ("number", {"unit": "employees"}, "exactly one of value or values"),
        ("number", {"values": []}, "values"),
    ],
)
def test_match_rules_need_a_valid_choice(kind: str, match: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        fact_with(kind, match)


def test_text_facts_need_every_keyword() -> None:
    fact = text_fact("Chennai", "headquarters")
    assert fact_matches(fact, "Its HEADQUARTERS are in chennai, India.")
    assert not fact_matches(fact, "It has an office in Chennai.")
    assert fact_matches(text_fact("Sao Paulo"), "An office in São Paulo.")


# --- recall --------------------------------------------------------------------------------------

TRUTH = GroundTruth.model_validate(
    {
        "company": "Zoho",
        "checked_on": "2026-11-29",
        "facts": [
            number_fact(18000).model_dump(),
            text_fact("Chennai", fact_id="hq").model_dump(),
            text_fact("Austin", fact_id="us", key=False).model_dump(),
        ],
    },
    strict=False,
)


def test_recall_counts_key_facts_in_any_claim() -> None:
    assert recall(TRUTH, ["Zoho has 18k employees.", "Offices in Austin."]) == 0.5
    assert recall(TRUTH, ["Zoho has 18k employees in Chennai."]) == 1.0
    assert recall(TRUTH, []) == 0.0
    empty = GroundTruth(company="Zoho", checked_on=TRUTH.checked_on)
    assert recall(empty, ["anything"]) is None


def test_recall_ignores_section_names() -> None:
    claims = ["Zoho has 18k employees.", "HQ is Chennai."]
    purpose = {"Snapshot": claims[:1], "Pitch angle": claims[1:]}
    generic = {"Overview": claims[1:], "Key takeaways": claims[:1]}
    flat = [c for section in (purpose, generic) for cs in section.values() for c in cs]
    assert recall(TRUTH, [c for cs in purpose.values() for c in cs]) == 1.0
    assert recall(TRUTH, [c for cs in generic.values() for c in cs]) == 1.0
    assert recall(TRUTH, flat) == 1.0


# --- schema and check ----------------------------------------------------------------------------

GOOD: dict[str, Any] = {
    "company": "Zoho",
    "checked_on": date(2026, 11, 29),  # YAML writes it unquoted, so it loads back as a date
    "facts": [
        {
            "id": "employees",
            "statement": "s",
            "kind": "number",
            "match": {"value": 18000, "unit": "employees", "tolerance_pct": 10},
            "source_url": "https://example.com/a",
            "key": True,
        }
    ],
}


def _write(tmp_path: Path, name: str, data: Any) -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(extra=1), "extra"),
        (lambda d: d["facts"][0].update(note="x"), "note"),
        (lambda d: d["facts"][0].update(kind="text"), "needs a TextMatch"),
        (lambda d: d["facts"][0].update(key="yes"), "key"),
        (lambda d: d["facts"][0].update(source_url="example.com"), "source_url"),
        (lambda d: d["facts"][0]["match"].update(tolerance_pct=150), "tolerance_pct"),
        (lambda d: d["facts"].append(dict(d["facts"][0])), "duplicate fact ids"),
        (lambda d: d.update(checked_on="last week"), "checked_on"),
    ],
)
def test_strict_schema_rejects_bad_files(tmp_path: Path, change: Any, message: str) -> None:
    data = yaml.safe_load(yaml.safe_dump(GOOD))
    change(data)
    with pytest.raises(TruthError, match=message):
        load_truth(tmp_path, [_write(tmp_path, "t", data).stem])


def test_a_good_file_loads(tmp_path: Path) -> None:
    _write(tmp_path, "t", GOOD)
    truth = load_truth(tmp_path, ["t", "missing"])
    assert list(truth) == ["t"] and truth["t"].key_facts[0].id == "employees"


def test_text_match_rejects_blank_keywords() -> None:
    with pytest.raises(ValidationError):
        text_fact("ok", " ")


def test_shipped_ground_truth_passes_the_check() -> None:
    tasks = [t.id for t in load_suite(REPO_ROOT / "evals" / "suite.yaml").tasks]
    assert tasks == ["sales-zoho", "competitor-unstop", "interview-freshworks"]
    assert sorted(p.name for p in TRUTH_DIR.glob("*.yaml")) == [
        "competitor-unstop.yaml",
        "interview-freshworks.yaml",
        "sales-zoho.yaml",
    ]
    errors, warnings = check_truth(TRUTH_DIR, tasks)
    assert errors == []
    assert warnings == []
    truth = load_truth(TRUTH_DIR, tasks)
    assert {k: (len(v.facts), len(v.key_facts)) for k, v in truth.items()} == {
        "sales-zoho": (14, 9),
        "competitor-unstop": (14, 10),
        "interview-freshworks": (14, 9),
    }


def test_check_reports_missing_invalid_and_stray_files(tmp_path: Path) -> None:
    _write(tmp_path, "a", GOOD)
    _write(tmp_path, "b", "company: [unclosed")
    _write(tmp_path, "stray", GOOD)
    errors, warnings = check_truth(tmp_path, ["a", "b", "c"])
    assert warnings == []
    assert any(e.startswith("b.yaml") for e in errors)
    assert "c: no c.yaml" in errors and "stray.yaml: not a suite task" in errors


def test_check_warns_when_a_file_has_no_key_facts(tmp_path: Path) -> None:
    _write(tmp_path, "a", {**GOOD, "facts": []})
    errors, warnings = check_truth(tmp_path, ["a"])
    assert errors == []
    assert warnings == ["a: no key facts yet (0 facts)"]


def test_eval_truth_check_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from scout.__main__ import app

    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    runner = CliRunner()
    shipped = runner.invoke(app, ["eval", "truth", "--check"])
    assert shipped.exit_code == 0, shipped.output
    assert "Ground truth OK for 3 tasks (0 warnings)." in shipped.output
    assert "no key facts yet" not in shipped.output

    warn_dir = tmp_path / "warn"
    warn_dir.mkdir()
    for task_id in ("sales-zoho", "competitor-unstop", "interview-freshworks"):
        _write(warn_dir, task_id, GOOD if task_id != "sales-zoho" else {**GOOD, "facts": []})
    warned = runner.invoke(app, ["eval", "truth", "--check", "--dir", str(warn_dir)])
    assert warned.exit_code == 0, warned.output
    assert "warning: sales-zoho: no key facts yet (0 facts)" in warned.output
    assert "Ground truth OK for 3 tasks (1 warnings)." in warned.output

    _write(tmp_path, "sales-zoho", GOOD)
    broken = runner.invoke(app, ["eval", "truth", "--check", "--dir", str(tmp_path)])
    assert broken.exit_code == 1 and "competitor-unstop: no competitor-unstop.yaml" in broken.output
    bare = runner.invoke(app, ["eval", "truth"])
    assert bare.exit_code != 0
