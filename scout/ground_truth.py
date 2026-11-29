"""Ground truth for the eval suite's tasks, and deterministic recall of key facts (no LLM).

One file per suite task, ``evals/ground_truth/<task-id>.yaml``::

    company: Zoho
    checked_on: 2026-11-29
    facts:
      - id: employees
        statement: Zoho has about 18,000 employees.
        kind: number
        match: {value: 18000, unit: employees, tolerance_pct: 10}
        source_url: https://example.com/about
        key: true
      - id: hq
        statement: Zoho is headquartered in Chennai.
        kind: text
        match: {all_of: [headquarter], any_of: [Chennai, Tamil Nadu]}
        source_url: https://example.com/about
        key: true

A ``number`` match has exactly one of ``value`` or ``values`` (a non-empty list, for sources that
disagree or a figure that changed). It matches a claim holding a quantity within ``tolerance_pct``
of any accepted value ("18,000", "18k" and "18 thousand" all read as 18000). With a currency or
"%" ``unit`` the quantity must carry that unit; any other unit is a word the claim must contain.

A ``text`` match has ``all_of``, ``any_of`` or both (non-blank keywords or phrases, case and
accent insensitive). It matches a claim containing every ``all_of`` keyword and, if ``any_of`` is
given, at least one ``any_of`` keyword.

Recall looks at every claim of a brief, never at section names: a generic brief uses other ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from scout.textutil import UNIT_ALIASES, canonical_unit, has_phrase, quantities

_STRICT_UNITS = frozenset(UNIT_ALIASES.values())  # currencies and "%": carried by the quantity


class TruthError(Exception):
    """A ground-truth file is missing or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class NumberMatch(_Strict):
    """One number (``value``) or several accepted ones (``values``), its unit and tolerance."""

    value: float | None = None
    values: list[float] | None = Field(default=None, min_length=1)
    unit: str | None = None
    tolerance_pct: float = Field(default=0.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _one_of_value_or_values(self) -> NumberMatch:
        if (self.value is None) == (self.values is None):
            raise ValueError("a number match needs exactly one of value or values")
        return self

    @property
    def targets(self) -> list[float]:
        """Every accepted value."""
        return [self.value] if self.value is not None else list(self.values or [])


class TextMatch(_Strict):
    """Keywords or phrases: every ``all_of`` one, and at least one ``any_of`` one if given."""

    all_of: list[str] | None = Field(default=None, min_length=1)
    any_of: list[str] | None = Field(default=None, min_length=1)

    @field_validator("all_of", "any_of")
    @classmethod
    def _not_blank(cls, keywords: list[str] | None) -> list[str] | None:
        if keywords is not None and any(not k.strip() for k in keywords):
            raise ValueError("keywords must not be blank")
        return keywords

    @model_validator(mode="after")
    def _some_keywords(self) -> TextMatch:
        if self.all_of is None and self.any_of is None:
            raise ValueError("a text match needs all_of, any_of or both")
        return self


class Fact(_Strict):
    """One checked fact about the company."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    statement: str = Field(min_length=1)
    kind: Literal["number", "text"]
    match: NumberMatch | TextMatch
    source_url: str = Field(pattern=r"^https?://\S+$")
    key: bool

    @model_validator(mode="after")
    def _match_fits_kind(self) -> Fact:
        expected = NumberMatch if self.kind == "number" else TextMatch
        if not isinstance(self.match, expected):
            raise ValueError(f"fact {self.id!r}: kind {self.kind} needs a {expected.__name__}")
        return self


class GroundTruth(_Strict):
    """The ground truth of one suite task."""

    company: str = Field(min_length=1)
    checked_on: date
    facts: list[Fact] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> GroundTruth:
        ids = [f.id for f in self.facts]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate fact ids: {duplicates}")
        return self

    @property
    def key_facts(self) -> list[Fact]:
        """The facts recall is measured on."""
        return [f for f in self.facts if f.key]


# --- loading -------------------------------------------------------------------------------------


def truth_path(truth_dir: Path, task_id: str) -> Path:
    """Where a task's ground truth lives."""
    return truth_dir / f"{task_id}.yaml"


def load_truth_file(path: Path) -> GroundTruth:
    """Parse and validate one ground-truth file."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return GroundTruth.model_validate(data)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise TruthError(f"{path.name}: {exc}") from exc


def load_truth(truth_dir: Path, task_ids: Iterable[str]) -> dict[str, GroundTruth]:
    """Ground truth of every task that has a file; an invalid file raises TruthError."""
    out: dict[str, GroundTruth] = {}
    for task_id in task_ids:
        path = truth_path(truth_dir, task_id)
        if path.is_file():
            out[task_id] = load_truth_file(path)
    return out


def check_truth(truth_dir: Path, task_ids: Sequence[str]) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the ground truth of these tasks.

    Errors: a task without a file, an invalid file, a file for no suite task. Warnings: a file
    with no key facts yet (recall is then n/a for that task).
    """
    errors: list[str] = []
    warnings: list[str] = []
    for task_id in task_ids:
        path = truth_path(truth_dir, task_id)
        if not path.is_file():
            errors.append(f"{task_id}: no {path.name}")
            continue
        try:
            truth = load_truth_file(path)
        except TruthError as exc:
            errors.append(str(exc))
            continue
        if not truth.key_facts:
            warnings.append(f"{task_id}: no key facts yet ({len(truth.facts)} facts)")
    known = set(task_ids)
    extra = sorted(p.stem for p in truth_dir.glob("*.yaml") if p.stem not in known)
    errors += [f"{name}.yaml: not a suite task" for name in extra]
    return errors, warnings


# --- matching ------------------------------------------------------------------------------------


def _number_matches(match: NumberMatch, claim: str) -> bool:
    unit = canonical_unit(match.unit)
    if unit is not None and unit not in _STRICT_UNITS and not has_phrase(claim, unit):
        return False
    for quantity in quantities(claim):
        if unit in _STRICT_UNITS and quantity.unit != unit:
            continue
        if any(_within(quantity.value, target, match.tolerance_pct) for target in match.targets):
            return True
    return False


def _within(found: float, target: float, tolerance_pct: float) -> bool:
    """Whether ``found`` is within ``tolerance_pct`` of ``target`` (relative to the target)."""
    # Relative to the true value (math.isclose would use the larger of the two); the epsilon
    # absorbs float noise such as 0.18 * 1e5 = 18000.000000000004.
    allowed = abs(target) * (tolerance_pct / 100.0 + 1e-9) + 1e-9
    return abs(found - target) <= allowed


def _text_matches(match: TextMatch, claim: str) -> bool:
    has_all = all(has_phrase(claim, keyword) for keyword in match.all_of or [])
    has_any = match.any_of is None or any(has_phrase(claim, k) for k in match.any_of)
    return has_all and has_any


def fact_matches(fact: Fact, claim: str) -> bool:
    """Whether one claim states this fact, by the fact's match rule."""
    if isinstance(fact.match, NumberMatch):
        return _number_matches(fact.match, claim)
    return _text_matches(fact.match, claim)


def matched_facts(facts: Iterable[Fact], claims: Sequence[str]) -> list[str]:
    """Ids of the facts that at least one claim states."""
    return [f.id for f in facts if any(fact_matches(f, c) for c in claims)]


def recall(truth: GroundTruth, claims: Sequence[str]) -> float | None:
    """Share of key facts stated by any claim (0..1); None when there are no key facts."""
    key = truth.key_facts
    if not key:
        return None
    return len(matched_facts(key, claims)) / len(key)
