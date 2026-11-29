"""The briefs a suite saved: claims and the evidence they cite, read from committed traces.

Everything scoring needs comes from each run's ``run_finished`` event (``brief`` and
``evidence``), never from ``report.md``, which names the run id and the purpose.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from scout.events import load_trace
from scout.schemas import Brief, Evidence
from scout.suite import MANIFEST_FILE, Manifest, ManifestEntry, RunKey, SuiteError, load_manifest


def text_sha(text: str) -> str:
    """Short sha256 of a text, to tie a label or verdict to the exact claim wording."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def domain(url: str) -> str:
    """Host of a URL without ``www.``."""
    host = url.split("://", 1)[-1].split("/", 1)[0].lower()
    return host.removeprefix("www.")


@dataclass(frozen=True)
class ClaimItem:
    """One claim of a brief: ``T<n>`` for a takeaway, ``S<s>C<c>`` for a section claim."""

    id: str
    text: str
    evidence_ids: tuple[str, ...]

    @property
    def sha(self) -> str:
        """Hash of the claim text."""
        return text_sha(self.text)


@dataclass(frozen=True)
class SavedBrief:
    """A committed run's brief, its claims and its evidence ledger."""

    key: RunKey
    run_id: str
    goal: str
    brief: Brief
    evidence: dict[str, Evidence]

    def claims(self) -> list[ClaimItem]:
        """Every claim: takeaways first, then section by section (titles are not used)."""
        items = [
            ClaimItem(f"T{i + 1}", c.text, tuple(c.evidence_ids))
            for i, c in enumerate(self.brief.summary)
        ]
        for si, section in enumerate(self.brief.sections):
            items += [
                ClaimItem(f"S{si + 1}C{ci + 1}", c.text, tuple(c.evidence_ids))
                for ci, c in enumerate(section.claims)
            ]
        return items

    def cited(self, claim: ClaimItem) -> list[Evidence]:
        """The evidence a claim cites that exists in the ledger, in citation order."""
        return [self.evidence[i] for i in dict.fromkeys(claim.evidence_ids) if i in self.evidence]


def _finished(trace: Path) -> dict[str, Any] | None:
    for event in reversed(load_trace(trace)):
        if event.type == "run_finished":
            return event.payload
    return None


def load_brief(suite_dir: Path, key: RunKey, entry: ManifestEntry, goal: str) -> SavedBrief | None:
    """The run's brief, or None (withheld, failed, no trace, or no brief in it)."""
    trace = suite_dir / key.key / "trace.jsonl"
    if entry.status != "ok" or not trace.is_file():
        return None
    payload = _finished(trace)
    if not payload or not payload.get("brief"):
        return None
    try:
        brief = Brief.model_validate(payload["brief"])
        evidence = [Evidence.model_validate(e) for e in payload.get("evidence") or []]
    except ValidationError:
        return None
    return SavedBrief(key, entry.run_id, goal, brief, {e.id: e for e in evidence})


def open_suite(suite_dir: Path) -> Manifest:
    """The manifest of a suite results directory; SuiteError if there is none."""
    manifest = load_manifest(suite_dir / MANIFEST_FILE)
    if manifest is None:
        raise SuiteError(f"no {MANIFEST_FILE} in {suite_dir}")
    return manifest


def saved_briefs(suite_dir: Path, manifest: Manifest) -> dict[str, SavedBrief]:
    """Every loadable brief of the suite, by run key, in schedule order."""
    out: dict[str, SavedBrief] = {}
    for key in manifest.spec.schedule():
        entry = manifest.runs.get(key.key)
        if entry is None:
            continue
        brief = load_brief(suite_dir, key, entry, manifest.spec.task(key.task).goal)
        if brief is not None:
            out[key.key] = brief
    return out
