"""Human claim labels (``scout eval label``): a blind, stratified, resumable sample.

A deterministic sample of claims is drawn from the suite's saved briefs, the same share from
every config (round robin, so a config with few claims leaves its share to the others), then
shuffled so configs interleave. Each claim is shown with its cited snippet(s) and source
domain(s) only: never a judge verdict, a config or a run id. Answers use the judge's scale
(s = supported, p = partial, u = unsupported), plus k = skip and q = quit. Every answer is
appended to ``evals/labels/<suite-id>/labels.jsonl`` at once, so quitting loses nothing and a
re-run continues with the next unlabelled claim.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scout.judge import append_jsonl, clip, read_jsonl
from scout.suite import Manifest
from scout.suite_briefs import domain, saved_briefs

LABELS_FILE = "labels.jsonl"
ANSWERS = {"s": "supported", "p": "partial", "u": "unsupported", "k": "skip"}
PROMPT = "[s]upported / [p]artial / [u]nsupported / s[k]ip / [q]uit"


@dataclass(frozen=True)
class LabelItem:
    """One claim to label; ``config`` is used for sampling only and is never shown."""

    run_id: str
    claim_id: str
    claim_sha: str
    config: str
    text: str
    sources: tuple[tuple[str, str], ...]  # (domain, snippet) per cited evidence

    @property
    def key(self) -> tuple[str, str, str]:
        """What a saved label refers to."""
        return (self.run_id, self.claim_id, self.claim_sha)


def labels_path(labels_dir: Path, suite_id: str) -> Path:
    """Where a suite's labels are saved."""
    return labels_dir / suite_id / LABELS_FILE


def _pools(suite_dir: Path, manifest: Manifest) -> dict[str, list[LabelItem]]:
    """Every claim of every saved brief, per config, in a stable order."""
    pools: dict[str, list[LabelItem]] = {name: [] for name in manifest.spec.configs}
    for saved in saved_briefs(suite_dir, manifest).values():
        for claim in saved.claims():
            sources = tuple(
                (domain(e.source_url), clip(e.snippet, 600)) for e in saved.cited(claim)
            )
            pools[saved.key.config].append(
                LabelItem(saved.run_id, claim.id, claim.sha, saved.key.config, claim.text, sources)
            )
    for items in pools.values():
        items.sort(key=lambda i: (i.run_id, i.claim_id))
    return pools


def sample_claims(suite_dir: Path, manifest: Manifest, n: int, seed: int) -> list[LabelItem]:
    """A deterministic sample of ``n`` claims, stratified across configs, then interleaved."""
    rng = random.Random(seed)
    pools = _pools(suite_dir, manifest)
    for name in manifest.spec.configs:  # config order, so the draws do not depend on dict order
        rng.shuffle(pools[name])
    picked: list[LabelItem] = []
    while len(picked) < n and any(pools.values()):
        for name in manifest.spec.configs:
            if pools[name] and len(picked) < n:
                picked.append(pools[name].pop())
    rng.shuffle(picked)
    return picked


def render_item(item: LabelItem, position: int, total: int) -> str:
    """What the labeller sees: the claim and its cited snippets with their domains, nothing else."""
    lines = [f"Claim {position} of {total}", "", f"  {item.text}", ""]
    if not item.sources:
        lines.append("  (cites no evidence)")
    for source_domain, snippet in item.sources:
        lines += [f"  Snippet ({source_domain}):", f"    {snippet}", ""]
    return "\n".join(lines).rstrip() + "\n"


def done_keys(path: Path) -> set[tuple[str, str, str]]:
    """Claims already labelled (or skipped) in a labels file."""
    return {(r["run_id"], r["claim_id"], r["claim_sha"]) for r in read_jsonl(path)}


def label_loop(
    items: Sequence[LabelItem],
    path: Path,
    ask: Callable[[str], str],
    show: Callable[[str], None],
    seed: int,
) -> int:
    """Ask for a label for every claim not labelled yet; returns how many were saved.

    ``ask`` returns the answer typed for a prompt; ``show`` displays text. Stops at "q" (or an
    empty answer stream, which ``ask`` signals by raising EOFError).
    """
    done = done_keys(path)
    saved = 0
    for position, item in enumerate(items, 1):
        if item.key in done:
            continue
        show(render_item(item, position, len(items)))
        while True:
            try:
                answer = ask(PROMPT).strip().lower()
            except EOFError:
                return saved
            if answer == "q":
                return saved
            if answer in ANSWERS:
                break
            show("Please type s, p, u, k or q.")
        record: dict[str, Any] = {
            "run_id": item.run_id,
            "claim_id": item.claim_id,
            "claim_sha": item.claim_sha,
            "label": ANSWERS[answer],
            "seed": seed,
            "n": len(items),
        }
        append_jsonl(path, record)
        saved += 1
    return saved
