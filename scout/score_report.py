"""Deterministic Markdown score report of an eval suite (``scout eval score <suite-dir>``).

Offline: built from the suite's saved briefs, the judge results in ``<suite-dir>/scores/``, the
ground truth in ``evals/ground_truth/`` and the human labels in ``evals/labels/<suite-id>/``. No
LLM call, no key, no quota. Rows follow the suite's schedule order, numbers have fixed formatting,
and there are no timestamps or absolute paths, so the same inputs always render the same bytes.
Every input's completeness is stated up front and every missing item is listed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scout.config import JUDGE_SNIPPET_CHARS, PAIRWISE_CONFIGS
from scout.ground_truth import GroundTruth, load_truth, recall, truth_path
from scout.judge import (
    JUDGEMENTS_FILE,
    PAIRWISE_FILE,
    VERDICTS,
    Outcome,
    combine,
    pairs,
    read_jsonl,
    scores_dir,
)
from scout.labels import labels_path
from scout.suite import Manifest
from scout.suite_briefs import SavedBrief, open_suite, saved_briefs
from scout.suite_report import number, spread, table


def cohen_kappa(
    ratings: Sequence[tuple[str, str]], categories: Sequence[str] = VERDICTS
) -> float | None:
    """Cohen's kappa of two raters over the same items; None when n = 0 or chance agreement is 1."""
    n = len(ratings)
    if n == 0:
        return None
    observed = sum(a == b for a, b in ratings) / n
    first, second = Counter(a for a, _ in ratings), Counter(b for _, b in ratings)
    expected = sum((first[c] / n) * (second[c] / n) for c in categories)
    if expected >= 1.0 - 1e-12:
        return None
    return (observed - expected) / (1.0 - expected)


def percent(part: int, whole: int) -> float | None:
    """``part / whole`` in percent to one decimal, None when ``whole`` is 0."""
    return None if whole == 0 else round(100.0 * part / whole, 1)


def _kappa_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


# --- inputs --------------------------------------------------------------------------------------


@dataclass
class Inputs:
    """Everything the report is built from."""

    manifest: Manifest
    briefs: dict[str, SavedBrief]
    support: dict[str, dict[str, Any]]  # run_id -> latest claim-support judgement
    orders: dict[tuple[str, int, int], dict[str, Any]]  # (task, rep, order) -> latest judgement
    truth: dict[str, GroundTruth]
    truth_files: dict[str, bool]
    labels: list[dict[str, Any]]
    labels_name: str


def _latest_orders(path: Path, briefs: dict[str, SavedBrief]) -> dict[Any, Any]:
    """The last judgement of each pair order whose run ids match the current briefs."""
    pa, gen = PAIRWISE_CONFIGS
    out: dict[tuple[str, int, int], dict[str, Any]] = {}
    for record in read_jsonl(path):
        first = briefs.get(f"{pa}/{record['task']}/{record['rep']}")
        second = briefs.get(f"{gen}/{record['task']}/{record['rep']}")
        if first is None or second is None:
            continue
        if (record["purpose_aware_run_id"], record["generic_run_id"]) == (
            first.run_id,
            second.run_id,
        ):
            out[(record["task"], int(record["rep"]), int(record["order"]))] = record
    return out


def load_inputs(suite_dir: Path, truth_dir: Path, labels_dir: Path) -> Inputs:
    """Read the suite, its judge results, ground truth and labels."""
    manifest = open_suite(suite_dir)
    briefs = saved_briefs(suite_dir, manifest)
    scores = scores_dir(suite_dir)
    support = {r["run_id"]: r for r in read_jsonl(scores / JUDGEMENTS_FILE)}  # the last one wins
    orders = _latest_orders(scores / PAIRWISE_FILE, briefs)
    task_ids = [t.id for t in manifest.spec.tasks]
    path = labels_path(labels_dir, manifest.suite)
    return Inputs(
        manifest=manifest,
        briefs=briefs,
        support=support,
        orders=orders,
        truth=load_truth(truth_dir, task_ids),
        truth_files={t: truth_path(truth_dir, t).is_file() for t in task_ids},
        labels=read_jsonl(path),
        labels_name=f"evals/labels/{manifest.suite}/{path.name}",
    )


# --- per-run numbers -----------------------------------------------------------------------------


def _support_rates(record: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """(supported %, supported-or-partial %) of one judgement."""
    if record is None:
        return None, None
    verdicts = Counter(v["verdict"] for v in record["verdicts"])
    total = sum(verdicts.values())
    return (
        percent(verdicts["supported"], total),
        percent(verdicts["supported"] + verdicts["partial"], total),
    )


def _recall(data: Inputs, brief: SavedBrief) -> float | None:
    truth = data.truth.get(brief.key.task)
    if truth is None:
        return None
    value = recall(truth, [c.text for c in brief.claims()])
    return None if value is None else round(100.0 * value, 1)


def _pair_outcome(data: Inputs, task: str, rep: int) -> Outcome | None:
    first, second = data.orders.get((task, rep, 1)), data.orders.get((task, rep, 2))
    if first is None or second is None:
        return None
    return combine(first["winner"], second["winner"])


# --- sections ------------------------------------------------------------------------------------


def _labels_summary(data: Inputs) -> tuple[list[dict[str, Any]], int, list[int]]:
    """(non-skip labels, skipped count, seeds) of the labels file."""
    labelled = [r for r in data.labels if r["label"] != "skip"]
    skipped = len(data.labels) - len(labelled)
    seeds = sorted({int(r["seed"]) for r in data.labels})
    return labelled, skipped, seeds


def _agreement_pairs(data: Inputs) -> list[tuple[str, str, str]]:
    """(config, human label, judge verdict) for every labelled claim the judge also scored."""
    verdicts = {
        (record["run_id"], v["id"], v["claim_sha"]): v["verdict"]
        for record in data.support.values()
        for v in record["verdicts"]
    }
    configs = {e.run_id: e.config for e in data.manifest.runs.values()}
    out = []
    labelled, _skipped, _seeds = _labels_summary(data)
    for label in labelled:
        key = (label["run_id"], label["claim_id"], label["claim_sha"])
        if key in verdicts:
            out.append((configs.get(label["run_id"], "?"), label["label"], verdicts[key]))
    return out


def _header(data: Inputs) -> list[str]:
    spec, manifest = data.manifest.spec, data.manifest
    scheduled = pairs(manifest)
    judged_briefs = sum(b.run_id in data.support for b in data.briefs.values())
    complete_pairs = sum(_pair_outcome(data, t, r) is not None for t, r in scheduled)
    labelled, skipped, seeds = _labels_summary(data)
    sampled = max((int(r["n"]) for r in data.labels), default=0)
    with_verdict = len(_agreement_pairs(data))
    judges = sorted({r["judge_model"] for r in data.support.values()})
    judges += sorted({r["judge_model"] for r in data.orders.values()} - set(judges))
    shas = sorted(
        {r["prompt_sha"] for r in data.support.values()}
        | {r["prompt_sha"] for r in data.orders.values()}
    )
    lines = [
        f"# Scores of eval suite `{spec.id}`",
        "",
        f"Generated by `python -m scout eval score examples/evals/{spec.id}` from the suite's "
        "saved briefs, the judge results in `scores/`, `evals/ground_truth/` and "
        f"`{data.labels_name}`. Recall is deterministic (no LLM); claim support and the "
        "pairwise comparison come from an LLM judge.",
        "",
        "## Completeness",
        "",
        f"- Briefs: {len(data.briefs)} saved of {len(manifest.runs)} runs finished "
        f"({len(spec.schedule())} scheduled).",
        f"- Claim support: {judged_briefs} of {len(data.briefs)} briefs judged.",
        f"- Pairwise (`{PAIRWISE_CONFIGS[0]}` vs `{PAIRWISE_CONFIGS[1]}`): {len(data.orders)} of "
        f"{2 * len(scheduled)} orders judged; {complete_pairs} of {len(scheduled)} scheduled "
        "pairs complete (both orders).",
        f"- Human labels: {len(labelled)} labelled of {sampled} sampled"
        + (f" (seed {', '.join(map(str, seeds))})" if seeds else "")
        + f", {skipped} skipped; {with_verdict} have a judge verdict.",
        "- Judge: "
        + (", ".join(f"`{j}`" for j in judges) or "none yet")
        + (f" (prompt fingerprints {', '.join(f'`{s}`' for s in shas)})" if shas else "")
        + ".",
        "- Ground truth:",
    ]
    for task in spec.tasks:
        truth = data.truth.get(task.id)
        if truth is None:
            lines.append(f"  - `{task.id}`: no ground-truth file.")
        else:
            lines.append(
                f"  - `{task.id}`: {len(truth.key_facts)} key of {len(truth.facts)} facts, "
                f"checked {truth.checked_on.isoformat()}."
            )
    return [*lines, ""]


def _cells(data: Inputs) -> list[str]:
    spec = data.manifest.spec
    rows = []
    for config in spec.configs:
        for task in spec.tasks:
            cell = [
                b for b in data.briefs.values() if (b.key.config, b.key.task) == (config, task.id)
            ]
            rates = [_support_rates(data.support.get(b.run_id)) for b in cell]
            rows.append(
                [
                    config,
                    task.id,
                    str(len(cell)),
                    spread(_recall(data, b) for b in cell),
                    spread(r[0] for r in rates),
                    spread(r[1] for r in rates),
                    str(sum(b.run_id in data.support for b in cell)),
                ]
            )
    header = ["config", "task", "n", "key-fact recall %", "supported %", "supported+partial %"]
    return [
        "## Config × task",
        "",
        *table([*header, "judged"], rows),
        "",
        "Cells are `median (min–max)` over the cell's `n` saved briefs; `n/a` = no data. Recall: "
        "share of the task's key facts stated by any claim (match rules only, section names "
        "ignored). Support: share of a brief's claims the judge found supported by their cited "
        "snippets (`judged` briefs only).",
        "",
    ]


def _share(count: int, whole: int) -> str:
    """``count (pct%)``, or n/a when nothing was judged."""
    return "n/a" if whole == 0 else f"{count} ({number(percent(count, whole))}%)"


def _config_row(data: Inputs, name: str, briefs: Sequence[SavedBrief]) -> list[str]:
    verdicts: Counter[str] = Counter(
        v["verdict"]
        for b in briefs
        if (record := data.support.get(b.run_id)) is not None
        for v in record["verdicts"]
    )
    total = sum(verdicts.values())
    return [
        name,
        str(len(briefs)),
        spread(_recall(data, b) for b in briefs),
        str(total),
        *(_share(verdicts[v], total) for v in VERDICTS),
    ]


def _configs(data: Inputs) -> list[str]:
    briefs = list(data.briefs.values())
    rows = [
        _config_row(data, config, [b for b in briefs if b.key.config == config])
        for config in data.manifest.spec.configs
    ]
    rows.append(_config_row(data, "all", briefs))
    header = ["config", "briefs", "key-fact recall %", "claims judged", *VERDICTS]
    return [
        "## Per config",
        "",
        *table(header, rows),
        "",
        "Recall is `median (min–max)` over the config's briefs across all tasks (tasks have "
        "different key facts; the table above is the per-task view). Support pools every judged "
        "claim of the config's briefs, so a brief with more claims weighs more.",
        "",
    ]


def _pairwise(data: Inputs) -> list[str]:
    totals: Counter[str] = Counter()
    rows = []
    for task in data.manifest.spec.tasks:
        outcomes = Counter(
            o
            for t, rep in pairs(data.manifest)
            if t == task.id and (o := _pair_outcome(data, t, rep)) is not None
        )
        totals.update(outcomes)
        rows.append(
            [task.id, str(sum(outcomes.values()))]
            + [str(outcomes[k]) for k in ("win", "tie", "loss")]
        )
    rows.append(
        ["all", str(sum(totals.values()))] + [str(totals[k]) for k in ("win", "tie", "loss")]
    )
    pa, gen = PAIRWISE_CONFIGS
    return [
        f"## `{pa}` vs `{gen}`",
        "",
        *table(["task", "pairs", "win", "tie", "loss"], rows),
        "",
        f"Win/loss for `{pa}`. Each pair (same task and repeat) is judged twice with the briefs' "
        "positions swapped; it counts as a win or a loss only when both orders agree, otherwise "
        "as a tie. The judge sees the goal and two blind briefs, never a config name.",
        "",
    ]


def _agreement(data: Inputs) -> list[str]:
    triples = _agreement_pairs(data)
    rows = []
    for config in data.manifest.spec.configs:
        mine = [(h, j) for c, h, j in triples if c == config]
        agree = sum(h == j for h, j in mine)
        rows.append([config, str(len(mine)), number(percent(agree, len(mine))), "–"])
    both = [(h, j) for _c, h, j in triples]
    agree = sum(h == j for h, j in both)
    rows.append(
        ["all", str(len(both)), number(percent(agree, len(both))), _kappa_text(cohen_kappa(both))]
    )
    return [
        "## Judge–human agreement",
        "",
        *table(["config", "n", "agreement %", "Cohen's κ"], rows),
        "",
        "Over the hand-labelled claims the judge also scored (skips excluded), on the same "
        "three-way scale. κ corrects agreement for chance; it is only given overall (per-config "
        "n is too small).",
        "",
    ]


def _missing(data: Inputs) -> list[str]:
    manifest = data.manifest
    lines = ["## Missing", ""]
    for key in manifest.spec.schedule():
        entry = manifest.runs.get(key.key)
        if entry is None:
            lines.append(f"- support `{key.key}`: not run yet")
        elif key.key not in data.briefs:
            lines.append(f"- support `{key.key}`: no brief ({entry.status})")
        elif entry.run_id not in data.support:
            lines.append(f"- support `{key.key}`: not judged")
    pa, gen = PAIRWISE_CONFIGS
    for task_id, rep in pairs(manifest):
        absent = [c for c in (pa, gen) if f"{c}/{task_id}/{rep}" not in data.briefs]
        if absent:
            lines.append(f"- pairwise `{task_id}/{rep}`: no brief for {', '.join(absent)}")
            continue
        for order in (1, 2):
            if (task_id, rep, order) not in data.orders:
                lines.append(f"- pairwise `{task_id}/{rep}` order {order}: not judged")
    for task in manifest.spec.tasks:
        truth = data.truth.get(task.id)
        if truth is None:
            lines.append(f"- recall `{task.id}`: no ground-truth file")
        elif not truth.key_facts:
            lines.append(f"- recall `{task.id}`: no key facts yet")
    labelled, _skipped, _seeds = _labels_summary(data)
    sampled = max((int(r["n"]) for r in data.labels), default=0)
    if not data.labels:
        lines.append("- labels: none collected yet")
    elif len(data.labels) < sampled:
        lines.append(f"- labels: {sampled - len(data.labels)} of {sampled} sampled not answered")
    unjudged = len(labelled) - len(_agreement_pairs(data))
    if unjudged:
        lines.append(f"- labels: {unjudged} labelled claims have no judge verdict")
    if len(lines) == 2:
        lines.append("None.")
    return [*lines, ""]


def _run_day(run_id: str) -> str:
    """The date a run id starts with (``20261129-...`` -> ``2026-11-29``)."""
    day = run_id[:8]
    return f"{day[:4]}-{day[4:6]}-{day[6:]}" if day.isdigit() else "unknown"


def _threats(data: Inputs) -> list[str]:
    cells = Counter((b.key.config, b.key.task) for b in data.briefs.values())
    sizes = sorted(cells.values())
    judges = sorted({r["judge_model"] for r in data.support.values()}) or ["none yet"]
    checked = sorted({t.checked_on.isoformat() for t in data.truth.values()})
    days = sorted({_run_day(e.run_id) for e in data.manifest.runs.values()})
    labelled, _skipped, _seeds = _labels_summary(data)
    run_days = f"{days[0]}–{days[-1]}" if len(days) > 1 else (days[0] if days else "none yet")
    return [
        "## Threats to validity",
        "",
        f"- Small n: {number(sizes[0]) if sizes else 0}–{number(sizes[-1]) if sizes else 0} briefs "
        f"per config × task cell, {len(pairs(data.manifest))} scheduled pairs, "
        f"{len(labelled)} human labels. Differences inside the ranges above are not evidence of "
        "an effect.",
        f"- Judge bias: one judge model ({', '.join(f'`{j}`' for j in judges)}), not a generation "
        "model of this suite but still an LLM. Position bias is controlled by the swap (a "
        "disagreement is a tie); length and formatting bias are not. Claim support is judged "
        f"against snippets cut to {JUDGE_SNIPPET_CHARS} characters. Judge–human agreement above "
        "is the check on these.",
        f"- Fact drift: ground truth checked on {', '.join(checked) or 'n/a'}; runs recorded on "
        f"{run_days} (run-id dates). Facts that changed in between count as misses.",
        "- Coverage: see Completeness and Missing; a partial suite favours configs that ran first.",
        "",
    ]


def render_score_report(suite_dir: Path, truth_dir: Path, labels_dir: Path) -> str:
    """The score report of the suite in ``suite_dir``."""
    data = load_inputs(suite_dir, truth_dir, labels_dir)
    lines = [
        *_header(data),
        *_cells(data),
        *_configs(data),
        *_pairwise(data),
        *_agreement(data),
        *_missing(data),
        *_threats(data),
    ]
    return "\n".join(lines)
