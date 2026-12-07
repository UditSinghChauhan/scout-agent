"""Scout CLI: ``python -m scout run "<goal>"`` with a Rich live trace.

``run --record`` also writes a cassette, ``replay-run <dir>`` re-executes one offline and
``quota`` shows today's usage per model.

Startup stays fast: only typer, Rich's console and ``scout.config`` load at import time; each
command imports the agent, tools and stores it needs (``scout --help`` never loads trafilatura).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import click
import typer
from rich.console import Console

from scout.config import (
    ABLATION_CHOICES,
    GROUND_TRUTH_DIR,
    LABELS_DIR,
    QUOTA_SKIP_RATIO,
    REPO_ROOT,
    load_settings,
    route_labels,
)

if TYPE_CHECKING:
    from scout.events import Event
    from scout.judge import JudgeOutcome
    from scout.suite import SuiteOutcome

app = typer.Typer(add_completion=False, help="Scout: purpose-aware company research agent.")
console = Console()
DEFAULT_SUITE_FILE = REPO_ROOT / "evals" / "suite.yaml"


@app.callback()
def main() -> None:
    """Scout command group."""


def _render_plan(payload: dict[str, Any]) -> None:
    """Show the plan as a table."""
    from rich.table import Table

    table = Table(title=f"Plan ({payload.get('purpose_type')})", show_lines=False)
    table.add_column("#", style="bold")
    table.add_column("Question")
    table.add_column("Tools", style="dim")
    for step in payload.get("steps", []):
        tools = ", ".join(step["suggested_tools"])
        if step.get("answered_from_memory"):
            tools = f"memory {['F' + str(i) for i in step.get('memory_fact_ids', [])]}"
        table.add_row(str(step["id"]), step["question"], tools)
    console.print(table)
    for lesson in payload.get("lessons", []):
        console.print(f"  [green]lesson injected[/] L{lesson['id']}: {lesson['text']}")


def _print_wait(kind: str, payload: dict[str, Any]) -> None:
    """Show a rate-limit wait the moment it starts (no silent gaps)."""
    if kind == "rate_limited":
        from scout.ui.viewmodel import wait_line

        console.print(f"  [dim]⏳ {wait_line(payload)}[/]")


def _render_stage(event: Event) -> None:
    p = event.payload
    console.rule(f"[bold cyan]{event.stage}")
    if event.stage == "recall":
        console.print(
            f"  memory: {p.get('fresh_facts')} fresh facts, {p.get('stale_facts')} stale, "
            f"{len(p.get('lessons', []))} lessons, {p.get('known_sources')} rated sources"
        )


def _render_memory_hit(event: Event) -> None:
    p = event.payload
    console.print(
        f"\n[bold green]Step {p['step_id']} from memory:[/] {p['question']} "
        f"(facts {p['fact_ids']} -> {p['evidence_ids']})"
    )


def _render_lesson(event: Event) -> None:
    p = event.payload
    tag = "merged into" if p.get("merged") else "new"
    console.print(f"  [bold green]lesson {tag}[/] L{p.get('lesson_id')}: {p.get('text')}")


def _render_step(event: Event) -> None:
    p = event.payload
    console.print(f"\n[bold magenta]Step {p['id']}:[/] {p['question']}")


def _render_tool_call(event: Event) -> None:
    p = event.payload
    args = json.dumps(p.get("args", {}), ensure_ascii=False)
    console.print(f"  [blue]tool[/] {p.get('tool')}({args})")


def _render_tool_result(event: Event) -> None:
    p = event.payload
    style = "green" if p.get("ok") else "red"
    console.print(f"  [{style}]result[/] {p.get('summary', '')}")


def _render_rejected(event: Event) -> None:
    p = event.payload
    where = p.get("url") or p.get("domain")
    console.print(f"  [red]rejected[/] {p.get('reason')}: {where}")


def _render_critique(event: Event) -> None:
    p = event.payload
    verdict = f"step {p.get('step_id')}: {p.get('verdict')} — {p.get('reason')}"
    console.print(f"  [bold cyan]critic[/] {verdict}")


def _render_switch(event: Event) -> None:
    p = event.payload
    console.print(
        f"  [bold magenta]switch[/] {p.get('tier')}: {p.get('from')} -> {p.get('to')} "
        f"({p.get('reason')})"
    )


def _render_verification(event: Event) -> None:
    p = event.payload
    console.print(
        f"  verifier: flagged={p.get('flagged')} numeric={len(p.get('flagged_numeric', []))} "
        f"revised={p.get('revised')} moved_to_unknowns={len(p.get('moved_to_unknowns', []))}"
    )


def _render_retry(event: Event) -> None:
    p = event.payload
    console.print(f"  [bold yellow]retry[/] step {p.get('step_id')}: {p.get('new_approach')}")


def _render_synthesis(event: Event) -> None:
    p = event.payload
    console.print(f"  claims: {p.get('claims')}, cited: {p.get('cited_claims')}")


# One renderer per trace event type; types not listed (e.g. llm_call) are not printed.
_RENDERERS: dict[str, Callable[[Event], None]] = {
    "stage_started": _render_stage,
    "memory_hit": _render_memory_hit,
    "lesson_learned": _render_lesson,
    "plan_created": lambda event: _render_plan(event.payload),
    "step_started": _render_step,
    "thought": lambda event: console.print(f"  [yellow]thought[/] {event.payload.get('text', '')}"),
    "tool_call": _render_tool_call,
    "tool_result": _render_tool_result,
    "evidence_rejected": _render_rejected,
    "critique": _render_critique,
    "retry": _render_retry,
    "replan": lambda event: console.print(
        f"  [bold yellow]replan[/] + {event.payload.get('added_step', {}).get('question')}"
    ),
    "provider_switched": _render_switch,
    "verification": _render_verification,
    "synthesis": _render_synthesis,
    "error": lambda event: console.print(
        f"  [bold red]error[/] {event.payload.get('message', '')}"
    ),
    "run_finished": lambda event: _render_finish(event),
}


def render_event(event: Event) -> None:
    """Print one trace event."""
    renderer = _RENDERERS.get(event.type)
    if renderer is not None:
        renderer(event)


def _render_finish(event: Event) -> None:
    """Print the brief and a metrics line."""
    from rich.markdown import Markdown
    from rich.panel import Panel

    p = event.payload
    if p.get("report_md"):
        console.print(Panel(Markdown(p["report_md"]), title="Brief", border_style="green"))
    m = p.get("metrics", {})
    console.print(
        f"[bold]run {event.run_id}[/] status={p.get('status')} tool_calls={m.get('tool_calls')} "
        f"llm_calls={m.get('llm_calls')} tokens={m.get('total_tokens')} "
        f"seconds={m.get('latency_s')} citation_coverage={m.get('citation_coverage')}% "
        f"budget={m.get('budget_reason') or 'ok'}"
    )
    console.print(
        f"models={m.get('tokens_by_model')} switches={m.get('provider_switches')} "
        f"verdicts={m.get('critique_verdicts')} retries={m.get('retries')} "
        f"replans={m.get('replans')} flagged_numeric={m.get('flagged_numeric_claims')} "
        f"unsupported={m.get('unsupported_claims')} memory_steps={m.get('memory_steps')} "
        f"facts_reused={m.get('facts_reused')} cache_hits={m.get('cache_hits')}"
    )
    console.print(derived_line(m))


def _na(value: Any, suffix: str = "") -> str:
    """A metric value, or n/a when it is unknown."""
    return "n/a" if value is None else f"{value}{suffix}"


def derived_line(m: dict[str, Any]) -> str:
    """What happened before verification, and how much of the run was waiting."""
    return (
        f"pre_verify_coverage={_na(m.get('coverage_pre_verify'), '%')} "
        f"claims_flagged={_na(m.get('claims_flagged'))} "
        f"wait_s={_na(m.get('wait_s'))} active_s={_na(m.get('active_s'))}"
    )


@app.command()
def run(
    goal: Annotated[str, typer.Argument(help="Who to research and why.")],
    max_tool_calls: Annotated[int | None, typer.Option(help="Override tool-call budget.")] = None,
    max_steps: Annotated[int | None, typer.Option(help="Override max planned steps.")] = None,
    max_llm_calls: Annotated[int | None, typer.Option(help="Override LLM-call budget.")] = None,
    user_context: Annotated[str | None, typer.Option(help="e.g. 'we sell X to Y'.")] = None,
    record: Annotated[
        bool,
        typer.Option("--record", help="Record a cassette for `scout replay-run` (local only)."),
    ] = False,
    playbook: Annotated[
        str | None,
        typer.Option(
            click_type=click.Choice(ABLATION_CHOICES["playbook"]),
            help="Ablation: 'generic' gives every stage the general playbook.",
        ),
    ] = None,
    critic: Annotated[
        str | None,
        typer.Option(
            click_type=click.Choice(ABLATION_CHOICES["critic"]),
            help="Ablation: 'off' skips the critic.",
        ),
    ] = None,
    lessons: Annotated[
        str | None,
        typer.Option(
            click_type=click.Choice(ABLATION_CHOICES["lessons"]),
            help="Ablation: 'off' neither recalls nor learns lessons.",
        ),
    ] = None,
) -> None:
    """Research a company for a purpose and write a cited brief to runs/<run_id>/."""
    from scout.agent.orchestrator import Orchestrator
    from scout.cassette import cassette_mode
    from scout.events import RunRecorder
    from scout.session import recording_orchestrator

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    try:
        mode = "record" if record else cassette_mode(settings.cassette)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if mode == "replay":
        console.print("[red]SCOUT_CASSETTE=replay: use `scout replay-run <run_dir>` instead.[/]")
        raise typer.Exit(1)
    overrides: dict[str, int | str] = {}
    for name, value in (("playbook", playbook), ("critic", critic), ("lessons", lessons)):
        if value is not None:
            overrides[name] = value
    if max_tool_calls is not None:
        overrides["max_tool_calls"] = max_tool_calls
    if max_llm_calls is not None:
        overrides["max_llm_calls"] = max_llm_calls
    if max_steps is not None:
        overrides["max_planned_steps"] = max_steps
        overrides["max_total_steps"] = max(max_steps, settings.max_total_steps)
    settings = settings.with_overrides(**overrides)

    if mode == "record":
        orchestrator, cassette = recording_orchestrator(
            settings, goal, user_context, listener=_print_wait
        )
    else:
        orchestrator, cassette = Orchestrator(settings, listener=_print_wait), None
    recorder = RunRecorder(settings.runs_dir, orchestrator.run_id)
    console.print(f"[dim]run_id {orchestrator.run_id} -> {recorder.run_dir}[/]")
    try:
        for event in recorder.record(orchestrator.run(goal, user_context)):
            render_event(event)
    finally:
        if cassette is not None:
            cassette.close()
            console.print(f"[dim]cassette: {cassette.path} ({cassette.total} calls)[/]")


@app.command("replay-run")
def replay_run(
    run_dir: Annotated[Path, typer.Argument(help="A run directory recorded with --record.")],
) -> None:
    """Re-execute a recorded run from its cassette (no network, no quota) and check the brief.

    The replay is written to <run_dir>/replay/; it must reproduce report.md byte for byte.
    """
    from scout.cassette import CASSETTE_FILE, CassetteError, CassetteMissError
    from scout.events import RunRecorder
    from scout.session import replay_orchestrator, report_diff

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not (run_dir / CASSETTE_FILE).is_file():
        console.print(f"[red]No {CASSETTE_FILE} in {run_dir}; record with `scout run --record`.[/]")
        raise typer.Exit(1)
    out_dir = run_dir / "replay"
    if out_dir.is_dir():
        shutil.rmtree(out_dir)  # the previous replay's output, never the recording
    with tempfile.TemporaryDirectory(prefix="scout-replay-") as work:
        try:
            orchestrator, cassette = replay_orchestrator(run_dir, Path(work))
        except CassetteError as exc:
            console.print(f"[red]{exc}[/]")
            raise typer.Exit(1) from exc
        recorder = RunRecorder(run_dir, "replay")
        try:
            for _event in recorder.record(
                orchestrator.run(cassette.header["goal"], cassette.header.get("user_context"))
            ):
                pass
        except CassetteMissError as exc:
            console.print(f"[bold red]{exc}[/]")
            raise typer.Exit(1) from None
        finally:
            orchestrator.store.close()
    diff = report_diff(run_dir / "report.md", out_dir / "report.md")
    used = f"{cassette.used}/{cassette.total} recorded calls used"
    if diff is not None:
        console.print(f"[bold red]Brief differs from the recording[/] ({used}):\n{diff}")
        raise typer.Exit(1)
    size = (out_dir / "report.md").stat().st_size if (out_dir / "report.md").is_file() else 0
    console.print(f"[green]Brief reproduced byte for byte[/] ({size} bytes, {used}).")
    if cassette.unused:
        console.print(f"[yellow]{cassette.unused} recorded calls were never asked for.[/]")


@app.command()
def quota() -> None:
    """Show today's requests and tokens per model against its free daily cap."""
    from rich.table import Table

    from scout.quota import QuotaLedger

    settings = load_settings()
    ledger = QuotaLedger.open(settings.db_path)
    labels = route_labels()
    table = Table(title="Daily quota (free tier)")
    # Full provider/model names at any width: the other columns wrap instead.
    table.add_column("Model", no_wrap=True, min_width=max(map(len, labels), default=5))
    for column in ("Requests", "Tokens", "Used", "Resets"):
        table.add_column(column)
    for usage in ledger.today(labels):
        fraction = usage.fraction
        used = "n/a" if fraction is None else f"{fraction:.0%}"
        style = "red" if fraction is not None and fraction >= QUOTA_SKIP_RATIO else ""
        reset = ledger.next_reset(usage.provider).astimezone().strftime("%Y-%m-%d %H:%M %Z")
        table.add_row(
            usage.label,
            f"{usage.requests}/{usage.request_cap or '?'}",
            f"{usage.tokens}/{usage.token_cap or '?'}",
            f"[{style}]{used}[/]" if style else used,
            reset,
        )
    console.print(table)
    console.print(
        f"[dim]Models are skipped at {QUOTA_SKIP_RATIO:.0%} of a known cap; '?' = no published "
        "cap (counted, never skipped).[/]"
    )


def _load_final(runs_dir: Path, run_id: str) -> dict[str, Any] | None:
    """The run_finished payload of a saved run (brief + evidence), or None."""
    from scout.events import load_trace

    trace = runs_dir / run_id / "trace.jsonl"
    if not trace.is_file():
        return None
    for event in reversed(load_trace(trace)):
        if event.type == "run_finished":
            return event.payload
    return None


@app.command()
def feedback(
    run_id: Annotated[str, typer.Argument(help="Run id, e.g. 20260927-091420-ac42.")],
    section: Annotated[str, typer.Argument(help="Section title (prefix, case-insensitive).")],
    rating: Annotated[str, typer.Argument(help="up or down.")],
) -> None:
    """Thumbs up/down on a report section: updates its cited domains and the run's lessons."""
    from scout.insights import apply_feedback
    from scout.memory.store import MemoryStore

    if rating not in ("up", "down"):
        raise typer.BadParameter("rating must be 'up' or 'down'")
    settings = load_settings()
    final = _load_final(settings.runs_dir, run_id)
    if not final or not final.get("brief"):
        console.print(f"[red]No finished run {run_id} in {settings.runs_dir}[/]")
        raise typer.Exit(1)
    store = MemoryStore(settings.db_path)
    result = apply_feedback(store, run_id, final, section, rating == "up")
    if result is None:
        titles = [s["title"] for s in final["brief"]["sections"]]
        console.print(f"[red]No section matching {section!r}. Sections: {titles}[/]")
        raise typer.Exit(1)
    title, domains, lesson_ids = result
    console.print(
        f"Recorded {rating} for [bold]{title}[/]: {len(domains)} domains "
        f"({', '.join(domains) or 'none'}), {len(lesson_ids)} lesson votes."
    )


@app.command()
def insights() -> None:
    """Show runs, lessons and the most and least reliable sources."""
    from scout.insights import insights_tables
    from scout.memory.store import MemoryStore

    settings = load_settings()
    store = MemoryStore(settings.db_path)
    for table in insights_tables(store):
        console.print(table)


@app.command()
def reset(
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm deleting the memory database.")
    ] = False,
    cache: Annotated[bool, typer.Option("--cache", help="Also delete data/cache.")] = False,
) -> None:
    """Wipe Scout's memory (data/scout.db) and optionally the search/fetch cache."""
    from scout.memory.store import reset_memory

    if not yes:
        console.print("Refusing to reset without --yes.")
        raise typer.Exit(1)
    settings = load_settings()
    removed = reset_memory(settings.db_path, settings.cache_dir if cache else None)
    console.print(f"Removed: {', '.join(removed) or 'nothing (already clean)'}")


eval_app = typer.Typer(help="Score recorded runs, or run the eval suite.")
app.add_typer(eval_app, name="eval")


@eval_app.callback(invoke_without_command=True)
def eval_cmd(
    ctx: typer.Context,
    from_runs: Annotated[
        bool,
        typer.Option("--from-runs", help="Score committed runs in examples/ (and dev-runs/)."),
    ] = False,
    live: Annotated[
        Path | None, typer.Option("--live", help="Run the tasks in this YAML first (real quota).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Write the results to this file instead of stdout.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Allow --out to replace an existing file.")
    ] = False,
) -> None:
    """Print eval results for recorded runs (examples/ and examples/dev-runs/), or run live."""
    if ctx.invoked_subcommand is not None:
        return  # `scout eval suite ...`: the subcommand does the work
    from scout.eval import collect, load_tasks, render, write_results

    settings = load_settings()
    if live is None and not from_runs:
        raise typer.BadParameter("use --from-runs or --live <tasks.yaml>")
    if live is not None:
        from scout.agent.orchestrator import Orchestrator
        from scout.events import RunRecorder

        tasks = load_tasks(live)
        live_dir = settings.runs_dir
        for task in tasks:
            console.rule(f"[bold]eval task {task.get('id', '?')}")
            orchestrator = Orchestrator(settings, listener=_print_wait)
            recorder = RunRecorder(settings.runs_dir, orchestrator.run_id)
            for event in recorder.record(orchestrator.run(task["goal"])):
                render_event(event)
        dirs = [live_dir, settings.examples_dir]
    else:
        dirs = [settings.examples_dir, settings.dev_runs_dir]
    rows = collect(dirs)
    if out is None:
        sys.stdout.write(render(rows))  # plain text: Rich would wrap and interpret markup
        return
    try:
        write_results(rows, out, force=force)
    except FileExistsError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"Scored {len(rows)} runs -> {out}")


@eval_app.command("suite")
def eval_suite(
    suite_file: Annotated[Path, typer.Argument(help="Suite YAML, e.g. evals/suite.yaml.")],
    only: Annotated[str | None, typer.Option(help="Run only this config's runs.")] = None,
    frozen_cache: Annotated[
        bool,
        typer.Option(
            "--frozen-cache",
            help="One search/fetch cache for the suite's whole life: every config sees the "
            "same web content.",
        ),
    ] = False,
) -> None:
    """Run the eval suite with real quota, resuming where it stopped (finished runs are skipped).

    Before each run a pre-flight check estimates its cost; when today's quota cannot cover it the
    suite stops and says when the quota resets.
    """
    from scout.suite import SuiteError, SuiteRunner, load_suite

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    try:
        spec = load_suite(suite_file)
        runner = SuiteRunner(
            spec,
            settings,
            frozen_cache=frozen_cache,
            only=only,
            listener=_print_wait,
            notify=lambda message: console.print(f"[dim]{message}[/]"),
        )
        outcome = runner.run()
    except SuiteError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    _print_outcome(outcome, runner.paths.results)


@eval_app.command("report")
def eval_report(
    suite_dir: Annotated[Path, typer.Argument(help="Suite results, e.g. examples/evals/<id>.")],
    out: Annotated[
        Path | None, typer.Option(help="Write the report to this file instead of stdout.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Allow --out to replace an existing file.")
    ] = False,
) -> None:
    """Deterministic Markdown report of a suite: medians and ranges per config × task, pairs."""
    from scout.suite import SuiteError
    from scout.suite_report import render_suite_report, write_report

    try:
        text = render_suite_report(suite_dir)
    except SuiteError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if out is None:
        sys.stdout.write(text)  # plain text: Rich would wrap and interpret markup
        return
    try:
        write_report(text, out, force=force)
    except FileExistsError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"Report -> {out}")


@eval_app.command("truth")
def eval_truth(
    check: Annotated[
        bool, typer.Option("--check", help="Validate the ground-truth files of the suite's tasks.")
    ] = False,
    suite_file: Annotated[
        Path, typer.Option("--suite", help="Suite YAML naming the tasks.")
    ] = DEFAULT_SUITE_FILE,
    truth_dir: Annotated[
        Path, typer.Option("--dir", help="Ground-truth directory (one <task-id>.yaml per task).")
    ] = GROUND_TRUTH_DIR,
) -> None:
    """Ground truth of the suite's tasks: --check validates every file (exit 1 on errors)."""
    from scout.ground_truth import check_truth
    from scout.suite import SuiteError, load_suite

    if not check:
        raise typer.BadParameter("nothing to do: pass --check")
    try:
        tasks = [t.id for t in load_suite(suite_file).tasks]
    except SuiteError as exc:
        console.print(f"[red]{exc}[/]", markup=False)
        raise typer.Exit(1) from exc
    errors, warnings = check_truth(truth_dir, tasks)
    for line in errors:
        console.print(f"error: {line}", markup=False, highlight=False)
    for line in warnings:
        console.print(f"warning: {line}", markup=False, highlight=False)
    if errors:
        raise typer.Exit(1)
    console.print(f"Ground truth OK for {len(tasks)} tasks ({len(warnings)} warnings).")


@eval_app.command("judge")
def eval_judge(
    suite_dir: Annotated[Path, typer.Argument(help="Suite results, e.g. examples/evals/<id>.")],
    suite_file: Annotated[
        Path, typer.Option("--suite", help="Suite YAML with scoring.judge_model.")
    ] = DEFAULT_SUITE_FILE,
) -> None:
    """Judge the suite's saved briefs with real quota (claim support, purpose-aware vs generic).

    Resumable: judged items are skipped. A pre-flight check before each call pauses the run when
    the judge model's quota cannot cover it, and says when the quota resets.
    """
    from scout.judge import JudgeError, JudgeRunner
    from scout.suite import SuiteError, load_suite
    from scout.suite_briefs import open_suite

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        spec = load_suite(suite_file)
        manifest = open_suite(suite_dir)
        if spec.scoring is None:
            raise JudgeError(f"{suite_file} has no scoring.judge_model")
        if spec.id != manifest.suite:
            raise JudgeError(
                f"{suite_file} is suite {spec.id!r}, {suite_dir} is {manifest.suite!r}"
            )
        runner = JudgeRunner(
            suite_dir,
            spec.scoring.judge_model,
            load_settings(),
            notify=lambda message: console.print(f"[dim]{message}[/]"),
        )
        outcome = runner.run()
    except (SuiteError, JudgeError) as exc:
        console.print(f"[red]{exc}[/]", markup=False)
        raise typer.Exit(1) from exc
    _print_judge_outcome(outcome)


def _print_judge_outcome(outcome: JudgeOutcome) -> None:
    """Summarise a judge invocation: progress, and why (per-minute or daily) and until when."""
    console.print(
        f"[bold]Judged {len(outcome.judged)}[/] ({outcome.already} already done, "
        f"{len(outcome.skipped)} skipped)"
    )
    for line in outcome.skipped:
        console.print(f"skipped {line}", markup=False, highlight=False)
    if not outcome.paused:
        return
    console.print(f"Paused: {outcome.paused}", markup=False, highlight=False)
    for provider, at in outcome.resets.items():
        if outcome.pause_kind == "rate_limit":
            console.print(f"  {provider} rate limit clears {at.astimezone():%Y-%m-%d %H:%M:%S %Z}")
        else:
            console.print(f"  {provider} daily quota resets {at.astimezone():%Y-%m-%d %H:%M %Z}")
    if outcome.resets:
        console.print("Re-run the same command after the reset to continue.")
    else:
        console.print("Fix the cause above, then re-run the same command to continue.")


@eval_app.command("label")
def eval_label(
    suite_dir: Annotated[Path, typer.Argument(help="Suite results, e.g. examples/evals/<id>.")],
    n: Annotated[int, typer.Option("--n", min=1, help="Claims in the sample.")] = 40,
    seed: Annotated[int, typer.Option("--seed", help="Sample seed.")] = 7,
    labels_dir: Annotated[
        Path, typer.Option("--labels-dir", help="Where <suite-id>/labels.jsonl is kept.")
    ] = LABELS_DIR,
) -> None:
    """Label a blind, stratified sample of claims by hand (s/p/u, k = skip, q = quit; resumable)."""
    from scout.labels import done_keys, label_loop, labels_path, sample_claims
    from scout.suite import SuiteError
    from scout.suite_briefs import open_suite

    try:
        manifest = open_suite(suite_dir)
    except SuiteError as exc:
        console.print(f"[red]{exc}[/]", markup=False)
        raise typer.Exit(1) from exc
    items = sample_claims(suite_dir, manifest, n, seed)
    path = labels_path(labels_dir, manifest.suite)
    done = len(done_keys(path) & {i.key for i in items})
    console.print(f"{len(items)} claims sampled (seed {seed}); {done} already labelled.")

    def ask(prompt: str) -> str:
        try:
            return str(click.prompt(prompt, default="", show_default=False, prompt_suffix=" > "))
        except click.Abort:
            raise EOFError from None

    def show(text: str) -> None:
        console.print(text, markup=False, highlight=False)

    saved = label_loop(items, path, ask, show, seed)
    console.print(f"Saved {saved} labels -> {path}")


@eval_app.command("score")
def eval_score(
    suite_dir: Annotated[Path, typer.Argument(help="Suite results, e.g. examples/evals/<id>.")],
    out: Annotated[
        Path | None, typer.Option(help="Write the report to this file instead of stdout.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Allow --out to replace an existing file.")
    ] = False,
    truth_dir: Annotated[
        Path, typer.Option("--truth-dir", help="Ground-truth directory.")
    ] = GROUND_TRUTH_DIR,
    labels_dir: Annotated[
        Path, typer.Option("--labels-dir", help="Where <suite-id>/labels.jsonl is kept.")
    ] = LABELS_DIR,
) -> None:
    """Deterministic score report (offline): recall, claim support, pairwise, agreement."""
    from scout.ground_truth import TruthError
    from scout.score_report import render_score_report
    from scout.suite import SuiteError
    from scout.suite_report import write_report

    try:
        text = render_score_report(suite_dir, truth_dir, labels_dir)
    except (SuiteError, TruthError) as exc:
        console.print(f"[red]{exc}[/]", markup=False)
        raise typer.Exit(1) from exc
    if out is None:
        sys.stdout.write(text)  # plain text: Rich would wrap and interpret markup
        return
    try:
        write_report(text, out, force=force)
    except FileExistsError as exc:
        console.print(f"[red]{exc}[/]", markup=False)
        raise typer.Exit(1) from exc
    console.print(f"Scores -> {out}")


def _print_outcome(outcome: SuiteOutcome, results: Path) -> None:
    """Summarise a suite invocation: progress, and why and until when it paused."""
    ran = len(outcome.ran)
    console.print(f"[bold]{outcome.done}/{outcome.total} runs done[/] ({ran} this time)")
    if outcome.skipped:
        console.print(f"[yellow]Skipped (cold run missing):[/] {', '.join(outcome.skipped)}")
    if outcome.paused:
        console.print(f"[yellow]Paused:[/] {outcome.paused}")
        for provider, at in outcome.resets.items():
            console.print(f"  {provider} quota resets {at.astimezone():%Y-%m-%d %H:%M %Z}")
        console.print("Re-run the same command after the reset to continue.")
    console.print(f"[dim]Results: {results} (report: python -m scout eval report {results})[/]")


@app.command()
def ui(
    port: Annotated[int, typer.Option(help="Port for the Streamlit server.")] = 8501,
) -> None:
    """Launch the Streamlit UI (live runs, replays, insights)."""
    package_dir = Path(__file__).resolve().parent
    app_path = package_dir / "ui" / "streamlit_app.py"
    # Streamlit only puts the script's directory on sys.path; `scout` must import from a checkout.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(package_dir.parent), env.get("PYTHONPATH", "")) if p
    )
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)]
    raise typer.Exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    app()
