"""Eval suite: a resumable, quota-aware schedule of ablation runs (``scout eval suite``).

A suite file (``evals/suite.yaml``) names the tasks, the generation models and the configs. A
config is a set of ablation switches plus where its memory comes from: ``fresh`` (a new, empty
memory database) or ``warm_from`` another config (a copy of that cold run's database after it
finished). The schedule runs each cold run immediately followed by its warm runs, repeat by
repeat, so a partial suite still holds complete pairs.

Before every run a pre-flight check compares the median cost of past runs with the quota the
generation models have left today; if it cannot cover the run, the suite stops cleanly and says
when the quota resets. Finished runs are recorded in a manifest and skipped on the next
invocation. Each run is recorded with a cassette (local only, under ``runs/evals/<suite-id>/``);
its trace, report and metrics are copied to ``examples/evals/<suite-id>/<config>/<task>/<rep>/``
unless the privacy gate finds a key or a personal-profile URL in them.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import statistics
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from scout.cassette import canonical_json
from scout.config import (
    ABLATION_CHOICES,
    DEFAULT_RUN_COST,
    PROVIDERS,
    QUOTA_SKIP_RATIO,
    SECRET_PATTERNS,
    Settings,
    git_commit,
    provider_key,
    route_labels,
)
from scout.events import Event, RunRecorder
from scout.llm import ChatBackend
from scout.quota import QuotaLedger
from scout.router import RouterBackend
from scout.session import Listener, recording_orchestrator
from scout.tools.cache import DiskCache
from scout.tools.web_search import SearchProvider

logger = logging.getLogger(__name__)

SLUG = r"^[a-z0-9][a-z0-9_-]*$"
RESULT_FILES = ("trace.jsonl", "report.md", "metrics.json")  # what is committed per run
MANIFEST_FILE = "manifest.json"
# Settings that change what a run does; a resumed suite must not mix values.
RUN_SETTINGS = (
    "llm_temperature",
    "max_planned_steps",
    "max_total_steps",
    "max_followups",
    "max_retries_per_step",
    "max_retries_per_run",
    "max_react_iterations",
    "max_tool_calls",
    "max_llm_calls",
    "max_wall_clock_s",
)


class SuiteError(Exception):
    """The suite file or its manifest cannot be used (bad spec, changed definition)."""


# --- spec ----------------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskSpec(_Strict):
    """One research goal of the suite."""

    id: str = Field(pattern=SLUG)
    purpose: str
    goal: str = Field(min_length=1)


class WarmFrom(_Strict):
    """Start from a copy of the named config's cold-run database (same task and repeat)."""

    warm_from: str


class ConfigSpec(_Strict):
    """Ablation switches and the memory a config starts from."""

    memory: Literal["fresh"] | WarmFrom = "fresh"
    ablations: dict[str, str] = Field(default_factory=dict)
    repeats: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _known_switches(self) -> ConfigSpec:
        for name, value in self.ablations.items():
            if name not in ABLATION_CHOICES:
                raise ValueError(f"unknown ablation {name!r}; known: {', '.join(ABLATION_CHOICES)}")
            if value not in ABLATION_CHOICES[name]:
                allowed = ", ".join(ABLATION_CHOICES[name])
                raise ValueError(f"ablation {name}={value!r}: expected one of {allowed}")
        return self

    @property
    def parent(self) -> str | None:
        """The config whose cold runs this one starts from, if it is a warm config."""
        return self.memory.warm_from if isinstance(self.memory, WarmFrom) else None


@dataclass(frozen=True)
class RunKey:
    """One scheduled run: config, task and repeat (1-based); warm runs name their cold parent."""

    config: str
    task: str
    rep: int
    parent: RunKey | None = None

    @property
    def key(self) -> str:
        """``config/task/rep``, the manifest key and the results sub-path."""
        return f"{self.config}/{self.task}/{self.rep}"


class ScoringSpec(_Strict):
    """How the suite's briefs are scored afterwards (not part of the run definition)."""

    judge_model: str


class SuiteSpec(_Strict):
    """A whole suite file."""

    id: str = Field(pattern=SLUG)
    repeats: int = Field(ge=1)
    generation_models: list[str] = Field(min_length=1)
    tasks: list[TaskSpec] = Field(min_length=1)
    configs: dict[str, ConfigSpec] = Field(min_length=1)
    scoring: ScoringSpec | None = None

    @model_validator(mode="after")
    def _consistent(self) -> SuiteSpec:
        known = route_labels()
        unknown = [m for m in self.generation_models if m not in known]
        if unknown:
            raise ValueError(f"unknown generation models {unknown}; known: {', '.join(known)}")
        if self.scoring is not None:
            judge = self.scoring.judge_model
            if judge not in known:
                raise ValueError(f"unknown judge model {judge!r}; known: {', '.join(known)}")
            if judge in self.generation_models:
                raise ValueError(
                    f"judge model {judge!r} is also a generation model; a judge must not score "
                    "its own output"
                )
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError(f"task ids must be unique: {ids}")
        for name, config in self.configs.items():
            if not re.match(SLUG, name):
                raise ValueError(f"config name {name!r} must match {SLUG}")
            parent = config.parent
            if parent is None:
                continue
            if parent not in self.configs or self.configs[parent].parent is not None:
                raise ValueError(f"{name}: warm_from {parent!r} must name a fresh config")
            if config.repeats is not None:
                raise ValueError(f"{name}: a warm config repeats with its parent; drop 'repeats'")
        return self

    def repeats_of(self, name: str) -> int:
        """How many repeats a config runs (a warm config follows its parent)."""
        config = self.configs[name]
        if config.parent is not None:
            return self.repeats_of(config.parent)
        return config.repeats or self.repeats

    def task(self, task_id: str) -> TaskSpec:
        """The task with this id."""
        return next(t for t in self.tasks if t.id == task_id)

    def schedule(self) -> list[RunKey]:
        """All runs, repeat by repeat; each cold run directly followed by its warm runs."""
        fresh = [name for name, c in self.configs.items() if c.parent is None]
        out: list[RunKey] = []
        for rep in range(1, max(self.repeats_of(n) for n in fresh) + 1):
            for name in fresh:
                if rep > self.repeats_of(name):
                    continue
                for task in self.tasks:
                    cold = RunKey(name, task.id, rep)
                    out.append(cold)
                    out += [
                        RunKey(warm, task.id, rep, parent=cold)
                        for warm, c in self.configs.items()
                        if c.parent == name
                    ]
        return out

    def has_warm_children(self, name: str) -> bool:
        """Whether any config starts from this config's cold runs."""
        return any(c.parent == name for c in self.configs.values())


def load_suite(path: Path) -> SuiteSpec:
    """Parse and validate a suite YAML file."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return SuiteSpec.model_validate(data)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise SuiteError(f"{path}: {exc}") from exc


def run_settings(settings: Settings) -> dict[str, Any]:
    """The settings a resumed suite must keep unchanged (temperature and budgets)."""
    return {name: getattr(settings, name) for name in RUN_SETTINGS}


def spec_hash(spec: SuiteSpec, settings: Settings) -> str:
    """Short hash of the suite definition plus the run-shaping settings.

    ``scoring`` is left out: choosing a judge does not change what the runs do, so it can be
    added or changed without forcing a new suite id.
    """
    definition = spec.model_dump(mode="json", exclude={"scoring"})
    payload = {"spec": definition, "settings": run_settings(settings)}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


# --- manifest ------------------------------------------------------------------------------------


class ManifestEntry(BaseModel):
    """One finished (or withheld) run."""

    run_id: str
    config: str
    task: str
    rep: int
    parent: str | None = None  # the cold run's key, for warm runs
    parent_run_id: str | None = None
    status: str  # "ok" | "failed" (no brief) | "withheld" (privacy gate; not committed)
    withheld_reason: str | None = None
    budget_reason: str | None = None
    llm_calls: int = 0
    total_tokens: int = 0
    git_commit: str | None = None


class Manifest(BaseModel):
    """What a suite has done so far; written atomically after every run."""

    suite: str
    spec_hash: str
    frozen_cache: bool
    spec: SuiteSpec
    run_settings: dict[str, Any]
    runs: dict[str, ManifestEntry] = Field(default_factory=dict)
    discarded_for_quota: dict[str, int] = Field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Write atomically (temp file + rename).

        Keys keep model order (not sorted): the order of ``spec.configs`` is the schedule order.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        text = json.dumps(self.model_dump(mode="json"), indent=2) + "\n"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)


def load_manifest(path: Path) -> Manifest | None:
    """The manifest at ``path``, or None if there is none yet."""
    if not path.is_file():
        return None
    try:
        return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise SuiteError(f"cannot read {path}: {exc}") from exc


# --- privacy gate --------------------------------------------------------------------------------


def privacy_findings(files: Iterable[Path], profile_patterns: Sequence[str]) -> list[str]:
    """Why these files must not be committed: key-shaped strings or personal-profile URLs.

    Returns ``"<file>: <kind>"`` lines and never the matched text itself.
    """
    found: list[str] = []
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lowered = text.lower()
        for kind, pattern in SECRET_PATTERNS.items():
            if re.search(pattern, text):
                found.append(f"{path.name}: {kind}")
        for pattern in profile_patterns:
            if pattern.lower() in lowered:
                found.append(f"{path.name}: personal profile URL ({pattern})")
    return found


# --- paths and files -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SuitePaths:
    """Committed results under ``examples/evals/<id>``; local state under ``runs/evals/<id>``."""

    results: Path
    work: Path

    @classmethod
    def for_suite(cls, settings: Settings, suite_id: str) -> SuitePaths:
        """Paths for ``suite_id`` from the configured examples and runs directories."""
        return cls(
            settings.examples_dir / "evals" / suite_id, settings.runs_dir / "evals" / suite_id
        )

    @property
    def manifest(self) -> Path:
        """The manifest file (committed)."""
        return self.results / MANIFEST_FILE

    @property
    def lock(self) -> Path:
        """The single-instance lock file (holds the running invocation's pid)."""
        return self.work / ".lock"

    @property
    def runs_dir(self) -> Path:
        """Full run directories with cassettes and memory snapshots (local only)."""
        return self.work / "runs"

    @property
    def cache(self) -> Path:
        """The frozen search and fetch cache (local only: it holds third-party text)."""
        return self.work / "cache"

    def result_dir(self, key: RunKey) -> Path:
        """Where a run's trace, report and metrics are committed."""
        return self.results / key.config / key.task / str(key.rep)

    def parent_db(self, task: str, rep: int) -> Path:
        """A cold run's memory database as it finished (the warm runs start from copies)."""
        return self.work / "parents" / task / f"{rep}.db"

    def scratch(self, key: RunKey) -> Path:
        """A run's own data directory (memory database), deleted after the run."""
        return self.work / "scratch" / f"{key.config}-{key.task}-{key.rep}"


@contextlib.contextmanager
def suite_lock(path: Path, suite_id: str) -> Iterator[None]:
    """Hold an exclusive, non-blocking ``flock`` on ``path`` for the duration of the block.

    A second holder fails at once with the first one's pid. The OS releases the lock when the
    file is closed or the process exits or crashes, so a lock is never stale; the file itself
    is left in place (deleting it would let two processes lock different files).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            pid = fh.read().strip() or "unknown"
            raise SuiteError(f"suite {suite_id} is already running (pid {pid})") from None
        fh.seek(0)
        fh.truncate()
        fh.write(str(os.getpid()))
        fh.flush()
        yield


def backup_db(src: Path, dst: Path) -> None:
    """Copy a SQLite database (WAL included) to ``dst`` atomically, as one self-contained file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    source = sqlite3.connect(src)
    try:
        target = sqlite3.connect(tmp)
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    os.replace(tmp, dst)


def copy_results(run_dir: Path, dest: Path) -> None:
    """Copy a run's committed files to ``dest``, replacing any earlier copy (temp dir + rename)."""
    tmp = dest.with_name(f".{dest.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name in RESULT_FILES:
        if (run_dir / name).is_file():
            shutil.copyfile(run_dir / name, tmp / name)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)


# --- pre-flight ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cost:
    """Estimated (or known) LLM requests and tokens of one run."""

    requests: int
    tokens: int
    source: str = ""


def _median_cost(costs: list[tuple[int, int]], source: str) -> Cost:
    return Cost(
        math.ceil(statistics.median(c[0] for c in costs)),
        math.ceil(statistics.median(c[1] for c in costs)),
        source,
    )


def example_costs(examples_dir: Path) -> list[tuple[int, int]]:
    """(llm_calls, total tokens) of the committed example and dev runs."""
    costs = []
    for directory in (examples_dir, examples_dir / "dev-runs"):
        for path in sorted(directory.glob("*/metrics.json")) if directory.is_dir() else []:
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
                costs.append(
                    (int(m["llm_calls"]), int(m["prompt_tokens"] + m["completion_tokens"]))
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return costs


def estimate_cost(manifest: Manifest, config: str, examples_dir: Path) -> Cost:
    """Median cost of past runs: this config, else this suite, else committed examples."""
    entries = list(manifest.runs.values())
    same = [(e.llm_calls, e.total_tokens) for e in entries if e.config == config]
    suite = [(e.llm_calls, e.total_tokens) for e in entries]
    for costs, source in ((same, f"{config} runs"), (suite, "suite runs")):
        if costs:
            return _median_cost(costs, f"median of {len(costs)} {source}")
    examples = example_costs(examples_dir)
    if examples:
        return _median_cost(examples, f"median of {len(examples)} committed example runs")
    requests, tokens = DEFAULT_RUN_COST
    return Cost(requests, tokens, "default estimate")


# --- runner --------------------------------------------------------------------------------------

BackendFactory = Callable[[Settings, Sequence[str], QuotaLedger | None], ChatBackend]


def router_backend(
    settings: Settings, models: Sequence[str], ledger: QuotaLedger | None
) -> ChatBackend:
    """The live router restricted to the generation models, counting against the real ledger."""
    return RouterBackend.from_settings(settings, ledger=ledger, models=models)


@dataclass
class SuiteOutcome:
    """What one invocation did."""

    total: int
    done: int
    ran: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    paused: str | None = None  # why the suite stopped early (quota), None if nothing is left
    resets: dict[str, datetime] = field(default_factory=dict)


class SuiteRunner:
    """Runs the scheduled runs a suite has not finished yet."""

    def __init__(
        self,
        spec: SuiteSpec,
        settings: Settings,
        *,
        frozen_cache: bool = False,
        only: str | None = None,
        ledger: QuotaLedger | None = None,
        backend_factory: BackendFactory | None = None,
        search_providers: list[tuple[str, SearchProvider]] | None = None,
        fetcher: Callable[[str], str] | None = None,
        listener: Listener | None = None,
        notify: Callable[[str], None] = logger.info,
    ) -> None:
        if only is not None and only not in spec.configs:
            raise SuiteError(f"unknown config {only!r}; configs: {', '.join(spec.configs)}")
        self.spec = spec
        self.settings = settings  # the base settings: the real memory database holds the ledger
        self.frozen_cache = frozen_cache
        self.only = only
        self.ledger = ledger if ledger is not None else QuotaLedger.open(settings.db_path)
        self.backend_factory = backend_factory or router_backend
        self.search_providers = search_providers
        self.fetcher = fetcher
        self.listener = listener
        self.notify = notify
        self.paths = SuitePaths.for_suite(settings, spec.id)
        # Quota only counts for models whose provider has a key (the router skips the rest).
        self.quota_models = [
            m
            for m in spec.generation_models
            if provider_key(settings, PROVIDERS[m.partition("/")[0]])
        ]

    # --- manifest --------------------------------------------------------------------------

    def open_manifest(self) -> Manifest:
        """The suite's manifest; refuses to resume a suite whose definition changed."""
        digest = spec_hash(self.spec, self.settings)
        manifest = load_manifest(self.paths.manifest)
        if manifest is None:
            return Manifest(
                suite=self.spec.id,
                spec_hash=digest,
                frozen_cache=self.frozen_cache,
                spec=self.spec,
                run_settings=run_settings(self.settings),
            )
        if manifest.spec_hash != digest:
            raise SuiteError(
                f"suite {self.spec.id!r} changed since its runs started (tasks, configs, models, "
                "temperature or budgets); give the new definition a new id"
            )
        if manifest.frozen_cache != self.frozen_cache:
            flag = "with" if manifest.frozen_cache else "without"
            raise SuiteError(
                f"suite {self.spec.id!r} was started {flag} --frozen-cache; resume it so"
            )
        return manifest

    # --- run all ---------------------------------------------------------------------------

    def run(self) -> SuiteOutcome:
        """Run every unfinished scheduled run, in order, until done or out of quota.

        The whole invocation holds the suite's lock: a second one fails at once (SuiteError).
        """
        with suite_lock(self.paths.lock, self.spec.id):
            return self._run_schedule()

    def _run_schedule(self) -> SuiteOutcome:
        """The body of :meth:`run`, under the lock."""
        manifest = self.open_manifest()
        schedule = self.spec.schedule()
        outcome = SuiteOutcome(total=len(schedule), done=len(manifest.runs))
        for key in schedule:
            if key.key in manifest.runs:
                continue
            if self.only is not None and key.config != self.only:
                continue
            if key.parent is not None and not self._parent_ready(manifest, key.parent):
                outcome.skipped.append(key.key)
                self.notify(f"skip {key.key}: its cold run {key.parent.key} has not finished")
                continue
            reason = self._preflight(manifest, key)
            if reason is None:
                progress = f"{len(manifest.runs) + 1}/{outcome.total}"
                status = self._run_one(manifest, key, progress)
                if status != "discarded":
                    outcome.ran.append(key.key)
                    outcome.done = len(manifest.runs)
                    continue
                reason = f"{key.key} hit the daily quota mid-run; the run was discarded"
            outcome.paused = reason
            outcome.resets = self.resets()
            break
        return outcome

    def _parent_ready(self, manifest: Manifest, parent: RunKey) -> bool:
        """Whether the cold run finished and its database is still here to copy."""
        return (
            parent.key in manifest.runs and self.paths.parent_db(parent.task, parent.rep).is_file()
        )

    def resets(self) -> dict[str, datetime]:
        """When each generation provider's daily quota resets next."""
        providers = sorted({m.partition("/")[0] for m in self.spec.generation_models})
        return {p: self.ledger.next_reset(p) for p in providers}

    def _preflight(self, manifest: Manifest, key: RunKey) -> str | None:
        """None if today's remaining quota covers the run's estimated cost, else why not."""
        cost = estimate_cost(manifest, key.config, self.settings.examples_dir)
        requests, tokens = self.ledger.headroom(self.quota_models, QUOTA_SKIP_RATIO)
        if cost.requests <= requests and cost.tokens <= tokens:
            return None
        return (
            f"pre-flight: {key.key} needs ~{cost.requests} requests and ~{cost.tokens} tokens "
            f"({cost.source}); the generation models have {requests} requests and {tokens} "
            f"tokens left today below {QUOTA_SKIP_RATIO:.0%} of their daily caps"
        )

    # --- one run ---------------------------------------------------------------------------

    def run_settings_for(self, key: RunKey, data_dir: Path) -> Settings:
        """Base settings plus the config's switches (all three set explicitly) and its own dirs."""
        switches = {name: choices[0] for name, choices in ABLATION_CHOICES.items()}
        switches.update(self.spec.configs[key.config].ablations)
        return self.settings.with_overrides(
            data_dir=data_dir, runs_dir=self.paths.runs_dir, **switches
        )

    def _cache(self) -> DiskCache | None:
        if self.frozen_cache:  # one cache for the suite's whole life: every config sees the same
            return DiskCache(self.paths.cache, math.inf)
        if self.settings.cache_enabled:  # today's behaviour: the shared 24 h cache
            return DiskCache(self.settings.cache_dir, self.settings.cache_ttl_s)
        return None

    def _run_one(self, manifest: Manifest, key: RunKey, progress: str = "") -> str:
        """Run, record and file one run; returns its status ("discarded" for a quota stop).

        ``progress`` ("7/42") is shown when the run starts.
        """
        scratch = self.paths.scratch(key)
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True)
        try:
            settings = self.run_settings_for(key, scratch)
            if key.parent is not None:
                shutil.copyfile(self.paths.parent_db(key.task, key.rep), settings.db_path)
            final, run_dir = self._record(key, settings, progress)
            metrics = (final or {}).get("metrics") or {}
            if metrics.get("budget_reason") == "quota":
                manifest.discarded_for_quota[key.key] = (
                    manifest.discarded_for_quota.get(key.key, 0) + 1
                )
                manifest.save(self.paths.manifest)
                self.notify(f"discarded {key.key}: the daily quota ran out mid-run")
                return "discarded"
            entry = self._file(manifest, key, final, run_dir, settings)
            manifest.runs[key.key] = entry
            manifest.save(self.paths.manifest)  # last: a crash before this re-runs the run
            self.notify(run_summary(key.key, entry.status, entry.run_id, metrics))
            return entry.status
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _record(
        self, key: RunKey, settings: Settings, progress: str = ""
    ) -> tuple[dict[str, Any] | None, Path]:
        """Run the orchestrator with a cassette; return the run_finished payload and run dir."""
        goal = self.spec.task(key.task).goal
        backend = self.backend_factory(settings, self.spec.generation_models, self.ledger)
        orchestrator, cassette = recording_orchestrator(
            settings,
            goal,
            None,
            self.listener,
            live=backend,
            search_providers=self.search_providers,
            fetcher=self.fetcher,
            cache=self._cache(),
        )
        counter = f"{progress} " if progress else ""
        self.notify(f"run {counter}{key.key} ({orchestrator.run_id})")
        recorder = RunRecorder(settings.runs_dir, orchestrator.run_id)
        final: dict[str, Any] | None = None
        try:
            with cassette:
                for event in recorder.record(orchestrator.run(goal)):
                    final = _finished(event) or final
        finally:
            orchestrator.store.close()
        return final, recorder.run_dir

    def _file(
        self,
        manifest: Manifest,
        key: RunKey,
        final: dict[str, Any] | None,
        run_dir: Path,
        settings: Settings,
    ) -> ManifestEntry:
        """Gate and copy the run's results, keep a cold run's database, build its entry."""
        metrics = (final or {}).get("metrics") or {}
        findings = privacy_findings(
            (run_dir / name for name in RESULT_FILES), settings.personal_profile_patterns
        )
        if findings:
            status = "withheld"
            shutil.rmtree(self.paths.result_dir(key), ignore_errors=True)  # an earlier attempt's
            self.notify(f"withheld {key.key}: {'; '.join(findings)} (kept local in {run_dir})")
        else:
            status = "ok" if (final or {}).get("status") == "ok" else "failed"
            copy_results(run_dir, self.paths.result_dir(key))
        if key.parent is None and self.spec.has_warm_children(key.config):
            backup_db(settings.db_path, self.paths.parent_db(key.task, key.rep))
        parent = manifest.runs.get(key.parent.key) if key.parent else None
        return ManifestEntry(
            run_id=run_dir.name,
            config=key.config,
            task=key.task,
            rep=key.rep,
            parent=key.parent.key if key.parent else None,
            parent_run_id=parent.run_id if parent else None,
            status=status,
            withheld_reason="; ".join(findings) or None,
            budget_reason=metrics.get("budget_reason"),
            llm_calls=int(metrics.get("llm_calls") or 0),
            total_tokens=int(metrics.get("total_tokens") or 0),
            git_commit=metrics.get("git_commit") or git_commit(),
        )


def _seconds(value: Any) -> str:
    """Whole seconds, or n/a when unknown."""
    return "n/a" if value is None else f"{float(value):.0f}s"


def run_summary(key: str, status: str, run_id: str, metrics: dict[str, Any]) -> str:
    """One line per finished run: status, tokens and active vs waiting time."""
    tokens = int(metrics.get("total_tokens") or 0)
    return (
        f"done {key}: {status} · {tokens:,} tokens · active {_seconds(metrics.get('active_s'))}"
        f" · waiting {_seconds(metrics.get('wait_s'))} ({run_id})"
    )


def _finished(event: Event) -> dict[str, Any] | None:
    """The payload of a run_finished event, else None."""
    return event.payload if event.type == "run_finished" else None
