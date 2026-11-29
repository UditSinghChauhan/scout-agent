"""Build orchestrators that record a live run to a cassette, or replay one exactly.

Recording keeps everything a replay needs next to the run: ``cassette.jsonl`` (header, every LLM,
search and fetch call, every clock reading) and ``memory.db`` (the memory database as the run
found it). Replay rebuilds the run from those two files alone: same settings, run id, start time
and memory, no network, no quota, no sleeping.
"""

from __future__ import annotations

import difflib
import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

from scout.agent.orchestrator import Orchestrator, new_run_id
from scout.cassette import (
    CASSETTE_FILE,
    SNAPSHOT_FILE,
    Cassette,
    CassetteBackend,
    CassetteClock,
    CassetteMissError,
)
from scout.config import Settings, git_commit
from scout.llm import LLM, ChatBackend, make_backend
from scout.memory.store import MemoryStore, now_utc
from scout.tools.cache import DiskCache
from scout.tools.registry import build_registry
from scout.tools.web_search import SearchProvider

# Settings a replay must not inherit: where files live, and the cassette mode itself.
_NOT_REPLAYED = {"cassette", "data_dir", "runs_dir", "examples_dir"}
Listener = Callable[[str, dict[str, object]], None]


def header_settings(settings: Settings) -> dict[str, Any]:
    """The settings that shape a run, minus secrets (``repr=False`` fields) and paths."""
    out: dict[str, Any] = {}
    for f in fields(Settings):
        if not f.repr or f.name in _NOT_REPLAYED:
            continue
        value = getattr(settings, f.name)
        out[f.name] = list(value) if isinstance(value, tuple) else value
    return out


def settings_from_header(values: dict[str, Any], work_dir: Path) -> Settings:
    """Settings for a replay: the recorded values, files under ``work_dir``, no disk cache."""
    defaults = Settings()
    known = {f.name for f in fields(Settings)} - _NOT_REPLAYED
    kwargs: dict[str, Any] = {}
    for name, value in values.items():
        if name in known:
            kwargs[name] = tuple(value) if isinstance(getattr(defaults, name), tuple) else value
    return Settings(**kwargs).with_overrides(
        data_dir=work_dir, runs_dir=work_dir, cache_enabled=False
    )


def recording_orchestrator(
    settings: Settings,
    goal: str,
    user_context: str | None = None,
    listener: Listener | None = None,
    *,
    live: ChatBackend | None = None,
    search_providers: list[tuple[str, SearchProvider]] | None = None,
    fetcher: Callable[[str], str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    cache: DiskCache | None = None,
) -> tuple[Orchestrator, Cassette]:
    """A live orchestrator whose LLM, search, fetch and clock are recorded to a new cassette.

    ``live``, ``search_providers``, ``fetcher``, ``sleep`` and ``clock`` default to the real
    ones; tests inject fakes. ``cache`` replaces the default disk cache (the eval suite's frozen
    one). The caller owns the cassette: use it as a context manager.
    """
    run_id = new_run_id()
    run_dir = settings.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(settings.db_path)
    snapshot = sqlite3.connect(run_dir / SNAPSHOT_FILE)  # one self-contained file
    try:
        store.conn.backup(snapshot)
    finally:
        snapshot.close()
    if live is None:
        live = make_backend(settings, time.monotonic)  # the router keeps the real clock
    started_at = now_utc()
    header = {
        "run_id": run_id,
        "goal": goal,
        "user_context": user_context,
        "started_at": started_at.isoformat(),
        "routed": bool(getattr(live, "is_router", False)),
        "git_commit": git_commit(),
        "settings": header_settings(settings),
    }
    cassette = Cassette.record(run_dir / CASSETTE_FILE, header)
    llm = LLM(
        settings=settings,
        backend=CassetteBackend(cassette, live),
        sleep=sleep,
        clock=CassetteClock(cassette, clock),
    )
    registry = build_registry(
        settings,
        search_providers,
        fetcher,
        cache=cache,
        store=store,
        cassette=cassette,
        now=lambda: started_at,
    )
    orchestrator = Orchestrator(
        settings,
        llm=llm,
        registry=registry,
        run_id=run_id,
        store=store,
        listener=listener,
        started_at=started_at,
    )
    return orchestrator, cassette


def _no_live_call(*_args: object) -> NoReturn:
    """Search provider and fetcher of a replay: the cassette answers, the network never does."""
    raise CassetteMissError("cassette miss: the replay tried a live search or fetch")


def replay_orchestrator(run_dir: Path, work_dir: Path) -> tuple[Orchestrator, Cassette]:
    """An orchestrator that re-executes a recorded run from its cassette and memory snapshot.

    ``work_dir`` holds the replay's own copy of the memory database (the run still learns, but
    only into the copy). The real memory database, quota ledger and network are never touched.
    """
    cassette = Cassette.replay(run_dir / CASSETTE_FILE)
    header = cassette.header
    settings = settings_from_header(header["settings"], work_dir)
    snapshot = run_dir / SNAPSHOT_FILE
    if snapshot.is_file():
        shutil.copyfile(snapshot, settings.db_path)
    store = MemoryStore(settings.db_path)
    started_at = datetime.fromisoformat(header["started_at"])
    llm = LLM(
        settings=settings,
        backend=CassetteBackend(cassette, routed=bool(header.get("routed"))),
        sleep=lambda _seconds: None,
        clock=CassetteClock(cassette, time.monotonic),
    )
    registry = build_registry(
        settings,
        search_providers=[("replay", _no_live_call)],
        fetcher=_no_live_call,
        cache=None,
        store=store,
        cassette=cassette,
        now=lambda: started_at,
    )
    orchestrator = Orchestrator(
        settings,
        llm=llm,
        registry=registry,
        run_id=header["run_id"],
        store=store,
        started_at=started_at,
    )
    return orchestrator, cassette


def report_diff(recorded: Path, replayed: Path, max_lines: int = 40) -> str | None:
    """None when both report files are byte-identical (or both absent), else a short diff."""
    old = recorded.read_bytes() if recorded.is_file() else None
    new = replayed.read_bytes() if replayed.is_file() else None
    if old == new:
        return None
    diff = difflib.unified_diff(
        (old or b"").decode("utf-8", "replace").splitlines(),
        (new or b"").decode("utf-8", "replace").splitlines(),
        str(recorded),
        str(replayed),
        lineterm="",
    )
    lines = list(diff)
    if not lines:  # same text, different bytes (line endings, trailing newline)
        return f"{recorded} and {replayed} differ only in whitespace or line endings"
    more = f"\n... {len(lines) - max_lines} more lines" if len(lines) > max_lines else ""
    return "\n".join(lines[:max_lines]) + more
