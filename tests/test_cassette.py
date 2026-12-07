"""Record/replay cassettes: a recorded run replays exactly, offline, and a miss never goes live."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from scout.cassette import (
    CASSETTE_FILE,
    SNAPSHOT_FILE,
    Cassette,
    CassetteBackend,
    CassetteMissError,
    cassette_mode,
    llm_request,
    request_key,
)
from scout.config import REPO_ROOT, Candidate, Settings
from scout.events import Event, RunRecorder
from scout.llm import QuotaExhaustedError, TransientLLMError
from scout.memory.store import MemoryStore
from scout.router import RouterBackend
from scout.schemas import Evidence
from scout.session import recording_orchestrator, replay_orchestrator
from tests.fakes import FakeLLM, FakeSearch
from tests.test_agent_core import (
    COMPLETE,
    PAGE_URL,
    SEARCH_URL,
    brief_reply,
    fake_fetch,
    fetch_action,
    finish_action,
    intake_reply,
    plan_reply,
    search_action,
)

GOAL = "Research Zoho as a prospect"
CONTEXT = "we sell campus hiring software"
A = Candidate("groq", "model-a")
B = Candidate("gemini", "model-b")
# Metrics measured with the wall clock (the event timestamps differ between runs anyway).
WALL_CLOCK = {"latency_s", "wait_s", "active_s"}


def happy_script() -> list[Any]:
    """Replies for a two-step run; the LLM entry index of each stage's first call is fixed."""
    return [
        intake_reply(),  # 0 intake
        plan_reply(2),  # 1 plan
        search_action(),  # 2 execute
        fetch_action(),
        finish_action(SEARCH_URL, PAGE_URL),
        COMPLETE,
        search_action("zoho news"),
        finish_action("https://example.com/zoho-news/2"),
        COMPLETE,
        brief_reply(["E1", "E2", "E3"]),  # 9 synthesize
        {"lessons": ["For hiring volume, search the careers page before news."]},
    ]


FIRST_LLM_ENTRY = {"intake": 0, "plan": 1, "execute": 2, "synthesize": 9}


def settings_for(tmp_path: Path) -> Settings:
    return Settings(
        scout_model="fake-model",
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        cache_enabled=False,
        max_wall_clock_s=10_000,
    )


def seed_memory(settings: Settings) -> None:
    """A remembered fact, so the planner prompt and recall_memory depend on memory."""
    store = MemoryStore(settings.db_path)
    fact = Evidence(
        id="E1",
        claim="Zoho is headquartered in Chennai.",
        source_url="https://en.wikipedia.org/wiki/Zoho_Corporation",
        snippet="Zoho is headquartered in Chennai.",
        topic="overview",
    )  # type: ignore[call-arg]
    store.add_facts("zoho", [fact], "earlier-run")
    store.close()


class Recorded:
    """A recorded run: its directory, final payload, events and the fakes that served it."""

    def __init__(
        self, run_dir: Path, events: list[Event], fakes: list[FakeLLM], search: FakeSearch
    ) -> None:
        self.run_dir = run_dir
        self.events = events
        self.final = events[-1].payload
        self.fakes = fakes
        self.search = search


def record(
    tmp_path: Path,
    live: Any,
    fakes: list[FakeLLM],
    clock: Any = time.monotonic,
    **overrides: Any,
) -> Recorded:
    settings = settings_for(tmp_path).with_overrides(**overrides)
    seed_memory(settings)
    search = FakeSearch()
    orch, cassette = recording_orchestrator(
        settings,
        GOAL,
        CONTEXT,
        live=live,
        search_providers=[search.provider("fake")],
        fetcher=fake_fetch,
        sleep=lambda _s: None,
        clock=clock,
    )
    recorder = RunRecorder(settings.runs_dir, orch.run_id)
    with cassette:
        events = list(recorder.record(orch.run(GOAL, CONTEXT)))
    orch.store.close()
    return Recorded(recorder.run_dir, events, fakes, search)


def record_routed(tmp_path: Path) -> Recorded:
    """Model A is out of daily quota (failover to B), and B rate-limits once (a backoff)."""
    a = FakeLLM([QuotaExhaustedError("RPD", reset_after=3600)])
    script = happy_script()
    script.insert(2, TransientLLMError("429", retry_after=2))
    b = FakeLLM(script)
    live = RouterBackend(
        routes={"smart": [A, B], "fast": [A, B]}, backends={A.label: a, B.label: b}
    )
    return record(tmp_path, live, [a, b])


def replay(run_dir: Path, work: Path) -> tuple[list[Event], Cassette]:
    work.mkdir(exist_ok=True)
    orch, cassette = replay_orchestrator(run_dir, work)
    events = list(RunRecorder(run_dir, "replay").record(orch.run(GOAL, CONTEXT)))
    orch.store.close()
    return events, cassette


def strip_wall_clock(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k not in WALL_CLOCK}


# --- record then replay --------------------------------------------------------------------------


def test_replay_reproduces_the_brief_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = record_routed(tmp_path)
    assert rec.final["status"] == "ok"
    assert rec.final["metrics"]["provider_switches"] >= 1
    assert "rate_limited" in [e.type for e in rec.events]
    calls = [f.calls for f in rec.fakes]
    queries = list(rec.search.queries)
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)

    events, cassette = replay(rec.run_dir, tmp_path / "work")

    final = events[-1].payload
    assert final["report_md"] == rec.final["report_md"]
    assert (rec.run_dir / "replay" / "report.md").read_bytes() == (
        rec.run_dir / "report.md"
    ).read_bytes()
    assert strip_wall_clock(final["metrics"]) == strip_wall_clock(rec.final["metrics"])
    assert [(e.stage, e.type) for e in events] == [(e.stage, e.type) for e in rec.events]
    assert [f.calls for f in rec.fakes] == calls  # no LLM call went to a backend
    assert rec.search.queries == queries  # no search went to a provider
    assert slept == []  # the recorded 2 s backoff was not slept
    assert cassette.unused == 0 and cassette.used == cassette.total


def test_replay_never_touches_the_real_memory(tmp_path: Path) -> None:
    rec = record_routed(tmp_path)
    db = settings_for(tmp_path).db_path
    before = db.read_bytes()
    replay(rec.run_dir, tmp_path / "work")
    assert db.read_bytes() == before


def test_replay_needs_the_memory_the_run_saw(tmp_path: Path) -> None:
    """The remembered fact is in the planner prompt: without the snapshot, replay must miss."""
    rec = record_routed(tmp_path)
    (rec.run_dir / SNAPSHOT_FILE).unlink()
    with pytest.raises(CassetteMissError):
        replay(rec.run_dir, tmp_path / "work")


def test_a_wall_clock_stop_replays_although_the_replay_is_instant(tmp_path: Path) -> None:
    class Slow:
        """Recorded clock: every reading is 40 s later (a slow, rate-limited live run)."""

        t = 0.0

        def __call__(self) -> float:
            self.t += 40.0
            return self.t

    fake = FakeLLM(happy_script())
    rec = record(tmp_path, fake, [fake], clock=Slow(), max_wall_clock_s=400)
    assert "wall clock" in (rec.final["metrics"]["budget_reason"] or "")
    events, cassette = replay(rec.run_dir, tmp_path / "work")
    final = events[-1].payload
    assert final["metrics"] == rec.final["metrics"]  # recorded clock: even latency matches
    assert final["report_md"] == rec.final["report_md"]
    assert cassette.unused == 0


def test_cassette_and_snapshot_are_written_next_to_the_run(tmp_path: Path) -> None:
    rec = record_routed(tmp_path)
    lines = [json.loads(x) for x in (rec.run_dir / CASSETTE_FILE).read_text().splitlines()]
    header, entries = lines[0], lines[1:]
    assert header["kind"] == "header" and header["goal"] == GOAL
    assert not any("api_key" in k for k in header["settings"])
    llm = [e for e in entries if e["kind"] == "llm"]
    answered = [
        e["response"]["provider"] + "/" + e["response"]["model"] for e in llm if "response" in e
    ]
    assert set(answered) == {B.label}  # the value records who answered
    assert any(e.get("error", {}).get("type") == "TransientLLMError" for e in llm)
    assert {e["kind"] for e in entries} >= {"llm", "web_search", "fetch_page", "clock"}
    assert (rec.run_dir / SNAPSHOT_FILE).is_file()


# --- strict replay -------------------------------------------------------------------------------


def _open_fds_under(path: Path) -> list[str]:
    fd_dir = Path("/proc/self/fd")
    out = []
    for fd in fd_dir.iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith(str(path)):
            out.append(target)
    return out


def _drop_llm_entry(run_dir: Path, index: int) -> None:
    path = run_dir / CASSETTE_FILE
    lines = path.read_text().splitlines()
    llm_lines = [i for i, line in enumerate(lines) if json.loads(line)["kind"] == "llm"]
    del lines[llm_lines[index]]
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("stage", list(FIRST_LLM_ENTRY))
def test_a_replay_miss_escapes_from_every_stage(tmp_path: Path, stage: str) -> None:
    fake = FakeLLM(happy_script())
    rec = record(tmp_path, fake, [fake])
    _drop_llm_entry(rec.run_dir, FIRST_LLM_ENTRY[stage])
    work = tmp_path / "work"
    work.mkdir()
    orch, _cassette = replay_orchestrator(rec.run_dir, work)
    recorder = RunRecorder(rec.run_dir, "replay")

    with pytest.raises(CassetteMissError, match="no recorded llm answer"):
        for _event in recorder.record(orch.run(GOAL, CONTEXT)):
            pass

    trace = (rec.run_dir / "replay" / "trace.jsonl").read_text().splitlines()
    assert json.loads(trace[-1])["stage"] == stage
    assert not any(json.loads(line)["type"] == "run_finished" for line in trace)
    if Path("/proc/self/fd").is_dir():
        assert _open_fds_under(rec.run_dir) == []
    orch.store.close()


def test_a_used_up_answer_is_a_miss_too(tmp_path: Path) -> None:
    path = tmp_path / CASSETTE_FILE
    request = llm_request([{"role": "user", "content": "hi"}], False, 0.2, "smart")
    with Cassette.record(path, {"run_id": "r"}) as cassette:
        CassetteBackend(cassette, FakeLLM(["once"])).chat(
            model="", messages=request["messages"], json_mode=False, temperature=0.2
        )
    backend = CassetteBackend(Cassette.replay(path), routed=True)
    assert (
        backend.chat(model="", messages=request["messages"], json_mode=False, temperature=0.2).text
        == "once"
    )
    with pytest.raises(CassetteMissError, match="already used"):
        backend.chat(model="", messages=request["messages"], json_mode=False, temperature=0.2)


def test_a_tool_error_replays_with_the_same_type_and_message(tmp_path: Path) -> None:
    from scout.tools.registry import build_registry
    from scout.tools.web_search import SearchError

    settings = settings_for(tmp_path)
    failing = FakeSearch(error=RuntimeError("tavily 432"))
    path = tmp_path / CASSETTE_FILE
    with Cassette.record(path, {"run_id": "r"}) as cassette:
        live = build_registry(settings, [failing.provider("tavily")], cache=None, cassette=cassette)
        recorded = live.run("web_search", {"query": "zoho"}).observation
    replayed = (
        build_registry(settings, [], cache=None, cassette=Cassette.replay(path))
        .run("web_search", {"query": "zoho"})
        .observation
    )
    assert not recorded.ok and SearchError.__name__ in (recorded.error or "")
    assert replayed.content == recorded.content and replayed.error == recorded.error


def test_a_router_cooldown_replays_with_its_wait_and_kind(tmp_path: Path) -> None:
    from scout.llm import CooldownError, LLMError

    path = tmp_path / CASSETTE_FILE
    request = llm_request([{"role": "user", "content": "hi"}], False, 0.2, "smart")
    cooling = CooldownError("No LLM candidate available (x)", 30.0, daily=False)
    with Cassette.record(path, {"run_id": "r"}) as cassette, pytest.raises(CooldownError):
        CassetteBackend(cassette, FakeLLM([cooling])).chat(
            model="", messages=request["messages"], json_mode=False, temperature=0.2
        )
    backend = CassetteBackend(Cassette.replay(path), routed=True)
    with pytest.raises(CooldownError, match="No LLM candidate available") as replayed:
        backend.chat(model="", messages=request["messages"], json_mode=False, temperature=0.2)
    assert isinstance(replayed.value, LLMError)
    assert (replayed.value.retry_after, replayed.value.daily) == (30.0, False)


def test_a_miss_is_not_an_exception_the_stages_can_swallow() -> None:
    assert not issubclass(CassetteMissError, Exception)


# --- keys ----------------------------------------------------------------------------------------


def test_the_llm_key_ignores_provider_and_model(tmp_path: Path) -> None:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "Zoho?"}]
    keys = []
    for i, cand in enumerate((A, B)):
        path = tmp_path / f"{i}.jsonl"
        live = RouterBackend(routes={"smart": [cand]}, backends={cand.label: FakeLLM(["same"])})
        with Cassette.record(path, {"run_id": str(i)}) as cassette:
            CassetteBackend(cassette, live).chat(
                model=f"requested-{i}", messages=messages, json_mode=True, temperature=0.2
            )
        [entry] = [json.loads(x) for x in path.read_text().splitlines()[1:]]
        assert entry["response"]["provider"] == cand.provider  # who answered is recorded
        keys.append(entry["key"])
    assert keys[0] == keys[1] == request_key("llm", llm_request(messages, True, 0.2, "smart"))
    # A cassette recorded on Gemini answers the same request whatever model is asked for.
    replayed = CassetteBackend(Cassette.replay(tmp_path / "1.jsonl"), routed=True).chat(
        model="anything", messages=messages, json_mode=True, temperature=0.2
    )
    assert (replayed.provider, replayed.text) == ("gemini", "same")


def test_the_key_covers_messages_and_parameters() -> None:
    base = llm_request([{"role": "user", "content": "x"}], False, 0.2, "smart")
    assert request_key("llm", base) != request_key("llm", {**base, "tier": "fast"})
    assert request_key("llm", base) != request_key("llm", {**base, "temperature": 0.0})
    assert request_key("web_search", {"query": "zoho", "max_results": 5}) == request_key(
        "web_search", {"max_results": 5, "query": "zoho"}
    )


def test_cassette_mode_is_validated() -> None:
    assert cassette_mode("") == "off" and cassette_mode(" Record ") == "record"
    with pytest.raises(ValueError, match="SCOUT_CASSETTE"):
        cassette_mode("rewind")


# --- local only ----------------------------------------------------------------------------------


def test_no_cassette_or_memory_snapshot_is_tracked() -> None:
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    names = {Path(p).name for p in tracked}
    assert CASSETTE_FILE not in names and SNAPSHOT_FILE not in names
