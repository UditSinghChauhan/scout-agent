"""Quota ledger (migration v2), daily-cap skipping in the router and the "quota" budget stop."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

import httpx2  # the openai SDK's HTTP client
import pytest

from scout.agent.orchestrator import Orchestrator
from scout.config import Candidate, Settings
from scout.llm import LLM, ChatResult, DailyCapReachedError, OpenAIBackend
from scout.memory.store import _MIGRATIONS, MemoryStore, reset_memory
from scout.quota import QuotaLedger
from scout.router import RouterBackend
from tests.fakes import FakeLLM
from tests.test_agent_core import (
    SEARCH_URL,
    brief_reply,
    finish_action,
    intake_reply,
    plan_reply,
    registry,
    search_action,
    settings_for,
)

A = Candidate("groq", "model-a")
B = Candidate("gemini", "model-b")
NOON = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


class Now:
    """Settable wall clock for the ledger."""

    def __init__(self, at: datetime = NOON) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at


def ledger(
    tmp_path: Path, caps: dict[str, tuple[int | None, int | None]], now: Now | None = None
) -> QuotaLedger:
    return QuotaLedger(MemoryStore(tmp_path / "scout.db").conn, now or Now(), caps=caps)


def seed(led: QuotaLedger, cand: Candidate, requests: int, tokens: int = 0) -> None:
    for _ in range(requests):
        led.record(cand.provider, cand.model, tokens // max(requests, 1))


def router(led: QuotaLedger, **backends: FakeLLM) -> RouterBackend:
    labels = {"a": A, "b": B}
    return RouterBackend(
        routes={"smart": [A, B], "fast": [A, B]},
        backends={labels[k].label: v for k, v in backends.items()},
        ledger=led,
    )


def ask(r: RouterBackend) -> ChatResult:
    return r.chat(
        model="", messages=[{"role": "user", "content": "x"}], json_mode=False, temperature=0
    )


# --- migration v2 --------------------------------------------------------------------------------


def _v1_db(path: Path) -> None:
    """A database as v1 left it: the baseline schema plus migration 1 only."""
    store = MemoryStore(path)
    store.conn.execute("DROP TABLE quota_usage")
    store.conn.execute("PRAGMA user_version = 1")
    store.conn.execute(
        "INSERT INTO facts (entity, claim, source_url, captured_at, confidence, provenance_checked)"
        " VALUES ('zoho', 'kept', 'https://zoho.com', '2026-11-01T00:00:00+00:00', 0.9, 1)"
    )
    store.conn.commit()
    store.close()


def test_migration_v2_applies_on_top_of_v1(tmp_path: Path) -> None:
    path = tmp_path / "scout.db"
    _v1_db(path)
    store = MemoryStore(path)
    version = store.conn.execute("PRAGMA user_version").fetchone()[0]
    columns = [r["name"] for r in store.conn.execute("PRAGMA table_info(quota_usage)")]
    assert version == len(_MIGRATIONS) == 2
    assert columns == ["provider", "model", "quota_day", "requests", "tokens", "updated_at"]
    assert [f.claim for f in store.facts("zoho")] == ["kept"]


def test_reset_keeps_the_quota_ledger(tmp_path: Path) -> None:
    led = ledger(tmp_path, {})
    seed(led, A, 3, 300)
    store = MemoryStore(tmp_path / "scout.db")
    store.add_feedback("r1", "Snapshot", "up")
    store.close()
    led.conn.close()
    reset_memory(tmp_path / "scout.db")
    after = QuotaLedger(MemoryStore(tmp_path / "scout.db").conn, Now(), caps={})
    assert (after.usage("groq", "model-a").requests, after.usage("groq", "model-a").tokens) == (
        3,
        300,
    )
    assert MemoryStore(tmp_path / "scout.db").feedback() == []


def test_reset_still_works_on_a_corrupt_database(tmp_path: Path) -> None:
    db = tmp_path / "scout.db"
    db.write_bytes(b"this is not a sqlite database" * 100)
    assert str(db) in reset_memory(db)
    assert not db.exists()


def test_two_connections_writing_the_ledger_do_not_raise(tmp_path: Path) -> None:
    path = tmp_path / "scout.db"
    MemoryStore(path).close()
    locked = threading.Event()
    errors: list[BaseException] = []

    def hold_lock() -> None:
        """Another writer (say the UI) holds the write lock for a moment."""
        holder = sqlite3.connect(path)
        holder.execute("BEGIN IMMEDIATE")
        locked.set()
        threading.Event().wait(0.3)
        holder.rollback()
        holder.close()

    def write() -> None:
        locked.wait()
        try:
            led = QuotaLedger(MemoryStore(path).conn, Now(), caps={})
            for _ in range(20):
                led.conn.execute(
                    "INSERT INTO quota_usage (provider, model, quota_day, requests) VALUES"
                    " ('groq', 'model-a', '2026-11-28', 1) ON CONFLICT DO UPDATE SET"
                    " requests = requests + 1"
                )
                led.conn.commit()
        except sqlite3.Error as exc:  # pragma: no cover - the failure this test guards against
            errors.append(exc)

    threads = [threading.Thread(target=f) for f in (hold_lock, write, write)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert ledger(tmp_path, {}).usage("groq", "model-a").requests == 40


# --- quota days ----------------------------------------------------------------------------------


def test_each_provider_rolls_over_at_its_own_reset_time(tmp_path: Path) -> None:
    now = Now(datetime(2026, 11, 28, 7, 59, tzinfo=UTC))  # 23:59 Pacific, Nov 27
    led = ledger(tmp_path, {}, now)
    led.record("gemini", "model-b", 10)
    led.record("groq", "model-a", 10)
    assert led.quota_day("gemini") == "2026-11-27" and led.quota_day("groq") == "2026-11-28"
    now.at = datetime(2026, 11, 28, 8, 1, tzinfo=UTC)  # 00:01 Pacific: Gemini's new day
    assert led.usage("gemini", "model-b").requests == 0
    assert led.usage("groq", "model-a").requests == 1  # Groq resets at UTC midnight
    assert led.next_reset("groq") == datetime(2026, 11, 29, tzinfo=UTC)
    now.at = datetime(2026, 11, 29, 0, 1, tzinfo=UTC)
    assert led.usage("groq", "model-a").requests == 0


def test_pacific_reset_follows_daylight_saving(tmp_path: Path) -> None:
    led = ledger(tmp_path, {}, Now(datetime(2026, 7, 1, 6, 59, tzinfo=UTC)))  # 23:59 PDT
    assert led.quota_day("gemini") == "2026-06-30"
    assert led.quota_day("gemini", datetime(2026, 7, 1, 7, 0, tzinfo=UTC)) == "2026-07-01"


# --- router --------------------------------------------------------------------------------------


def test_router_skips_a_model_at_90_percent_of_its_cap(tmp_path: Path) -> None:
    led = ledger(tmp_path, {A.label: (10, None), B.label: (10, None)})
    seed(led, A, 9)
    a, b = FakeLLM(["a"]), FakeLLM(["b"])
    r = router(led, a=a, b=b)
    result = ask(r)
    assert result.model == "model-b" and a.calls == 0
    assert led.usage("gemini", "model-b").requests == 1


def test_token_cap_also_counts(tmp_path: Path) -> None:
    led = ledger(tmp_path, {A.label: (None, 1_000)})
    seed(led, A, 1, 950)
    assert led.near_cap("groq", "model-a", 0.9)
    assert not led.near_cap("groq", "model-a", 1.0)


def test_model_without_a_known_cap_is_never_skipped(tmp_path: Path) -> None:
    led = ledger(tmp_path, {})
    seed(led, A, 2_000)  # twice Groq's published 1K RPD
    assert not led.near_cap("groq", "model-a", 0.9)
    assert led.usage("groq", "model-a").fraction is None


def test_every_model_at_cap_raises_daily_cap_reached(tmp_path: Path) -> None:
    led = ledger(tmp_path, {A.label: (10, None), B.label: (10, None)})
    seed(led, A, 9)
    seed(led, B, 10)
    a, b = FakeLLM(["a"]), FakeLLM(["b"])
    llm = LLM(settings=Settings(), backend=router(led, a=a, b=b))
    with pytest.raises(DailyCapReachedError, match="daily cap"):
        llm.complete([{"role": "user", "content": "x"}])
    assert llm.quota_stopped and a.calls == b.calls == 0


def test_provider_daily_quota_marks_the_model_exhausted(tmp_path: Path) -> None:
    from scout.llm import QuotaExhaustedError

    led = ledger(tmp_path, {A.label: (10, None)})
    r = router(led, a=FakeLLM([QuotaExhaustedError("RPD")]), b=FakeLLM(["b"]))
    ask(r)
    assert led.usage("groq", "model-a").requests == 10  # the next run skips it up front


def _groq_reply(remaining: str) -> httpx2.MockTransport:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "model-a",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
        headers = {
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": remaining,
            "x-ratelimit-limit-tokens": "8000",  # per minute: must not touch the daily count
            "x-ratelimit-remaining-tokens": "10",
        }
        return httpx2.Response(200, json=body, headers=headers)

    return httpx2.MockTransport(handler)


def test_rate_limit_headers_correct_the_ledger(tmp_path: Path) -> None:
    backend = OpenAIBackend(
        "test-key",
        "https://api.groq.example/openai/v1",
        provider="groq",
        http_client=httpx2.Client(transport=_groq_reply("990")),
    )
    led = ledger(tmp_path, {A.label: (1_000, 200_000)})
    r = RouterBackend(routes={"smart": [A]}, backends={A.label: backend}, ledger=led)
    result = ask(r)
    assert result.remaining_requests == 990
    usage = led.usage("groq", "model-a")
    assert (usage.requests, usage.tokens) == (10, 7)  # 1000 - 990 used today, from any machine


# --- the "quota" budget stop ---------------------------------------------------------------------


def _quota_run(tmp_path: Path, seeded: int, cap: int, script: list) -> tuple[dict, QuotaLedger]:
    settings = settings_for(tmp_path)
    led = ledger(tmp_path, {A.label: (cap, None)})
    seed(led, A, seeded)
    fake = FakeLLM(script)
    backend = RouterBackend(
        routes={"smart": [A], "fast": [A]}, backends={A.label: fake}, ledger=led
    )
    llm = LLM(settings=settings, backend=backend, sleep=fake.sleeps.append)
    orch = Orchestrator(settings, llm=llm, registry=registry(settings))
    events = list(orch.run("Research Zoho as a prospect"))
    return events[-1].payload, led


def test_crossing_90_percent_still_writes_a_real_brief_then_stops_with_quota(
    tmp_path: Path,
) -> None:
    # Cap 25, 19 used: intake, plan, one search and one finish bring it to 23 (92%), so the
    # critic is skipped and the run stops; synthesis may use the last 10% and writes the brief.
    script = [
        intake_reply(),
        plan_reply(2),
        search_action(),
        finish_action(SEARCH_URL),
        brief_reply(["E1"]),
        {"lessons": []},
    ]
    final, led = _quota_run(tmp_path, 19, 25, script)
    metrics = final["metrics"]
    assert metrics["budget_reason"] == "quota"
    assert final["brief"]["title"] == "Zoho as a prospect"  # synthesized, not fallback_brief
    assert "Zoho hires freshers through campus drives." in final["report_md"]
    assert metrics["critique_verdicts"] == {}
    assert led.usage("groq", "model-a").requests == 25  # the synthesis reserve, never more


def test_every_model_at_cap_from_the_start_stops_with_quota(tmp_path: Path) -> None:
    final, led = _quota_run(tmp_path, 10, 10, [intake_reply()])
    assert final["metrics"]["budget_reason"] == "quota"
    assert final["metrics"]["llm_calls"] == 0
    assert led.usage("groq", "model-a").requests == 10


# --- headroom (eval suite pre-flight) ------------------------------------------------------------


def test_headroom_sums_known_caps_below_the_skip_ratio(tmp_path: Path) -> None:
    c = Candidate("gemini", "model-c")
    caps = {A.label: (100, 10_000), B.label: (20, None), c.label: (None, None)}
    led = ledger(tmp_path, caps)
    seed(led, A, 10, 2_000)
    # A: 90 - 10 requests, 9000 - 2000 tokens. B: 18 requests, unknown tokens add nothing.
    # C has no known cap and adds nothing at all.
    assert led.headroom([A.label, B.label, c.label]) == (80 + 18, 7_000)
    seed(led, B, 18)  # B now at 90%: skipped by the router, so it adds no headroom
    assert led.headroom([A.label, B.label]) == (80, 7_000)
    assert led.headroom([A.label], ratio=1.0) == (90, 8_000)


# --- generation-model allow-list -----------------------------------------------------------------


def test_router_allow_list_restricts_every_tier() -> None:
    settings = Settings(groq_api_key="g", gemini_api_key="m")
    models = ["groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b", "gemini/gemini-3.8-flash"]
    router_ = RouterBackend.from_settings(settings, models=models)
    for tier in ("smart", "fast"):
        labels = [c.label for c in router_.routes[tier]]
        assert sorted(labels) == sorted(models)
        assert "groq/qwen/qwen3.8-27b" not in labels
    assert [c.label for c in router_.routes["smart"]][0] == "groq/openai/gpt-oss-120b"
    assert set(router_.backends) == set(models)
    full = RouterBackend.from_settings(settings)
    assert "groq/qwen/qwen3.8-27b" in [c.label for c in full.routes["fast"]]


def test_router_allow_list_rejects_unknown_models() -> None:
    settings = Settings(groq_api_key="g")
    with pytest.raises(ValueError, match="known models"):
        RouterBackend.from_settings(settings, models=["groq/llama-9"])
    with pytest.raises(ValueError):
        RouterBackend.from_settings(settings, models=[])
