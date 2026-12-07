"""LLM judge: reply parsing with one repair, swap consistency, blindness, quota, resume (fakes)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scout.config import Settings
from scout.judge import (
    JUDGEMENTS_FILE,
    PAIRWISE_FILE,
    JudgeError,
    JudgeRunner,
    PairVerdict,
    append_jsonl,
    blind_render,
    combine,
    read_jsonl,
    support_schema,
)
from scout.llm import (
    LLM,
    DailyCapReachedError,
    LLMValidationError,
    QuotaExhaustedError,
    TransientLLMError,
)
from scout.quota import QuotaLedger
from scout.router import RouterBackend
from scout.schemas import Brief
from scout.suite import SuiteError
from tests.fakes import FakeLLM
from tests.scoring_fixtures import (
    GENERATION,
    JUDGE,
    SPEC,
    FakeJudge,
    RouterFactory,
    judge_settings,
    run_id,
    write_suite,
)
from tests.scoring_fixtures import ledger as make_ledger


def runner(
    tmp_path: Path,
    suite_dir: Path,
    judge: FakeJudge,
    ledger: QuotaLedger | None = None,
    backend_factory: RouterFactory | None = None,
    **kwargs: Any,
) -> JudgeRunner:
    return JudgeRunner(
        suite_dir,
        JUDGE,
        judge_settings(tmp_path),
        ledger=ledger if ledger is not None else make_ledger(tmp_path),
        backend_factory=backend_factory or RouterFactory(judge.fake),
        **kwargs,
    )


class FakeClock:
    """The router's monotonic clock; the judge's ``sleep`` advances it instead of waiting."""

    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


class ClockedRouterFactory(RouterFactory):
    """The real router (fake backends) on a fake clock, so a cooldown ends when the judge sleeps."""

    def __init__(self, judge: FakeJudge, clock: FakeClock) -> None:
        super().__init__(judge.fake)
        self.clock = clock

    def __call__(
        self, settings: Settings, models: Sequence[str], quota: QuotaLedger | None
    ) -> RouterBackend:
        router = super().__call__(settings, models, quota)
        assert isinstance(router, RouterBackend)
        router.clock = self.clock
        return router


NOW = datetime(2026, 12, 7, 13, 0, tzinfo=UTC)


# --- swap consistency ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "first, second, outcome",
    [
        ("A", "B", "win"),  # purpose-aware chosen in both orders
        ("B", "A", "loss"),  # generic chosen in both orders
        ("A", "A", "tie"),  # always the first position: order bias, not a preference
        ("B", "B", "tie"),
        ("tie", "B", "tie"),
        ("A", "tie", "tie"),
        ("tie", "tie", "tie"),
    ],
)
def test_a_win_needs_both_orders_to_agree(first: str, second: str, outcome: str) -> None:
    assert combine(first, second) == outcome


# --- reply parsing -------------------------------------------------------------------------------


def _llm(fake: FakeLLM) -> LLM:
    return fake.llm(Settings(scout_model="judge"))


ASK = [{"role": "user", "content": "x"}]


def test_support_reply_is_repaired_once() -> None:
    schema = support_schema(["T1", "S1C1"])
    good = {
        "verdicts": [{"id": "T1", "verdict": "supported"}, {"id": "S1C1", "verdict": "partial"}]
    }
    fake = FakeLLM(["not json at all", good])
    reply = _llm(fake).complete_json(ASK, schema)
    assert [v.verdict for v in reply.verdicts] == ["supported", "partial"]
    assert fake.calls == 2 and "not json at all" in fake.requests[1].messages[-2]["content"]


@pytest.mark.parametrize(
    "bad",
    [
        {"verdicts": [{"id": "T1", "verdict": "supported"}]},  # a claim missing
        {"verdicts": [{"id": "T1", "verdict": "true"}, {"id": "S1C1", "verdict": "partial"}]},
        {
            "verdicts": [
                {"id": "T1", "verdict": "supported"},
                {"id": "S1C1", "verdict": "partial"},
                {"id": "S9C9", "verdict": "partial"},
            ]
        },
    ],
)
def test_wrong_ids_or_labels_trigger_the_repair_then_fail(bad: dict) -> None:
    schema = support_schema(["T1", "S1C1"])
    fake = FakeLLM([bad, bad])
    with pytest.raises(LLMValidationError):
        _llm(fake).complete_json(ASK, schema)
    assert fake.calls == 2


def test_schemas_for_different_briefs_do_not_share_ids() -> None:
    one, two = support_schema(["T1"]), support_schema(["T1", "T2"])
    assert one.model_validate({"verdicts": [{"id": "T1", "verdict": "partial"}]})
    with pytest.raises(ValueError):
        two.model_validate({"verdicts": [{"id": "T1", "verdict": "partial"}]})
    assert PairVerdict.model_validate({"winner": "tie"}).winner == "tie"


# --- blindness -----------------------------------------------------------------------------------


def test_blind_render_drops_markers_urls_and_purpose() -> None:
    brief = Brief.model_validate(
        {
            "title": "Zoho [1]",
            "purpose_type": "sales_prospect",
            "summary": [{"text": "18k staff [E1] (https://zoho.com/x)", "evidence_ids": ["E1"]}],
            "sections": [{"title": "Risks", "claims": []}],
        }
    )
    text = blind_render(brief)
    assert "[1]" not in text and "[E1]" not in text and "https://" not in text
    assert "sales_prospect" not in text and "(nothing verified)" in text


def test_the_judge_never_sees_configs_switches_or_run_ids(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    judge = FakeJudge()
    runner(tmp_path, suite_dir, judge).run()
    prompts = judge.prompts()
    assert len(prompts) == 12 + 8  # 12 briefs; 2 tasks x 2 repeats x 2 orders
    # Config names, switch names and values, the brief's purpose label and run ids. (The rubric
    # itself talks about "the stated purpose" of the goal: that is the task, not the config.)
    secrets = [*SPEC.configs, "generic", "ablation", "playbook", "critic", "lessons"]
    secrets += ["purpose_type", "sales_prospect", "warm", "cold"]
    secrets += [run_id(k.config, k.task, k.rep) for k in SPEC.schedule()]
    for prompt in prompts:
        lowered = prompt.lower()
        assert not [s for s in secrets if s.lower() in lowered]


# --- runner: model, records, resume, quota -------------------------------------------------------


def test_judge_records_verdicts_and_swapped_pairs(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    judge = FakeJudge(biased_goals=["Analyse Unstop."])
    factory = RouterFactory(judge.fake)
    outcome = runner(tmp_path, suite_dir, judge, backend_factory=factory).run()
    assert outcome.paused is None and outcome.skipped == [] and len(outcome.judged) == 20
    assert factory.offered == [[JUDGE]]  # the router only ever offers the judge model
    support = read_jsonl(suite_dir / "scores" / JUDGEMENTS_FILE)
    assert [r["key"] for r in support] == [k.key for k in SPEC.schedule()]
    first = support[0]
    assert first["judge_model"] == JUDGE
    assert first["run_id"] == run_id("purpose_aware", "sales-zoho", 1)
    assert [(v["id"], v["verdict"]) for v in first["verdicts"]] == [
        ("T1", "supported"),
        ("S1C1", "partial"),
        ("S2C1", "unsupported"),
    ]
    pairs = read_jsonl(suite_dir / "scores" / PAIRWISE_FILE)
    assert [(p["task"], p["rep"], p["order"], p["purpose_aware_position"]) for p in pairs] == [
        ("sales-zoho", 1, 1, "A"),
        ("sales-zoho", 1, 2, "B"),
        ("sales-zoho", 2, 1, "A"),
        ("sales-zoho", 2, 2, "B"),
        ("competitor-unstop", 1, 1, "A"),
        ("competitor-unstop", 1, 2, "B"),
        ("competitor-unstop", 2, 1, "A"),
        ("competitor-unstop", 2, 2, "B"),
    ]
    winners = [p["winner"] for p in pairs]
    assert winners == ["A", "B", "A", "B", "A", "A", "A", "A"]
    cassettes = list((tmp_path / "runs" / "evals" / SPEC.id / "judge").glob("*.jsonl"))
    assert len(cassettes) == 1 and len(cassettes[0].read_text().splitlines()) == 1 + 20


def test_resume_skips_scored_items(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path, skip=["generic/competitor-unstop/2"])
    first = FakeJudge()
    done = runner(tmp_path, suite_dir, first).run()
    assert len(done.judged) == 11 + 6  # one brief and one pair missing: a partial suite
    again = FakeJudge()
    outcome = runner(tmp_path, suite_dir, again).run()
    assert again.fake.calls == 0 and outcome.judged == [] and outcome.already == 17
    # The missing run arrives later: only its brief and its pair are judged.
    suite_dir = write_suite(tmp_path)
    later = FakeJudge()
    outcome = runner(tmp_path, suite_dir, later).run()
    assert outcome.judged == [
        "support generic/competitor-unstop/2",
        "pairwise competitor-unstop/2 order 1",
        "pairwise competitor-unstop/2 order 2",
    ]


def test_a_crash_mid_file_only_redoes_the_unsaved_call(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    runner(tmp_path, suite_dir, FakeJudge()).run()
    path = suite_dir / "scores" / JUDGEMENTS_FILE
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20], encoding="utf-8")  # torn line
    again = FakeJudge()
    outcome = runner(tmp_path, suite_dir, again).run()
    assert outcome.judged == ["support generic/competitor-unstop/2"] and again.fake.calls == 1
    assert len(read_jsonl(path)) == 12


def test_invalid_replies_are_skipped_not_saved(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path, skip=[k.key for k in SPEC.schedule()][1:])
    fake = FakeLLM(["nope", "still nope"])
    judge = FakeJudge()
    judge.fake = fake
    outcome = runner(tmp_path, suite_dir, judge).run()
    assert outcome.judged == [] and "invalid reply after one repair" in outcome.skipped[0]
    assert read_jsonl(suite_dir / "scores" / JUDGEMENTS_FILE) == []


def test_preflight_pauses_when_the_judge_quota_cannot_cover_a_call(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    judge = FakeJudge()
    tight = make_ledger(tmp_path, caps={JUDGE: (1000, 1000)})
    outcome = runner(tmp_path, suite_dir, judge, ledger=tight).run()
    assert judge.fake.calls == 0 and outcome.judged == []
    assert outcome.paused is not None and outcome.paused.startswith("pre-flight: support")
    assert set(outcome.resets) == {"groq"}


def test_the_daily_cap_mid_run_pauses_the_judge(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    judge = FakeJudge()
    ids = ("T1", "S1C1", "S2C1")
    judge.fake.add({"verdicts": [{"id": i, "verdict": "supported"} for i in ids]})
    judge.fake.add(DailyCapReachedError("every smart model is at its daily cap"))
    outcome = runner(tmp_path, suite_dir, judge).run()
    assert outcome.judged == ["support purpose_aware/sales-zoho/1"]
    assert outcome.paused is not None and "daily cap" in outcome.paused
    assert outcome.pause_kind == "daily"
    assert len(read_jsonl(suite_dir / "scores" / JUDGEMENTS_FILE)) == 1


def test_a_short_rate_limit_cooldown_is_waited_out(tmp_path: Path) -> None:
    # Groq's per-minute limit: a 429 asking for 30 s puts the only judge candidate in a 30 s
    # cooldown, which the router does not wait out (over router_max_wait_s). The judge must.
    suite_dir = write_suite(tmp_path)
    judge, clock = FakeJudge(), FakeClock()
    judge.fake.add(TransientLLMError("429 tokens per minute (TPM)", retry_after=30))
    notes: list[str] = []
    outcome = runner(
        tmp_path,
        suite_dir,
        judge,
        backend_factory=ClockedRouterFactory(judge, clock),
        sleep=clock.sleep,
        notify=notes.append,
    ).run()
    assert outcome.paused is None and outcome.pause_kind is None and outcome.skipped == []
    assert clock.slept == [31.0]  # the cooldown plus a second of margin, once
    assert outcome.judged[0] == "support purpose_aware/sales-zoho/1"
    assert any("rate limited" in n and "waiting 31 s" in n for n in notes)
    saved = read_jsonl(suite_dir / "scores" / JUDGEMENTS_FILE)
    assert saved[0]["key"] == "purpose_aware/sales-zoho/1"


def test_a_long_rate_limit_cooldown_pauses_with_its_own_reset(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    judge, clock = FakeJudge(), FakeClock()
    judge.fake.add(TransientLLMError("429 requests per minute (RPM)", retry_after=90))
    outcome = runner(
        tmp_path,
        suite_dir,
        judge,
        backend_factory=ClockedRouterFactory(judge, clock),
        sleep=clock.sleep,
        now=lambda: NOW,
    ).run()
    assert clock.slept == [] and outcome.judged == []
    assert outcome.pause_kind == "rate_limit"
    assert outcome.paused == (
        f"support purpose_aware/sales-zoho/1: {JUDGE} is rate limited (per-minute cooldown of 90 s)"
    )
    assert outcome.resets == {"groq": NOW + timedelta(seconds=90)}


def test_a_cooldown_that_keeps_coming_back_pauses_after_the_last_wait(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    judge, clock = FakeJudge(), FakeClock()
    judge.fake.add(*[TransientLLMError("429 TPM", retry_after=30) for _ in range(6)])
    outcome = runner(
        tmp_path,
        suite_dir,
        judge,
        backend_factory=ClockedRouterFactory(judge, clock),
        sleep=clock.sleep,
    ).run()
    assert clock.slept == [31.0] * 5 and outcome.judged == []
    assert outcome.pause_kind == "rate_limit"
    assert outcome.paused is not None and outcome.paused.endswith("still after waiting 5 times")


@pytest.mark.parametrize("reported", [3600.0, None])
def test_a_provider_daily_quota_pauses_with_the_daily_reset(
    tmp_path: Path, reported: float | None
) -> None:
    # Groq's tokens-per-day limit: the router sits the judge out until the reported reset, or
    # for a day when the provider reports none (then the ledger's quota day says when).
    suite_dir = write_suite(tmp_path)
    judge, clock = FakeJudge(), FakeClock()
    judge.fake.add(QuotaExhaustedError("tokens per day (TPD)", reset_after=reported))
    quota = make_ledger(tmp_path)
    outcome = runner(
        tmp_path,
        suite_dir,
        judge,
        ledger=quota,
        backend_factory=ClockedRouterFactory(judge, clock),
        sleep=clock.sleep,
        now=lambda: NOW,
    ).run()
    assert clock.slept == [] and outcome.judged == []
    assert outcome.pause_kind == "daily"
    assert outcome.paused is not None
    assert outcome.paused.startswith(
        f"support purpose_aware/sales-zoho/1: {JUDGE} used up its daily"
    )
    expected = NOW + timedelta(seconds=reported) if reported else quota.next_reset("groq")
    assert outcome.resets == {"groq": expected}


def test_a_judge_that_generated_the_briefs_is_refused(tmp_path: Path) -> None:
    suite_dir = write_suite(tmp_path)
    settings, quota = judge_settings(tmp_path), make_ledger(tmp_path)
    with pytest.raises(JudgeError, match="must not score its own output"):
        JudgeRunner(suite_dir, GENERATION[0], settings, ledger=quota)
    with pytest.raises(JudgeError, match="unknown judge model"):
        JudgeRunner(suite_dir, "groq/llama-9", settings, ledger=quota)
    with pytest.raises(SuiteError, match="manifest.json"):
        JudgeRunner(tmp_path, JUDGE, settings, ledger=quota)


def test_append_starts_a_fresh_line_after_a_torn_one(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{"b"', encoding="utf-8")
    append_jsonl(path, {"c": 3})
    assert read_jsonl(path) == [{"a": 1}, {"c": 3}]
    assert json.loads(path.read_text().splitlines()[-1]) == {"c": 3}
