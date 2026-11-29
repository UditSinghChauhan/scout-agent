"""Ablation switches: generic playbook, critic off, lessons off (fakes only, no network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scout.agent.orchestrator import Orchestrator
from scout.config import Settings, load_settings
from scout.events import Event
from scout.memory.store import MemoryStore
from scout.session import header_settings, settings_from_header
from tests.fakes import FakeLLM
from tests.test_agent_core import (
    COMPLETE,
    SEARCH_URL,
    brief_reply,
    finish_action,
    intake_reply,
    plan_reply,
    registry,
    search_action,
    settings_for,
)

GOAL = "Research Zoho as a prospect"
LESSON = {"lessons": ["For hiring volume, search the careers page before news."]}


def _run(settings: Settings, script: list[Any], store: MemoryStore | None = None) -> tuple:
    fake = FakeLLM(script)
    orch = Orchestrator(settings, llm=fake.llm(settings), registry=registry(settings), store=store)
    events = list(orch.run(GOAL))
    return events, fake, orch


def _prompt(fake: FakeLLM, opening: str) -> str:
    """The system prompt of the first request whose prompt starts with ``opening``."""
    for request in fake.requests:
        content = request.messages[0]["content"]
        if content.startswith(opening):
            return content
    raise AssertionError(f"no request starting with {opening!r}")


def _sent(fake: FakeLLM, opening: str) -> int:
    return sum(r.messages[0]["content"].startswith(opening) for r in fake.requests)


def _one_step_script(*, critic: bool = True, reflect: bool = True) -> list[Any]:
    script: list[Any] = [intake_reply(), plan_reply(1), search_action(), finish_action(SEARCH_URL)]
    if critic:
        script.append(COMPLETE)
    script.append(brief_reply(["E1"]))  # the fake writes "70/100" as the score
    if reflect:
        script.append(LESSON)
    return script


def _first(events: list[Event], type_: str, stage: str | None = None) -> dict[str, Any]:
    return next(e.payload for e in events if e.type == type_ and stage in (None, e.stage))


# --- defaults are unchanged ----------------------------------------------------------------------


def test_defaults_keep_the_purpose_playbook(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    assert (settings.playbook, settings.critic, settings.lessons) == ("purpose", "on", "on")
    events, fake, _ = _run(settings, _one_step_script())
    assert "Buying signals" in _prompt(fake, "You are the planner")
    final = events[-1].payload
    assert final["brief"]["purpose_type"] == "sales_prospect"
    assert final["brief"]["score"] == "Fit 70/100"
    assert final["metrics"]["ablations"] == {"playbook": "purpose", "critic": "on", "lessons": "on"}


# --- playbook=generic ----------------------------------------------------------------------------


def test_generic_playbook_reaches_every_stage(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, playbook="generic")
    events, fake, orch = _run(settings, _one_step_script())

    planner = _prompt(fake, "You are the planner")
    assert "Purpose: general" in planner and "Planner decides" in planner
    assert "Buying signals" not in planner and "Fit score" not in planner
    assert "general: General company research" in _prompt(fake, "You are Scout's executor")
    assert "Purpose: general: General company research" in _prompt(fake, "You are Scout's critic")
    synth = _prompt(fake, "You are Scout's synthesizer")
    assert "1. Summary\n2. Key facts\n3. Open questions" in synth and "No score." in synth
    assert "Pitch angle" not in synth

    final = events[-1].payload
    assert final["task"]["purpose_type"] == "sales_prospect"  # intake still classifies
    assert _first(events, "plan_created")["playbook"] == "general"
    assert final["brief"]["purpose_type"] == "general"
    assert final["brief"]["score"] is None  # the fake's "70/100" is not a general-purpose score
    assert "_Purpose: General research" in final["report_md"]
    assert final["metrics"]["ablations"]["playbook"] == "generic"
    # Lessons learned under the generic playbook never land on the purpose-specific shelf.
    assert [lesson.purpose_type for lesson in orch.store.lessons()] == ["general"]


# --- critic=off ----------------------------------------------------------------------------------


def test_critic_off_sends_no_critic_call_and_emits_no_critique(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, critic="off")
    script = [
        intake_reply(),
        plan_reply(2),
        search_action(),
        finish_action(SEARCH_URL),
        search_action("zoho news"),
        finish_action("https://example.com/zoho-news/2"),
        brief_reply(["E1", "E2"]),
        LESSON,
    ]
    events, fake, _ = _run(settings, script)
    types = [e.type for e in events]
    assert "critique" not in types and "error" not in types
    assert types.count("step_started") == 2  # each step counts as complete and the run goes on
    assert _sent(fake, "You are Scout's critic") == 0
    final = events[-1].payload
    assert final["metrics"]["critique_verdicts"] == {}
    assert final["metrics"]["ablations"]["critic"] == "off"
    reflector = _prompt(fake, "You are Scout's reflector")
    assert "-> not critiqued" in reflector  # the reflector still sees which steps ran


# --- lessons=off ---------------------------------------------------------------------------------


def test_lessons_off_recalls_and_learns_no_lessons(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, lessons="off")
    store = MemoryStore(settings.db_path)
    lesson, _ = store.add_or_merge_lesson("sales_prospect", "Start from the careers page.", 0.6)
    events, fake, _ = _run(settings, _one_step_script(reflect=False), store=store)

    assert _first(events, "stage_started", "recall")["lessons"] == []
    assert _first(events, "plan_created")["lessons"] == []
    assert "Start from the careers page." not in _prompt(fake, "You are the planner")
    assert _sent(fake, "You are Scout's reflector") == 0
    final = events[-1].payload
    assert final["status"] == "ok"
    assert final["metrics"]["lessons_injected"] == 0
    assert final["metrics"]["ablations"]["lessons"] == "off"
    [kept] = store.lessons()
    assert (kept.id, kept.text, kept.last_used_at) == (lesson.id, lesson.text, None)
    assert store.facts("zoho")  # fact memory still works: only lessons are switched off


# --- settings ------------------------------------------------------------------------------------


def test_ablation_values_come_from_env_and_are_validated() -> None:
    env = {"SCOUT_PLAYBOOK": "generic", "SCOUT_CRITIC": "OFF", "SCOUT_LESSONS": "off"}
    settings = load_settings(env=env, env_file=None)
    assert (settings.playbook, settings.critic, settings.lessons) == ("generic", "off", "off")
    for bad in ({"critic": "of"}, {"lessons": "no"}, {"playbook": "purposeful"}):
        with pytest.raises(ValueError, match="SCOUT_"):
            Settings(**bad)
    with pytest.raises(ValueError, match="SCOUT_CRITIC"):
        load_settings(env={"SCOUT_CRITIC": "false"}, env_file=None)


def test_ablations_are_recorded_for_replay(tmp_path: Path) -> None:
    header = header_settings(Settings(playbook="generic", critic="off", lessons="off"))
    assert (header["playbook"], header["critic"], header["lessons"]) == ("generic", "off", "off")
    replayed = settings_from_header(header, tmp_path)
    assert (replayed.playbook, replayed.critic, replayed.lessons) == ("generic", "off", "off")
    old = settings_from_header({"scout_model": "m"}, tmp_path)  # a cassette from before the switch
    assert (old.playbook, old.critic, old.lessons) == ("purpose", "on", "on")


def test_run_cli_rejects_a_bad_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from scout.__main__ import app

    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    result = CliRunner().invoke(app, ["run", "Research Zoho", "--critic", "maybe"])
    assert result.exit_code != 0 and "run_id" not in result.output  # refused before any run
    assert "'maybe' is not one of 'on', 'off'" in result.output + str(result.exception)
