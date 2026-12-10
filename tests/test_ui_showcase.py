"""Showcase UI: accessible chips and theme (pure), plus Streamlit AppTest checks."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from scout.events import load_trace
from scout.ui import showcase
from scout.ui.chips import (
    STATUS_STYLE,
    TONES,
    chip_html,
    contrast_ratio,
    palette_css,
    status_chip,
    style_for,
    stylesheet,
)
from scout.ui.runs import SavedRun, list_runs, load_events
from scout.ui.showcase import (
    FOUND,
    FROM_MEMORY,
    NOT_CHECKED,
    RunSummary,
    claim_badge,
    hero_run,
    metric_groups,
    summarize_view,
    trust_rows,
)
from scout.ui.viewmodel import STEP_STATUSES, build_view

# --- chips and contrast --------------------------------------------------------------------------


def test_contrast_ratio_matches_wcag_reference_values() -> None:
    assert contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert contrast_ratio("#777777", "#FFFFFF") == pytest.approx(4.48, abs=0.01)
    assert contrast_ratio("#FFFFFF", "#FFFFFF") == pytest.approx(1.0)


@pytest.mark.parametrize("tone", sorted(TONES))
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_every_chip_tone_meets_wcag_aa(tone: str, scheme: str) -> None:
    pair = TONES[tone][scheme]  # type: ignore[index]
    assert contrast_ratio(pair.fg, pair.bg) >= 4.5, (tone, scheme, pair)


def test_every_status_has_words_not_just_colour() -> None:
    for status in (*STEP_STATUSES, "error", "n/a", "retried → done", "retried → unknown"):
        style = STATUS_STYLE[status]
        assert style.text and style.glyph
        assert style.text in status_chip(status)
    assert style_for("something new").text == "something new"  # never an empty chip


def test_chip_html_escapes_text_and_hides_glyph() -> None:
    out = chip_html("<script>alert(1)</script>", "danger", "✕", title='"x"')
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert 'aria-hidden="true">✕' in out and 'title="&quot;x&quot;"' in out


def test_palette_css_defaults_light_and_pins_a_chosen_scheme() -> None:
    light, dark = TONES["success"]["light"].fg, TONES["success"]["dark"].fg
    default = palette_css()
    assert default.index(light) < default.index("prefers-color-scheme: dark") < default.index(dark)
    pinned = palette_css("dark")
    assert pinned.rstrip("}").endswith(";") and pinned.rfind(dark) > pinned.rfind(light)


def test_stylesheet_ships_with_the_package_and_is_scoped() -> None:
    css = stylesheet()
    assert ".scout-chip--success" in css and "tabular-nums" in css
    assert "<" not in css  # st.html's sanitizer drops a style element whose text looks like markup
    selectors = re.findall(r"^([^\s@/*}][^{]*)\{", css.split("\n", 1)[1], re.M)
    for selector in selectors:
        for part in selector.split(","):
            part = part.strip()
            assert part.startswith((".scout-", "[data-testid=")), part


# --- hero run and honest failures ----------------------------------------------------------------

REPO = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
DEMO_ID = "20260101-120000-demo"
HERO_ID = "20261129-031659-d651"


def _run(run_id: str, source: str = "example", status: str = "ok") -> SavedRun:
    recorded = f"2026-01-0{run_id[-1]}T00:00:00"
    return SavedRun(run_id, "g", "general", recorded, status, Path(run_id), source)


def test_hero_run_most_answered_steps_then_fewer_unknowns_then_newest() -> None:
    runs = [
        _run("a1"),
        _run("b2"),
        _run("c3"),
        _run("d4", source="run"),
        _run("e5", status="failed"),
    ]
    summaries = {
        "a1": RunSummary(3, 5, 2),
        "b2": RunSummary(3, 5, 1),  # same steps, fewer Unknowns: wins over a1
        "c3": RunSummary(2, 5, 0),
        "d4": RunSummary(5, 5, 0),  # not an example: ignored while examples exist
        "e5": RunSummary(5, 5, 0),  # failed runs never lead
    }
    pick = hero_run(runs, lambda r: summaries[r.run_id])
    assert pick is not None and pick.run_id == "b2"
    tie = {**summaries, "c3": RunSummary(3, 5, 1)}  # full tie with b2: the newer one
    assert hero_run(runs, lambda r: tie[r.run_id]).run_id == "c3"  # type: ignore[union-attr]
    only_runs = [_run("d4", source="run")]
    fallback = hero_run(only_runs, lambda r: summaries[r.run_id])
    assert fallback is not None and fallback.run_id == "d4"
    assert hero_run([], lambda r: None) is None


def test_hero_run_on_the_committed_examples_is_the_post_provenance_run() -> None:
    runs = list_runs(REPO / "no-runs-here", REPO / "examples")
    pick = hero_run(runs, lambda r: summarize_view(build_view(load_events(r))))
    assert pick is not None and pick.run_id == HERO_ID


@pytest.mark.parametrize(
    ("summary", "failure"),
    [
        (RunSummary(4, 5, 1), False),
        (RunSummary(3, 6, 2), False),  # exactly half answered is not a failure
        (RunSummary(2, 5, 2), True),  # under half the plan answered
        (RunSummary(3, 5, 3), True),  # many Unknowns
        (RunSummary(0, 0, 0), False),
    ],
)
def test_honest_failure_rule(summary: RunSummary, failure: bool) -> None:
    assert summary.honest_failure is failure


def test_summary_counts_steps_the_brief_cites() -> None:
    summary = summarize_view(
        build_view(
            load_events(
                next(
                    r
                    for r in list_runs(REPO / "no-runs-here", REPO / "examples")
                    if r.run_id == HERO_ID
                )
            )
        )
    )
    assert (summary.steps_done, summary.steps_total, summary.brief_unknowns) == (4, 5, 1)
    assert summarize_view(build_view([])) == RunSummary(0, 0, 0)


# --- trust panel ---------------------------------------------------------------------------------


def _checked_copy(dest: Path, rejected: int = 2) -> Path:
    """The demo fixture as if recorded after the provenance check (adds snippets_rejected)."""
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, dest / DEMO_ID)
    trace = dest / DEMO_ID / "trace.jsonl"
    lines = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["type"] == "run_finished":
            event["payload"]["metrics"]["snippets_rejected"] = rejected
        lines.append(json.dumps(event))
    trace.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest / DEMO_ID


def test_trust_rows_badge_by_provenance_and_memory(tmp_path: Path) -> None:
    old = build_view(load_trace(FIXTURES / "runs" / DEMO_ID / "trace.jsonl"))
    rows = trust_rows(old)
    assert rows and all(c.badge is NOT_CHECKED for r in rows for c in r.citations)
    assert rows[0].section == "Key takeaways" or rows[0].section  # takeaways lead when present

    new = build_view(load_trace(_checked_copy(tmp_path) / "trace.jsonl"))
    badges = {c.badge for r in trust_rows(new) for c in r.citations}
    assert FOUND in badges and NOT_CHECKED not in badges
    for row in trust_rows(new):
        for cite in row.citations:
            evidence = next(e for e in new.evidence if e["id"] == cite.evidence_id)
            assert cite.badge is (FROM_MEMORY if evidence.get("from_memory") else FOUND)
            assert cite.domain and "/" not in cite.domain and not cite.domain.startswith("www.")


def test_claim_badge_is_the_weakest_citation() -> None:
    cite = showcase.Citation
    row = showcase.ClaimTrust(
        "S",
        "t",
        (cite("E1", "s", "https://a.com", "a.com", FOUND), cite("E2", "s", "u", "u", FROM_MEMORY)),
    )
    assert claim_badge(row) is FROM_MEMORY
    assert claim_badge(showcase.ClaimTrust("S", "t", ())) is None


def test_metric_groups_never_invent_values() -> None:
    groups = metric_groups({"total_tokens": 1234, "active_s": 70.1, "wait_s": None})
    cells = {c.label: c for g in groups.values() for c in g}
    assert list(groups) == ["Cost", "Time", "Trust"]
    assert cells["Tokens"].value == "1,234" and cells["Active"].value == "70.1 s"
    assert cells["Waiting"].value == "–" and cells["Waiting"].help == showcase.NOT_RECORDED
    assert cells["Rejected"].value == "–" and "predates" in cells["Rejected"].help
    checked = metric_groups({"snippets_rejected": 0})
    assert next(c for c in checked["Trust"] if c.label == "Rejected").value == "0"


def test_citation_html_escapes_snippets_and_refuses_script_links() -> None:
    from scout.ui import streamlit_app as app

    evil = showcase.Citation("E1", "<script>x</script>", "javascript:alert(1)", "evil", FOUND)
    out = app.citation_html(evil)
    assert "<script>" not in out and "&lt;script&gt;" in out and "href" not in out
    good = showcase.Citation("E2", "ok", 'https://a.com/?q="x"', "a.com", FOUND)
    assert 'href="https://a.com/?q=&quot;x&quot;"' in app.citation_html(good)


# --- Streamlit AppTest ---------------------------------------------------------------------------


def _app(  # noqa: ANN202 - AppTest type
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: Path, examples: Path
):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SCOUT_ENV_FILE", "none")
    for key in ("LLM_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("SCOUT_RUNS_DIR", str(runs))
    monkeypatch.setenv("SCOUT_EXAMPLES_DIR", str(examples))
    monkeypatch.setenv("SCOUT_DATA_DIR", str(tmp_path / "data"))
    return AppTest.from_file(str(REPO / "app" / "streamlit_app.py"), default_timeout=60)


def _text(at) -> str:  # noqa: ANN001 - AppTest
    return " ".join(m.value for m in at.markdown)


def test_app_trust_panel_after_provenance_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _checked_copy(tmp_path / "runs", rejected=2)
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    at.run()
    assert not at.exception
    labels = [e.label for e in at.expander]
    trust = [label for label in labels if label.endswith(("· found in source", "· from memory"))]
    assert trust and any(label.endswith("found in source") for label in trust)
    assert not any("recorded before provenance check" in label for label in labels)
    text = _text(at)
    assert 'class="scout-snippet"' in text and "en.wikipedia.org" in text
    assert any("2 findings failed that check" in c.value for c in at.caption)


def test_app_trust_panel_before_provenance_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, tmp_path / "runs" / DEMO_ID)
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    at.run()
    assert not at.exception
    labels = [e.label for e in at.expander]
    assert any(label.endswith("· recorded before provenance check") for label in labels)
    assert not any("found in source" in label for label in labels)
    assert "found in source" not in _text(at)
    assert any("Recorded before the provenance check (17e8102)" in c.value for c in at.caption)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rejected"] == "–"


def test_app_opens_the_hero_run_and_labels_honest_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", REPO / "examples")
    at.run()
    assert not at.exception
    picker = at.sidebar.selectbox(key="run")
    assert picker.value.run_id == HERO_ID
    assert any(o.endswith("· honest failure") for o in picker.options)
    assert not any(o.endswith("· honest failure") and "d651" in o for o in picker.options)
    assert any(i.value.startswith(f"Replay of recorded run {HERO_ID}") for i in at.info)
    assert 'class="scout-stepper"' in _text(at)


def test_app_title_shown_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    at.run()
    assert not at.exception
    titles = [t.value for t in at.title] + [m.value for m in at.markdown if "Scout" in m.value]
    assert sum("🔭 Scout" in t for t in titles) == 1


def test_replay_autoplays_at_the_default_speed_with_a_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay_sleeps: list[float]
) -> None:
    from scout.ui import streamlit_app as app

    assert app.speed_label(0.0) == "Instant" and app.speed_label(0.1) == "0.10 s"
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, tmp_path / "runs" / DEMO_ID)
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    at.run()
    assert not at.exception
    speed = at.sidebar.select_slider(key="delay")
    assert speed.value == 0.15 and speed.format_func(speed.value) == "0.15 s"
    assert "Instant" in speed.options
    assert replay_sleeps and set(replay_sleeps) == {0.15}  # the first load animates
    assert [c.value for c in at.caption].count(app.REPLAY_GUIDE) == 1


def test_replay_speed_choice_persists_and_instant_does_not_animate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay_sleeps: list[float]
) -> None:
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, tmp_path / "runs" / DEMO_ID)
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    at.session_state["animated"] = {DEMO_ID}  # already seen: a rerun shows the final view
    at.run()
    at.sidebar.select_slider(key="delay").set_value(0.0).run()
    at.run()
    assert not at.exception
    assert at.sidebar.select_slider(key="delay").value == 0.0
    at.sidebar.button(key="replay-again").click().run()
    assert not at.exception and replay_sleeps == []  # Instant replays never pause


def test_replay_this_run_restarts_the_animation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay_sleeps: list[float]
) -> None:
    shutil.copytree(FIXTURES / "runs" / DEMO_ID, tmp_path / "runs" / DEMO_ID)
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    at.run()
    first = len(replay_sleeps)
    assert first > 0
    at.run()
    assert len(replay_sleeps) == first  # an ordinary rerun shows the final view at once
    button = at.sidebar.button(key="replay-again")
    assert button.label == "↻ Replay this run"
    button.click().run()
    assert not at.exception
    assert len(replay_sleeps) == 2 * first


def test_app_empty_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "examples")
    at.run()
    assert not at.exception
    assert any("No recorded runs to replay yet" in i.value for i in at.info)


def test_app_error_state_when_the_trace_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scout.ui import streamlit_app

    shutil.copytree(FIXTURES / "runs" / DEMO_ID, tmp_path / "runs" / DEMO_ID)

    def broken(run: SavedRun) -> list:  # type: ignore[type-arg]
        raise ValueError("damaged trace")

    monkeypatch.setattr(streamlit_app, "load_events", broken)
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    at.run()
    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("could not be read" in e and "Pick another run" in e for e in errors)


def test_app_live_mode_empty_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(tmp_path, monkeypatch, tmp_path / "runs", tmp_path / "none")
    monkeypatch.setenv("GROQ_API_KEY", "test-placeholder")  # enables the mode; nothing is called
    at.run()
    at.sidebar.radio(key="mode").set_value("Live run").run()
    assert not at.exception
    assert any("streams here stage by stage" in c.value for c in at.caption)
