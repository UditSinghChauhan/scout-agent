"""scripts/wake_demo.py and its workflow stay in step with the UI, README and sleep rule."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
WORKFLOW = REPO / ".github" / "workflows" / "wake-demo.yml"
STREAMLIT_SLEEP_HOURS = 12  # Community Cloud: apps without traffic for 12 hours go to sleep


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("wake_demo", REPO / "scripts" / "wake_demo.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # playwright is imported inside main(), so this needs none
    return module


wake = _script()


def test_ready_texts_still_appear_in_the_ui() -> None:
    ui = (REPO / "scout" / "ui" / "streamlit_app.py").read_text(encoding="utf-8")
    for text in wake.READY_TEXTS:
        assert text in ui, f"{text!r} is gone from the UI: update READY_TEXTS in wake_demo.py"


def test_demo_url_is_the_one_the_readme_links() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"[Live demo]({wake.DEMO_URL})" in readme


def test_schedule_runs_well_inside_the_sleep_window() -> None:
    on = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))[True]  # YAML 1.1 reads `on` as True
    assert "workflow_dispatch" in on
    (cron,) = (entry["cron"] for entry in on["schedule"])
    minute, hour, *_ = cron.split()
    assert minute.isdigit() and minute != "0", "avoid :00, when GitHub delays scheduled runs most"
    step = re.fullmatch(r"\*/(\d+)", hour)
    assert step, f"expected an hourly step such as */3, got {hour!r}"
    # Up to two consecutive dropped or late runs must still land inside the sleep window.
    assert 3 * int(step.group(1)) <= STREAMLIT_SLEEP_HOURS


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            {"url": "u", "ready": True, "was_asleep": True, "seconds": 41, "reason": None},
            "✅ Scout demo rendered in 41 s (woke it from sleep).",
        ),
        (
            {
                "url": "u",
                "ready": False,
                "was_asleep": False,
                "seconds": 480,
                "reason": "timed out",
            },
            "❌ Scout demo did not render within 480 s: timed out",
        ),
    ],
)
def test_summary_line(
    result: dict[str, object], expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    wake.write_summary(result)
    assert summary.read_text(encoding="utf-8").startswith(expected)
