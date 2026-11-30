"""Showcase UI: accessible chips and theme (pure), plus Streamlit AppTest checks."""

from __future__ import annotations

import re

import pytest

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
from scout.ui.viewmodel import STEP_STATUSES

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
    selectors = re.findall(r"^([^\s@/*}][^{]*)\{", css.split("\n", 1)[1], re.M)
    for selector in selectors:
        for part in selector.split(","):
            part = part.strip()
            assert part.startswith((".scout-", "[data-testid=")), part
