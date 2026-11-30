"""Status chips: one accessible palette for every status, badge and stepper node in the UI.

A status is always shown as a glyph *and* words, never by colour alone. Each tone has a
foreground/background pair per colour scheme; ``tests/test_ui_showcase.py`` checks every pair
meets WCAG AA (4.5:1). The pairs are emitted as CSS custom properties so ``theme.css`` (layout)
and this module (colour) stay in one place each.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from importlib import resources
from typing import Literal

Scheme = Literal["light", "dark"]
Tone = Literal["neutral", "info", "success", "memory", "warn", "danger"]


@dataclass(frozen=True)
class TonePair:
    """Foreground and background colour of one tone in one colour scheme."""

    fg: str
    bg: str


TONES: dict[Tone, dict[Scheme, TonePair]] = {
    "neutral": {"light": TonePair("#3F4652", "#EEF0F3"), "dark": TonePair("#C9CED6", "#26292F")},
    "info": {"light": TonePair("#0B4FA8", "#E6F0FD"), "dark": TonePair("#9CC7FF", "#14263F")},
    "success": {"light": TonePair("#1C6431", "#E4F3E9"), "dark": TonePair("#8EDBA5", "#12301D")},
    "memory": {"light": TonePair("#5B3AA8", "#EFEAFB"), "dark": TonePair("#C9B8FF", "#251C3E")},
    "warn": {"light": TonePair("#874600", "#FFF0DC"), "dark": TonePair("#FFC97A", "#3A2810")},
    "danger": {"light": TonePair("#A4161A", "#FDE8E8"), "dark": TonePair("#FFA8A8", "#3D1416")},
}


@dataclass(frozen=True)
class ChipStyle:
    """How one status looks: a glyph (decorative), a tone and the words that carry meaning."""

    glyph: str
    tone: Tone
    text: str


STATUS_STYLE: dict[str, ChipStyle] = {
    "pending": ChipStyle("○", "neutral", "pending"),
    "running": ChipStyle("●", "info", "running"),
    "done": ChipStyle("✓", "success", "done"),
    "from memory": ChipStyle("◆", "memory", "from memory"),
    "retried": ChipStyle("↻", "warn", "retried"),
    "retried → done": ChipStyle("↻", "success", "retried → done"),
    "retried → unknown": ChipStyle("?", "warn", "retried → unknown"),
    "unknown": ChipStyle("?", "warn", "unknown"),
    "skipped (budget)": ChipStyle("–", "neutral", "skipped (budget)"),
    "not reached": ChipStyle("–", "neutral", "not reached"),
    "error": ChipStyle("✕", "danger", "error"),
    "n/a": ChipStyle("–", "neutral", "n/a"),
}
FALLBACK = ChipStyle("•", "neutral", "")


def style_for(status: str) -> ChipStyle:
    """The chip style of ``status`` (unknown statuses get a neutral chip with their own words)."""
    return STATUS_STYLE.get(status) or ChipStyle(FALLBACK.glyph, FALLBACK.tone, status)


def chip_html(text: str, tone: Tone, glyph: str = "", title: str = "") -> str:
    """An inline chip; ``text`` and ``title`` are escaped, the glyph is hidden from readers."""
    mark = f'<span class="scout-chip__glyph" aria-hidden="true">{html.escape(glyph)}</span>'
    tip = f' title="{html.escape(title, quote=True)}"' if title else ""
    return (
        f'<span class="scout-chip scout-chip--{tone}"{tip}>'
        f"{mark if glyph else ''}{html.escape(text)}</span>"
    )


def status_chip(status: str) -> str:
    """The chip for a step or stage status."""
    style = style_for(status)
    return chip_html(style.text, style.tone, style.glyph)


# --- contrast (WCAG 2.x) -------------------------------------------------------------------------


def _channel(value: int) -> float:
    """Linearised sRGB channel."""
    c = value / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    """WCAG relative luminance of a ``#RRGGBB`` colour."""
    raw = hex_color.lstrip("#")
    r, g, b = (int(raw[i : i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio between two ``#RRGGBB`` colours (1.0 to 21.0)."""
    la, lb = sorted((relative_luminance(a), relative_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# --- CSS -----------------------------------------------------------------------------------------


def _variables(scheme: Scheme) -> str:
    """CSS custom properties for one colour scheme."""
    return "".join(
        f"--scout-{tone}-fg:{pair[scheme].fg};--scout-{tone}-bg:{pair[scheme].bg};"
        for tone, pair in TONES.items()
    )


def palette_css(scheme: str | None = None) -> str:
    """Tone variables: light by default, dark under ``prefers-color-scheme: dark``.

    Streamlit follows the system scheme unless the viewer picks one in the settings menu; pass
    that choice (``st.context.theme.type``) as ``scheme`` to pin it.
    """
    css = f":root{{{_variables('light')}}}"
    css += f"@media (prefers-color-scheme: dark){{:root{{{_variables('dark')}}}}}"
    pinned: Scheme | None = "dark" if scheme == "dark" else "light" if scheme == "light" else None
    if pinned:
        css += f":root:root{{{_variables(pinned)}}}"  # doubled selector outranks the media rule
    return css


def stylesheet(scheme: str | None = None) -> str:
    """The whole scoped stylesheet: tone variables plus ``theme.css``."""
    layout = resources.files("scout.ui").joinpath("theme.css").read_text(encoding="utf-8")
    return palette_css(scheme) + "\n" + layout
