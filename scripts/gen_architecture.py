"""Generate docs/architecture/scout.excalidraw: Scout's architecture on one hand-drawn page.

    python scripts/gen_architecture.py            # (re)write docs/architecture/scout.excalidraw
    python scripts/gen_architecture.py --check    # validate it; exit 1 if invalid or stale

Four frames, left to right: the system, one run's lifecycle, the trust chain, and evals and
delivery. The numbered callouts ①-⑫ are the ones docs/interview-walkthrough.md refers to.
Render the SVG and PNG with scripts/render_architecture.py.

Layout is computed here, not by hand: each box is wrapped to its width with an estimated
Excalifont advance (``CHAR_W``) and stacked, so boxes never overlap. The renderer re-measures the
text with the real font and reports anything that does not fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "architecture" / "scout.excalidraw"

FONT_FAMILY = 5  # Excalifont
LINE_HEIGHT = 1.25
CHAR_W = 0.6  # estimated Excalifont advance per em, for wrapping; the renderer checks real widths
BODY = 18
LABEL = 16
TITLE = 28
PAD = 16  # inner padding of a box
GAP = 6  # arrow end gap to its box
UPDATED = 1_764_460_800_000  # fixed timestamp, so the output is byte-for-byte reproducible
INK = "#1e1e1e"
FRAME_W, FRAME_H, FRAME_GAP = 1200, 1360, 120

Element = dict[str, Any]


@dataclass(frozen=True)
class Layer:
    """Stroke and fill of one architectural layer."""

    stroke: str
    fill: str


LAYERS = {
    "ui": Layer("#1971c2", "#d0ebff"),  # UI / CLI: blue
    "core": Layer("#6741d9", "#e5dbff"),  # agent core: violet
    "tools": Layer("#e8590c", "#ffe8cc"),  # tools and web: orange
    "memory": Layer("#2f9e44", "#d3f9d8"),  # memory and quota: green
    "llm": Layer("#c2255c", "#ffdeeb"),  # LLM layer: pink
    "eval": Layer("#495057", "#e9ecef"),  # eval and CI: grey
    "note": Layer("#868e96", "#ffffff"),  # annotations
}
CALLOUTS = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫"


def seed(text: str) -> int:
    """A stable pseudo-random seed for an element (Excalidraw uses it for the hand-drawn jitter)."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 2**31


def wrap(text: str, width: float, font: int) -> list[str]:
    """Greedy word wrap of each paragraph of ``text`` to ``width`` pixels at ``font`` px."""
    limit = max(1, int(width // (font * CHAR_W)))
    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            candidate = f"{line} {word}".strip()
            if len(candidate) <= limit or not line:
                line = candidate
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def text_size(lines: list[str], font: int) -> tuple[float, float]:
    """Estimated (width, height) of wrapped ``lines`` at ``font`` px."""
    width = max(len(line) for line in lines) * font * CHAR_W
    return width, len(lines) * font * LINE_HEIGHT


@dataclass
class Box:
    """A placed rectangle (absolute coordinates)."""

    id: str
    x: float
    y: float
    w: float
    h: float

    @property
    def center(self) -> tuple[float, float]:
        """Centre point."""
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def bottom(self) -> float:
        """Bottom edge."""
        return self.y + self.h

    def edge(self, tx: float, ty: float) -> tuple[float, float]:
        """Point on this box's border on the line from its centre toward ``(tx, ty)``."""
        cx, cy = self.center
        dx, dy = tx - cx, ty - cy
        if dx == 0 and dy == 0:
            return cx, cy
        sx = (self.w / 2) / abs(dx) if dx else math.inf
        sy = (self.h / 2) / abs(dy) if dy else math.inf
        s = min(sx, sy)
        return cx + dx * s, cy + dy * s


@dataclass
class Scene:
    """Builds Excalidraw elements; frames are appended after their children."""

    elements: list[Element] = field(default_factory=list)
    frames: list[Element] = field(default_factory=list)
    boxes: dict[str, Box] = field(default_factory=dict)
    by_id: dict[str, Element] = field(default_factory=dict)
    frame_id: str | None = None
    ox: float = 0.0  # current frame origin
    oy: float = 0.0

    def _add(self, el: Element) -> Element:
        if el["id"] in self.by_id:
            raise ValueError(f"duplicate element id {el['id']}")
        self.by_id[el["id"]] = el
        self.elements.append(el)
        return el

    def _base(self, eid: str, etype: str, x: float, y: float, w: float, h: float) -> Element:
        return {
            "id": eid,
            "type": etype,
            "x": round(x, 2),
            "y": round(y, 2),
            "width": round(w, 2),
            "height": round(h, 2),
            "angle": 0,
            "strokeColor": INK,
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 2,
            "strokeStyle": "solid",
            "roughness": 1,
            "opacity": 100,
            "groupIds": [],
            "frameId": self.frame_id,
            "roundness": None,
            "seed": seed(eid),
            "version": 1,
            "versionNonce": seed(eid + "#nonce"),
            "isDeleted": False,
            "boundElements": [],
            "updated": UPDATED,
            "link": None,
            "locked": False,
        }

    def _text(
        self,
        eid: str,
        text: str,
        x: float,
        y: float,
        font: int,
        container: str | None,
        width: float,
        align: str = "center",
    ) -> Element:
        lines = wrap(text, width, font)
        tw, th = text_size(lines, font)
        el = self._base(eid, "text", x, y, tw, th)
        el.update(
            {
                "frameId": self.frame_id,
                "strokeWidth": 1,
                "text": "\n".join(lines),
                "originalText": text,
                "fontSize": font,
                "fontFamily": FONT_FAMILY,
                "textAlign": align,
                "verticalAlign": "middle" if container else "top",
                "containerId": container,
                "autoResize": True,
                "lineHeight": LINE_HEIGHT,
            }
        )
        return self._add(el)

    def frame(self, eid: str, name: str, index: int) -> None:
        """Start frame ``index`` (0-based, left to right) with a title text at its top."""
        self.frame_id = eid
        self.ox, self.oy = index * (FRAME_W + FRAME_GAP), 0.0
        el = self._base(eid, "frame", self.ox, self.oy, FRAME_W, FRAME_H)
        el.update({"frameId": None, "name": name, "strokeColor": "#bbbbbb", "strokeWidth": 1})
        self.by_id[eid] = el
        self.frames.append(el)
        self._text(
            f"{eid}-title", name, self.ox + 40, self.oy + 32, TITLE, None, FRAME_W - 80, "left"
        )

    def box(
        self,
        eid: str,
        text: str,
        layer: str,
        x: float,
        y: float,
        w: float,
        *,
        style: str = "solid",
        min_h: float = 70,
    ) -> Box:
        """A rectangle at frame-relative ``(x, y)`` with ``text`` bound inside it."""
        lines = wrap(text, w - 2 * PAD, BODY)
        tw, th = text_size(lines, BODY)
        h = max(min_h, th + 2 * PAD)
        ax, ay = self.ox + x, self.oy + y
        colours = LAYERS[layer]
        rect = self._base(eid, "rectangle", ax, ay, w, h)
        rect.update(
            {
                "strokeColor": colours.stroke,
                "backgroundColor": colours.fill,
                "strokeStyle": style,
                "roundness": {"type": 3},
            }
        )
        self._add(rect)
        tid = f"{eid}-text"
        self._text(tid, text, ax + (w - tw) / 2, ay + (h - th) / 2, BODY, eid, w - 2 * PAD)
        rect["boundElements"].append({"type": "text", "id": tid})
        box = Box(eid, ax, ay, w, h)
        self.boxes[eid] = box
        return box

    def stack(
        self, x: float, y: float, w: float, items: list[tuple[str, str, str]], gap: float = 56
    ) -> list[Box]:
        """Boxes ``(id, text, layer)`` placed top to bottom at frame-relative ``x`` from ``y``."""
        placed = []
        for eid, text, layer in items:
            placed.append(self.box(eid, text, layer, x, y, w))
            y = placed[-1].bottom - self.oy + gap
        return placed

    def arrow(
        self,
        eid: str,
        src: str,
        dst: str,
        label: str | None = None,
        *,
        via: tuple[tuple[float, float], ...] = (),
        style: str = "solid",
        both: bool = False,
    ) -> None:
        """A bound arrow from box ``src`` to ``dst``, optionally through frame-relative points."""
        a, b = self.boxes[src], self.boxes[dst]
        waypoints = [(self.ox + px, self.oy + py) for px, py in via]
        first = waypoints[0] if waypoints else b.center
        last = waypoints[-1] if waypoints else a.center
        start = _shorten(a.edge(*first), first, GAP)
        end = _shorten(b.edge(*last), last, GAP)
        path = [start, *waypoints, end]
        x0, y0 = path[0]
        points = [[round(px - x0, 2), round(py - y0, 2)] for px, py in path]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        el = self._base(eid, "arrow", x0, y0, max(xs) - min(xs), max(ys) - min(ys))
        el.update(
            {
                "strokeColor": "#495057",
                "strokeStyle": style,
                "points": points,
                "lastCommittedPoint": None,
                "startBinding": {"elementId": src, "focus": 0, "gap": GAP},
                "endBinding": {"elementId": dst, "focus": 0, "gap": GAP},
                "startArrowhead": "arrow" if both else None,
                "endArrowhead": "arrow",
                "elbowed": False,
            }
        )
        self._add(el)
        self.by_id[src]["boundElements"].append({"type": "arrow", "id": eid})
        self.by_id[dst]["boundElements"].append({"type": "arrow", "id": eid})
        if label:
            mx, my = _midpoint(path)
            lines = wrap(label, 400, LABEL)
            tw, th = text_size(lines, LABEL)
            tid = f"{eid}-label"
            self._text(tid, label, mx - tw / 2, my - th / 2, LABEL, eid, 400)
            el["boundElements"].append({"type": "text", "id": tid})

    def scene(self) -> dict[str, Any]:
        """The whole file as a dict."""
        return {
            "type": "excalidraw",
            "version": 2,
            "source": "https://excalidraw.com",
            "elements": [*self.elements, *self.frames],
            "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
            "files": {},
        }


def _shorten(
    point: tuple[float, float], toward: tuple[float, float], by: float
) -> tuple[float, float]:
    """Move ``point`` ``by`` pixels toward ``toward`` (leaves the arrow's gap to its box)."""
    dx, dy = toward[0] - point[0], toward[1] - point[1]
    length = math.hypot(dx, dy) or 1.0
    return point[0] + dx / length * by, point[1] + dy / length * by


def _midpoint(path: list[tuple[float, float]]) -> tuple[float, float]:
    """The point halfway along a polyline."""
    lengths = [math.dist(p, q) for p, q in zip(path, path[1:], strict=False)]
    remaining = sum(lengths) / 2
    for (p, q), length in zip(zip(path, path[1:], strict=False), lengths, strict=True):
        if remaining <= length and length:
            t = remaining / length
            return p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
        remaining -= length
    return path[-1]


# --- the four frames ------------------------------------------------------------------------------


def system(s: Scene) -> None:
    """Frame 1: what talks to what."""
    s.frame("f1", "1 · System architecture", 0)
    s.box(
        "ui",
        "① Streamlit UI · scout CLI\nlive runs, and replays of recorded runs",
        "ui",
        380,
        110,
        440,
    )
    s.box(
        "orch",
        "② Orchestrator\na hand-written state machine: a Python generator that yields every "
        "step as an event (no agent framework)",
        "core",
        300,
        270,
        600,
    )
    row = 500
    s.box(
        "tools",
        "③ Tool registry\nweb_search: Tavily, DuckDuckGo fallback, re-ranked by source "
        "scores\nfetch_page: SSRF guard on every redirect hop; focus text\nrecall_memory: "
        "stored facts\nweb text reaches prompts only as <untrusted_content>",
        "tools",
        40,
        row,
        320,
    )
    s.stack(
        440,
        row,
        320,
        [
            ("llm", "④ LLM.complete\nJSON mode, Pydantic validation, one repair, backoff", "llm"),
            (
                "router",
                "RouterBackend\nsmart and fast tiers, failover, cooldown until reset",
                "llm",
            ),
            (
                "models",
                "Groq: gpt-oss-120b, gpt-oss-20b, Qwen 3.8 27B (the eval suite keeps Qwen "
                "free to judge)\nGemini fallback",
                "llm",
            ),
        ],
    )
    s.stack(
        840,
        row,
        320,
        [
            (
                "memory",
                "⑥ SQLite memory\nfacts (provenance_checked) · lessons · source scores · runs · "
                "quota_usage\nmigrations tracked in PRAGMA user_version",
                "memory",
            ),
            (
                "ledger",
                "⑤ QuotaLedger\nskips a model at 90% of its daily cap; the last 10% is kept for "
                "synthesis, verify, reflect",
                "memory",
            ),
        ],
    )
    bottom = max(b.bottom for b in s.boxes.values()) - s.oy + 90
    s.box(
        "events",
        "⑦ Event stream → RunRecorder\ntrace.jsonl · report.md · metrics.json",
        "eval",
        40,
        bottom,
        320,
    )
    s.stack(
        440,
        bottom,
        320,
        [
            ("brief", "Brief (report.md)\ncited claims, score, Unknowns", "ui"),
            (
                "replay",
                "Replay UI\ntrace.jsonl through the same reducer as a live run",
                "ui",
            ),
        ],
        gap=40,
    )
    s.box(
        "cassette",
        "Cassette (record / replay)\nevery live LLM, search and fetch call; replay is offline "
        "and strict",
        "eval",
        840,
        bottom,
        320,
    )
    s.arrow("a-ui-orch", "ui", "orch", "goal")
    s.arrow("a-orch-tools", "orch", "tools", "action / observation", both=True)
    s.arrow("a-orch-llm", "orch", "llm", "tier")
    s.arrow("a-orch-mem", "orch", "memory", "recall / persist", both=True)
    s.arrow("a-llm-router", "llm", "router")
    s.arrow("a-router-models", "router", "models")
    s.arrow("a-router-ledger", "router", "ledger", "check", both=True)
    s.arrow("a-ledger-mem", "ledger", "memory", "rows")
    o = s.boxes["orch"]
    left_x = 16
    s.arrow(
        "a-orch-events",
        "orch",
        "events",
        via=((left_x, o.center[1] - s.oy), (left_x, s.boxes["events"].center[1] - s.oy)),
    )
    s.arrow("a-events-brief", "events", "brief")
    s.arrow("a-events-replay", "events", "replay")
    s.arrow("a-models-cassette", "models", "cassette", "recorded", style="dashed")


def lifecycle(s: Scene) -> None:
    """Frame 2: one run, stage by stage."""
    s.frame("f2", "2 · One run's lifecycle", 1)
    stages = s.stack(
        200,
        110,
        340,
        [
            ("intake", "Intake\ngoal → task: targets, purpose, playbook", "core"),
            ("recall", "Recall\nfresh facts, top 3 lessons, source scores", "core"),
            ("plan", "Plan\nup to 5 purpose-shaped steps; memory steps cost nothing", "core"),
            ("execute", "Execute\na ReAct loop per step, up to 3 iterations", "core"),
            ("critique", "Critique\ncomplete · retry · follow-up step · unknown", "core"),
            ("synth", "Synthesize\nthe brief; every claim cites evidence ids", "core"),
            (
                "verify",
                "⑨ Verify\ncitations exist; numbers appear in a cited snippet; one revision; "
                "leftovers → Unknowns",
                "core",
            ),
            ("reflect", "⑩ Reflect\nlessons and votes, facts, source scores → memory", "memory"),
        ],
        gap=44,
    )
    for a, b in zip(stages, stages[1:], strict=False):
        s.arrow(f"a-{a.id}-{b.id}", a.id, b.id)
    crit, exe, plan = s.boxes["critique"], s.boxes["execute"], s.boxes["plan"]
    synth, ver = s.boxes["synth"], s.boxes["verify"]
    near, far = 130, 60
    s.arrow(
        "a-retry",
        "critique",
        "execute",
        "retry",
        via=((near, crit.center[1] - s.oy), (near, exe.center[1] - s.oy)),
    )
    s.arrow(
        "a-replan",
        "critique",
        "plan",
        "replan",
        via=((far, crit.center[1] + 14 - s.oy), (far, plan.center[1] - s.oy)),
    )
    s.arrow(
        "a-revise",
        "verify",
        "synth",
        "revise",
        via=((near, ver.center[1] - s.oy), (near, synth.center[1] - s.oy)),
    )
    s.stack(
        660,
        110,
        480,
        [
            ("thought", "thought\nwhat to look up next", "llm"),
            ("action", "JSON action\n{tool, arguments}, validated by Pydantic", "llm"),
            ("toolcall", "tool call\nweb_search · fetch_page · recall_memory", "tools"),
            ("observation", "observation\nweb text as <untrusted_content>", "tools"),
            ("findings", "findings\nclaim, source URL, quoted snippet", "llm"),
            (
                "provenance",
                "⑧ Provenance check\nthe snippet must be found in the source text the model saw "
                "(exact, or one block covering 85%), at least 20 characters; rejected findings "
                "are counted",
                "core",
            ),
        ],
        gap=40,
    )
    for a, b in (
        ("thought", "action"),
        ("action", "toolcall"),
        ("toolcall", "observation"),
        ("observation", "findings"),
        ("findings", "provenance"),
    ):
        s.arrow(f"a-{a}-{b}", a, b)
    obs, th = s.boxes["observation"], s.boxes["thought"]
    s.arrow(
        "a-loop",
        "observation",
        "thought",
        "next",
        via=((1170, obs.center[1] - s.oy), (1170, th.center[1] - s.oy)),
    )
    lane = 600  # the gap between the stage column and the ReAct column
    s.arrow(
        "a-exec-thought",
        "execute",
        "thought",
        "each step",
        via=((lane, exe.center[1] - s.oy), (lane, th.center[1] - s.oy)),
    )
    s.arrow("a-prov-critique", "provenance", "critique", "evidence")
    exits_y = s.boxes["provenance"].bottom - s.oy + 70
    s.box(
        "budget",
        "Budget stop\n30 tool calls · 60 LLM calls · 480 s wall clock; 2 LLM calls are kept "
        "for synthesis",
        "eval",
        660,
        exits_y,
        480,
        style="dashed",
    )
    s.box(
        "quota",
        "Quota stop\nthe router skips models past 90% of a daily cap; the suite's pre-flight "
        "pauses before a run it cannot finish",
        "eval",
        660,
        s.boxes["budget"].bottom - s.oy + 40,
        480,
        style="dashed",
    )
    s.arrow("a-budget-synth", "budget", "synth", "partial brief", style="dashed")


def trust(s: Scene) -> None:
    """Frame 3: why a published claim can be believed, and how far."""
    s.frame("f3", "3 · The trust chain", 2)
    chain = s.stack(
        40,
        110,
        520,
        [
            ("claim", "MODEL · claim in the brief\nwritten by the synthesizer, cites [E3]", "llm"),
            ("evid", "CODE · evidence id E3\nmust exist in the run's evidence ledger", "core"),
            (
                "snippet",
                "CODE · snippet\nstored as the exact span of the source it matched",
                "core",
            ),
            (
                "source",
                "CODE · source text it was matched in\nthe fetched page or search result the "
                "model was shown for that URL",
                "tools",
            ),
            (
                "verifier",
                "CODE · verifier\nevery number in the claim appears in a cited snippet; else one "
                "revision, then Unknowns",
                "core",
            ),
            (
                "judge",
                "⑪ MODEL · blind LLM judge\nQwen 3.8 27B, a model family the suite never "
                "generates with: supported / partial / unsupported",
                "eval",
            ),
            (
                "labels",
                "HUMAN · Udit's hand labels\na blind, stratified sample of claims; agreement % "
                "and Cohen's κ against the judge",
                "eval",
            ),
        ],
        gap=50,
    )
    kinds = {"claim": "dashed", "judge": "dashed", "labels": "dotted"}
    for box in chain:
        s.by_id[box.id]["strokeStyle"] = kinds.get(box.id, "solid")
    for (a, b), label in zip(
        zip(chain, chain[1:], strict=False),
        ("cites", "holds", "found in", "checked by", "scored by", "calibrated by"),
        strict=True,
    ):
        s.arrow(f"a-{a.id}-{b.id}", a.id, b.id, label)
    s.stack(
        660,
        110,
        480,
        [
            (
                "guarantee",
                "What “found in source” guarantees\nthe quoted words exist in text Scout "
                "actually retrieved for the cited URL",
                "note",
            ),
            (
                "not",
                "What it does not guarantee\nthat the claim paraphrases the snippet faithfully, "
                "or that the source itself is right: the judge and the hand labels measure the "
                "first",
                "note",
            ),
        ],
        gap=40,
    )
    legend_y = s.boxes["not"].bottom - s.oy + 80
    s.stack(
        660,
        legend_y,
        480,
        [
            (
                "leg-code",
                "CODE · deterministic: the same input always gives the same answer",
                "note",
            ),
            ("leg-model", "MODEL · model-based: an LLM decides (dashed)", "note"),
            ("leg-human", "HUMAN · a person decides (dotted)", "note"),
        ],
        gap=24,
    )
    s.by_id["leg-model"]["strokeStyle"] = "dashed"
    s.by_id["leg-human"]["strokeStyle"] = "dotted"


def delivery(s: Scene) -> None:
    """Frame 4: how the evals run and how the code ships."""
    s.frame("f4", "4 · Evals and delivery", 3)
    flow = s.stack(
        40,
        110,
        520,
        [
            (
                "suite",
                "⑫ Ablation suite · evals/suite.yaml\n"
                "42 runs: 3 tasks × 5 configs, 3 repeats (no critic: 2)",
                "eval",
            ),
            (
                "configs",
                "Configs\ncold purpose_aware → warm purpose_aware and warm no_lessons (paired, "
                "from the cold run's memory)\ngeneric playbook · no critic",
                "eval",
            ),
            (
                "guards",
                "Run guards\nfrozen search and fetch cache · pre-flight quota check · privacy "
                "gate · resumable manifest",
                "eval",
            ),
            (
                "examples",
                "examples/evals/ablation-v1/\ncommitted trace, report, metrics per run",
                "eval",
            ),
            (
                "scoring",
                "Scoring\nground-truth recall · claim support · pairwise A/B with position swap "
                "· hand labels",
                "eval",
            ),
            ("scorerep", "Score report\nscout eval report · scout eval score", "eval"),
        ],
        gap=50,
    )
    for a, b in zip(flow, flow[1:], strict=False):
        s.arrow(f"a-{a.id}-{b.id}", a.id, b.id)
    s.stack(
        660,
        110,
        480,
        [
            ("pr", "Pull request", "ui"),
            (
                "ci",
                "CI (GitHub Actions)\nruff check and format · strict mypy · pytest on 3.11-3.13, "
                "coverage ≥ 90% · pip-audit · build smoke · the pinned deploy set\ntests use "
                "FakeLLM and FakeSearch: no live API",
                "eval",
            ),
        ],
    )
    y = s.boxes["ci"].bottom - s.oy + 80
    s.box("cloud", "Streamlit Cloud\npinned requirements.txt; replays, no keys", "ui", 660, y, 225)
    s.box("docker", "Docker\nnon-root; replay mode by default", "ui", 915, y, 225)
    s.arrow("a-pr-ci", "pr", "ci")
    s.arrow("a-ci-cloud", "ci", "cloud")
    s.arrow("a-ci-docker", "ci", "docker")


def build() -> dict[str, Any]:
    """The whole diagram."""
    s = Scene()
    for frame in (system, lifecycle, trust, delivery):
        frame(s)
    return s.scene()


# --- validation -----------------------------------------------------------------------------------


def _overlap(a: Element, b: Element) -> bool:
    return (
        a["x"] < b["x"] + b["width"]
        and b["x"] < a["x"] + a["width"]
        and a["y"] < b["y"] + b["height"]
        and b["y"] < a["y"] + a["height"]
    )


def validate(scene: dict[str, Any]) -> list[str]:
    """Problems with an Excalidraw scene (empty when it is valid)."""
    problems: list[str] = []
    if scene.get("type") != "excalidraw" or scene.get("version") != 2:
        problems.append("not an Excalidraw v2 file")
    elements: list[Element] = scene.get("elements", [])
    ids = [e["id"] for e in elements]
    by_id = {e["id"]: e for e in elements}
    if len(ids) != len(set(ids)):
        problems.append("element ids are not unique")
    for el in elements:
        ref = el.get("containerId")
        if ref and ref not in by_id:
            problems.append(f"{el['id']}: containerId {ref} does not exist")
        listed = by_id.get(ref, {}).get("boundElements") or [] if ref else []
        if ref and {"type": "text", "id": el["id"]} not in listed:
            problems.append(f"{el['id']}: container {ref} does not list it in boundElements")
        for key in ("startBinding", "endBinding"):
            bind = el.get(key)
            if bind and bind["elementId"] not in by_id:
                problems.append(f"{el['id']}: {key} {bind['elementId']} does not exist")
        for bound in el.get("boundElements") or []:
            if bound["id"] not in by_id:
                problems.append(f"{el['id']}: bound element {bound['id']} does not exist")
        frame = el.get("frameId")
        if frame and by_id.get(frame, {}).get("type") != "frame":
            problems.append(f"{el['id']}: frameId {frame} is not a frame")
        if el["type"] == "arrow" and not (el.get("startBinding") and el.get("endBinding")):
            problems.append(f"{el['id']}: arrow is not bound at both ends")
        if el["type"] == "rectangle" and not any(
            b["type"] == "text" for b in el.get("boundElements") or []
        ):
            problems.append(f"{el['id']}: rectangle has no bound text")
    rects = [e for e in elements if e["type"] == "rectangle"]
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            if a["frameId"] == b["frameId"] and _overlap(a, b):
                problems.append(f"rectangles {a['id']} and {b['id']} overlap")
    for frame in (e for e in elements if e["type"] == "frame"):
        titles = [e for e in elements if e.get("frameId") == frame["id"] and e["type"] == "text"]
        if not any(t["text"] == frame["name"] for t in titles):
            problems.append(f"frame {frame['id']} has no title text")
        for child in (e for e in elements if e.get("frameId") == frame["id"]):
            if not (
                frame["x"] <= child["x"]
                and child["x"] + child["width"] <= frame["x"] + frame["width"]
                and frame["y"] <= child["y"]
                and child["y"] + child["height"] <= frame["y"] + frame["height"]
            ):
                problems.append(f"{child['id']} sticks out of frame {frame['id']}")
    text = "".join(e.get("text", "") for e in elements)
    for mark in CALLOUTS:
        if text.count(mark) != 1:
            problems.append(f"callout {mark} appears {text.count(mark)} times, not once")
    return problems


def render(scene: dict[str, Any]) -> str:
    """The file contents for ``scene`` (stable formatting)."""
    return json.dumps(scene, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    """Write (or check) the diagram."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--check", action="store_true", help="validate; fail if stale")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    scene = build()
    problems = validate(scene)
    for problem in problems:
        print(f"invalid: {problem}", file=sys.stderr)
    if problems:
        return 1
    content = render(scene)
    if args.check:
        if not args.out.exists() or args.out.read_text(encoding="utf-8") != content:
            print(f"{args.out} is stale: run python scripts/gen_architecture.py", file=sys.stderr)
            return 1
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    print(f"wrote {args.out} ({len(scene['elements'])} elements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
