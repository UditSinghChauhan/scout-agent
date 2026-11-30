"""docs/architecture/scout.excalidraw: valid, self-consistent and regenerated from its script."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
DIAGRAM = REPO / "docs" / "architecture" / "scout.excalidraw"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "gen_architecture", REPO / "scripts" / "gen_architecture.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


gen = _generator()


@pytest.fixture(scope="module")
def scene() -> dict[str, Any]:
    return json.loads(DIAGRAM.read_text(encoding="utf-8"))


def test_file_is_excalidraw_json(scene: dict[str, Any]) -> None:
    assert scene["type"] == "excalidraw" and scene["version"] == 2
    assert scene["source"] == "https://excalidraw.com"
    assert scene["appState"] == {"viewBackgroundColor": "#ffffff", "gridSize": None}
    assert scene["files"] == {}


def test_committed_file_matches_the_generator() -> None:
    assert DIAGRAM.read_text(encoding="utf-8") == gen.render(gen.build()), (
        "stale: run python scripts/gen_architecture.py (and re-render the SVG and PNG)"
    )


def test_diagram_is_valid(scene: dict[str, Any]) -> None:
    assert gen.validate(scene) == []


def test_ids_unique_and_references_resolve(scene: dict[str, Any]) -> None:
    elements = scene["elements"]
    ids = {e["id"] for e in elements}
    assert len(ids) == len(elements)
    for el in elements:
        refs = [el.get("containerId"), el.get("frameId")]
        refs += [(el.get(k) or {}).get("elementId") for k in ("startBinding", "endBinding")]
        refs += [b["id"] for b in el.get("boundElements") or []]
        assert all(ref in ids for ref in refs if ref), el["id"]


def test_four_titled_frames_left_to_right(scene: dict[str, Any]) -> None:
    frames = [e for e in scene["elements"] if e["type"] == "frame"]
    assert [f["name"] for f in sorted(frames, key=lambda f: f["x"])] == [
        "1 · System architecture",
        "2 · One run's lifecycle",
        "3 · The trust chain",
        "4 · Evals and delivery",
    ]
    for frame in frames:
        texts = [e.get("text") for e in scene["elements"] if e.get("frameId") == frame["id"]]
        assert frame["name"] in texts


def test_no_overlapping_rectangles_in_a_frame(scene: dict[str, Any]) -> None:
    rects = [e for e in scene["elements"] if e["type"] == "rectangle"]
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            assert a["frameId"] != b["frameId"] or not gen._overlap(a, b), (a["id"], b["id"])


def test_style_hand_drawn_excalifont(scene: dict[str, Any]) -> None:
    for el in scene["elements"]:
        if el["type"] != "frame":
            assert el["roughness"] == 1, el["id"]
        if el["type"] == "text":
            assert el["fontFamily"] == 5, el["id"]
            title = el["containerId"] is None
            assert el["fontSize"] == gen.TITLE if title else 16 <= el["fontSize"] <= 20, el["id"]


def test_every_callout_once(scene: dict[str, Any]) -> None:
    text = "".join(e.get("text", "") for e in scene["elements"])
    assert [text.count(mark) for mark in "①②③④⑤⑥⑦⑧⑨⑩⑪⑫"] == [1] * 12


def test_box_text_fits_by_estimate(scene: dict[str, Any]) -> None:
    by_id = {e["id"]: e for e in scene["elements"]}
    for el in scene["elements"]:
        box = by_id.get(el.get("containerId") or "")
        if box and box["type"] == "rectangle":
            assert el["width"] <= box["width"] - 2 * gen.PAD + 1, el["id"]
            assert el["height"] <= box["height"] - 2 * gen.PAD + 1, el["id"]


def test_validate_catches_broken_scenes(scene: dict[str, Any]) -> None:
    broken = copy.deepcopy(scene)
    arrow = next(e for e in broken["elements"] if e["type"] == "arrow")
    arrow["endBinding"]["elementId"] = "missing"
    rects = [e for e in broken["elements"] if e["type"] == "rectangle"]
    rects[1]["x"], rects[1]["y"] = rects[0]["x"], rects[0]["y"]
    rects[1]["frameId"] = rects[0]["frameId"]
    broken["elements"].append(copy.deepcopy(rects[0]))
    problems = "\n".join(gen.validate(broken))
    assert "endBinding missing does not exist" in problems
    assert "overlap" in problems
    assert "not unique" in problems


def test_wrap_keeps_words_and_paragraphs() -> None:
    lines = gen.wrap("alpha beta gamma\ndelta", 10 * gen.BODY * gen.CHAR_W, gen.BODY)
    assert lines == ["alpha beta", "gamma", "delta"]
