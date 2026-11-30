"""Render docs/architecture/scout.excalidraw to scout.svg and scout.png (2x, white background).

Uses the official ``@excalidraw/excalidraw`` export functions in a local page driven by
Playwright, after re-measuring every text with the real Excalifont. It fails if any text no
longer fits its box or an arrow label covers a box, so a layout change is caught here and fixed
in scripts/gen_architecture.py (never by editing the renders).

Build the page bundle once, outside the repository (needs Node.js):

    mkdir -p ~/.cache/scout-excalidraw-render && cd ~/.cache/scout-excalidraw-render
    npm init -y && npm install @excalidraw/excalidraw@0.18.0 react@18.3.1 react-dom@18.3.1 \\
        esbuild@0.25.0
    python <repo>/scripts/render_architecture.py --build    # writes bundle/ next to node_modules

Then, from the repository (``pip install -e '.[capture]'``, ``python -m playwright install
chromium``):

    python scripts/render_architecture.py --work ~/.cache/scout-excalidraw-render
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import functools
import http.server
import json
import logging
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
SCENE = REPO / "docs" / "architecture" / "scout.excalidraw"
DEFAULT_WORK = Path.home() / ".cache" / "scout-excalidraw-render"
logger = logging.getLogger("render_architecture")

ENTRY = """
import { exportToBlob, exportToSvg, restoreElements } from "@excalidraw/excalidraw";
window.ExcalidrawLib = { exportToBlob, exportToSvg, restoreElements };
"""

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>render</title>
<script>window.EXCALIDRAW_ASSET_PATH = "/";</script>
<script src="/excalidraw-export.js"></script>
</head><body></body></html>
"""

# Runs in the page: load fonts, re-measure and re-centre text, check fit, export.
RENDER_JS = """
async (scene) => {
  const L = window.ExcalidrawLib;
  const appState = { ...scene.appState, exportBackground: true, exportWithDarkMode: false,
                     viewBackgroundColor: "#ffffff" };
  await L.exportToSvg({ elements: scene.elements, appState, files: {} });  // loads the fonts
  await document.fonts.ready;
  const original = new Map(scene.elements.map((e) => [e.id, e]));
  const elements = L.restoreElements(scene.elements, null,
                                     { refreshDimensions: true, repairBindings: true })
    .map((e) => ({ ...e }));
  const byId = new Map(elements.map((e) => [e.id, e]));
  const problems = [];
  const pad = 8;
  for (const el of elements) {
    const before = original.get(el.id);
    if (el.type === "rectangle" && Math.abs(el.height - before.height) > 0.5) {
      problems.push(`${el.id}: box resized from ${before.height} to ${el.height}`);
    }
    if (el.type !== "text" || !el.containerId) continue;
    const box = byId.get(el.containerId);
    if (box.type === "rectangle") {
      el.x = box.x + (box.width - el.width) / 2;
      el.y = box.y + (box.height - el.height) / 2;
      if (el.width > box.width - 2 * pad || el.height > box.height - 2 * pad) {
        problems.push(`${el.id}: text ${Math.round(el.width)}x${Math.round(el.height)} ` +
                      `does not fit ${box.width}x${box.height}`);
      }
    } else {
      el.x = before.x + before.width / 2 - el.width / 2;
      el.y = before.y + before.height / 2 - el.height / 2;
      for (const other of elements) {
        if (other.type !== "rectangle" || other.frameId !== el.frameId) continue;
        const hit = el.x < other.x + other.width && other.x < el.x + el.width &&
                    el.y < other.y + other.height && other.y < el.y + el.height;
        if (hit) problems.push(`${el.id}: arrow label covers ${other.id}`);
      }
    }
    const lines = (t) => t.split("\\n").length;
    if (lines(el.text) !== lines(before.text)) {
      problems.push(`${el.id}: wraps to ${lines(el.text)} lines, generator planned ` +
                    `${lines(before.text)}`);
    }
  }
  const opts = { elements, appState, files: {}, exportPadding: 40 };
  const svg = await L.exportToSvg(opts);
  const blob = await L.exportToBlob({ ...opts, mimeType: "image/png",
                                      getDimensions: (w, h) => ({ width: w * 2, height: h * 2,
                                                                  scale: 2 }) });
  const png = await new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.readAsDataURL(blob);
  });
  return { svg: svg.outerHTML, png, problems };
}
"""


def build_bundle(work: Path) -> Path:
    """Bundle the export functions with esbuild and copy the fonts into ``work/bundle``."""
    out = work / "bundle"
    out.mkdir(exist_ok=True)
    (work / "entry.mjs").write_text(ENTRY, encoding="utf-8")
    esbuild = work / "node_modules" / ".bin" / "esbuild"
    cmd = [str(esbuild), "entry.mjs", "--bundle", "--format=iife", "--minify"]
    cmd += ["--define:process.env.NODE_ENV='production'", "--loader:.css=empty"]
    cmd += [f"--outfile={out / 'excalidraw-export.js'}"]
    subprocess.run(cmd, cwd=work, check=True)
    fonts = work / "node_modules" / "@excalidraw" / "excalidraw" / "dist" / "prod" / "fonts"
    shutil.copytree(fonts, out / "fonts", dirs_exist_ok=True)
    (out / "index.html").write_text(PAGE, encoding="utf-8")
    return out


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        """Drop per-request logging."""


@contextlib.contextmanager
def serve(directory: Path) -> Iterator[str]:
    """Serve ``directory`` on a free local port for the duration of the block; yields its URL."""
    handler = functools.partial(_QuietHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()


def render(scene: dict[str, Any], bundle: Path) -> dict[str, Any]:
    """Export ``scene`` in a headless Chromium page; returns svg, png (base64) and problems."""
    from playwright.sync_api import sync_playwright

    with serve(bundle) as url, sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(url)
            page.wait_for_function("() => window.ExcalidrawLib", timeout=30_000)
            result: dict[str, Any] = page.evaluate(RENDER_JS, scene)
            result["problems"] = [*result["problems"], *errors]
            return result
        finally:
            browser.close()


def main() -> int:
    """Build the bundle, or render the committed scene."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="npm work directory")
    parser.add_argument("--build", action="store_true", help="(re)build the page bundle first")
    parser.add_argument("--scene", type=Path, default=SCENE)
    args = parser.parse_args()
    bundle = args.work / "bundle"
    if args.build or not (bundle / "excalidraw-export.js").exists():
        bundle = build_bundle(args.work)
    scene = json.loads(args.scene.read_text(encoding="utf-8"))
    result = render(scene, bundle)
    svg_path, png_path = args.scene.with_suffix(".svg"), args.scene.with_suffix(".png")
    svg_path.write_text(result["svg"] + "\n", encoding="utf-8")
    png_path.write_bytes(base64.b64decode(result["png"]))
    for path in (svg_path, png_path):
        logger.info("wrote %s (%d KB)", path, path.stat().st_size // 1024)
    for problem in result["problems"]:
        logger.error("layout: %s", problem)
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
