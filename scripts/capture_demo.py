"""Capture the README screenshots and the replay GIF from a real Scout UI in replay mode.

    pip install -e '.[capture]' && python -m playwright install chromium
    python scripts/capture_demo.py                 # writes docs/img/*.png and docs/img/demo.gif

The UI is started on a free port with no API keys, an empty runs/ directory and a throwaway
data directory, so it shows only the committed examples/ and makes no network or LLM calls.
Needs ffmpeg on PATH for the GIF (``--no-gif`` skips it).
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

REPO = Path(__file__).resolve().parent.parent
logger = logging.getLogger("capture_demo")
DESKTOP = {"width": 1440, "height": 900}
MOBILE = {"width": 390, "height": 844}
GIF_MAX_BYTES = 8 * 1024 * 1024
GIF_SECONDS = (20.0, 30.0)
SETTLED = "Why you can trust this"


def free_port() -> int:
    """An unused local TCP port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def scout_ui(port: int) -> Iterator[str]:
    """Run the Streamlit UI in replay-only mode for the duration of the block; yields its URL."""
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ | {
            "SCOUT_ENV_FILE": "none",
            "LLM_API_KEY": "",
            "GROQ_API_KEY": "",
            "GEMINI_API_KEY": "",
            "TAVILY_API_KEY": "",
            "SCOUT_RUNS_DIR": str(Path(tmp) / "runs"),
            "SCOUT_DATA_DIR": str(Path(tmp) / "data"),
            "SCOUT_EXAMPLES_DIR": str(REPO / "examples"),
        }
        cmd = [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"]
        cmd += ["--server.port", str(port), "--server.headless", "true"]
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.DEVNULL)
        url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(120):
                with contextlib.suppress(OSError):
                    urllib.request.urlopen(f"{url}/_stcore/health", timeout=1)  # noqa: S310
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("the Scout UI did not start")
            yield url
        finally:
            proc.terminate()
            proc.wait(timeout=20)


def settle(page: Page, text: str = SETTLED) -> None:
    """Wait until ``text`` is visible and Streamlit has stopped rerunning."""
    page.get_by_text(text, exact=False).first.wait_for(timeout=90_000)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=90_000
    )
    page.wait_for_timeout(800)  # fonts and charts


def open_app(page: Page, url: str) -> None:
    """Load the app on its default (hero) replay."""
    page.goto(url)
    settle(page)


def expand_first_trust_claim(page: Page) -> None:
    """Open the first claim in the trust panel."""
    heading = page.get_by_text(SETTLED).first
    heading.scroll_into_view_if_needed()
    claim = page.locator('[data-testid="stExpander"] summary').filter(has_text="found in source")
    claim.first.click()
    page.wait_for_timeout(600)


def shot_set(browser_type: object, url: str, out: Path) -> list[Path]:
    """Light, dark, mobile and trust-panel screenshots plus the Insights tab."""
    written: list[Path] = []
    browser = browser_type.launch()  # type: ignore[attr-defined]
    try:
        for scheme in ("light", "dark"):
            ctx = browser.new_context(viewport=DESKTOP, color_scheme=scheme, device_scale_factor=2)
            page = ctx.new_page()
            open_app(page, url)
            path = out / f"replay-{scheme}.png"
            page.screenshot(path=path)
            written.append(path)
            if scheme == "light":
                cost = page.get_by_text("Cost", exact=True).first
                cost.scroll_into_view_if_needed()
                box = cost.bounding_box()
                if box:
                    page.mouse.wheel(0, box["y"] - 60)
                    page.wait_for_timeout(500)
                path = out / "verdict-metrics.png"
                page.screenshot(path=path)
                written.append(path)
                expand_first_trust_claim(page)
                panel = page.get_by_text(SETTLED).first
                box = panel.bounding_box()
                if box:
                    page.mouse.wheel(0, box["y"] - 80)
                    page.wait_for_timeout(500)
                path = out / "trust-panel.png"
                page.screenshot(path=path)
                written.append(path)
                page.evaluate("window.scrollTo(0, 0)")
                page.get_by_role("tab", name="Insights").click()
                settle(page, "Compare plans")
                path = out / "insights.png"
                page.screenshot(path=path)
                written.append(path)
                page.get_by_text("Compare plans").first.scroll_into_view_if_needed()
                page.wait_for_timeout(500)
                path = out / "compare.png"
                page.screenshot(path=path)
                written.append(path)
            ctx.close()
        ctx = browser.new_context(
            viewport=MOBILE, color_scheme="light", device_scale_factor=2, is_mobile=True
        )
        page = ctx.new_page()
        open_app(page, url)
        path = out / "replay-mobile.png"
        page.screenshot(path=path)
        written.append(path)
        ctx.close()
    finally:
        browser.close()
    return written


def set_replay_speed(page: Page, steps: int) -> None:
    """Move the sidebar's replay-speed slider ``steps`` notches (0.05 s per event each)."""
    sidebar = page.locator('[data-testid="stSidebar"]')
    slider = sidebar.locator('[data-testid="stSlider"], [data-testid="stSelectSlider"]').first
    track = slider.locator('[role="group"] > div').first
    box = track.bounding_box()
    if box is None:
        raise RuntimeError("replay speed slider not found")
    fraction = steps * 0.05 / 0.5  # the slider runs 0.0 to 0.5
    page.mouse.click(box["x"] + box["width"] * fraction, box["y"] + box["height"] / 2)
    page.wait_for_timeout(300)
    # the replay starts at once and re-renders the slider, so log the request, not the DOM
    logger.info("replay speed set to %.2f s per event", steps * 0.05)


def record_replay(
    browser_type: object, url: str, tmp: Path, speed_steps: int | None
) -> tuple[Path, float]:
    """Record the animated hero replay to webm; returns the file and when the animation began.

    The first load autoplays at the UI's default speed, which is what a visitor sees. With
    ``speed_steps`` the slider is moved first and "Replay this run" restarts the animation.
    """
    browser = browser_type.launch()  # type: ignore[attr-defined]
    size = {"width": 1280, "height": 800}
    ctx = browser.new_context(
        viewport=size, color_scheme="light", record_video_dir=str(tmp), record_video_size=size
    )
    page = ctx.new_page()
    started = time.monotonic()
    page.goto(url)
    page.locator(".scout-stepper").first.wait_for(timeout=90_000)  # the animation has begun
    begin = time.monotonic() - started
    if speed_steps is not None:
        settle(page)
        set_replay_speed(page, speed_steps)
        page.wait_for_timeout(1000)  # let the slider's rerun finish before restarting
        page.get_by_role("button", name="↻ Replay this run").click()
        # settle() cannot tell a rerun of a loaded page apart from a finished one: follow the
        # stepper instead, from its first unfinished stage until every stage is done
        stages = "[...document.querySelectorAll('.scout-stepper__status')]"
        restarted = f"() => {stages}.some(s => s.textContent !== 'done')"
        page.wait_for_function(restarted, timeout=20_000)
        begin = time.monotonic() - started
        page.wait_for_function(
            f"() => {stages}.length > 0 && {stages}.every(s => s.textContent === 'done')",
            timeout=180_000,
        )
    settle(page)
    page.wait_for_timeout(800)
    heading = page.get_by_text(SETTLED).first
    for _ in range(14):  # a slow scroll down to the verdict, metrics and trust panel
        page.mouse.wheel(0, 260)
        page.wait_for_timeout(180)
    with contextlib.suppress(Exception):
        expand_first_trust_claim(page)
    heading.scroll_into_view_if_needed()
    page.wait_for_timeout(2500)
    video = page.video
    ctx.close()
    browser.close()
    if video is None:
        raise RuntimeError("no video was recorded")
    return Path(video.path()), begin


def to_gif(video: Path, start: float, out: Path, fps: int = 10, width: int = 960) -> None:
    """Convert ``video`` from ``start`` seconds to a palette-optimised GIF."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is needed for the GIF (or pass --no-gif)")
    scale = f"fps={fps},scale={width}:-1:flags=lanczos"
    graph = f"{scale},split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(video)]
    subprocess.run([*cmd, "-vf", graph, "-loop", "0", str(out)], check=True)


def gif_seconds(path: Path) -> float:
    """Duration of a GIF, via ffprobe."""
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    return float(subprocess.run([*probe, str(path)], check=True, capture_output=True).stdout)


def main() -> int:
    """Parse arguments, start the UI and write the images."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "img")
    parser.add_argument("--url", help="use an already running Scout UI instead of starting one")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--no-shots", action="store_true")
    parser.add_argument(
        "--speed-steps",
        type=int,
        default=None,
        help="replay speed for the GIF, 0.05 s each (default: the UI's autoplay speed)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        url = args.url or stack.enter_context(scout_ui(free_port()))
        with sync_playwright() as pw:
            if not args.no_shots:
                for path in shot_set(pw.chromium, url, args.out):
                    logger.info("wrote %s (%d KB)", path, path.stat().st_size // 1024)
            if not args.no_gif:
                tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                video, begin = record_replay(pw.chromium, url, tmp, args.speed_steps)
                gif = args.out / "demo.gif"
                to_gif(video, begin, gif)
                seconds, size = gif_seconds(gif), gif.stat().st_size
                logger.info("wrote %s (%.1f s, %.2f MB)", gif, seconds, size / 1e6)
                low, high = GIF_SECONDS
                if size > GIF_MAX_BYTES or not low <= seconds <= high:
                    logger.error("GIF out of bounds: want %s-%s s and < 8 MB", low, high)
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
