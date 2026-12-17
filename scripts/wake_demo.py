"""Open the public Scout demo in a real browser and wake it if Streamlit put it to sleep.

    pip install 'playwright>=1.55,<2' && python -m playwright install chromium
    python scripts/wake_demo.py [--url URL] [--timeout SECONDS] [--screenshot PATH]

Streamlit Community Cloud puts an app to sleep after 12 hours without traffic, and a plain HTTP
request does not count as traffic. This opens the app the way a visitor would, presses
"Yes, get this app back up!" if the sleep page shows, and succeeds only once the replay itself
has rendered. The demo runs in replay mode, so a visit makes no LLM calls and needs no keys.

Exits 0 when the app rendered, 1 otherwise. Run by .github/workflows/wake-demo.yml.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEMO_URL = "https://scout-agent-bcqfwi4o8mgdxqc3ydjrex.streamlit.app/"
WAKE_BUTTON = "Yes, get this app back up!"
# Both must show before the app counts as ready. tests/test_wake_demo.py checks they still
# appear in scout/ui/streamlit_app.py, so a copy change there fails CI rather than this job.
READY_TEXTS = (
    "Purpose-aware company research",  # page header caption
    "This is a real recorded run",  # replay guide: the default replay has rendered
)
# The app's own error banner, and the Streamlit Cloud page shown when an app fails to start.
ERROR_TEXTS = ("Something went wrong while", "Error running app")
POLL_SECONDS = 2.0
REWAKE_SECONDS = 90.0  # press the wake button again if the sleep page is still up after this
LINGER_SECONDS = 15.0  # stay connected a little, like a visitor, once the app has rendered


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("DEMO_URL", DEMO_URL))
    parser.add_argument("--timeout", type=float, default=480.0, help="seconds to wait in all")
    parser.add_argument("--screenshot", type=Path, help="save the final page here")
    return parser.parse_args(argv)


def write_summary(result: dict[str, object]) -> None:
    """Print the result and add it to the GitHub Actions job summary when there is one."""
    print(json.dumps(result))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    if result["ready"]:
        how = "woke it from sleep" if result["was_asleep"] else "it was already awake"
        line = f"✅ Scout demo rendered in {result['seconds']} s ({how})."
    else:
        line = f"❌ Scout demo did not render within {result['seconds']} s: {result['reason']}"
    with open(summary, "a", encoding="utf-8") as fh:
        fh.write(f"{line}\n\n{result['url']}\n")


def main(argv: list[str] | None = None) -> int:
    """Visit the demo, wake it if asleep, and wait until the replay has rendered."""
    from playwright.sync_api import Page, sync_playwright

    args = parse_args(argv)

    def visible_in_any_frame(page: Page, text: str) -> bool:
        # The app renders inside an iframe on *.streamlit.app; the sleep page does not.
        for frame in page.frames:
            try:
                if frame.get_by_text(text, exact=False).first.is_visible():
                    return True
            except Exception:  # noqa: BLE001 - a frame can detach while the page reloads
                continue
        return False

    started = time.monotonic()
    was_asleep = False
    last_wake = -REWAKE_SECONDS
    ready = False
    reason = "timed out"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            page.goto(args.url, wait_until="domcontentloaded", timeout=60_000)
            while time.monotonic() - started < args.timeout:
                now = time.monotonic() - started
                wake = page.get_by_role("button", name=WAKE_BUTTON)
                if wake.count() and wake.first.is_visible():
                    was_asleep = True
                    if now - last_wake >= REWAKE_SECONDS:
                        wake.first.click()
                        last_wake = now
                        print(f"[{now:5.0f} s] sleep page shown; pressed the wake button")
                elif all(visible_in_any_frame(page, text) for text in READY_TEXTS):
                    ready = True
                    break
                elif error := next((t for t in ERROR_TEXTS if visible_in_any_frame(page, t)), None):
                    reason = f"the page shows an error ({error!r})"
                    break
                page.wait_for_timeout(POLL_SECONDS * 1000)
            seconds = round(time.monotonic() - started)
            if ready:
                page.wait_for_timeout(LINGER_SECONDS * 1000)
        except Exception as exc:  # noqa: BLE001 - report any browser failure as a failed visit
            seconds = round(time.monotonic() - started)
            reason = f"{type(exc).__name__}: {exc}".splitlines()[0]
        finally:
            if args.screenshot:
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                try:
                    page.screenshot(path=str(args.screenshot), full_page=True)
                except Exception as exc:  # noqa: BLE001 - the screenshot is only a debugging aid
                    print(f"could not save the screenshot: {exc}")
            browser.close()

    write_summary(
        {
            "url": args.url,
            "ready": ready,
            "was_asleep": was_asleep,
            "seconds": seconds,
            "reason": None if ready else reason,
        }
    )
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
