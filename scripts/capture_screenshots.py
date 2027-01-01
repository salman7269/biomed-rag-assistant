"""Capture the README screenshots and walkthrough GIF from the running demo.

Start the demo first (docker compose up, or scripts/run_demo.sh), then:

    pip install playwright && playwright install chromium
    python scripts/capture_screenshots.py            # writes docs/images/

The GIF needs ffmpeg on PATH; without it you get the .webm video instead.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

QUESTION = "Does clearing plaques from the brain actually help people think better?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--question",
        default=QUESTION,
        help="Question to ask. The default suits the bundled corpus; an ingested store "
        "needs one its own papers can answer.",
    )
    parser.add_argument(
        "--out", default=str(Path(__file__).resolve().parent.parent / "docs" / "images")
    )
    parser.add_argument(
        "--compare-only",
        metavar="NAME",
        help="Only capture the before/after view, saved as NAME.png (no GIF)",
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    video_dir = out / "_video"

    if args.compare_only:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1366, "height": 900}, device_scale_factor=2)
            page.goto(args.url)
            page.wait_for_selector(".tile")
            page.fill("#question", args.question)
            page.click("#ask-btn")
            page.wait_for_selector("#results:not([hidden]) .answer")
            page.wait_for_timeout(800)
            page.locator("#results").screenshot(path=str(out / f"{args.compare_only}.png"))
            browser.close()
        print(f"Wrote {out / (args.compare_only + '.png')}")
        return

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1366, "height": 900},
            device_scale_factor=2,
            record_video_dir=str(video_dir),
            record_video_size={"width": 1366, "height": 900},
        )
        page = context.new_page()
        page.goto(args.url)
        page.wait_for_selector(".tile")
        page.wait_for_timeout(800)
        page.screenshot(path=str(out / "demo-overview.png"))

        page.fill("#question", args.question)
        page.wait_for_timeout(600)
        page.click("#ask-btn")
        page.wait_for_selector("#results:not([hidden]) .answer")
        page.wait_for_timeout(1200)
        page.locator("#results").screenshot(path=str(out / "demo-answer.png"))

        page.click("details.measure summary")
        page.wait_for_timeout(600)
        page.locator("details.measure").screenshot(path=str(out / "demo-measurement.png"))
        page.wait_for_timeout(800)

        video = page.video.path()
        context.close()
        browser.close()

    webm = out / "demo-walkthrough.webm"
    shutil.move(video, webm)
    shutil.rmtree(video_dir, ignore_errors=True)
    if shutil.which("ffmpeg"):
        gif = out / "demo-walkthrough.gif"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(webm),
                "-vf",
                "fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                str(gif),
            ],
            check=True,
        )
        webm.unlink()
        print(f"Wrote {gif}")
    print(f"Screenshots in {out}")


if __name__ == "__main__":
    main()
