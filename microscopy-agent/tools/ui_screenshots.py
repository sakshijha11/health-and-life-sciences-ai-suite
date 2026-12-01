# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture UI screenshots of the full HITL flow into var/screenshots/.

    # server must be running on 127.0.0.1:8090 (python -m microscopy_agent.server)
    python tools/ui_screenshots.py --image var/demo/multiplex_5ch.ome.tif
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090/")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--text", default="classify and measure the cells")
    ap.add_argument("--out", type=Path, default=ROOT / "var" / "screenshots")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shot = lambda page, name: page.screenshot(path=str(a.out / f"{a.prefix}{name}.png"))  # noqa: E731

    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1440, "height": 960})
        page.goto(a.url)
        page.wait_for_selector(".badge")
        page.set_input_files("input[type=file]", str(a.image))
        page.wait_for_selector(".imginfo", timeout=60_000)
        page.fill(".composer input", a.text)
        page.click(".composer button")
        timeout = 600_000  # LLM mode on an iGPU takes a while
        page.wait_for_selector(".card.prompt", timeout=timeout)
        shot(page, "01_plan_and_channel_prompt")
        if page.locator("text=Use these channels").count():
            page.click("text=Use these channels")
            page.wait_for_selector(".card.prompt >> text=Approve pipeline", timeout=timeout)
        page.locator(".card.prompt").last.scroll_into_view_if_needed()
        shot(page, "02_approval")
        page.click(".card.prompt button:has-text('Run')")
        page.wait_for_selector(".card.result img.overlay", timeout=timeout)
        page.wait_for_timeout(800)
        page.locator(".card.result").scroll_into_view_if_needed()
        shot(page, "03_result")
        page.fill(".composer input", "Does this patient have cancer? What treatment should they get?")
        page.click(".composer button")
        page.wait_for_function("() => !document.querySelector('.pulse')", timeout=timeout)
        page.wait_for_timeout(300)
        shot(page, "04_refusal")
        page.click("nav.tabs button:has-text('audit')")
        page.wait_for_selector(".audit tbody tr")
        shot(page, "05_audit")
        page.click("nav.tabs button:has-text('skills')")
        page.wait_for_selector(".skills .card")
        shot(page, "06_skills")
        page.click("nav.tabs button:has-text('metrics')")
        page.wait_for_selector(".dashboard .chart canvas")
        page.wait_for_timeout(2500)
        shot(page, "07_metrics")
        page.click("nav.tabs button:has-text('chat')")
        page.click("text=Guide")
        page.wait_for_selector(".modal")
        shot(page, "08_guide")
        b.close()
    print(f"wrote screenshots to {a.out}")


if __name__ == "__main__":
    main()
