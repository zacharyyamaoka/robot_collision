#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0"]
# ///
"""Record the landing page's media from the REAL viewer in headless Chrome, and check the built pages.

    nice -n 10 taskset -c 2-5,16,17 uv run --script /home/bam/robot_collision/site/record_media.py
    nice -n 10 taskset -c 2-5,16,17 uv run --script /home/bam/robot_collision/site/record_media.py --check

Record (default): launches ``python -m robot_collision view ur_cell`` on port 0 (this script owns that
process and stops it by its process group), waits until the viewer has measured every Never pair's
closest approach, then drives it with real mouse clicks on the collision-matrix widget: the two-UR cell,
a two-robot Checked pair posed at its first touching sample, a wrist link's row (partners coloured by
verdict), the swept boxes. Then stills: the Panda with a finger pair, a Panda Never pair with its
closest approach, the planar arm scene, and the 900 px layout. Raw PNGs, the webm and ``steps.json``
(when each step happened) go to tmpfs; ``build_site.py`` turns them into site/media/.

Check (``--check``): renders site/index.html and reports/robot-collision-<date>.html at 1440 and 390 px
and asserts the hero video can play (readyState >= 2), no horizontal page scroll, and that every local
src/href exists; screenshots go to tmpfs for a human (or agent) to look at.

Host rules (WHY): the workstation is memory-starved and a robot arm is powered, so Chrome runs inside
its own systemd scope (MemoryMax 2500M, no swap) via a wrapper executable, pinned to CPUs 2-5,16,17
like the viewer; one viewer and one Chrome at a time.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("/dev/shm/robot_collision_site_raw")  # tmpfs: raw 1440p PNGs + webm never touch the disk or git
CHECK = RAW / "check"
PYTHON = ROOT / ".venv" / "bin" / "python"
CPUS = "2-5,16,17"
HOST_PREFIX = ["nice", "-n", "10", "taskset", "-c", CPUS]
CHROME = "/opt/google/chrome/chrome"
WIDE = {"width": 1440, "height": 900}  # --size overrides (a smaller canvas when the host is short of memory)

# The hero's story (ur_cell). WHY this pair: both forearms are big, both arms are in frame, and their
# first touching sample (7,486 of 10,000 at seed 0) is a visible forearm-on-forearm contact; the
# *_ee_link pairs are 1 cm cubes. WHY this row: a wrist can reach the other arm, so its partners
# span Checked / Never / Adjacent.
HERO_PAIR = ("left_forearm_link", "right_forearm_link")
HERO_ROW = "left_wrist_1_link"
PANDA_PAIR = ("panda_link5", "panda_leftfinger")  # Checked; the finger is a box shape on the hand
PANDA_NEVER = ("panda_link2", "panda_link4")  # Never; two big links that fold toward each other


def chrome_wrapper() -> Path:
    """A launcher Playwright runs instead of Chrome: the same Chrome inside its own memory-capped scope."""
    path = RAW / "chrome-scoped.sh"
    path.write_text("#!/bin/sh\nexec systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 "
                    f"-p OOMPolicy=continue -- nice -n 10 taskset -c {CPUS} {CHROME} \"$@\"\n")
    path.chmod(0o755)
    return path


def start_viewer(example: str) -> tuple[subprocess.Popen, str]:
    cmd = [*HOST_PREFIX, str(PYTHON), "-m", "robot_collision", "view", example, "--port", "0",
           "--out", str(RAW / "acm")]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    deadline = time.time() + 240
    while time.time() < deadline:
        line = proc.stdout.readline()
        if line:
            print("viewer:", line.rstrip(), flush=True)
        m = re.search(r"READY (http://127\.0\.0\.1:\d+/?)", line or "")
        if m:
            return proc, m.group(1)
        if proc.poll() is not None:
            break
    stop(proc)
    raise RuntimeError("viewer never printed READY")


def stop(proc: subprocess.Popen) -> None:
    """Stop the viewer this script started: its own process group, by PID."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


# A visible pointer: headless Chrome records no cursor, so the clicks would be invisible in the video.
# It only draws where the REAL mouse events land (pointer-events: none); it changes nothing in the app.
POINTER_JS = """
(() => {
  const add = () => {
    if (document.getElementById('__rec_ptr')) return;
    const d = document.createElement('div');
    d.id = '__rec_ptr';
    d.style.cssText = 'position:fixed;left:-50px;top:-50px;width:18px;height:18px;margin:-9px 0 0 -9px;' +
      'border-radius:50%;background:rgba(255,200,40,.92);border:2px solid #222;z-index:2147483647;' +
      'pointer-events:none;transition:transform .12s;box-shadow:0 0 0 3px rgba(255,255,255,.55)';
    document.documentElement.appendChild(d);
    document.addEventListener('mousemove', e => { d.style.left = e.clientX + 'px'; d.style.top = e.clientY + 'px'; }, true);
    document.addEventListener('mousedown', () => { d.style.transform = 'scale(1.9)'; }, true);
    document.addEventListener('mouseup', () => { setTimeout(() => { d.style.transform = 'scale(1)'; }, 160); }, true);
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', add); else add();
})();
"""
# WHY hide toasts: headless Chrome renders WebGL in software and viser says so in a toast; on a GPU
# machine it never appears, so it is not part of the app.
HIDE_TOASTS = "[class*='Notification'], [class*='notification'] { display: none !important; }"


class Driver:
    """Real mouse input on one viewer page, with timestamps for the video cut."""

    def __init__(self, page, t0: float, steps: list):
        self.page, self.t0, self.steps = page, t0, steps

    def mark(self, name: str, **extra) -> None:
        self.steps.append({"step": name, "t": round(time.time() - self.t0, 2), **extra})

    def text(self) -> str:
        # WHY a long timeout: software WebGL can hold the main thread for a while after a click
        return self.page.locator("body").inner_text(timeout=120_000)

    def wait_text(self, *needles: str, timeout: float = 90.0) -> str:
        deadline = time.time() + timeout
        while time.time() < deadline:
            body = self.text()
            if all(n in body for n in needles):
                return body
            self.page.wait_for_timeout(250)
        raise TimeoutError(f"never saw {needles!r}")

    def wait_closest_done(self, timeout: float = 240.0) -> str:
        """The viewer measures every Never pair's closest approach in the background; wait it out so
        the recording is not competing with it for the CPU."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            body = self.text()
            if "Closest Never pair:" in body and "so far" not in body and "measuring" not in body:
                return body
            self.page.wait_for_timeout(1000)
        raise TimeoutError("closest-approach worker never finished")

    def glide_click(self, locator, steps: int = 18) -> None:
        """Move the real mouse to the element's centre (visibly), then click there."""
        locator.scroll_into_view_if_needed()
        box = locator.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.page.mouse.move(x, y, steps=steps)
        self.page.wait_for_timeout(250)
        self.page.mouse.down()
        self.page.mouse.up()

    def click_pair(self, a: str, b: str) -> None:
        self.glide_click(self.page.locator(f'.rcm-c[data-s="pair:{a}|{b}"]').first)

    def click_row(self, body: str) -> None:
        self.glide_click(self.page.locator(f'.rcm-lab[data-s="body:{body}"]').first)

    def choose(self, label: str, option: str, wait: int = 1200) -> None:
        self.glide_click(self.page.get_by_label(label, exact=True), steps=12)
        self.page.wait_for_timeout(400)
        self.glide_click(self.page.get_by_role("option", name=option, exact=True), steps=8)
        self.page.wait_for_timeout(wait)

    def canvas_centre(self) -> tuple[float, float]:
        canvas = max(self.page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
        box = canvas.bounding_box()
        return box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.55

    def zoom(self, delta: float, steps: int = 6) -> None:
        """Mouse-wheel zoom over the 3D canvas (viser's own camera control), in a few notches."""
        x, y = self.canvas_centre()
        self.page.mouse.move(x, y, steps=10)
        for _ in range(steps):
            self.page.mouse.wheel(0, delta / steps)
            self.page.wait_for_timeout(90)

    def shot(self, name: str) -> None:
        self.page.screenshot(path=str(RAW / f"{name}.png"))
        self.mark(name)


def open_viewer(browser, url: str, viewport: dict, video: bool):
    kw = {"viewport": viewport}
    if video:
        kw.update(record_video_dir=str(RAW / "video"), record_video_size=viewport)
    ctx = browser.new_context(**kw)
    if video:  # stills show the real hover outline instead; the dot would hide the clicked cell
        ctx.add_init_script(POINTER_JS)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url)
    page.locator("canvas").first.wait_for(state="visible", timeout=90_000)
    page.add_style_tag(content=HIDE_TOASTS)
    return ctx, page, errors


def first_checked_with(page, body: str) -> tuple[str, str]:
    """The first Checked pair (in matrix order) that involves `body`, read off the widget itself."""
    for cell in page.locator(".rcm-c.v-checked").all():
        s = cell.get_attribute("data-s") or ""
        a, _, b = s.removeprefix("pair:").partition("|")
        if body in (a, b):
            return a, b
    raise LookupError(f"no Checked pair with {body}")


def record() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for old in list(RAW.glob("*.png")) + list(RAW.glob("*.webm")) + list((RAW / "video").glob("*")):
        old.unlink()
    wrapper = chrome_wrapper()
    proc, url = start_viewer("ur_cell")
    steps: list[dict] = []
    errors_all: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=str(wrapper), headless=True,
                                        args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            try:
                # ── the hero: one continuous take ──────────────────────────────────────────
                ctx, page, errors = open_viewer(browser, url, WIDE, video=True)
                t0 = time.time()
                d = Driver(page, t0, steps)
                d.wait_text("ACM:", "pairs checked")
                d.wait_closest_done()
                page.mouse.move(700, 450)
                page.wait_for_timeout(2500)  # let the software renderer settle on the home view
                d.mark("start")
                page.wait_for_timeout(1200)
                d.zoom(-420)  # the home view frames the 4 m floor; come in to the two arms
                page.wait_for_timeout(1200)
                d.shot("01-cell-overview")
                d.click_pair(*HERO_PAIR)
                body = d.wait_text(f"{HERO_PAIR[0]} × ", "Shown: sample")
                m = re.search(r"Shown: sample (\d+)", body)
                page.wait_for_timeout(3200)
                d.shot("02-pair-witness")
                d.mark("pair", sample=int(m.group(1)) if m else None,
                       detail=next((ln for ln in body.splitlines() if "Shown:" in ln), ""))
                # WHY Frame selection off first: a body frames everywhere it and its partners reach,
                # which for a wrist that can hit the floor is the whole cell; staying on the witness
                # pose shows the partners' colours on the arms themselves.
                d.glide_click(page.get_by_label("Frame selection", exact=True), steps=14)
                page.wait_for_timeout(500)
                d.click_row(HERO_ROW)
                body = d.wait_text(HERO_ROW, "with the other bodies")
                page.wait_for_timeout(3400)
                d.shot("03-row-partners")
                d.mark("row", detail=next((ln for ln in body.splitlines() if "with the other bodies" in ln), ""))
                d.glide_click(page.locator('[aria-label="Home view"]').first, steps=14)
                page.wait_for_timeout(900)
                d.choose("Swept boxes", "All", wait=2800)
                d.shot("04-swept-all")
                d.choose("Swept boxes", "Off", wait=900)
                d.mark("end")
                d.glide_click(page.get_by_label("Frame selection", exact=True), steps=4)  # back on for the stills
                page.wait_for_timeout(400)
                video = page.video.path()
                errors_all += errors
                ctx.close()
                Path(video).rename(RAW / "hero.webm")

                # ── stills (same viewer; the world is server-side state, so worlds go in turn) ─
                ctx, page, errors = open_viewer(browser, url, WIDE, video=False)
                d = Driver(page, t0, steps)
                d.wait_text("ACM:")
                d.choose("World", "panda", wait=2500)
                d.wait_text("ACM:", "of 55")
                d.choose("Geometry", "Both", wait=1000)
                d.click_pair(*PANDA_PAIR)
                body = d.wait_text(f"{PANDA_PAIR[0]} × ", "Shown: sample")
                page.wait_for_timeout(2500)
                d.shot("05-panda-finger")
                d.mark("panda-finger", detail=[ln for ln in body.splitlines() if "×" in ln or "Shown:" in ln][:3])
                d.choose("Geometry", "Visual", wait=800)
                d.click_pair(*PANDA_NEVER)
                body = d.wait_text(f"{PANDA_NEVER[0]} × ", "Closest approach over all")
                page.wait_for_timeout(2500)
                d.shot("06-panda-never")
                d.mark("panda-never", detail=[ln for ln in body.splitlines() if "Closest approach" in ln][:1])
                d.choose("World", "planar_arm_scene", wait=2500)
                d.wait_text("ACM:", "of 21")
                pair = first_checked_with(page, "post")
                d.click_pair(*pair)
                body = d.wait_text(f"{pair[0]} × ", "Shown:")
                page.wait_for_timeout(1200)
                d.zoom(1400)  # back out: the table, the post and the crate are the scene
                page.locator(f'.rcm-c[data-s="pair:{pair[0]}|{pair[1]}"]').first.hover()  # its outline marks the pair
                page.wait_for_timeout(2500)
                d.shot("07-planar-scene")
                d.mark("planar-scene", pair=list(pair))
                d.choose("World", "ur_cell", wait=2500)
                d.wait_text("ACM:", "of 231")
                errors_all += errors
                ctx.close()

                # ── the narrow layout ─────────────────────────────────────────────────────
                ctx, page, errors = open_viewer(browser, url, {"width": 900, "height": 1000}, video=False)
                d = Driver(page, t0, steps)
                d.wait_text("ACM:", "of 231")
                page.wait_for_timeout(1500)
                d.click_pair(*HERO_PAIR)
                d.wait_text(f"{HERO_PAIR[0]} × ", "Shown: sample")
                page.wait_for_timeout(2500)
                d.shot("08-narrow-900")
                d.mark("narrow", scroll_width=page.evaluate("document.documentElement.scrollWidth"),
                       inner_width=page.evaluate("innerWidth"))
                errors_all += errors
                ctx.close()
            finally:
                browser.close()
    finally:
        stop(proc)
    steps.append({"errors": errors_all})
    (RAW / "steps.json").write_text(json.dumps(steps, indent=1))
    print(json.dumps(steps, indent=1))
    return 0


# ── --check: the built pages, as a reader sees them ──────────────────────────────────────────


def local_refs(page) -> list[str]:
    return page.evaluate("""() => [...document.querySelectorAll('[src],[href],[poster]')].flatMap(e =>
        ['src','href','poster'].map(a => e.getAttribute(a)).filter(Boolean))""")


def check_page(browser, path: Path, tag: str) -> dict:
    out = {"page": str(path), "views": []}
    missing = []
    for width, height in ((1440, 900), (390, 844)):
        ctx = browser.new_context(viewport={"width": width, "height": height})
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(path.as_uri())
        page.wait_for_load_state("load")
        video = page.locator("video").first
        ready = None
        if video.count():
            video.scroll_into_view_if_needed()
            page.evaluate("v => { v.muted = true; return v.play(); }", video.element_handle())
            deadline = time.time() + 30
            while time.time() < deadline:
                ready = page.evaluate("v => v.readyState", video.element_handle())
                if ready >= 2:
                    break
                page.wait_for_timeout(300)
            playing_t = page.evaluate("v => v.currentTime", video.element_handle())
        else:
            playing_t = None
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(500)
        scroll_w = page.evaluate("document.documentElement.scrollWidth")
        inner_w = page.evaluate("innerWidth")
        height_px = page.evaluate("document.documentElement.scrollHeight")
        shots = []
        for k, y in enumerate(range(0, height_px, 1600)):
            name = CHECK / f"{tag}-{width}-{k:02d}.png"
            page.screenshot(path=str(name), full_page=True,
                            clip={"x": 0, "y": y, "width": width, "height": min(1600, height_px - y)})
            shots.append(str(name))
        for ref in local_refs(page):
            parsed = urlparse(ref)
            if parsed.scheme in ("http", "https", "mailto") or ref.startswith("#") or ref.startswith("data:"):
                continue
            target = (path.parent / unquote(parsed.path)).resolve()
            if not target.exists():
                missing.append(ref)
        out["views"].append({"width": width, "video_ready_state": ready, "video_current_time": playing_t,
                             "scroll_width": scroll_w, "inner_width": inner_w, "no_h_scroll": scroll_w <= inner_w,
                             "height": height_px, "errors": errors, "shots": shots})
        ctx.close()
    out["missing_local_refs"] = sorted(set(missing))
    out["pass"] = (not out["missing_local_refs"] and all(v["no_h_scroll"] for v in out["views"])
                   and all((v["video_ready_state"] or 0) >= 2 for v in out["views"])
                   and not any(v["errors"] for v in out["views"]))
    return out


def check(date: str) -> int:
    CHECK.mkdir(parents=True, exist_ok=True)
    for old in CHECK.glob("*.png"):
        old.unlink()
    wrapper = chrome_wrapper()
    pages = [(ROOT / "site" / "index.html", "site"), (ROOT / "reports" / f"robot-collision-{date}.html", "report")]
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(wrapper), headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        try:
            for path, tag in pages:
                if path.exists():
                    results.append(check_page(browser, path, tag))
                else:
                    results.append({"page": str(path), "pass": False, "error": "missing"})
        finally:
            browser.close()
    (CHECK / "check.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    return 0 if all(r["pass"] for r in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="check the built pages instead of recording")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="the report's date (check mode)")
    parser.add_argument("--size", default="1440x900", help="the recording viewport, WxH")
    args = parser.parse_args()
    w, h = (int(v) for v in args.size.lower().split("x"))
    WIDE.update(width=w, height=h)
    RAW.mkdir(parents=True, exist_ok=True)
    return check(args.date) if args.check else record()


if __name__ == "__main__":
    sys.exit(main())
