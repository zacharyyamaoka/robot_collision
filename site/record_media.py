#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0"]
# ///
"""Record the site's media from the REAL viewer in headless Chrome, and check the built pages.

    nice -n 10 taskset -c 2-5,16,17 uv run --script /home/bam/robot_collision/site/record_media.py
    nice -n 10 taskset -c 2-5,16,17 uv run --script /home/bam/robot_collision/site/record_media.py --check

Record (default): launches ``python -m robot_collision view ur_cell --emit-state`` on port 0 (this script
owns that process and stops it by its process group), waits until the viewer has measured every Never
pair's closest approach, then drives it with real mouse clicks on the collision matrix in its floating
window: the two-UR cell, a sampled Checked pair (a left-arm link against a bin) posed at its first
touching sample, an arm × arm pair left to runtime, a wrist's row (partners coloured by verdict), a drag
of the window itself, the swept boxes. Then stills in the same viewer: the window's Evidence and Legend
tabs, the Panda (a finger pair, a Never pair), the planar arm scene, the BAM FB arm closed by its
five-bar maths and the same pair in its open tree (worlds registered only where bam_ws is installed),
and, from a second viewer started with ``--matrix docked``, the 900 px layout. Each selection's
``STATE`` line (pair, pose, sample, note) and its on-screen evidence text go to ``steps.json``, so the
captions say what is shown. Raw PNGs, the webm and ``steps.json`` go to tmpfs; ``build_site.py
--encode-media`` turns them into site/media/.

Check (``--check``): renders every site page and the report at 1440 and 390 px, light and dark, and
asserts the hero video can play (readyState >= 2), no horizontal page scroll, every local src/href
exists and no console errors; screenshots go to tmpfs for a human (or agent) to look at.

Host rules (WHY): the workstation is memory-starved and a robot arm is powered, so this script holds
/dev/shm/robot_collision_chrome.lock for its whole run (one browser on the machine at a time, shared
with the other robot_collision lanes), Chrome runs inside its own systemd scope (MemoryMax 2500M, no
swap) via a wrapper executable, and everything is pinned to CPUs 2-5,16,17; one viewer at a time.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("/dev/shm/robot_collision_media_v3")  # tmpfs: raw 1440p PNGs + webm never touch the disk or git
CHECK = RAW / "check"
LOCK = Path("/dev/shm/robot_collision_chrome.lock")
PYTHON = ROOT / ".venv" / "bin" / "python"
CPUS = "2-5,16,17"
HOST_PREFIX = ["nice", "-n", "10", "taskset", "-c", CPUS]
CHROME = "/opt/google/chrome/chrome"
WIDE = {"width": 1440, "height": 900}  # --size overrides (a smaller canvas when the host is short of memory)
SAMPLES = 10_000  # --samples overrides (MoveIt's default; fewer only to survive a memory-starved host)

# The hero's story (ur_cell, Zach's two-robot rule, b7bb3aa). WHY this sampled pair: a left-arm link
# against the scene is still sampled (the bin never moves), the forearm is the biggest link, and at its
# first touching sample it visibly reaches into the bin's wall; arm × arm pairs are left to runtime now,
# so none of them has a sampled witness. WHY the forearm × forearm pair second: it is the pair the old
# hero showed touching, and today it reads "left to runtime". WHY this row: a wrist can reach the other
# arm and the scene, so its partners span Checked, runtime, Never and Adjacent.
HERO_PAIR = ("left_forearm_link", "left_bin")
RUNTIME_PAIR = ("left_forearm_link", "right_forearm_link")
HERO_ROW = "left_upper_arm_link"  # WHY not a wrist: a wrist reaches the floor, which paints the whole view blue
PAN_PX = (170, 10)  # the overview's right-drag pan (viser: right button = truck)
WINDOW_DRAG_PX = (130, 60)
PANDA_PAIR = ("panda_link5", "panda_leftfinger")  # Checked; the finger is a box shape on the hand
PANDA_NEVER = ("panda_link2", "panda_link4")  # Never; two big links that fold toward each other
# BAM FB (docs/bam_fb-2026-11-23.json): the crank C1 reaches the elbow lever only in poses the loop cannot
# take, so the open tree calls it Checked and the closed linkage Never. Same pair in both worlds.
BAM_PAIR = ("elbow_link", "c1_link")
BAM_PIN = ("elbow_link", "c2_link")  # the coupler pin: Adjacent once the loop is closed, Default as a tree
# (still, pair, view-cube face or None): the closed linkage, then the open tree (bam_fb_open_tree)
BAM_CLOSED_SHOTS = [("11-bamfb-closed", BAM_PIN, None), ("13-bamfb-c1-closed", BAM_PAIR, "FRONT")]
BAM_OPEN_SHOTS = [("12-bamfb-open-tree", BAM_PIN, None), ("14-bamfb-c1-open-tree", BAM_PAIR, None)]
STILL_STEP = {"11-bamfb-closed": "bamfb-closed", "12-bamfb-open-tree": "bamfb-open",
              "13-bamfb-c1-closed": "bamfb-c1-closed", "14-bamfb-c1-open-tree": "bamfb-c1-open"}


def chrome_wrapper() -> Path:
    """A launcher Playwright runs instead of Chrome: the same Chrome inside its own memory-capped scope."""
    path = RAW / "chrome-scoped.sh"
    path.write_text("#!/bin/sh\nexec systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 "
                    f"-p OOMPolicy=continue -- nice -n 10 taskset -c {CPUS} {CHROME} \"$@\"\n")
    path.chmod(0o755)
    return path


def hold_browser_lock():
    """The machine's one-browser lock (flock(2), the same lock `flock /dev/shm/robot_collision_chrome.lock` takes)."""
    fh = open(LOCK, "a+")  # noqa: SIM115 - held for the process' life
    print(f"waiting for {LOCK} ...", flush=True)
    fcntl.flock(fh, fcntl.LOCK_EX)
    print("lock held", flush=True)
    return fh


class Viewer:
    """One `python -m robot_collision view` process with --emit-state; its STATE lines are read on a thread."""

    def __init__(self, example: str, matrix: str = "floating"):
        cmd = [*HOST_PREFIX, str(PYTHON), "-m", "robot_collision", "view", example, "--port", "0", "--emit-state",
               "--samples", str(SAMPLES), "--matrix", matrix, "--out", str(RAW / "acm")]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     start_new_session=True)
        print(f"viewer pid {self.proc.pid}: {' '.join(cmd[6:])}", flush=True)
        self.states: list[dict] = []
        self.log: list[str] = []
        self.url: str | None = None
        self._ready = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        if not self._ready.wait(300):
            self.stop()
            raise RuntimeError("viewer never printed READY:\n" + "\n".join(self.log[-30:]))

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.rstrip()
            if line.startswith("STATE "):
                self.states.append(json.loads(line[6:]))
                continue
            self.log.append(line)
            print("viewer:", line, flush=True)
            m = re.search(r"READY (http://127\.0\.0\.1:\d+/?)", line)
            if m:
                self.url = m.group(1)
                self._ready.set()

    def wait_state(self, pred, after: int, timeout: float = 90.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            for st in self.states[after:]:
                if pred(st):
                    return st
            time.sleep(0.1)
        raise TimeoutError("no matching STATE; last: " + json.dumps(self.states[-1] if self.states else None)[:600])

    def stop(self) -> None:
        """Stop the viewer this script started: its own process group, by PID."""
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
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
MATRIX_WINDOW_JS = """() => { const w = [...document.querySelectorAll('[data-floating-window]')].find(w => w.querySelector('.rcm'));
  return w ? w.getAttribute('data-floating-window') : null; }"""


def brief(st: dict) -> dict:
    """The parts of a STATE line a caption needs."""
    keys = ("event", "world", "matrix_layout", "selection", "kind", "names", "pose", "sample", "pose_note", "geometry",
            "swept", "swept_boxes", "matrix_selected_cells")
    return {k: st.get(k) for k in keys} | {"touching_n": len(st.get("touching") or [])}


class Driver:
    """Real mouse input on one viewer page, with timestamps for the video cut."""

    def __init__(self, page, viewer: Viewer, t0: float, steps: list, phase: str = "hero"):
        self.page, self.v, self.t0, self.steps, self.phase = page, viewer, t0, steps, phase
        self.wid: str | None = None

    def mark(self, name: str, **extra) -> None:
        self.steps.append({"step": name, "t": round(time.time() - self.t0, 2), "phase": self.phase, **extra})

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

    def wait_closest_done(self, timeout: float = 300.0) -> str:
        """The viewer measures every Never pair's closest approach in the background; wait it out so
        the recording is not competing with it for the CPU."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            body = self.text()
            if "Closest Never pair:" in body and "so far" not in body and "measuring" not in body:
                return body
            self.page.wait_for_timeout(1000)
        raise TimeoutError("closest-approach worker never finished")

    def glide_to(self, x: float, y: float, steps: int = 18) -> None:
        self.page.mouse.move(x, y, steps=steps)

    def glide_click(self, locator, steps: int = 18) -> tuple[float, float]:
        """Move the real mouse to the element's centre (visibly), then click there."""
        locator.scroll_into_view_if_needed()
        box = locator.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.glide_to(x, y, steps)
        self.page.wait_for_timeout(250)
        self.page.mouse.down()
        self.page.mouse.up()
        return x, y

    def cell(self, a: str, b: str):
        """The visible matrix cell of a pair, in whichever order the matrix lists it."""
        for s in (f"pair:{a}|{b}", f"pair:{b}|{a}"):
            loc = self.page.locator(f'.rcm-c[data-s="{s}"]').filter(visible=True)
            if loc.count():
                return loc.first, s
        raise LookupError(f"no visible matrix cell for {a} × {b}")

    def click_pair(self, a: str, b: str, steps: int = 18) -> dict:
        loc, sel = self.cell(a, b)
        n = len(self.v.states)
        self.glide_click(loc, steps)
        return self.v.wait_state(lambda s: s["event"] == "select" and s["selection"] == sel, after=n)

    def click_row(self, body: str, steps: int = 18) -> dict:
        n = len(self.v.states)
        self.glide_click(self.page.locator(f'.rcm-lab[data-s="body:{body}"]').filter(visible=True).first, steps)
        return self.v.wait_state(lambda s: s["event"] == "select" and s["selection"] == f"body:{body}", after=n)

    def choose(self, label: str, option: str, wait: int = 1200) -> None:
        self.glide_click(self.page.get_by_label(label, exact=True), steps=12)
        self.page.wait_for_timeout(400)
        self.glide_click(self.page.get_by_role("option", name=option, exact=True), steps=8)
        self.page.wait_for_timeout(wait)

    def world(self, key: str, total_pairs: int | None = None) -> dict:
        n = len(self.v.states)
        self.choose("World", key, wait=1500)
        st = self.v.wait_state(lambda s: s.get("world") == key, after=n, timeout=300)
        self.wait_text("ACM:", *([f"of {total_pairs}"] if total_pairs else []), timeout=300)
        self.wait_closest_done()
        self.page.wait_for_timeout(1500)
        return st

    def tab(self, name: str, steps: int = 10) -> None:
        self.glide_click(self.page.locator("[data-dock-tab]", has_text=name).first, steps=steps)
        self.page.wait_for_timeout(700)

    def matrix_window(self):
        # WHY by id: a minimised window unmounts its body (the .rcm goes away), the window stays.
        if self.wid is None:
            self.wid = self.page.evaluate(MATRIX_WINDOW_JS)
        return self.page.locator(f'[data-floating-window="{self.wid}"]').first

    def drag_window(self, dx: float, dy: float, steps: int = 30) -> dict:
        """Drag the matrix window by its grip bar, as a user does; returns its rect before and after."""
        before = self.matrix_window().bounding_box()
        grip = self.matrix_window().locator("[data-dock-griphandle]").first.bounding_box()
        x0, y0 = grip["x"] + grip["width"] / 2, grip["y"] + grip["height"] / 2
        self.glide_to(x0, y0, 16)
        self.page.wait_for_timeout(200)
        self.page.mouse.down()
        self.page.mouse.move(x0 + dx, y0 + dy, steps=steps)
        self.page.wait_for_timeout(200)
        self.page.mouse.up()
        self.page.wait_for_timeout(600)
        return {"before": before, "after": self.matrix_window().bounding_box()}

    def view_centre(self) -> tuple[float, float]:
        """The middle of the 3D view the user actually sees: between the matrix window and the control panel."""
        canvas = max(self.page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
        box = canvas.bounding_box()
        left, right = box["x"], box["x"] + box["width"]
        if self.page.evaluate(MATRIX_WINDOW_JS):
            win = self.matrix_window().bounding_box()
            if win:
                left = max(left, win["x"] + win["width"])
        panel = self.page.locator('[data-dock-region="right"]')
        if panel.count() and (pb := panel.first.bounding_box()) and pb["width"] > 0:
            right = min(right, pb["x"])
        return (left + right) / 2, box["y"] + box["height"] * 0.55

    def quiet_spot(self) -> tuple[float, float]:
        """A spot over empty sky in the visible view: the pointer rests there between clicks."""
        x, _ = self.view_centre()
        return x, 120

    def pan(self, dx: float, dy: float, steps: int = 24) -> None:
        """Right-drag over the view: viser's camera trucks (pans) with it."""
        x, y = self.view_centre()
        self.glide_to(x, y, 10)
        self.page.mouse.down(button="right")
        self.page.mouse.move(x + dx, y + dy, steps=steps)
        self.page.mouse.up(button="right")
        self.page.wait_for_timeout(300)

    def set_checkbox(self, label: str, value: bool, glide: bool = True) -> None:
        box = self.page.get_by_label(label, exact=True)
        if box.is_checked() != value:
            if glide:
                self.glide_click(box, steps=10)
            else:
                box.click()
            self.page.wait_for_timeout(400)

    def zoom(self, delta: float, steps: int = 6) -> None:
        """Mouse-wheel zoom over the visible 3D view (viser's own camera control), in a few notches."""
        x, y = self.view_centre()
        self.glide_to(x, y, 10)
        for _ in range(steps):
            self.page.mouse.wheel(0, delta / steps)
            self.page.wait_for_timeout(90)

    def evidence(self, *keys: str) -> list[str]:
        """The on-screen evidence lines for the caption (the matrix window's text, else the page's)."""
        try:
            body = self.matrix_window().inner_text(timeout=30_000) if self.page.evaluate(MATRIX_WINDOW_JS) else self.text()
        except Exception:  # noqa: BLE001 - a docked layout has no window
            body = self.text()
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        return [ln for ln in lines if any(k in ln for k in keys)][:6]

    def evidence_tab(self, *keys: str) -> list[str]:
        """The Evidence tab's lines (closest approach, exact counts), read after the shot; back to Matrix."""
        if not self.page.evaluate(MATRIX_WINDOW_JS):
            return self.evidence(*keys)
        self.tab("Evidence", steps=4)
        lines = self.evidence(*keys)
        self.tab("Matrix", steps=4)
        return lines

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
    t_page = time.time()  # WHY: the video's clock starts with the page, before it has even loaded
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url)
    page.locator("canvas").first.wait_for(state="visible", timeout=90_000)
    page.add_style_tag(content=HIDE_TOASTS)
    return ctx, page, errors, t_page


def hero(browser, viewer: Viewer, steps: list) -> list[str]:
    """One continuous take on ur_cell, the matrix in its floating window."""
    ctx, page, errors, t0 = open_viewer(browser, viewer.url, WIDE, video=True)
    d = Driver(page, viewer, t0, steps)
    d.wait_text("ACM:", "pairs checked")
    d.wait_closest_done()
    d.set_checkbox("Frame selection", True, glide=False)
    page.wait_for_timeout(1500)
    # WHY a zoom and a pan, before the cut: the home view centres the cell in the whole canvas, half under
    # the window; come in to the two arms and slide them into the part of the view the window leaves free.
    # Done off camera because viser outlines whatever the pointer passes over (the floor, here).
    d.zoom(-300)
    d.pan(*PAN_PX)
    page.mouse.move(*d.quiet_spot(), steps=10)
    page.wait_for_timeout(2500)  # let the software renderer settle on the overview
    d.mark("start")
    page.wait_for_timeout(1600)
    d.shot("01-cell-overview")

    st = d.click_pair(*HERO_PAIR)
    page.wait_for_timeout(2600)
    d.shot("02-pair-witness")
    d.mark("pair", pair=list(HERO_PAIR), state=brief(st), detail=d.evidence("×", "Shown:", "touching sample"))

    st = d.click_pair(*RUNTIME_PAIR)
    page.wait_for_timeout(2600)
    d.shot("03-runtime-pair")
    d.mark("runtime", pair=list(RUNTIME_PAIR), state=brief(st), detail=d.evidence("×", "runtime"))

    # WHY Frame selection off first: a body frames everywhere it and its partners reach, which is most
    # of the cell; staying on the runtime pair's view (the whole cell beside the window) shows the
    # partners' colours on the arms and the scene.
    d.glide_click(page.get_by_label("Frame selection", exact=True), steps=14)
    page.wait_for_timeout(300)
    st = d.click_row(HERO_ROW)
    d.wait_text(HERO_ROW, "with the other bodies")
    page.wait_for_timeout(2800)
    d.shot("04-row-partners")
    d.mark("row", body=HERO_ROW, state=brief(st), detail=d.evidence("with the other bodies"))

    # The matrix is a window: drag it by its grip bar, then put it back where it was.
    moved = d.drag_window(*WINDOW_DRAG_PX)
    page.wait_for_timeout(700)
    d.shot("05-window-dragged")
    d.mark("window", **moved)
    d.drag_window(-WINDOW_DRAG_PX[0], -WINDOW_DRAG_PX[1])
    page.wait_for_timeout(500)

    d.choose("Swept boxes", "All", wait=400)
    page.mouse.move(*d.quiet_spot(), steps=10)  # off the controls: no tooltip over the boxes
    page.wait_for_timeout(2400)
    d.shot("06-swept-all")
    d.mark("swept-all", state=brief(viewer.states[-1]))
    d.choose("Swept boxes", "Off", wait=700)
    d.mark("end")
    d.set_checkbox("Frame selection", True)  # after the cut: the stills frame their pairs
    video = page.video.path()
    ctx.close()
    Path(video).rename(RAW / "hero.webm")
    return errors


def stills(browser, viewer: Viewer, steps: list) -> list[str]:
    """Stills from the same viewer (the world is server-side state, so worlds go in turn)."""
    ctx, page, errors, t0 = open_viewer(browser, viewer.url, WIDE, video=False)
    d = Driver(page, viewer, t0, steps)
    d.wait_text("ACM:", "of 231")
    d.wait_closest_done()
    d.set_checkbox("Frame selection", True)  # WHY: the stills frame each pair beside the window
    page.wait_for_timeout(1500)

    # The floating window's other tabs, on the hero's sampled pair.
    st = d.click_pair(*HERO_PAIR)
    page.wait_for_timeout(2500)
    d.tab("Evidence")
    d.shot("09-ur-evidence")
    d.mark("ur-evidence", pair=list(HERO_PAIR), state=brief(st), detail=d.evidence("×", "Shown:", "Exact", "touch"))
    d.tab("Legend")
    d.shot("10-ur-legend")
    d.mark("ur-legend", detail=d.evidence("Checked", "runtime"))
    d.tab("Matrix")

    # Panda: a finger pair with both geometries, then a Never pair at its closest approach.
    d.world("panda", 55)
    d.choose("Geometry", "Both", wait=1000)
    st = d.click_pair(*PANDA_PAIR)
    page.wait_for_timeout(2500)
    d.shot("05-panda-finger")
    d.mark("panda-finger", pair=list(PANDA_PAIR), state=brief(st), detail=d.evidence("×", "Shown:", "Exact"))
    d.choose("Geometry", "Visual", wait=800)
    st = d.click_pair(*PANDA_NEVER)
    page.wait_for_timeout(2500)
    d.shot("06-panda-never")
    d.mark("panda-never", pair=list(PANDA_NEVER), state=brief(st), detail=d.evidence_tab("×", "Closest approach", "Shown:"))

    # The planar arm scene: its first arm × post pair, zoomed out so the table, post and crate are the scene.
    d.world("planar_arm_scene", 21)
    st = d.click_pair("arm_link2", "post")
    page.wait_for_timeout(1200)
    d.zoom(1400)
    d.cell("arm_link2", "post")[0].hover()  # its outline marks the pair
    page.wait_for_timeout(2500)
    d.shot("07-planar-scene")
    d.mark("planar-scene", pair=["arm_link2", "post"], state=brief(st), detail=d.evidence("×", "Shown:"))

    ctx.close()
    return errors


def bam(browser, viewer: Viewer, steps: list) -> list[str]:
    """BAM FB (registered only where bam_ws is installed): the same pairs closed by the five-bar maths and as the
    URDF's open tree. WHY Geometry Visual, not Both: its collision and visual meshes are the same files."""
    ctx, page, errors, t0 = open_viewer(browser, viewer.url, WIDE, video=False)
    d = Driver(page, viewer, t0, steps, phase="bam")
    d.wait_text("ACM:", "pairs checked")
    d.wait_closest_done()
    d.set_checkbox("Frame selection", True)
    page.wait_for_timeout(1500)
    for world, shots in (("bam_fb", BAM_CLOSED_SHOTS), ("bam_fb_open_tree", BAM_OPEN_SHOTS)):
        if (next((s.get("world") for s in reversed(viewer.states) if s.get("world")), None)) != world:
            d.world(world)
        for name, pair, face in shots:
            st = d.click_pair(*pair)
            page.wait_for_timeout(2500)
            if face:  # WHY a view-cube face: the default framing looks along the linkage's plane, edge-on
                d.glide_click(page.get_by_text(face, exact=True).first, steps=6)
                page.wait_for_timeout(2200)
            page.mouse.move(*d.quiet_spot())
            page.wait_for_timeout(600)
            d.shot(name)
            d.mark(STILL_STEP[name], pair=list(pair), state=brief(st), face=face, summary=d.evidence("ACM:"),
                   detail=d.evidence_tab("×", "Closest approach", "Shown:", "Exact", "joint"))
    ctx.close()
    return errors


def narrow(browser, viewer: Viewer, steps: list) -> list[str]:
    """The 900 px layout, the matrix docked in the control panel (--matrix docked)."""
    ctx, page, errors, t0 = open_viewer(browser, viewer.url, {"width": 900, "height": 1000}, video=False)
    d = Driver(page, viewer, t0, steps, phase="narrow")
    d.wait_text("ACM:", "of 231")
    d.wait_closest_done()
    page.wait_for_timeout(1500)
    st = d.click_pair(*HERO_PAIR)
    page.wait_for_timeout(2800)
    d.shot("08-narrow-900")
    d.mark("narrow", pair=list(HERO_PAIR), state=brief(st), scroll_width=page.evaluate("document.documentElement.scrollWidth"),
           inner_width=page.evaluate("innerWidth"))
    ctx.close()
    return errors


def record(only: str | None) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    if only is None:
        for old in list(RAW.glob("*.png")) + list(RAW.glob("*.webm")) + list((RAW / "video").glob("*")):
            old.unlink()
    lock = hold_browser_lock()
    wrapper = chrome_wrapper()
    steps_path = RAW / "steps.json"
    steps: list[dict] = []
    if only and steps_path.exists():  # keep the other phase's steps (the last entry is the run's errors)
        steps = [s for s in json.loads(steps_path.read_text()) if "step" in s and s.get("phase") != only]
    errors_all: list[str] = []
    phases = [("hero", "ur_cell", "floating", [hero, stills]), ("bam", "bam_fb", "floating", [bam]),
              ("narrow", "ur_cell", "docked", [narrow])]
    if "bam_fb" not in subprocess.run([*HOST_PREFIX, str(PYTHON), "-m", "robot_collision", "examples"], cwd=ROOT,
                                      capture_output=True, text=True).stdout:
        phases = [ph for ph in phases if ph[0] != "bam"]  # no bam_ws here: no BAM FB stills (the site says so)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=str(wrapper), headless=True,
                                        args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            try:
                for name, example, matrix, fns in phases:
                    if only and only != name:
                        continue
                    viewer = Viewer(example, matrix)
                    try:
                        for fn in fns:
                            errors_all += fn(browser, viewer, steps)
                    finally:
                        viewer.stop()
                        print(f"viewer {viewer.proc.pid} stopped: exit {viewer.proc.poll()}", flush=True)
            finally:
                browser.close()
    finally:
        lock.close()
    steps.append({"errors": errors_all, "samples": SAMPLES, "viewport": WIDE,
                  "recorded": dt.datetime.now().isoformat(timespec="minutes")})
    steps_path.write_text(json.dumps(steps, indent=1))
    print(json.dumps(steps, indent=1))
    return 0


# ── --check: the built pages, as a reader sees them ──────────────────────────────────────────

PAGES = ["index.html", "how-it-works.html", "examples.html", "docs.html", "evaluation.html"]


def local_refs(page) -> list[str]:
    return page.evaluate("""() => [...document.querySelectorAll('[src],[href],[poster]')].flatMap(e =>
        ['src','href','poster'].map(a => e.getAttribute(a)).filter(Boolean))""")


def check_page(browser, path: Path, tag: str) -> dict:
    out = {"page": str(path), "views": []}
    missing = []
    for width, height in ((1440, 900), (390, 844)):
        for scheme in ("light", "dark"):
            ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme)
            page = ctx.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(path.as_uri())
            page.wait_for_load_state("load")
            videos = []
            for k in range(page.locator("video").count()):
                handle = page.locator("video").nth(k).element_handle()
                handle.scroll_into_view_if_needed()
                page.evaluate("v => { v.muted = true; return v.play().catch(() => null); }", handle)
                ready, deadline = 0, time.time() + 30
                while time.time() < deadline:
                    ready = page.evaluate("v => v.readyState", handle)
                    if ready >= 2:
                        break
                    page.wait_for_timeout(300)
                videos.append({"src": page.evaluate("v => v.currentSrc", handle).rsplit("/", 1)[-1], "ready_state": ready})
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(500)
            scroll_w = page.evaluate("document.documentElement.scrollWidth")
            inner_w = page.evaluate("innerWidth")
            height_px = page.evaluate("document.documentElement.scrollHeight")
            shots = []
            for k, y in enumerate(range(0, height_px, 1600)):
                name = CHECK / f"{tag}-{width}-{scheme}-{k:02d}.png"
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
            out["views"].append({"width": width, "scheme": scheme, "videos": videos, "scroll_width": scroll_w,
                                 "inner_width": inner_w, "no_h_scroll": scroll_w <= inner_w, "height": height_px,
                                 "errors": errors, "shots": shots})
            ctx.close()
    out["missing_local_refs"] = sorted(set(missing))
    out["pass"] = (not out["missing_local_refs"] and all(v["no_h_scroll"] for v in out["views"])
                   and all(x["ready_state"] >= 2 for v in out["views"] for x in v["videos"])
                   and not any(v["errors"] for v in out["views"]))
    return out


def check(date: str) -> int:
    CHECK.mkdir(parents=True, exist_ok=True)
    for old in CHECK.glob("*.png"):
        old.unlink()
    lock = hold_browser_lock()
    wrapper = chrome_wrapper()
    pages = [(ROOT / "site" / n, n.removesuffix(".html")) for n in PAGES]
    pages.append((ROOT / "reports" / f"robot-collision-{date}.html", "report"))
    results = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=str(wrapper), headless=True,
                                        args=["--autoplay-policy=no-user-gesture-required"])
            try:
                for path, tag in pages:
                    if path.exists():
                        results.append(check_page(browser, path, tag))
                    else:
                        results.append({"page": str(path), "pass": False, "error": "missing"})
            finally:
                browser.close()
    finally:
        lock.close()
    (CHECK / "check.json").write_text(json.dumps(results, indent=1))
    print(json.dumps([{"page": r["page"], "pass": r["pass"], "missing": r.get("missing_local_refs"),
                       "views": [{k: v[k] for k in ("width", "scheme", "videos", "scroll_width", "inner_width", "errors")}
                                 for v in r.get("views", [])]} for r in results], indent=1))
    return 0 if all(r["pass"] for r in results) else 1


def main() -> int:
    global SAMPLES
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="check the built pages instead of recording")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="the report's date (check mode)")
    parser.add_argument("--size", default="1440x900", help="the recording viewport, WxH")
    parser.add_argument("--samples", type=int, default=SAMPLES, help="the viewer's samples (fewer only to survive memory pressure)")
    parser.add_argument("--only", choices=("hero", "bam", "narrow"), help="re-record one phase, keeping the others' steps")
    args = parser.parse_args()
    w, h = (int(v) for v in args.size.lower().split("x"))
    WIDE.update(width=w, height=h)
    SAMPLES = args.samples
    RAW.mkdir(parents=True, exist_ok=True)
    return check(args.date) if args.check else record(args.only)


if __name__ == "__main__":
    sys.exit(main())
