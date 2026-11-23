"""Build the robot_collision site (site/*.html) and, with --report, the review report.

    nice -n 10 taskset -c 2-5,16,17 uv run --no-sync --frozen --with markdown --project /home/bam/robot_collision python /home/bam/robot_collision/site/build_site.py
    nice -n 10 taskset -c 2-5,16,17 uv run --no-sync --frozen --with markdown --project /home/bam/robot_collision python /home/bam/robot_collision/site/build_site.py --report

The site follows pidtuna.com's structure (pidtuna-website @ 28c1f9b): a landing page in Landing.vue's
order (hero -> proof table -> "How it works, step by step" -> Quickstart -> promises -> CTA), and a page per
nav entry / docs sidebar group ("Use it", "How it works", "Does it work?"):

    site/index.html          the landing page
    site/how-it-works.html   every stage in full, with its figures (anchors match the landing's stages)
    site/examples.html       one card per example world: its matrix, counts, still and viewer command
    site/docs.html           Use it: quickstart, Python API, command line, the ACM type, the viewer
    site/evaluation.html     Does it work?: benchmark, fast == brute, vs MoveIt, sampling, limits

Look: pidtuna's "1 · Yellowfin" tokens (site/.vitepress/theme/style.css) and Landing.vue's scoped rules,
copied under the same --pt-* names, light and dark as pidtuna's, the hero panel as Yellowfin's deep-ocean
card (as robot_reach's builder did, 8691fe7). WHY a copy: that look lives inside a VitePress Vue theme with
no published package, and these pages are plain static HTML served from site/ (GitHub Pages under
/robot_collision/, or file://), so every link is relative and there is nothing to import.

Nothing on the pages is a hand-typed number:

- computed here, now, from the code (cached in tmpfs per code commit + this file's computing half): the
  benchmark (`cli.run_bench`, the function docs/bench.py and `python -m robot_collision bench` use) and
  the sampling sufficiency (docs/bench.py's own `sufficiency`); every example world's matrix
  (`matrix_html`) with each Never pair's closest approach; the two-robot evidence (MoveIt's sampled rule
  at 10,000 and 20,000 samples vs the default); the discovery curves (cross-checked against brute's first
  hits); the frozen ruler and its mutation tests (pytest, run during the build); and the CLI / Python
  output, captured by running the commands shown;
- read from dated evidence: the MoveIt oracle, ``docs/oracle-<date>.json`` (``docs/oracle_panda.py``),
  checked against this build's own counts for the same robots and flagged on the page if they differ.
  WHY the bench is computed, not read from ``docs/bench-<date>.json``: the two-robot rule changed after
  that file was written (b7bb3aa), so its two-robot worlds' counts and times no longer describe the code;
  the BAM FB closed-chain evidence, ``docs/bam_fb-<date>.json``, checked against what the viewer printed
  for the same world while recording;
- the media come from the running viewer (``site/record_media.py``): each caption's pair, verdict, sample
  and distance are the viewer's own STATE line and evidence text for that click (site/media/steps.json),
  and a caption says so if the viewer or the two-robot rule changed after the recording.

Media: a plain build only READS site/media/. `--encode-media` re-encodes it from the raw recording in
tmpfs (/dev/shm/robot_collision_media_v3, which site/record_media.py writes); so does a build that finds
no site/media/hero.mp4. WHY (2026-11-23): every build used to re-encode whenever the raw webm sat in
/dev/shm, and the host's memory guard killed one encode mid-write, leaving a corrupt hero.mp4. ffmpeg now
runs in its own memory-capped scope, writes into tmpfs, and only a finished file is moved into place.

`--report` writes reports/robot-collision-<date>.html: the dispatcher's handoff (docs/handoff-<date>.md)
on top, then the landing page's content, every link pointing into ../site/ (the site is built first).
WHY `--no-sync --frozen`: a plain `uv run` would re-sync .venv to the default extras and drop the
viewer's (viser, trimesh); `--with markdown` layers the renderer on top without touching it.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import datetime as dt
import hashlib
import html
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
MEDIA = SITE / "media"
RAW = Path("/dev/shm/robot_collision_site_raw")  # tmpfs: this build's cache of computed evidence
MEDIA_RAW = Path("/dev/shm/robot_collision_media_v3")  # tmpfs: record_media.py's raw PNGs, webm and steps.json
ENC = MEDIA_RAW / "enc"  # tmpfs: finished encodes wait here until they move into site/media/
DATE = "2026-11-23"  # the dated evidence files' date (and the report's)
ORACLE = ROOT / "docs" / f"oracle-{DATE}.json"
HANDOFF = ROOT / "docs" / f"handoff-{DATE}.md"
README = ROOT / "README.md"
REPORT = ROOT / "reports" / f"robot-collision-{DATE}.html"
PYTHON = ROOT / ".venv" / "bin" / "python"
HOST = ("nice", "-n", "10", "taskset", "-c", "2-5,16,17")  # the host's rule for every heavy child process
# WHY a scope for ffmpeg: a memory-starved host; an encode that grows past this is killed alone, never the desktop
SCOPE = ("systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=2500M", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", "--")
BAM_FB = ROOT / "docs" / f"bam_fb-{DATE}.json"  # the BAM FB closed-chain evidence (docs/bam_fb-<date>.py)
HERO_MAX_S = 19.5  # WHY: the brief's 8-20 s hero; the raw take is sped up only as much as needed
RULE_COMMIT = "b7bb3aa"  # moving links of two robots left to runtime (Zach, 2026-11-23)
ZACH_RUNTIME = ("We are not interested in two arm to arm collision ... we would do that kinda like during runtime "
                "after planning both arms ... any kinda like grounded links we should check against, but not things "
                "that change. So like the scene of course, within yourself of course, and then within the elements "
                "of other robot descriptions that are fixed to the scene.")
SNIPPET = '''from robot_collision import analyze
from robot_collision.urdf import world_from_urdf
arm = world_from_urdf("src/robot_collision/fixtures/example-robot-data/robots/panda_description/urdf/panda.urdf")
result = analyze(arm)  # 10,000 samples, seed 0, method="fast"
acm = result.acm()     # robot_msgs.manipulation.AllowedCollisionMatrix
print(result.counts(), "|", len(acm.checked_pairs()), "checked |", acm.reason("panda_link0", "panda_link2"))
'''
INSTALL = ('pip install "robot-msgs @ git+https://github.com/zacharyyamaoka/robot_msgs"\n'
           'pip install "robot-collision[urdf] @ git+https://github.com/zacharyyamaoka/robot_collision"')
LOCAL_VIEW = "uv run --project /home/bam/robot_collision --extra viz python -m robot_collision view"
STILLS = {  # raw name (record_media.py's shot) -> its step in steps.json: the caption's pair, verdict and pose
    "05-panda-finger": "panda-finger",
    "06-panda-never": "panda-never",
    "07-planar-scene": "planar-scene",
    "08-narrow-900": "narrow",
    "09-ur-evidence": "ur-evidence",
    "10-ur-legend": "ur-legend",
    "11-bamfb-closed": "bamfb-closed",
    "12-bamfb-open-tree": "bamfb-open",
    "13-bamfb-c1-closed": "bamfb-c1-closed",
    "14-bamfb-c1-open-tree": "bamfb-c1-open",
}
BAM_PAIRS = (  # (closed still, its step, open-tree still, its step): one pair each, before and after the loop closes
    ("11-bamfb-closed", "bamfb-closed", "12-bamfb-open-tree", "bamfb-open"),
    ("13-bamfb-c1-closed", "bamfb-c1-closed", "14-bamfb-c1-open-tree", "bamfb-c1-open"),
)
WORLDS: tuple[str, ...] = ()  # the shipped example worlds by pair count, fewest first; set by build() from the computed data
TITLES = {"planar_arm": "Planar arm", "planar_arm_scene": "Planar arm + scene", "ur5": "UR5", "panda": "Franka Panda",
          "two_planar_arms": "Two planar arms and a far third", "ur_cell": "Two UR5s over a conveyor",
          "four_bar": "Four-bar linkage, closed", "four_bar_open_tree": "Four-bar as an open tree"}
RULER = ("tests/test_acceptance.py", "tests/test_fast.py", "tests/test_cross_robot.py", "tests/test_loops.py")
SUFFICIENCY = ("panda", "ur_cell")


def esc(s) -> str:
    return html.escape(str(s))


def sh(*cmd: str) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def code_sha() -> str:
    """The commit of the code the numbers come from (src/, docs/, tests/), not of this page."""
    sha = git("log", "-1", "--format=%h", "--", "src", "docs", "tests", "pyproject.toml")
    dirty = git("status", "--porcelain", "--", "src", "docs", "tests", "pyproject.toml")
    return sha + ("+uncommitted" if dirty else "")


# ── media ─────────────────────────────────────────────────────────────────────────────────────


def place(tmp: Path, out: Path) -> None:
    """Move a finished file from tmpfs into site/media/: copied beside `out`, then renamed (atomic on one disk)."""
    part = out.with_name(f"{out.stem}.part{out.suffix}")
    try:
        shutil.copyfile(tmp, part)
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def ffmpeg(*args: str, out: Path) -> None:
    """Run ffmpeg inside its own memory-capped scope, into tmpfs; only a finished file moves into site/media/.
    WHY (2026-11-23): the host's memory guard killed an encode mid-write and left a corrupt hero.mp4."""
    ENC.mkdir(parents=True, exist_ok=True)
    tmp = ENC / out.name
    tmp.unlink(missing_ok=True)
    sh(*SCOPE, *HOST, "ffmpeg", "-y", "-loglevel", "error", *args, str(tmp))
    if not tmp.exists() or tmp.stat().st_size == 0:
        raise SystemExit(f"ffmpeg wrote no {tmp}")
    place(tmp, out)


def encode_media() -> None:
    """site/media/ from record_media.py's raw recording in tmpfs. Only with --encode-media, or when
    site/media/hero.mp4 is missing; a plain build never writes site/media/."""
    steps_raw = MEDIA_RAW / "steps.json"
    if not ((MEDIA_RAW / "hero.webm").exists() and steps_raw.exists()):
        print(f"encode: no raw recording in {MEDIA_RAW} (run site/record_media.py); site/media/ left as it is", file=sys.stderr)
        return
    from PIL import Image

    MEDIA.mkdir(parents=True, exist_ok=True)
    steps = json.loads(steps_raw.read_text())
    times = {s["step"]: s["t"] for s in steps if "t" in s and "step" in s and s.get("phase", "hero") == "hero"}
    start, end = times["start"], times["end"] + 0.4
    speed = max(1.0, (end - start) / HERO_MAX_S)
    ffmpeg("-ss", f"{start}", "-to", f"{end}", "-i", str(MEDIA_RAW / "hero.webm"), "-vf", f"setpts=PTS/{speed:.4f},scale=1280:-2",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", "-preset", "slow", "-movflags", "+faststart",
           out=MEDIA / "hero.mp4")
    poster_t = max(0.0, (times.get("02-pair-witness", start + 4) - start) / speed - 0.2)
    ffmpeg("-ss", f"{poster_t:.2f}", "-i", str(MEDIA / "hero.mp4"), "-frames:v", "1", "-q:v", "4", out=MEDIA / "hero-poster.jpg")
    ffmpeg("-i", str(MEDIA / "hero.mp4"), "-vf", "fps=6,scale=640:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=80[p];"
           "[b][p]paletteuse=dither=bayer:bayer_scale=4", out=MEDIA / "hero.gif")
    for raw in STILLS:
        png = MEDIA_RAW / f"{raw}.png"
        if png.exists():
            img = Image.open(png).convert("RGB")
            if img.width > 1200:
                img = img.resize((1200, round(img.height * 1200 / img.width)), Image.LANCZOS)
            ENC.mkdir(parents=True, exist_ok=True)
            tmp = ENC / f"{raw}.jpg"
            img.save(tmp, quality=82, optimize=True, progressive=True)
            place(tmp, MEDIA / f"{raw}.jpg")
    meta = {"steps": steps, "speed": speed, "raw_seconds": end - start,
            "recorded": dt.datetime.fromtimestamp((MEDIA_RAW / "hero.webm").stat().st_mtime).isoformat(timespec="minutes")}
    (MEDIA / "steps.json").write_text(json.dumps(meta, indent=1))


def media_meta() -> dict:
    """What site/media/ holds, read only: the recording's steps and the hero's duration."""
    meta = json.loads((MEDIA / "steps.json").read_text()) if (MEDIA / "steps.json").exists() else {"steps": []}
    meta["duration"] = None
    if (MEDIA / "hero.mp4").exists():
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                              str(MEDIA / "hero.mp4")], capture_output=True, text=True).stdout.strip()
        meta["duration"] = float(out) if out else None
    # WHY: a recording shows the viewer and the counts of its day; captions name what changed since, from git.
    meta["before_rule"], meta["viewer_since"] = False, []
    if meta.get("recorded"):
        since = dt.datetime.fromisoformat(meta["recorded"]).astimezone().isoformat()
        try:
            rule = dt.datetime.fromisoformat(git("show", "-s", "--format=%cI", RULE_COMMIT)).astimezone().replace(tzinfo=None)
            meta["before_rule"] = dt.datetime.fromisoformat(meta["recorded"]) < rule
            meta["viewer_since"] = git("log", f"--since={since}", "--format=%h", "--", "src/robot_collision/viewer.py",
                                       "src/robot_collision/matrix_html.py").split()
        except (subprocess.CalledProcessError, ValueError):
            pass
    return meta


def was_note(meta: dict, cell: dict) -> str:
    """What the recording no longer shows truthfully, or "" (a guard: it says so if the viewer or the
    two-robot rule changes after the media were recorded)."""
    changed = []
    if meta.get("before_rule"):
        changed.append(f"the two-robot rule changed (<code>{RULE_COMMIT}</code>)")
    if meta.get("viewer_since"):
        changed.append("the viewer itself changed (" + ", ".join(f"<code>{esc(c)}</code>" for c in meta["viewer_since"]) + ")")
    if not changed:
        return ""
    return (f"Recorded {esc(meta['recorded'].replace('T', ' '))}; since then " + "; and ".join(changed)
            + f". The counts on this page are today's: {cell['counts']['Checked']} of {cell['pairs']} pairs checked in the cell.")


# ── computed evidence ─────────────────────────────────────────────────────────────────────────


def closest_map(world, analysis) -> dict:
    """Every no-touch pair's closest approach over the samples (m): exact, the viewer's own search."""
    from robot_collision.geometry import Narrowphase
    from robot_collision.matrix_html import no_touch_pairs
    from robot_collision.viewer import body_hull, closest_approach

    pairs = no_touch_pairs(analysis)
    if not pairs:
        return {}
    poses = world.poses(analysis.samples)
    narrow = Narrowphase(world, analysis.margin)
    hulls: dict[int, object] = {}
    names = analysis.body_names
    out = {}
    for k in pairs:
        i, j = (int(x) for x in analysis.pairs[k])
        for b in (i, j):
            if b not in hulls:
                hulls[b] = body_hull(world.bodies[b])
        dist, _, _ = closest_approach(world, narrow.geoms, poses, i, j, hulls=(hulls[i], hulls[j]))
        out[(names[i], names[j])] = dist
    return out


def first_hits(analysis) -> list[dict]:
    names = analysis.body_names
    return [{"a": names[i], "b": names[j], "first_hit": int(f), "hits": int(h), "verdict": v,
             "independent": bool(analysis.independent[k]) if analysis.independent is not None else False}
            for k, ((i, j), f, h, v) in enumerate(zip(analysis.pairs.tolist(), analysis.first_hit, analysis.hits,
                                                        analysis.verdict, strict=True))]


def run_out(cmd: list[str], cwd: Path) -> str:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.rstrip()


def run_cli(workdir: Path) -> dict:
    """The commands the pages show, run now; their output is what the pages print."""
    workdir.mkdir(parents=True, exist_ok=True)
    py = [str(PYTHON), "-m", "robot_collision"]
    out = {"acm_cmd": "python -m robot_collision acm ur5 -o ur5.srdf",
           "acm_out": run_out([*py, "acm", "ur5", "-o", "ur5.srdf"], workdir)}
    srdf = (workdir / "ur5.srdf").read_text().splitlines()
    out.update(srdf_head=srdf[:14], srdf_lines=len(srdf))
    snippet = workdir / "snippet.py"
    snippet.write_text(SNIPPET)
    out["snippet_out"] = run_out([str(PYTHON), str(snippet)], ROOT)
    out["examples_out"] = run_out([*py, "examples"], workdir)
    out["bench_cmd"] = "python -m robot_collision bench planar_arm_scene --samples 2000 --extra-seeds 1"
    out["bench_out"] = run_out([*py, "bench", "planar_arm_scene", "--samples", "2000", "--extra-seeds", "1"], workdir)
    out["help"] = {sub: run_out([*py, sub, "--help"], workdir) for sub in ("acm", "view", "bench", "examples")}
    out["help"]["top"] = run_out([*py, "--help"], workdir)
    return out


def run_ruler(workdir: Path) -> dict:
    """The frozen ruler, the fast tests (mutation test included) and the two-robot tests, run now."""
    workdir.mkdir(parents=True, exist_ok=True)
    xml = workdir / "ruler.xml"
    t = time.perf_counter()
    proc = subprocess.run([str(PYTHON), "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", *RULER],
                          cwd=ROOT, capture_output=True, text=True)
    cases = []
    if xml.exists():
        for case in ET.parse(xml).getroot().iter("testcase"):
            outcome = ("failed" if case.find("failure") is not None or case.find("error") is not None
                       else "skipped" if case.find("skipped") is not None else "passed")
            cls = case.get("classname", "")
            cases.append({"file": "tests/" + cls.split(".")[-1] + ".py", "name": case.get("name", ""), "outcome": outcome})
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return {"cmd": "python -m pytest " + " ".join(RULER), "summary": lines[-1] if lines else "", "returncode": proc.returncode,
            "seconds": time.perf_counter() - t, "cases": cases}


def sufficiency(world, ref, doubled_n: int = 20_000) -> dict:
    """docs/bench.py's sufficiency measure (same keys), with the pairs left to runtime set aside: they are
    Checked without being sampled, so they have no first hit to measure. WHY here and not docs/bench.py's own:
    that one predates the two-robot rule (b7bb3aa) and counts them as sampled Checked pairs with first hit -1."""
    from robot_collision import analyze

    names = ref.body_names
    runtime = (np.asarray(ref.independent, bool) if ref.cross_robot == "runtime" and ref.independent is not None
               else np.zeros(len(ref.verdict), bool))
    checked = [k for k, v in enumerate(ref.verdict) if v == "Checked" and not runtime[k]]
    first = np.array([int(ref.first_hit[k]) for k in checked])
    hits = np.array([int(ref.hits[k]) for k in checked])
    pairs = [{"a": names[ref.pairs[k, 0]], "b": names[ref.pairs[k, 1]], "first_hit": int(ref.first_hit[k]),
              "hits": int(ref.hits[k])} for k in checked]
    doubled = analyze(world, doubled_n, seed=ref.seed, method="fast", cross_robot=ref.cross_robot)
    assert np.array_equal(doubled.samples[:ref.n_samples], ref.samples), "20k must extend the 10k samples"
    before, after = ref.verdict_map(), doubled.verdict_map()
    moved = [{"a": a, "b": b, "at_10k": before[a, b], "at_20k": after[a, b]} for (a, b) in before if before[a, b] != after[a, b]]
    never = {"far_apart": 0, "by_sampling_same_group": 0, "by_sampling_cross_group": 0}
    for k, verdict in enumerate(ref.verdict):
        if verdict != "Never":
            continue
        i, j = ref.pairs[k]
        a, b = ref.swept_boxes[i], ref.swept_boxes[j]
        if np.max(np.maximum(a[0] - b[1], b[0] - a[1])) > 0:
            never["far_apart"] += 1
        else:
            never["by_sampling_same_group" if ref.groups[i] == ref.groups[j] else "by_sampling_cross_group"] += 1
    return {"world": ref.world_name, "samples": ref.n_samples, "seed": ref.seed, "checked_pairs": len(checked),
            "runtime_pairs": int(runtime.sum()),
            "first_hit_quantiles": {q: int(np.quantile(first, q / 100)) for q in (50, 90, 99, 100)} if len(first) else {},
            "checked_first_seen_after_half": int((first >= ref.n_samples // 2).sum()),
            "checked_with_at_most_10_hits": int((hits <= 10).sum()),
            "rarest_checked": min(pairs, key=lambda p: p["hits"]) if pairs else None, "never": never,
            "doubled": {"samples": doubled_n, "counts": doubled.counts(), "verdicts_moved": moved}}


def shipped_examples() -> list[str]:
    """The example worlds a user of the package gets: those registered with bam_ws out of sight. WHY: examples that
    need bam_ws (the BAM FB arm) register only on machines that have it; a public page shows what ships."""
    env = {**os.environ, "BAM_WS_SRC": str(RAW / "no-bam-ws")}
    out = subprocess.run([str(PYTHON), "-m", "robot_collision", "examples"], cwd=ROOT, env=env, capture_output=True,
                         text=True, check=True).stdout
    return [line.split()[0] for line in out.splitlines() if line.strip() and not line.startswith(" ")]


def compute() -> dict:
    from robot_collision import analyze
    from robot_collision.analysis import moving_bodies
    from robot_collision.cli import _examples, _plain, run_bench
    from robot_collision.matrix_html import matrix_html, summary_html

    t0 = time.perf_counter()
    ex = _examples()
    shipped = [n for n in shipped_examples() if n in ex]
    out: dict = {"timings": {}, "local_only": sorted(set(ex) - set(shipped))}

    # The benchmark, docs/bench.py's logic: brute vs fast on every example world at 10,000 samples, seed 0,
    # then seeds 1-3 at 2,000; and whether 10,000 samples are enough (its `sufficiency`).
    t = time.perf_counter()
    bench = run_bench(shipped, samples=10_000, seed=0, extra_seeds=(1, 2, 3), extra_samples=2000, log=lambda *_: None,
                      keep_results=True)
    results = {row["example"]: row.pop("_results") for row in bench["rows"]}
    order = [r["example"] for r in sorted(bench["rows"], key=lambda r: (r["pairs"], r["example"]))]
    out["order"] = order
    bench["sufficiency"] = [sufficiency(ex[name](), results[name]["brute"]) for name in SUFFICIENCY]
    bench["host"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                     "cpus": sorted(os.sched_getaffinity(0)), "nice": os.nice(0)}
    out["bench"] = _plain(bench)
    out["timings"]["bench"] = time.perf_counter() - t

    # Every example world's matrix as analyze(world) gives it (the bench's fast run is exactly that), with
    # every Never pair's closest approach over the samples.
    t = time.perf_counter()
    built = {}
    out["worlds"] = {}
    for name in order:
        world = built[name] = ex[name]()
        a = results[name]["fast"]
        closest = closest_map(world, a)
        moving = moving_bodies(world.poses(a.samples))
        groups: dict[str, int] = {}
        for g in a.groups:
            groups[g] = groups.get(g, 0) + 1
        out["worlds"][name] = {
            "doc": " ".join((ex[name].__doc__ or "").split()), "bodies": len(world.bodies), "dof": world.dof,
            "pairs": len(a.verdict), "groups": groups, "counts": a.counts(), "seconds": a.stats["seconds"],
            "runtime": int(a.stats.get("pairs_left_to_runtime", 0)),
            "grounded": [n for n, m, b in zip(world.body_names, moving, world.blocks, strict=True) if not m and b >= 0],
            "moving": int(moving.sum()), "blocks": len({b for b in world.blocks if b >= 0}),
            "default_pairs": [list(p) for p, v in a.verdict_map().items() if v == "Default"],
            "summary": summary_html(a, closest), "matrix": matrix_html(a, interactive=False, closest=closest),
            "closest_never_mm": min((d * 1000 for p, d in closest.items() if a.verdict_of(*p) == "Never"), default=None),
        }
    out["timings"]["matrices"] = time.perf_counter() - t

    # Closed chains: the four-bar closed by its loop closure vs the same URDF as an open tree (what MoveIt samples).
    if "four_bar" in results and "four_bar_open_tree" in results:
        closed, tree = results["four_bar"]["fast"], results["four_bar_open_tree"]["fast"]
        vc_, vt_ = closed.verdict_map(), tree.verdict_map()
        out["loops"] = {"closed": closed.counts(), "tree": tree.counts(), "pairs": len(vc_),
                        "differ": [{"a": a, "b": b, "closed": v, "tree": vt_.get((a, b), "–")}
                                   for (a, b), v in vc_.items() if v != vt_.get((a, b))],
                        "closed_dof": built["four_bar"].dof, "tree_dof": built["four_bar_open_tree"].dof,
                        "meta": _plain({k: v for k, v in built["four_bar"].meta.get("closed_chain", {}).items()})}

    # Two robots: MoveIt's sampled rule at 10k and 20k (the first 10k are the same poses) vs the default.
    t = time.perf_counter()
    cell = built["ur_cell"]
    c10 = results["ur_cell"]["fast"]
    s10 = analyze(cell, 10_000, cross_robot="sampled")
    s20 = analyze(cell, 20_000, cross_robot="sampled")
    assert np.array_equal(s20.samples[:10_000], s10.samples), "20k must extend the 10k samples"
    v10, v20, vc = s10.verdict_map(), s20.verdict_map(), c10.verdict_map()
    collides_20k = {p for p, v in v20.items() if v in ("Checked", "Always")}
    moved = []
    for (a, b), v in v10.items():
        if v != v20[a, b]:
            k = s20.pair_index(a, b)
            moved.append({"a": a, "b": b, "sampled_10k": v, "sampled_20k": v20[a, b], "default_10k": vc[a, b],
                          "first_hit_20k": int(s20.first_hit[k]), "hits_20k": int(s20.hits[k]),
                          "runtime": bool(c10.independent[c10.pair_index(a, b)])})
    moved.sort(key=lambda m: m["first_hit_20k"])
    names = c10.body_names
    runtime = [(names[int(i)], names[int(j)]) for k, (i, j) in enumerate(c10.pairs.tolist()) if c10.independent[k]]
    out["cross"] = {
        "moved": moved, "sampled_10k": s10.counts(), "sampled_20k": s20.counts(), "default_10k": c10.counts(),
        "runtime_pairs": len(runtime),
        "runtime_never_sampled_10k": sum(v10[p] == "Never" for p in runtime),
        "default_allows_hit_at_20k": sorted(f"{a} × {b}" for (a, b), v in vc.items() if v != "Checked" and (a, b) in collides_20k),
        "sampled_allows_hit_at_20k": sorted(f"{a} × {b}" for (a, b), v in v10.items() if v != "Checked" and (a, b) in collides_20k),
    }
    out["timings"]["cross"] = time.perf_counter() - t

    # Discovery curves: first hits over 20k samples (fast, MoveIt's sampled rule: every pair searched, samples
    # visited in order), cross-checked against brute's first hits over the first 10k under the same rule.
    t = time.perf_counter()
    curves = {}
    for key, twenty, brute in (
            ("panda", analyze(built["panda"], 20_000, cross_robot="sampled"), results["panda"]["brute"]),
            ("ur_cell", s20, analyze(cell, 10_000, method="brute", cross_robot="sampled"))):
        fh20, fhb = first_hits(twenty), first_hits(brute)
        agree = sum(1 for p, q in zip(fh20, fhb, strict=True)
                    if (q["first_hit"] >= 0 and p["first_hit"] == q["first_hit"])
                    or (q["first_hit"] < 0 and (p["first_hit"] < 0 or p["first_hit"] >= 10_000)))
        hit = [p for p in fh20 if p["first_hit"] >= 0 and p["verdict"] in ("Checked", "Always")]
        curves[key] = {"pairs": hit, "agree_with_brute": agree, "total_pairs": len(fh20)}
    out["curves"] = curves
    out["timings"]["curves"] = time.perf_counter() - t

    t = time.perf_counter()
    out["cli"] = run_cli(RAW / "cli")
    out["ruler"] = run_ruler(RAW / "ruler")
    out["timings"]["cli_and_ruler"] = time.perf_counter() - t
    out["timings"]["total"] = time.perf_counter() - t0
    return out


def computed(recompute: bool) -> dict:
    """compute(), cached in tmpfs per code commit + this file's computing half (re-styling is instant)."""
    key = hashlib.sha1((code_sha() + Path(__file__).read_text().split("# ── page")[0]).encode()).hexdigest()[:12]
    cache = RAW / f"computed-{key}.json"
    if cache.exists() and not recompute:
        return json.loads(cache.read_text())
    RAW.mkdir(parents=True, exist_ok=True)
    data = compute()
    cache.write_text(json.dumps(data, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)))
    return json.loads(cache.read_text())


# ── page: formatting ──────────────────────────────────────────────────────────────────────────


def secs(s: float) -> str:
    return f"{s:.2f}" if s >= 0.1 else f"{s:.3f}"


def fmt_s(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def times_x(x: float) -> str:
    return f"{x:.0f}×" if x >= 10 else f"{x:.1f}×"


def title(name: str) -> str:
    return TITLES.get(name) or name.replace("_", " ").capitalize()


def bench_row(bench: dict, example: str) -> dict:
    return next(r for r in bench["rows"] if r["example"] == example)


def code(src: str, lang: str = "python") -> str:
    try:
        from pygments import highlight
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import BashLexer, PythonLexer

        body = highlight(src.rstrip("\n"), PythonLexer() if lang == "python" else BashLexer(), HtmlFormatter(nowrap=True))
    except ImportError:
        body = esc(src.rstrip("\n"))
    return f'<div class="code"><span class="lang">{lang}</span><pre><code>{body}</code></pre></div>'


def term(cmd: str, out: str) -> str:
    return code(cmd, "bash") + f'<pre class="out"><code>{esc(out)}</code></pre>'


def ticks(text: str) -> str:
    """A docstring's ``x`` / `x` as <code>, the rest escaped."""
    parts = re.split(r"(``.+?``|`[^`]+`)", text)
    return "".join(f"<code>{esc(p.strip('`'))}</code>" if p.startswith("`") else esc(p) for p in parts)


def figure(M: str, name: str, caption: str, cls: str = "shot") -> str:
    return (f'<figure class="{cls}"><a href="{M}{name}"><img src="{M}{name}" alt="{esc(re.sub("<[^>]+>", "", caption))}" '
            f'loading="lazy"></a><figcaption>{caption}</figcaption></figure>')


def step(meta: dict, name: str) -> dict:
    return next((s for s in meta.get("steps", []) if s.get("step") == name), {})


def pair_of(meta: dict, name: str, default: tuple[str, str]) -> tuple[str, str]:
    """The pair a recorded step selected (record_media.py writes it), else the default."""
    pair = step(meta, name).get("pair")
    return (pair[0], pair[1]) if pair and len(pair) == 2 else default


def verdict_in(meta: dict, name: str) -> str:
    """The verdict the viewer printed for a step's selection ("■ a × ■ b — Checked (…)"), or ""."""
    for line in step(meta, name).get("detail") or []:
        m = re.search(r"— (Checked|Never|Adjacent|Default|Always)\b", line)
        if m:
            return m.group(1)
    return ""


def witness(meta: dict, name: str) -> str:
    """Where the viewer posed a step's selection, in words, from its STATE line (pose, sample, note)."""
    st = step(meta, name).get("state") or {}
    note, sample = st.get("pose_note") or "", st.get("sample")
    m = re.search(r"closest approach, ([\d.,]+) mm", note)
    if m and sample is not None:
        return f"posed where it came closest: <b>{esc(m.group(1))} mm</b> apart, at sample {sample:,}"
    if "first touching sample" in note and sample is not None:
        return f"posed at its first touching sample, <b>{sample:,}</b>"
    if "runtime" in note:
        return "shown at the default pose (left to runtime, so no sample is its witness)"
    if st.get("pose") == "default":
        if "(Adjacent)" in note:
            return "shown at the default pose (joined by a joint, so never sampled)"
        if "(Default)" in note:
            return "shown at the default pose, where they already touch (so never sampled)"
        return "shown at the default pose"
    return esc(note)


def summary_in(meta: dict, name: str) -> str:
    """The viewer's own "ACM: n of m pairs checked" line for a step, or ""."""
    lines = step(meta, name).get("summary") or []
    return next((ln for ln in lines if ln.startswith("ACM:")), "")


def list_breaks(text: str) -> str:
    """A blank line before a list item that follows a paragraph line: CommonMark (GitHub) starts a new
    item there, Python-Markdown would fold it into the paragraph ("… can fail. - **Benchmark** …")."""
    item = re.compile(r"\s*[-*+] ")
    out: list[str] = []
    for line in text.splitlines():
        if item.match(line) and out and out[-1].strip() and not item.match(out[-1]):
            out.append("")
        out.append(line)
    return "\n".join(out) + "\n"


def md(text: str, shift: bool = True) -> str:
    import markdown

    body = markdown.markdown(list_breaks(text), extensions=["tables", "fenced_code"], tab_length=2)
    return re.sub(r"<(/?)h2", r"<\1h3", body) if shift else body


def readme_section(name: str) -> str:
    sections = re.split(r"(?m)^## ", README.read_text())
    by_name = {s.split("\n", 1)[0].strip(): s.split("\n", 1)[1] for s in sections[1:]}
    return by_name.get(name, "")


def oracle_check(oracle: dict, data: dict) -> dict:
    """The oracle JSON was written at an earlier commit: do its counts still match this build's?"""
    out = {}
    for robot in ("panda", "ur5"):
        ours = data["worlds"].get(robot, {}).get("counts")
        out[robot] = ours == oracle[robot]["counts_ours"]
    return out


# ── page: pieces ──────────────────────────────────────────────────────────────────────────────

LOG_LO, LOG_HI = 0.03, 30.0


def log_pct(seconds: float) -> float:
    span = math.log10(LOG_HI) - math.log10(LOG_LO)
    return max(2.0, min(100.0, (math.log10(max(seconds, LOG_LO)) - math.log10(LOG_LO)) / span * 100))


def seeds_of(bench: dict, name: str) -> tuple[int, int]:
    row = bench_row(bench, name)
    checks = [c for c in bench["extra_seeds"] if c["world"] == name]
    return int(row["identical"]) + sum(c["identical"] for c in checks), 1 + len(checks)


def proof_table(bench: dict, oracle: dict, P: str) -> str:
    """pidtuna's proof table, re-cast: one row per example world, brute vs fast, same-ACM and MoveIt verdicts."""
    moveit = {"panda": (oracle["panda"]["agree_allowed"], oracle["panda"]["pairs"]),
              "ur5": (oracle["ur5"]["agree_allowed"], oracle["ur5"]["pairs_both_name"])}
    rows = []
    for name in WORLDS:
        r = bench_row(bench, name)
        ok, runs = seeds_of(bench, name)
        same = "PASS" if ok == runs else "FAIL"
        if name in moveit:
            agree, total = moveit[name]
            mv = (f'<span class="verdict" role="cell" data-pass="{"yes" if agree == total else "partial"}" '
                  f'title="{"every pair agrees" if agree == total else f"{total - agree} pairs the SRDF disables really collide"}">'
                  f'{agree}/{total}</span>')
        else:
            mv = '<span class="verdict dim" role="cell" title="no MoveIt SRDF for this world">–</span>'
        rows.append(
            f'<a class="tr" role="row" href="{P}examples.html#{name}">'
            f'<span class="name" role="cell"><strong>{esc(title(name))}</strong><small>{r["bodies"]} bodies · {r["pairs"]} pairs</small></span>'
            f'<span class="num brute" role="cell">{secs(r["brute"]["seconds"])}</span>'
            f'<span class="num fast" role="cell">{secs(r["fast"]["seconds"])}</span>'
            f'<span class="num speed" role="cell">{times_x(r["speedup"])}</span>'
            f'<span class="verdict" role="cell" data-pass="{"yes" if same == "PASS" else "no"}" '
            f'title="seed 0 at 10,000 samples and seeds 1–3 at 2,000: verdicts and ACM digest {"identical" if same == "PASS" else "DIFFER"}">'
            f'{same}<small>{ok}/{runs}</small></span>{mv}'
            f'<span class="bars" role="cell" aria-hidden="true"><i class="b brute" style="width:{log_pct(r["brute"]["seconds"]):.1f}%"></i>'
            f'<i class="b fast" style="width:{log_pct(r["fast"]["seconds"]):.1f}%"></i></span></a>')
    # WHY long/short labels: pidtuna's own fix for five number columns on a phone (Landing.vue's .truth .long/.short)
    lab = lambda long, short: f'<span class="long">{long}</span><span class="short">{short}</span>'  # noqa: E731
    head = ('<div class="tr head" role="row"><span role="columnheader" class="name">World</span>'
            f'<span role="columnheader" class="num">{lab("Brute, s", "Brute")}</span><span role="columnheader" class="num">{lab("Fast, s", "Fast")}</span>'
            f'<span role="columnheader" class="num">{lab("Speed-up", "×")}</span><span role="columnheader" class="verdict">{lab("Same ACM", "Same")}</span>'
            f'<span role="columnheader" class="verdict">{lab("vs MoveIt", "MoveIt")}</span>'
            f'<span role="columnheader" class="bars">Log scale, {LOG_LO:g}–{LOG_HI:g} s: <i class="k brute"></i>brute <i class="k fast"></i>fast</span></div>')
    return f'<div class="table" role="table" aria-label="Brute force vs fast, per example world">{head}{"".join(rows)}</div>'


def bench_chart(bench: dict) -> str:
    """Seconds per world, brute vs fast, on a log axis (inline SVG, no plotting dependency)."""
    rows = [bench_row(bench, n) for n in WORLDS]
    w, left, right, top, row_h = 640, 150, 70, 34, 38
    h = top + row_h * len(rows) + 34
    span = math.log10(LOG_HI) - math.log10(LOG_LO)

    def x(s: float) -> float:
        return left + (math.log10(max(s, LOG_LO)) - math.log10(LOG_LO)) / span * (w - left - right)

    parts = [f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Seconds per world, brute force vs fast, log scale">']
    for tick in (0.03, 0.1, 0.3, 1, 3, 10, 30):
        tx = x(tick)
        parts.append(f'<line class="grid" x1="{tx:.1f}" x2="{tx:.1f}" y1="{top - 6}" y2="{h - 28}"/>'
                     f'<text class="axis" x="{tx:.1f}" y="{h - 12}" text-anchor="middle">{tick:g} s</text>')
    parts.append(f'<g><rect class="m-brute" x="{left}" y="6" width="12" height="12" rx="3"/>'
                 f'<text class="lbl" x="{left + 18}" y="16">brute (every pair, every sample)</text>'
                 f'<rect class="m-fast" x="{left + 250}" y="6" width="12" height="12" rx="3"/>'
                 f'<text class="lbl" x="{left + 268}" y="16">fast (same verdicts)</text></g>')
    for k, r in enumerate(rows):
        y = top + k * row_h
        b, f = r["brute"]["seconds"], r["fast"]["seconds"]
        parts.append(f'<text class="lbl" x="{left - 10}" y="{y + 15}" text-anchor="end">{esc(r["example"])}</text>'
                     f'<text class="axis" x="{left - 10}" y="{y + 28}" text-anchor="end">{r["pairs"]} pairs</text>')
        parts.append(f'<rect class="m-brute" x="{left}" y="{y + 2}" width="{x(b) - left:.1f}" height="12" rx="3">'
                     f'<title>{esc(r["example"])}: brute {fmt_s(b)}, {r["brute"]["narrowphase_calls"]:,} narrowphase calls</title></rect>')
        parts.append(f'<rect class="m-fast" x="{left}" y="{y + 16}" width="{x(f) - left:.1f}" height="12" rx="3">'
                     f'<title>{esc(r["example"])}: fast {fmt_s(f)}, {r["fast"]["narrowphase_calls"]:,} narrowphase calls</title></rect>')
        parts.append(f'<text class="val" x="{x(b) + 6:.1f}" y="{y + 13}">{fmt_s(b)}</text>'
                     f'<text class="val strong" x="{x(f) + 6:.1f}" y="{y + 27}">{fmt_s(f)} · {times_x(r["speedup"])}</text>')
    parts.append("</svg>")
    return f'<div class="chart">{"".join(parts)}</div>'


def bench_table(bench: dict) -> str:
    rows = [bench_row(bench, n) for n in WORLDS]
    head = ("<tr><th>World</th><th class=r>Bodies</th><th class=r>Pairs</th><th class=r>Brute</th><th class=r>Fast</th>"
            "<th class=r>Speed-up</th><th class=r>Narrowphase calls, brute</th><th class=r>… fast</th><th>Identical</th></tr>")
    body = "".join(
        f"<tr><td><code>{esc(r['example'])}</code></td><td class=r>{r['bodies']}</td><td class=r>{r['pairs']}</td>"
        f"<td class=r>{fmt_s(r['brute']['seconds'])}</td><td class=r>{fmt_s(r['fast']['seconds'])}</td><td class=r><b>{times_x(r['speedup'])}</b></td>"
        f"<td class=r>{r['brute']['narrowphase_calls']:,}</td><td class=r>{r['fast']['narrowphase_calls']:,}</td>"
        f"<td>{'yes' if r['identical'] else '<b class=bad>NO</b>'}</td></tr>" for r in rows)
    return f'<div class="scroll"><table class="t num-table">{head}{body}</table></div>'


def seeds_table(bench: dict) -> str:
    seeds = sorted({c["seed"] for c in bench["extra_seeds"]})
    head = ("<tr><th>World</th><th>seed 0, 10,000 samples</th>"
            + "".join(f"<th>seed {s}, {bench['extra_seeds'][0]['samples']:,}</th>" for s in seeds) + "</tr>")
    mark = lambda ok: '<span class="ok">identical</span>' if ok else '<b class="bad">DIFFERS</b>'  # noqa: E731
    body = []
    for name in WORLDS:
        checks = {c["seed"]: c for c in bench["extra_seeds"] if c["world"] == name}
        body.append(f"<tr><td><code>{esc(name)}</code></td><td>{mark(bench_row(bench, name)['identical'])}</td>"
                    + "".join(f"<td>{mark(checks[s]['identical']) if s in checks else '–'}</td>" for s in seeds) + "</tr>")
    return f'<div class="scroll"><table class="t">{head}{"".join(body)}</table></div>'


def shortcuts(bench: dict) -> str:
    """Where the two-UR cell's pair-samples went (fast's stats), one row per shortcut."""
    r = bench_row(bench, "ur_cell")
    fs = r["fast_stats"]
    n = fs["samples"]
    total = fs["pair_samples"]
    runtime = int(fs.get("pairs_left_to_runtime", 0))
    rows = [
        ("Swept boxes apart", f"{fs['pairs_pruned_by_swept_boxes']} pairs never come near each other: Never, no narrowphase",
         fs["pairs_pruned_by_swept_boxes"] * n),
        ("Per-sample boxes apart", "at that sample their two world boxes are apart: a certain miss", fs["samples_pruned_by_boxes"]),
        ("Oriented boxes apart", "each shape's own box, carried by the pose, separated (SAT)", fs["samples_pruned_by_obb"]),
        ("Early stop", f"{fs['pairs_stopped_early']} pairs stopped once more samples could not change the verdict",
         fs["pair_samples_skipped_by_early_stop"]),
        ("Narrowphase (coal)", "the only pair-samples actually tested", fs["pair_samples_narrowphase"]),
    ]
    residual = total - sum(v for _, _, v in rows)
    if runtime and residual >= runtime * n:  # WHY: fast counts left-to-runtime pairs among the sampled ones
        rows.insert(0, ("Left to runtime", f"{runtime} pairs of two robots' moving links: Checked, never sampled", runtime * n))
        residual -= runtime * n
    if residual:
        rows.append(("Other", "not accounted for by the stats above", residual))
    body = []
    for name, what, value in rows:
        share = value / total if total else 0.0
        hot = " hot" if name.startswith("Narrow") else " rt" if name.startswith("Left") else ""
        body.append(f'<tr><td><b>{esc(name)}</b><div class="what">{esc(what)}</div></td><td class="r">{value:,}</td>'
                    f'<td class="barcell"><div class="bar{hot}" style="width:{max(share * 100, 0.4):.2f}%"></div>'
                    f'<span>{share * 100:.1f} %</span></td></tr>')
    note = (f"{r['pairs']} pairs: {fs['pairs_adjacent']} Adjacent and {fs['pairs_default']} touching at the default pose are decided "
            f"without sampling, as in brute; {fs['pairs_static']} static pairs. The other {fs['pairs_sampled']} pairs × {n:,} samples "
            f"= {total:,} pair-samples went:")
    return (f'<p class="note">{esc(note)}</p><div class="scroll"><table class="t funnel"><tr><th>Shortcut</th>'
            f'<th class="r">Pair-samples</th><th>Share</th></tr>{"".join(body)}</table></div>')


def discovery_chart(curves: dict) -> tuple[str, dict]:
    """Cumulative share of the pairs found touching by 20,000 samples (MoveIt's sampled rule), against the
    sample index of each pair's first hit: Panda, the cell's arm × arm pairs, everything else in the cell."""
    cell = curves["ur_cell"]["pairs"]
    series = [("Panda", "s1", sorted(p["first_hit"] for p in curves["panda"]["pairs"])),
              ("Two-UR cell, arm × arm (moving links)", "s2", sorted(p["first_hit"] for p in cell if p["independent"])),
              ("Two-UR cell, everything else", "s3", sorted(p["first_hit"] for p in cell if not p["independent"]))]
    w, left, right, top, bottom = 680, 52, 30, 24, 44
    h = 330
    pw, ph = w - left - right, h - top - bottom
    n_max = 20_000

    def x(s: float) -> float:
        return left + s / n_max * pw

    def y(frac: float) -> float:
        return top + (1 - frac) * ph

    parts = [f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Share of touching pairs found against sample index">']
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(frac):.1f}" y2="{y(frac):.1f}"/>'
                     f'<text class="axis" x="{left - 6}" y="{y(frac) + 4:.1f}" text-anchor="end">{frac * 100:.0f} %</text>')
    for s in range(0, n_max + 1, 5000):
        parts.append(f'<text class="axis" x="{x(s):.1f}" y="{h - bottom + 16}" text-anchor="middle">{s:,}</text>')
    parts.append(f'<text class="axis" x="{left + pw / 2:.1f}" y="{h - 8}" text-anchor="middle">sample index of the pair\'s first touch</text>')
    parts.append(f'<line class="mark10k" x1="{x(10_000):.1f}" x2="{x(10_000):.1f}" y1="{top - 4}" y2="{h - bottom}"/>'
                 f'<text class="axis" x="{x(10_000) + 5:.1f}" y="{y(0.04):.1f}">10,000: MoveIt\'s default</text>')
    facts = {}
    for name, cls, hits in series:
        if not hits:
            continue
        total = len(hits)
        pts = [(x(0), y(0))]
        for k, s in enumerate(hits):
            pts.append((x(s), y(k / total)))
            pts.append((x(s), y((k + 1) / total)))
        pts.append((x(n_max), y(1.0)))
        d = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        last, after = hits[-1], sum(s >= 10_000 for s in hits)
        facts[name] = {"pairs": total, "last": last, "after_10k": after}
        parts.append(f'<path class="line {cls}" d="{d}"><title>{esc(name)}: {total} pairs, the last first touched at '
                     f'sample {last:,}; {after} after 10,000</title></path>')
        parts.append(f'<circle class="dot {cls}" cx="{x(last):.1f}" cy="{y(1.0):.1f}" r="4.5"><title>{esc(name)}: '
                     f'last new pair at sample {last:,}</title></circle>')
    parts.append("</svg>")
    # WHY a legend outside the SVG: three long labels do not fit one row at phone width.
    legend = "".join(f'<span class="sw-l"><i class="{cls}"></i>{esc(name)}: <b>{facts[name]["pairs"]}</b> pairs, '
                     f'last new one at sample <b>{facts[name]["last"]:,}</b>'
                     + (f", {facts[name]['after_10k']} after 10,000" if facts[name]["after_10k"] else "") + "</span>"
                     for name, cls, _ in series if name in facts)
    return f'<div class="legend-row">{legend}</div><div class="chart">{"".join(parts)}</div>', facts


def cross_table(cross: dict) -> str:
    head = ("<tr><th>Pair (left arm × right arm)</th><th>MoveIt's rule, 10,000</th><th>MoveIt's rule, 20,000</th>"
            "<th>First touch</th><th>Default rule</th></tr>")
    body = "".join(
        f"<tr><td><code>{esc(m['a'])}</code> × <code>{esc(m['b'])}</code></td><td>{esc(m['sampled_10k'])}</td>"
        f"<td><b>{esc(m['sampled_20k'])}</b> ({m['hits_20k']} hit{'s' if m['hits_20k'] != 1 else ''})</td>"
        f"<td>sample {m['first_hit_20k']:,}</td><td><b>{esc(m['default_10k'])}</b>{', left to runtime' if m['runtime'] else ''}</td></tr>"
        for m in cross["moved"])
    return f'<div class="scroll"><table class="t">{head}{body}</table></div>'


def oracle_section(oracle: dict, fresh: dict) -> str:
    panda, ur5 = oracle["panda"], oracle["ur5"]
    counted = [d for d in ur5["disagreements"] if d.get("in_srdf")]
    ee = [d for d in ur5["disagreements"] if not d.get("in_srdf")]
    rows = "".join(
        f"<tr><td><code>{esc(d['a'])}</code> × <code>{esc(d['b'])}</code></td><td>disabled (no reason given)</td>"
        f"<td><b>{esc(d['ours'])}</b></td><td class=r>{d['hits']:,} of {ur5['samples']:,} ({100 * d['hits'] / ur5['samples']:.1f} %)</td>"
        f"<td>sample {d['first_hit']:,}: q = [{', '.join(f'{v:.0f}' for v in d['witness_q_deg'])}]°</td></tr>"
        for d in counted)
    ee_txt = "; ".join(f"<code>{esc(d['a'])}</code> × <code>{esc(d['b'])}</code>: ours {esc(d['ours'])}"
                       + (f" (closest {d['closest_approach_m'] * 1000:.1f} mm)" if d.get("closest_approach_m") else "")
                       for d in ee)
    stale = [r for r, ok in fresh.items() if not ok]
    freshness = (f'<p class="note">This build\'s counts for {", ".join(fresh)} match the oracle file\'s, so its comparison '
                 f"still describes the code.</p>" if not stale else
                 f'<p class="note bad">This build\'s counts for {", ".join(stale)} differ from the oracle file\'s: it was '
                 f"written at an earlier commit; re-run <code>docs/oracle_panda.py</code>.</p>")
    return f"""
<div class="cards">
<div class="card"><h3>Panda: {panda['agree_allowed']} of {panda['pairs']}</h3>
<p>Against the <code>panda.srdf</code> MoveIt ships (example-robot-data), {panda['samples']:,} samples, seed {panda['seed']}:
allowed-or-checked agrees on <b>{panda['agree_allowed']}/{panda['pairs']}</b> pairs, and the reason (Adjacent / Default / Never …)
on <b>{panda['agree_reason']}/{panda['pairs']}</b>. Ours: {', '.join(f"{k} {v}" for k, v in panda['counts_ours'].items())}.</p></div>
<div class="card"><h3>UR5: {ur5['agree_allowed']} of {ur5['pairs_both_name']}</h3>
<p><code>ur5.srdf</code> is hand-written, not setup-assistant output (no reasons). Of the {ur5['pairs_both_name']} pairs it names,
{ur5['agree_allowed']} agree. The {len(counted)} that do not are pairs it disables that <b>do</b> collide in this URDF's meshes,
inside its ±360° limits: a planner using that file would never check them.</p></div>
</div>
<div class="scroll"><table class="t">
<tr><th>UR5 pair</th><th>ur5.srdf</th><th>Ours</th><th class=r>Touching samples</th><th>First touch (joint angles)</th></tr>
{rows}</table></div>
<p class="note">Not counted: <code>ee_link</code> (the URDF's 1 cm box on wrist_3) is not named in ur5.srdf at all, so MoveIt
would check every <code>ee_link</code> pair; ours: {ee_txt}. From <code>docs/oracle-{DATE}.json</code>
(<code>docs/oracle_panda.py</code>).</p>{freshness}"""


STOCK = [
    ("Narrowphase (does this pose touch?)", "Pinocchio's collision model (hpp-fcl), in <code>pin_utils/srdf.py</code> and <code>bam_collision/acm.py</code>",
     '<a href="https://github.com/coal-library/coal">coal</a> 3.x (formerly hpp-fcl): the fork of FCL that Pinocchio uses; MoveIt\'s default checker is FCL itself',
     "GJK/EPA contact from the FCL family, so “collides” is decided the way MoveIt decides it"),
    ("The ACM type", "<code>bam_collision.AllowedCollisionMatrix</code> (bam_ws only)",
     '<a href="https://github.com/zacharyyamaoka/robot_msgs">robot_msgs</a> <code>manipulation.AllowedCollisionMatrix</code>: moveit_msgs fields + the SRDF reason per pair',
     "SRDF round trip both ways, so bam_ws planners can read it today"),
    ("Verdict rules", "ported from mplib's <code>generate_srdf</code>",
     "MoveIt setup assistant's <code>compute_default_collisions</code>, read from its source",
     "Adjacent (geometry-less links bridged) · Default · Always &gt; 95 % · Never · 10,000 samples"),
    ("URDF → forward kinematics", "Pinocchio model",
     "ours: <code>xml.etree</code> + batched numpy FK, ported from robot_reach; meshes via trimesh",
     "one pure batched <code>fk(q)</code>; mimic joints; <code>package://</code> meshes"),
    ("Viewer", "none",
     '<a href="https://github.com/nerfstudio-project/viser">viser</a> 1.1.1 via viser-3d-viewer (the house viewer)',
     "the matrix is the control; every verdict one click from its witness"),
    ("The fast method and the two-robot rule", "none: the sampling loop only",
     "<b>ours</b> (<code>fast.py</code>, <code>analysis.left_to_runtime</code>)",
     "identical verdicts to brute (the frozen ruler); arm × arm left to the planner at runtime"),
]


def stock_table() -> str:
    head = "<tr><th>Element</th><th>Before (bam_ws)</th><th>Part used now</th><th>What must survive</th></tr>"
    body = "".join(f"<tr><td><b>{e}</b></td><td>{b}</td><td>{p}</td><td>{m}</td></tr>" for e, b, p, m in STOCK)
    return f'<div class="scroll"><table class="t">{head}{body}</table></div>'


def verdict_table() -> str:
    from robot_collision.analysis import DEFAULT_ALWAYS_FRACTION

    pct = f"{DEFAULT_ALWAYS_FRACTION * 100:.0f} %"
    rows = [("checked", "Checked", "sometimes touching, or moving links of two robots (left to runtime): the pairs a planner tests", "checked"),
            ("never", "Never", "touching in no sample", "allowed"),
            ("adjacent", "Adjacent", "joined by a joint (links without geometry are bridged, as MoveIt does)", "allowed"),
            ("default", "Default", "already touching at the default pose (0, or mid-limit when 0 is outside)", "allowed"),
            ("always", "Always", f"touching in more than {pct} of samples, or in all", "allowed")]
    body = "".join(f'<tr><td class="nowrap"><span class="vs v-{c}"></span><b>{v}</b></td><td>{m}</td><td>{a}</td></tr>' for c, v, m, a in rows)
    return (f'<div class="scroll"><table class="t verdicts"><tr><th>Verdict</th><th>Meaning (MoveIt setup assistant\'s rules, '
            f'read from its source)</th><th>In the ACM</th></tr>{body}</table></div>')


def plain_sig(obj, name: str) -> str:
    """A signature without annotations: what a caller types."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return name + "(…)"
    parts, star = [], False
    params = list(sig.parameters.values())
    for p in params:
        if p.name in ("self", "cls"):
            continue
        if p.kind == p.KEYWORD_ONLY and not star and not any(q.kind == q.VAR_POSITIONAL for q in params):
            parts.append("*")
            star = True
        text = ("*" if p.kind == p.VAR_POSITIONAL else "**" if p.kind == p.VAR_KEYWORD else "") + p.name
        if p.default is not p.empty:
            default = "…" if "factory" in repr(p.default) else repr(p.default)
            text += "=" + (f"{p.default:_}" if isinstance(p.default, int) and not isinstance(p.default, bool) and p.default >= 10_000
                           else default)
        parts.append(text)
    ret = sig.return_annotation
    ret = "" if ret is sig.empty else f" → {ret if isinstance(ret, str) else getattr(ret, '__name__', ret)}"
    return f"{name}({', '.join(parts)}){ret}"


def api_reference() -> str:
    import robot_collision as rc
    from robot_collision import urdf, viewer

    no_doc = {  # WHY hand-written: these methods have no docstring; each line says what the one-liner returns
        "counts": "{verdict: number of pairs} for the five verdicts.",
        "verdict_of": "One pair's verdict, by body names, in either order.",
        "verdict_map": "{(a, b): verdict} for every pair.",
        "save": "Write the analysis to a folder: one .npz + one .json, no pickle.",
        "load": "Read back a folder `save` wrote.",
    }
    items = [
        ("World", rc.World, "robot_collision.World"), ("Body", rc.Body, "robot_collision.Body"),
        ("Shape", rc.Shape, "robot_collision.Shape"),
        ("World.placed", rc.World.placed, None), ("World.prefixed", rc.World.prefixed, None),
        ("World.sample", rc.World.sample, None), ("World.poses", rc.World.poses, None),
        ("combine", rc.combine, "robot_collision.combine"), ("static_world", rc.static_world, "robot_collision.static_world"),
        ("analyze", rc.analyze, "robot_collision.analyze"),
        ("CollisionAnalysis", rc.CollisionAnalysis, "robot_collision.CollisionAnalysis"),
        ("CollisionAnalysis.acm", rc.CollisionAnalysis.acm, None), ("CollisionAnalysis.counts", rc.CollisionAnalysis.counts, None),
        ("CollisionAnalysis.verdict_of", rc.CollisionAnalysis.verdict_of, None),
        ("CollisionAnalysis.verdict_map", rc.CollisionAnalysis.verdict_map, None),
        ("CollisionAnalysis.save", rc.CollisionAnalysis.save, None), ("CollisionAnalysis.load", rc.CollisionAnalysis.load, None),
        ("world_from_urdf", urdf.world_from_urdf, "robot_collision.urdf.world_from_urdf"),
        ("world_from_description", urdf.world_from_description, "robot_collision.urdf.world_from_description"),
        ("view", viewer.view, "robot_collision.viewer.view"),
    ]
    out = []
    for name, obj, where in items:
        short = name.split(".")[-1]
        doc = (inspect.getdoc(obj) or "").split("\n\n")[0].replace("\n", " ")
        if dataclasses.is_dataclass(obj) and obj.__doc__ and obj.__doc__.startswith(obj.__name__ + "("):
            doc = ""  # the dataclass' generated signature, not a docstring
        doc = doc or no_doc.get(short, "")
        anchor = "api-" + name.lower().replace(".", "-")
        out.append(f'<div class="ref" id="{anchor}"><div class="sig"><code>{esc(plain_sig(obj, name))}</code></div>'
                   f'{f"<div class=where>{esc(where)}</div>" if where else ""}<p>{ticks(doc)}</p></div>')
    return "".join(out)


def acm_reference() -> str:
    from robot_msgs.manipulation import AllowedCollisionMatrix as ACM
    from robot_msgs.manipulation import allowed_collision_matrix_from_srdf, allowed_collision_matrix_to_srdf

    fields = [f.name for f in dataclasses.fields(ACM)] if dataclasses.is_dataclass(ACM) else []
    methods = []
    for name in sorted(n for n in dir(ACM) if not n.startswith("_") and n not in fields):
        obj = getattr(ACM, name)
        if callable(obj):
            first = (inspect.getdoc(obj) or "").split("\n\n")[0].replace("\n", " ")
            methods.append(f"<li><code>{esc(plain_sig(obj, name))}</code>{(' — ' + ticks(first)) if first else ''}</li>")
    funcs = "".join(f'<li><code>{esc(plain_sig(f, f.__name__))}</code> — {ticks((inspect.getdoc(f) or "").split(chr(10) + chr(10))[0].replace(chr(10), " "))}</li>'
                    for f in (allowed_collision_matrix_to_srdf, allowed_collision_matrix_from_srdf))
    doc = inspect.getdoc(ACM) or ""
    return (f'<p><code>robot_msgs.manipulation.AllowedCollisionMatrix({", ".join(fields)})</code></p>'
            f'<div class="prose">{md(doc, shift=False)}</div><h3>Methods</h3><ul class="refs">{"".join(methods)}</ul>'
            f'<h3>SRDF</h3><ul class="refs">{funcs}</ul>')


def ruler_meta() -> dict:
    """What the frozen ruler asks, read from the test files themselves, and its git history."""
    text = (ROOT / RULER[0]).read_text()
    seeds = re.search(r"^SEEDS = \((.*?)\)", text, re.M)
    samples = re.search(r"^SAMPLES = ([\d_]+)", text, re.M)
    commits = git("log", "--format=%h %ad %s", "--date=short", "--", RULER[0]).splitlines()
    docs = {}
    for path in RULER[:2]:
        for node in ast.walk(ast.parse((ROOT / path).read_text())):
            if isinstance(node, ast.FunctionDef) and node.name in ("test_the_comparison_can_fail", "test_an_unsafe_box_test_is_caught"):
                docs[node.name] = (path, " ".join((ast.get_docstring(node) or "").split()))
    later = commits[:-1]  # newest first; the last is the commit that wrote it
    amended = [c for c in later if "amendment" in c.lower()]
    edited = ("never edited since" if not later else
              f"edited since only by {len(later)} recorded spec amendment{'s' if len(later) != 1 else ''}" if len(amended) == len(later)
              else f"edited {len(later)} times since ({len(amended)} of them recorded spec amendments)")
    return {"edited": edited, "seeds": [int(s) for s in re.findall(r"\d+", seeds.group(1))] if seeds else [],
            "samples": int(samples.group(1).replace("_", "")) if samples else None, "commits": commits, "mutations": docs}


MARK = """<svg class="mark" viewBox="0 0 48 48" role="img" aria-label="robot_collision">
<rect x="4" y="4" width="40" height="40" rx="7" fill="none" stroke="var(--pt-logo-body)" stroke-width="2.4"/>
<rect x="10" y="20" width="8.5" height="8.5" rx="1.6" fill="var(--pt-logo-body)"/>
<rect x="10" y="30.5" width="8.5" height="8.5" rx="1.6" fill="var(--pt-logo-belly)"/>
<rect x="20.5" y="30.5" width="8.5" height="8.5" rx="1.6" fill="var(--pt-logo-fin)"/>
<path d="M10.5 10.5 L17.5 17.5 M21 21 L28 28 M31.5 31.5 L38.5 38.5" stroke="var(--pt-logo-body)" stroke-width="1.6" stroke-linecap="round" opacity=".45"/>
</svg>"""


# ── page: the pages ───────────────────────────────────────────────────────────────────────────

NAV = [("how", "how-it-works.html", "How it works"), ("examples", "examples.html", "Examples"),
       ("docs", "docs.html", "Docs"), ("evaluation", "evaluation.html", "Does it work?")]
STAGES = [  # (n, name, anchor): the landing's strip and how-it-works' sections share these anchors
    ("1", "World in", "world"), ("2", "Adjacent", "adjacent"), ("3", "Default", "default"), ("4", "Sample", "sample"),
    ("5", "Swept boxes", "swept-boxes"), ("6", "Per-sample boxes", "per-sample"), ("7", "Early stop", "early-stop"),
    ("8", "Two robots", "two-robots"),
]
SIDEBAR = [
    ("Use it", [("docs.html#quickstart", "Quickstart"), ("docs.html#api", "Python API"), ("docs.html#cli", "Command line"),
                ("docs.html#acm", "The ACM type"), ("docs.html#viewer", "The viewer")]),
    ("How it works", [("how-it-works.html", "Step by step"),
                      *[(f"how-it-works.html#{a}", f"{n} · {name}") for n, name, a in STAGES[:1]],
                      ("how-it-works.html#closed-chains", "   Closed chains"),
                      *[(f"how-it-works.html#{a}", f"{n} · {name}") for n, name, a in STAGES[1:]],
                      ("how-it-works.html#acm-out", "→ ACM out"), ("how-it-works.html#matrix", "Reading the matrix"),
                      ("how-it-works.html#stock", "Stock parts and prior art"), ("examples.html", "Examples")]),
    ("Does it work?", [("evaluation.html#bench", "Benchmark"), ("evaluation.html#fast-equals-brute", "Fast == brute"),
                       ("evaluation.html#moveit", "vs MoveIt"), ("evaluation.html#sampling", "Sampling"),
                       ("evaluation.html#linkages", "Linkages"), ("evaluation.html#limits", "Limits")]),
]


def sidebar(P: str, page: str) -> str:
    groups = []
    for title, links in SIDEBAR:
        items = "".join(f'<li><a href="{P}{href}"{" class=here" if href.split("#")[0] == page and "#" not in href else ""}>{esc(label)}</a></li>'
                        for href, label in links)
        groups.append(f'<div class="side-group"><p class="side-title">{esc(title)}</p><ul>{items}</ul></div>')
    return (f'<aside class="side"><details class="side-menu" open><summary>Docs menu</summary><nav aria-label="Docs">'
            f'{"".join(groups)}</nav></details></aside>')


def shell(*, title: str, description: str, main: str, active: str, P: str, ctx: dict, evidence: list[str]) -> str:
    nav = "".join(f'<a href="{P}{href}"{" class=on aria-current=page" if key == active else ""}>{label}</a>' for key, href, label in NAV)
    sha = esc(ctx["sha"])
    named = (", or read from the dated evidence it names: " + ", ".join(f"<code>{esc(e)}</code>" for e in evidence)) if evidence else ""
    footer = (f'<span>robot_collision · MIT · Source: coming soon</span><span>Every number on this page is computed by '
              f'<code>site/build_site.py</code> from the code at <code>{sha}</code>{named}. Built {esc(ctx["built"])}.</span>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(description)}">
<meta name="theme-color" content="#0f3b5f">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@400;600&amp;family=Space+Grotesk:wght@500;700&amp;display=swap">
<script>try{{var t=localStorage.getItem('rc-theme');if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<style>{PT_CSS}</style></head><body>
<header class="nav"><div class="nav-in">
<a class="brand" href="{P}index.html">{MARK}<span>robot_collision</span></a>
<nav class="nav-links" aria-label="Site">{nav}<span class="soon" title="The repository is not public yet">Source: coming soon</span></nav>
<button class="theme" type="button" aria-label="Toggle dark mode" title="Toggle dark mode"></button>
</div></header>
{main}
<footer>{footer}</footer>
<script>
document.querySelector('.theme').addEventListener('click',function(){{var r=document.documentElement,dark=r.classList.contains('is-dark');r.dataset.theme=dark?'light':'dark';try{{localStorage.setItem('rc-theme',r.dataset.theme)}}catch(e){{}}sync()}});
function sync(){{var r=document.documentElement,t=r.dataset.theme;r.classList.toggle('is-dark',t?t==='dark':matchMedia('(prefers-color-scheme: dark)').matches)}}sync();
var m=document.querySelector('.side-menu');if(m&&matchMedia('(max-width:960px)').matches)m.open=false;
</script>
</body></html>
"""


def hero_video(M: str, meta: dict, ctx: dict) -> tuple[str, str]:
    """The hero video and its caption: each clicked pair with the verdict and pose the viewer showed."""
    if not (MEDIA / "hero.mp4").exists():
        return "", ""
    speed, dur = meta.get("speed", 1.0), meta.get("duration")
    pa, pb = pair_of(meta, "pair", ("left_forearm_link", "left_bin"))
    ra, rb = pair_of(meta, "runtime", ("left_forearm_link", "right_forearm_link"))
    row = step(meta, "row").get("body") or "left_upper_arm_link"
    video = (f'<video autoplay muted loop playsinline controls preload="auto" poster="{M}hero-poster.jpg">'
             f'<source src="{M}hero.mp4" type="video/mp4"><img src="{M}hero.gif" alt="the viewer, recorded"></video>')
    caption = (f"Recorded from the running viewer (<code>python -m robot_collision view ur_cell</code>; headless Chrome, real clicks"
               f"{f', {speed:.2f}× speed' if speed > 1.001 else ''}{f', {dur:.0f} s' if dur else ''}): the two-UR cell, its matrix in a "
               f"floating window → <b>{esc(pa)} × {esc(pb)}</b>, {esc(verdict_in(meta, 'pair') or 'Checked')} and sampled (the bin never "
               f"moves), {witness(meta, 'pair')} → <b>{esc(ra)} × {esc(rb)}</b>, hatched: {esc(verdict_in(meta, 'runtime') or 'Checked')} but "
               f"left to runtime (two robots' moving links), so no sample is its witness and it is shown at the default pose → the "
               f"<code>{esc(row)}</code> row, every partner in its verdict colour "
               f"→ the window dragged by its grip bar → the box each body swept over {ctx['bench']['samples']:,} samples. <a href=\"{M}hero.gif\">GIF</a>")
    note = was_note(meta, ctx["data"]["worlds"]["ur_cell"])
    if note:
        caption += f'<span class="was">{note}</span>'
    return video, caption


def landing(ctx: dict, P: str) -> str:
    bench, oracle, data, meta = ctx["bench"], ctx["oracle"], ctx["data"], ctx["meta"]
    M = P + "media/"
    cell = bench_row(bench, "ur_cell")
    fs = cell["fast_stats"]
    cross = data["cross"]
    ruler = data["ruler"]
    rm = ctx["ruler_meta"]
    n_worlds = len(bench["rows"])
    total_pairs = sum(r["pairs"] for r in bench["rows"])
    ok_runs = sum(seeds_of(bench, n)[0] for n in WORLDS)
    all_runs = sum(seeds_of(bench, n)[1] for n in WORLDS)
    counted = [d for d in oracle["ur5"]["disagreements"] if d.get("in_srdf")]
    video, caption = hero_video(M, meta, ctx)
    passed = sum(c["outcome"] == "passed" for c in ruler["cases"])
    stage_text = {
        "world": "Bodies (robot links, scene objects) with robot_msgs shapes, and one pure batched FK: <code>q (N, dof) → (N, B, 4, 4)</code>. From a URDF, a RobotDescription or your own function; linkages through their own loop closure.",
        "adjacent": "Bodies joined by a joint are allowed without sampling; links with no geometry are bridged, as MoveIt does.",
        "default": "A pair already touching at the default pose (each joint at 0, or mid-limit when 0 is outside) is allowed.",
        "sample": f"{bench['samples']:,} configurations from a seed. Touching in none: Never; in more than 95 %: Always; otherwise Checked.",
        "swept-boxes": f"Each body's box over every sample. Two boxes apart: Never, no narrowphase call. {fs['pairs_pruned_by_swept_boxes']} of the two-UR cell's {cell['pairs']} pairs end here.",
        "per-sample": "At one sample, two world boxes apart, or two shapes' oriented boxes separated: a certain miss, no narrowphase.",
        "early-stop": "A pair stops sampling once more samples cannot change its verdict: a Checked pair usually ends at its first hit.",
        "two-robots": "Moving links of two different robots are left to runtime: Checked, never sampled, never disabled. Grounded links and the scene are sampled like any pair.",
    }
    stages = "".join(f'<li><a href="{P}how-it-works.html#{a}"><span class="n">{n}</span><strong>{name}</strong><p>{stage_text[a]}</p></a></li>'
                     for n, name, a in STAGES)
    stages += (f'<li class="out"><a href="{P}how-it-works.html#acm-out"><span class="n">→</span><strong>ACM out</strong>'
               f'<p>A robot_msgs <code>AllowedCollisionMatrix</code>, every allowed pair with its reason; MoveIt SRDF '
               f'<code>&lt;disable_collisions&gt;</code> or JSON.</p></a></li>')
    cli = data["cli"]
    return f"""
<section class="hero">
<div class="hero-copy">
<div class="tin-label" aria-hidden="true"><span>Net wt. {n_worlds} worlds · {total_pairs} body pairs</span></div>
<p class="eyebrow">Allowed Collision Matrix generator · open source, MIT</p>
<h1 class="wordmark">{MARK}<span class="word">robot_collision</span><span class="cursor" aria-hidden="true">_</span></h1>
<p class="lead">Turns a robot description into a valid Allowed Collision Matrix: MoveIt's verdict for every pair of bodies,
for one robot, a robot and its scene, or several robots.</p>
<p class="sub">Pass a URDF, a bam RobotDescription or your own pure FK function; get back a robot_msgs AllowedCollisionMatrix with
the reason for every allowed pair. The fast method returns exactly brute force's verdicts, {times_x(cell['speedup'])} faster on a
two-arm cell, and a viser viewer shows the evidence behind each one.</p>
<div class="actions">
<a class="btn primary" href="{P}docs.html#quickstart">Quickstart</a>
<a class="btn" href="{P}how-it-works.html">How it works</a>
<a class="btn" href="{P}examples.html">See it on {n_worlds} worlds</a>
<a class="btn" href="{P}docs.html#viewer">Open the viewer</a>
<span class="btn ghost soon" title="The repository is not public yet">Source: coming soon</span>
</div>
</div>
<div class="hero-stage">
<div class="scope-readout" aria-hidden="true"><span class="ch ch1">CH1 brute {cell['brute']['seconds']:.2f} s</span>
<span class="ch mid">ur_cell · {cell['pairs']} pairs · {bench['samples']:,} samples</span><span class="ch ch2">CH2 fast {cell['fast']['seconds']:.2f} s</span></div>
{video}
<p class="caption">{caption}</p>
</div>
</section>

<section class="proof" id="proof">
<div class="section-head"><h2>Same ACM, brute force and fast</h2>
<p>Seconds to give every pair its verdict at MoveIt's {bench['samples']:,} samples, per example world, measured while this page was
built. <strong>Brute</strong> runs the narrowphase on every sampled pair at every sample, as MoveIt and mplib do; <strong>fast</strong>
skips only answers already certain for those same samples, and must return the same ACM.</p></div>
{proof_table(bench, oracle, P)}
<p class="footnote"><strong>Same ACM</strong>: brute and fast must give every pair the same verdict and the ACM the same digest, at
seed 0 with {bench['samples']:,} samples and seeds 1–3 with {bench['extra_seeds'][0]['samples']:,}: {ok_runs} of {all_runs} runs identical.
The frozen ruler <code>tests/test_acceptance.py</code> asks the same on every example world at seeds {', '.join(map(str, rm['seeds']))},
and two mutation tests prove it can go red; with the fast, two-robot and closed-chain tests it ran during this build: <strong>{passed} of
{len(ruler['cases'])} passed</strong>. <strong>vs MoveIt</strong>: Panda against the <code>panda.srdf</code> MoveIt ships,
{oracle['panda']['agree_allowed']} of {oracle['panda']['pairs']} pairs, reasons too; UR5 against the hand-written <code>ur5.srdf</code>,
{oracle['ur5']['agree_allowed']} of {oracle['ur5']['pairs_both_name']}: the {len(counted)} pairs it disables really collide in this
URDF's meshes ({', '.join(f"{d['hits']:,}" for d in counted)} of {oracle['ur5']['samples']:,} samples). <strong>The 20k check</strong>: on
the two-UR cell, MoveIt's rule at 10,000 samples calls {len(cross['moved'])} arm × arm pairs Never that 20,000 see collide; the
default rule leaves arm × arm to runtime and allows {'nothing' if not cross['default_allows_hit_at_20k'] else len(cross['default_allows_hit_at_20k'])}
that collides at 20,000. <a href="{P}evaluation.html">How it's evaluated →</a></p>
</section>

<section class="pipeline" id="steps">
<div class="section-head"><h2>How it works, step by step</h2>
<p>The verdicts are MoveIt setup assistant's, read from its source. The speed comes from steps 5 to 7, each skipping only an
answer that is already certain; step 8 is the one departure from MoveIt.</p></div>
<ol class="stages">{stages}</ol>
<p class="more"><a href="{P}how-it-works.html">Every step with its figures, computed on the example worlds →</a></p>
</section>

<section class="quick" id="quickstart">
<div class="section-head"><h2>Quickstart</h2>
<p>The core is numpy, robot_msgs and coal. Mesh files need the <code>urdf</code> extra (trimesh); the viewer needs <code>viz</code> (viser).</p></div>
<div class="quick-code">
{code(INSTALL, "bash")}
<p class="footnote">Once the repository is public. robot_msgs comes from git first: its AllowedCollisionMatrix is in no PyPI release yet.</p>
{code(SNIPPET)}
<pre class="out"><code>{esc(cli['snippet_out'])}</code></pre>
{term(cli['acm_cmd'], cli['acm_out'])}
<p class="footnote">Both ran from a checkout of the repository while this page was built (the Panda path is relative to it); the
output is theirs. The <a href="{P}docs.html">docs</a> have the Python API, every command and the viewer.</p>
</div>
</section>

<section class="promises">
<div class="promise"><strong>Fast is brute force, exactly</strong><p>Every shortcut skips only an answer already certain for the
same samples, so fast returns brute's verdict for every pair and the same ACM, not an approximation. A frozen test, written
before fast existed, fails on any difference, and two mutation tests prove it can.</p></div>
<div class="promise"><strong>MoveIt's rules, read from its source</strong><p>Adjacent with geometry-less links bridged, Default at
the zero (or mid-limit) pose, Always above 95 %, Never, {bench['samples']:,} samples: the setup assistant's
<code>compute_default_collisions</code>. The Panda matches the SRDF MoveIt ships on {oracle['panda']['agree_allowed']} of
{oracle['panda']['pairs']} pairs.</p></div>
<div class="promise"><strong>Arm against arm is left to runtime</strong><p>Moving links of two different robots are never sampled
and never disabled: they stay Checked for the planner to test after both arms are planned. Across robots, only pairs with
something that stays put (a base, a pedestal, the scene) are pre-cleared; each robot's own pairs are judged as MoveIt does.</p></div>
</section>

<section class="cta">{MARK}<p>See <a href="{P}how-it-works.html">how it works</a>, open the <a href="{P}examples.html">{n_worlds} example
worlds</a>, read the <a href="{P}docs.html">docs</a>, or check <a href="{P}evaluation.html">whether it works</a>.</p></section>
"""


def doc_page(P: str, page: str, article: str) -> str:
    return f'<div class="doc-wrap">{sidebar(P, page)}<article class="doc">{article}</article></div>'


def how_page(ctx: dict, P: str) -> str:
    import robot_collision.urdf as urdf_mod
    from robot_collision import fast as fast_mod
    from robot_collision.analysis import classify
    import robot_collision.matrix_html as mh

    bench, data, meta = ctx["bench"], ctx["data"], ctx["meta"]
    M = P + "media/"
    cell = bench_row(bench, "ur_cell")
    fs = cell["fast_stats"]
    w = data["worlds"]["ur_cell"]
    panda = data["worlds"]["panda"]
    cross = data["cross"]
    cli = data["cli"]
    curve_html, _ = discovery_chart(data["curves"])
    groups = ", ".join(f"{g} {n}" for g, n in w["groups"].items())
    defaults = "; ".join(f"<code>{esc(a)}</code> × <code>{esc(b)}</code>" for a, b in w["default_pairs"])
    adj = {n: data["worlds"][n]["counts"]["Adjacent"] for n in WORLDS}
    swept_t = None
    t_swept, t_start = step(meta, "06-swept-all").get("t"), step(meta, "start").get("t")
    if t_swept is not None and t_start is not None:
        swept_t = max(0.0, (t_swept - t_start) / meta.get("speed", 1.0) - 0.3)
    swept_fig = ""
    if swept_t is not None and (MEDIA / "hero.mp4").exists():
        was = " " + was_note(meta, w) if was_note(meta, w) else ""
        boxes = (step(meta, "swept-all").get("state") or {}).get("swept_boxes")
        swept_fig = (f'<figure class="shot wide"><video muted playsinline controls preload="auto" src="{M}hero.mp4#t={swept_t:.1f}">'
                     f'</video><figcaption><b>Swept boxes → All</b> in the viewer, on the two-UR cell: one wireframe box per body'
                     f'{f" ({boxes} drawn)" if boxes else ""}, each the union of its {bench["samples"]:,} per-sample boxes (a frame from '
                     f'the end of the hero recording; press play to run it from there).{was}</figcaption></figure>')
    moved_n = len(cross["moved"])
    runtime_n = cross["runtime_pairs"]
    eps_mm = fast_mod.EPS * 1000
    # WHY getattr: the widget's runtime marks are its own (matrix_html.RUNTIME_*); say what it draws, in its words
    hatch, label = getattr(mh, "RUNTIME_HATCH", None), getattr(mh, "RUNTIME_LABEL", None)
    runtime_li = (f'<li><span class="vs" style="background:{hatch}"></span><b>{esc(label)}</b>: '
                  f'{esc(getattr(mh, "RUNTIME_MEANING", ""))}</li>' if hatch and label else "")
    article = f"""
<h1>How it works</h1>
<p class="lede">robot_collision gives every pair of bodies in a world MoveIt setup assistant's verdict, then turns the verdicts into
an Allowed Collision Matrix. The rules are MoveIt's; the speed comes from skipping only answers that are already certain; arm
against arm is left to the planner. Every figure on this page is computed from the code by <code>site/build_site.py</code>, most of
them on the two-UR cell (<code>ur_cell</code>).</p>

<h2 id="world"><span class="n">1</span>World in</h2>
<p>A <code>World</code> is the one input: its bodies (robot links and scene objects, each a name, a group and robot_msgs
<code>SolidPrimitive</code> / <code>Mesh</code> collision shapes, plus optional visuals), its joint names and limits, which bodies
are joined by a joint, and <b>one pure, batched FK function</b> <code>q (N, dof) → (N, B, 4, 4)</code>. Nothing else is read.
<code>world_from_urdf</code> builds one from a URDF (box, sphere, cylinder and mesh shapes; revolute, continuous, prismatic, fixed
and mimic joints), <code>world_from_description</code> from anything with <code>to_urdf_string()</code>, and your own FK works the
same way. Worlds compose: <code>prefixed</code> and <code>placed</code> copy an arm into a cell, <code>static_world</code> places
fixed objects, <code>combine</code> joins them and records which bodies belong to which independently moving robot. The two-UR
cell, as <code>robot_collision.urdf</code> builds it:</p>
{code(inspect.getsource(urdf_mod.ur_cell))}
<p class="note">{w['bodies']} bodies in {len(w['groups'])} groups ({esc(groups)}), {w['dof']} joints, {w['pairs']} pairs
(every two bodies with collision geometry).</p>
{closed_chains(data, P, meta)}

<h2 id="adjacent"><span class="n">2</span>Adjacent</h2>
<p>MoveIt setup assistant's rule (<code>computeConnectionGraph</code>): one edge per joint, fixed joints too; a link without collision
geometry connects all its neighbours to each other, repeated until nothing changes; two links with geometry that share an edge are
<b>Adjacent</b>, allowed without a single sample. That is {adj['ur_cell']} of the cell's {w['pairs']} pairs and {adj['panda']} of the
Panda's {panda['pairs']}; <code>tests/test_urdf.py</code> checks the Panda's against MoveIt's own.</p>

<h2 id="default"><span class="n">3</span>Default</h2>
<p>Each pair is posed once at the default configuration: every joint at 0, or at the middle of its limits when 0 is outside them
(<code>moveit_default</code>). A pair already touching there is allowed as <b>Default</b> and never sampled, as MoveIt does
("collision by default": a base on its pedestal). That is why the example cell's arms are turned to point along the conveyor at
q = 0: a default pose that overlapped would hide real collisions. The cell's {len(w['default_pairs'])} Default pairs: {defaults}.</p>

<h2 id="sample"><span class="n">4</span>Sample and classify</h2>
<p><code>World.sample</code> draws N configurations uniformly inside the joint limits from a seeded generator (or your own sampler),
so two methods given the same world, count and seed judge the same configurations; MoveIt's default is {bench['samples']:,}. Every
remaining pair gets its verdict from its hit count, through one function both methods call:</p>
{code(inspect.getsource(classify))}
<p>One sample set serves both Always and Never (MoveIt runs a separate 200-sample loop for Always), so both verdicts rest on the
same evidence. The verdicts:</p>
{verdict_table()}

<h2 id="swept-boxes"><span class="n">5</span>Swept boxes</h2>
<p>Brute force (<code>method="brute"</code>) runs coal's narrowphase on every sampled pair at every sample, as MoveIt and mplib do.
<code>method="fast"</code>, the default, first computes each body's world bounding box at every sample (it contains the body's shapes at
that pose) and their union: the box the body <b>sweeps</b> over all samples. If two bodies' swept boxes do not overlap (inflated by the
safety margin plus {eps_mm:.1f} mm, so a box test never calls apart what coal calls touching), the pair touches at no sample:
<b>Never</b>, with zero narrowphase calls. On the cell, <b>{fs['pairs_pruned_by_swept_boxes']} of its {cell['pairs']} pairs</b> end here.</p>
{swept_fig}

<h2 id="per-sample"><span class="n">6</span>Per-sample and oriented boxes</h2>
<p>For the pairs left, the same test runs per sample, vectorised: at a sample where the two world boxes are apart, the pair is a
certain miss. Where they overlap, each collision shape's own box, carried by the pose (an oriented box), is tested with the
separating-axis theorem; apart is again a certain miss, and for a body of several shapes (a bin of five plates) it also skips the
shape pairs that are apart. Static pairs (both bodies bitwise in the same pose at every sample) take one call for all samples. Only
what is left reaches the narrowphase, the same <code>Narrowphase</code> brute calls. On the cell: {fs['samples_pruned_by_boxes']:,}
pair-samples settled by world boxes, {fs['samples_pruned_by_obb']:,} by oriented boxes.</p>

<h2 id="early-stop"><span class="n">7</span>Early stop</h2>
<p>The verdict is a step function of the hit count (0 → Never, above 95 % or all → Always, else Checked). With the hits seen so far
as a lower bound and hits plus the samples still possible as an upper bound, a pair stops the moment both bounds give the same
verdict: a Checked pair usually ends at its first hit. Samples are visited in order, so the first hit is the true first colliding
sample, the witness the viewer shows. On the cell {fs['pairs_stopped_early']} pairs stopped early, skipping
{fs['pair_samples_skipped_by_early_stop']:,} pair-samples. Every shortcut, counted:</p>
{shortcuts(bench)}
<p class="note">Fast is {times_x(cell['speedup'])} faster than brute here ({fmt_s(cell['brute']['seconds'])} → {fmt_s(cell['fast']['seconds'])},
{cell['brute']['narrowphase_calls']:,} → {cell['fast']['narrowphase_calls']:,} narrowphase calls) with
{'identical' if cell['identical'] else '<b class=bad>DIFFERENT</b>'} verdicts: <a href="{P}evaluation.html#fast-equals-brute">how that is held</a>.</p>

<h2 id="two-robots"><span class="n">8</span>Two robots: arm against arm is left to runtime</h2>
<blockquote class="quote"><p>“{esc(ZACH_RUNTIME)}”</p><cite>Zach, 2026-11-23</cite></blockquote>
<p>With <code>cross_robot="runtime"</code>, the default, a pair of <b>moving</b> links from two different robots is left to runtime:
<b>Checked</b>, never sampled, never disabled, whatever the default pose or the samples would say. A link is moving when its pose changes across the samples; one whose pose is bitwise
the same at every sample is <b>grounded</b> (a robot's base on its pedestal, the scene). Grounded links, the scene and each robot's
own pairs are judged by sampling like any pair, so one arm is still cleared against the other's base, and both against the cell.
<code>cross_robot="sampled"</code> is MoveIt's rule: every pair sampled (<code>"checked"</code>, the rule's name for an afternoon,
still means runtime). In the cell: {w['moving']} moving links in {w['blocks']} robots, grounded links {', '.join(f'<code>{esc(g)}</code>' for g in w['grounded'])}
and the scene; <b>{runtime_n} pairs left to runtime</b>.</p>
<p><b>Why sampling would be wrong there.</b> Two independent arms meet whenever their swept volumes do, but N paired samples (both arms
posed together, sample by sample) test only N of the N × N pose combinations. MoveIt's rule run on the cell shows it:</p>
<ul>
<li><b>MoveIt's rule, 10,000 samples</b>: {cross['runtime_never_sampled_10k']} of the {runtime_n} arm × arm pairs Never.</li>
<li><b>MoveIt's rule, 20,000 samples</b> (the first 10,000 are the same poses): <b>{moved_n}</b> of those Never pairs collide.</li>
<li><b>The default rule</b>: all {runtime_n} are Checked, so none of the {moved_n} is allowed, and nothing the matrix allows at
10,000 samples is seen colliding at 20,000{'' if not cross['default_allows_hit_at_20k'] else ' <b class=bad>except: ' + esc(', '.join(cross['default_allows_hit_at_20k'])) + '</b>'}.</li>
</ul>
{cross_table(cross)}
<h3>Discovery curve: when each pair is first seen touching</h3>
<p>Each step is one pair, at the sample where it first touched (fast with MoveIt's rule over 20,000 samples, so every pair is searched;
over the first 10,000 the first hits match brute force's on {data['curves']['panda']['agree_with_brute']}/{data['curves']['panda']['total_pairs']}
Panda pairs and {data['curves']['ur_cell']['agree_with_brute']}/{data['curves']['ur_cell']['total_pairs']} cell pairs). One robot saturates
early; arm × arm keeps finding new pairs.</p>
{curve_html}

<h2 id="acm-out"><span class="n">→</span>ACM out</h2>
<p><code>analysis.acm()</code> returns a robot_msgs <code>manipulation.AllowedCollisionMatrix</code>: every analysed body is an entry,
every pair but Checked is allowed with its verdict as the SRDF reason, and <code>why</code> records how it was made (method, samples,
seed, the always fraction, the margin, the two-robot rule). <code>digest()</code> names which pairs are checked, so a planner config can
say which matrix it was built against. <code>allowed_collision_matrix_to_srdf</code> writes MoveIt's <code>&lt;disable_collisions&gt;</code>;
<code>allowed_collision_matrix_from_srdf</code> reads one back (<a href="{P}docs.html#acm">the type</a>). From the command line, run
during this build:</p>
{term(cli['acm_cmd'], cli['acm_out'])}
<pre class="out"><code>$ {"cat ur5.srdf" if cli['srdf_lines'] <= len(cli['srdf_head']) else f"head -n {len(cli['srdf_head'])} ur5.srdf"}
{esc(chr(10).join(cli['srdf_head']))}</code></pre>

<h2 id="matrix">Reading the matrix</h2>
<p>The viewer's own widget (<code>matrix_html(analysis, interactive=False)</code>) for the two-UR cell, from this build's analysis: one
cell per pair, rows and columns grouped by robot and scene and numbered along the top. <b>Hover a cell</b> for its evidence: hits, swept
boxes, and for a Never pair its closest approach over all samples (computed with the viewer's exact search). In the viewer, a click
poses the world at the pair's witness.</p>
<ul class="legend-list">
<li><span class="vs v-checked"></span><b>Checked</b>, the one saturated colour: the planner tests it.</li>{runtime_li}
<li><span class="vs v-never"></span><span class="vs v-adjacent"></span><span class="vs v-default"></span><span class="vs v-always"></span>
The four allowed verdicts, muted: Never, Adjacent, Default, Always.</li>
<li><span class="vs ring"></span>An amber ring: a Never pair whose closest approach is under {mh.NEAR_MISS_M * 1000:.0f} mm: it never touched,
but a slightly different sample set or tolerance could make it.</li>
</ul>
<div class="mcard">{w['summary']}{w['matrix']}</div>
<p class="note">More matrices, one per example world: <a href="{P}examples.html">Examples</a>.</p>

<h2 id="stock">Stock parts and prior art</h2>
{stock_table()}
<p class="note">Prior art: MoveIt setup assistant (<a href="https://moveit.picknik.ai/main/doc/examples/setup_assistant/setup_assistant_tutorial.html">tutorial</a>,
<a href="https://github.com/moveit/moveit2">source</a>: <code>compute_default_collisions.cpp</code>); mplib's <code>generate_srdf</code>
(<a href="https://github.com/haosulab/MPlib">MPlib</a>); the earlier bam_ws ports <code>pin_utils/srdf.py</code> and <code>bam_collision/acm.py</code>,
left in place as donor code.</p>
"""
    return doc_page(P, "how-it-works.html", article)


def bam_fb_evidence() -> dict:
    """docs/bam_fb-<date>.json (docs/bam_fb-<date>.py), or {} where it is missing."""
    return json.loads(BAM_FB.read_text()) if BAM_FB.exists() else {}


def acm_line(meta: dict, name: str) -> tuple[int, int] | None:
    """(checked, pairs) from the viewer's own "ACM: n of m pairs checked" line for a recorded step."""
    m = re.search(r"ACM: (\d+) of (\d+) pairs checked", summary_in(meta, name))
    return (int(m.group(1)), int(m.group(2))) if m else None


def bam_fb_figures(M: str, meta: dict, why: bool = True) -> str:
    """The BAM FB before/after: each pair in the URDF's open tree and in the closed linkage, as the viewer shows them.
    Captions read the viewer's own STATE and evidence lines (record_media.py) and docs/bam_fb-<date>.json."""
    ev = bam_fb_evidence()
    n = ev.get("samples", 10_000)
    counts = lambda acm: f"; {acm[0]} of {acm[1]} pairs checked" if acm else ""  # noqa: E731
    out = []
    for closed_img, closed_step, open_img, open_step in BAM_PAIRS:
        if not ((MEDIA / f"{closed_img}.jpg").exists() and (MEDIA / f"{open_img}.jpg").exists() and step(meta, closed_step)):
            continue
        a, b = pair_of(meta, closed_step, ("", ""))
        row = next((r for r in ev.get("open_vs_closed", []) if set(r["pair"]) == {a, b}), {})
        touched = (f"; {row['open_tree_contacts_all_samples']:,} of its {n:,} samples touch" if "open_tree_contacts_all_samples" in row else "")
        closed_touch = (f"; {row['closed_contacts_all_samples']:,} of {n:,} closed samples touch" if "closed_contacts_all_samples" in row else "")
        before = figure(M, f"{open_img}.jpg",
                        f"<b>Before: the URDF as a tree</b> (<code>bam_fb_open_tree</code>, what MoveIt samples{counts(acm_line(meta, open_step))}). "
                        f"<code>{esc(a)} × {esc(b)}</code> is <b>{esc(verdict_in(meta, open_step) or row.get('open_tree', ''))}</b>, "
                        f"{witness(meta, open_step)}{touched}.")
        after = figure(M, f"{closed_img}.jpg",
                       f"<b>After: closed by its five-bar maths</b> (<code>bam_fb</code>, six motors{counts(acm_line(meta, closed_step))}). "
                       f"The same pair is <b>{esc(verdict_in(meta, closed_step) or row.get('closed', ''))}</b>, "
                       f"{witness(meta, closed_step)}{closed_touch}.")
        note = f'<p class="note">{esc(row["why"])} (<code>docs/bam_fb-{DATE}.json</code>)</p>' if why and row.get("why") else ""
        out.append(f'<div class="grid2">{before}{after}</div>{note}')
    return "".join(out)


def closed_chains(data: dict, P: str, meta: dict) -> str:
    """The closed-chain section of "World in": the four-bar closed vs as an open tree, from this build's analyses."""
    from robot_collision import loops

    lp = data.get("loops")
    if not lp:
        return ""
    cmeta = lp["meta"]
    local = ", ".join(f"<code>{esc(n)}</code>" for n in data.get("local_only", []))
    figs = bam_fb_figures(P + "media/", meta)
    bam_txt = (f'<h4 id="bam-fb">The BAM FB arm, in the viewer</h4><p>Where bam_ws is installed, the BAM FB arm is closed the same way '
               f'(<code>bam_fb</code>: its five-bar maths as <code>expand</code>, the coupler pin as the closure; <code>bam_fb_open_tree</code> '
               f'is its URDF left as a tree). The package does not ship those '
               f'worlds, so their matrices are not on these pages; the viewer runs them there. Before and after, as the viewer shows them:</p>{figs}'
               f'<p class="note">More on the BAM FB evidence: <a href="{P}evaluation.html#linkages">Does it work? → Linkages</a>.</p>'
               if local and figs else
               f'<p class="note">Where bam_ws is installed, the BAM FB arm is closed the same way ({local}); the package does not ship '
               f'those worlds.</p>' if local else "")
    rows = "".join(f"<tr><td><code>{esc(d['a'])}</code> × <code>{esc(d['b'])}</code></td><td><b>{esc(d['closed'])}</b></td>"
                   f"<td>{esc(d['tree'])}</td></tr>" for d in lp["differ"])
    probe = cmeta.get("acceptance_probe", {})
    return f"""
<h3 id="closed-chains">Closed chains: linkages and parallel robots</h3>
<p>A URDF is a tree, so a five-bar or a delta is written with each loop cut open and its passive joints free. Sampled as a tree, the
passive links take poses the real linkage never can, the cut joint is not Adjacent, and the all-zero default pose need not be one the
linkage can take. <code>close_loops</code> (or <code>closed_world_from_urdf</code> / <code>closed_world_from_description</code>) takes the
tree World plus the robot's own loop closure, <code>expand(q) → every passive joint</code>, and gives a World over the <b>actuated
joints only</b>: FK at the closed configuration (a configuration that cannot close is an error, never a wrong pose), a sampler that keeps
only poses that close within every passive joint's limits, a default pose the linkage can take, and the cut joint's bodies Adjacent.
A closed World judges one assembly mode; another branch is a second World.</p>
<p>The synthetic four-bar (<code>four_bar</code>, a crank-rocker of boxes) closed by its analytic loop closure has {lp['closed_dof']}
actuated joint (the passive ones: {', '.join(f'<code>{esc(j)}</code>' for j in cmeta.get('passive', []))}); as an open tree
(<code>four_bar_open_tree</code>) it has {lp['tree_dof']} free joints. At {probe.get('draws', 0):,} probe draws,
{probe.get('acceptance', 0) * 100:.0f} % close within limits. Of its {lp['pairs']} pairs, the open tree gets {len(lp['differ'])} different:</p>
<div class="scroll"><table class="t"><tr><th>Pair</th><th>Closed (its loop closure)</th><th>Open tree (what MoveIt samples)</th></tr>{rows}</table></div>
<p class="note"><code>tests/test_loops.py</code> checks the closed four-bar against an independent truth computed without FK or coal
(<a href="{P}evaluation.html#fast-equals-brute">it ran during this build</a>). Tolerance {cmeta.get('tolerance_m', loops.CLOSURE_TOLERANCE) * 1e6:.0f} µm;
default pose: {esc(cmeta.get('default_q_source', ''))}.</p>
{bam_txt}"""


def examples_page(ctx: dict, P: str) -> str:
    bench, oracle, data, meta = ctx["bench"], ctx["oracle"], ctx["data"], ctx["meta"]
    M = P + "media/"
    pl = pair_of(meta, "planar-scene", ("arm_link2", "post"))
    pf = pair_of(meta, "panda-finger", ("panda_link5", "panda_leftfinger"))
    pn = pair_of(meta, "panda-never", ("panda_link2", "panda_link4"))
    ha = pair_of(meta, "pair", ("left_forearm_link", "left_bin"))
    note = was_note(meta, data["worlds"]["ur_cell"])
    was = f" {note}" if note else ""
    stills = {
        "planar_arm_scene": [figure(M, "07-planar-scene.jpg", f"The viewer on <code>planar_arm_scene</code>: <code>{esc(pl[0])} × "
                                                             f"{esc(pl[1])}</code>, {esc(verdict_in(meta, 'planar-scene') or 'Checked')}, "
                                                             f"{witness(meta, 'planar-scene')}.")],
        "panda": [figure(M, "05-panda-finger.jpg", f"<b>Geometry → Both</b>, the finger pair <code>{esc(pf[0])} × {esc(pf[1])}</code> "
                                                  f"({esc(verdict_in(meta, 'panda-finger') or 'Checked')}), {witness(meta, 'panda-finger')}: "
                                                  "the finger's boxes inside the link-5 mesh."),
                  figure(M, "06-panda-never.jpg", f"A {esc(verdict_in(meta, 'panda-never') or 'Never')} pair, <code>{esc(pn[0])} × "
                                                 f"{esc(pn[1])}</code>, {witness(meta, 'panda-never')}.")],
        "ur_cell": [figure(M, "hero-poster.jpg", f"<code>{esc(ha[0])} × {esc(ha[1])}</code>, {esc(verdict_in(meta, 'pair') or 'Checked')} "
                                                 f"and sampled (the bin never moves), {witness(meta, 'pair')}; a frame of the hero "
                                                 "recording, the matrix in its floating window." + was),
                    figure(M, "09-ur-evidence.jpg", f"The same pair in the window's <b>Evidence</b> tab: "
                                                    f"{esc(' '.join(ln for ln in step(meta, 'ur-evidence').get('detail', []) if ln.startswith('Exact')))}")],
    }
    moveit = {"panda": f"{oracle['panda']['agree_allowed']}/{oracle['panda']['pairs']} pairs agree with MoveIt's <code>panda.srdf</code>",
              "ur5": f"{oracle['ur5']['agree_allowed']}/{oracle['ur5']['pairs_both_name']} pairs agree with the hand-written <code>ur5.srdf</code>"}
    chips = "".join(f'<a href="#{n}">{esc(title(n))}</a>' for n in WORLDS)
    cards = []
    for name in WORLDS:
        w = data["worlds"][name]
        r = bench_row(bench, name)
        c = w["counts"]
        facts = [("Bodies · joints · pairs", f"{w['bodies']} · {w['dof']} · {w['pairs']}"),
                 ("Checked / allowed", f"<b>{c['Checked']}</b> / {w['pairs'] - c['Checked']}"),
                 ("Verdicts", " · ".join(f"{v} {c[v]}" for v in ("Never", "Adjacent", "Default", "Always"))),
                 ("Brute → fast", f"{fmt_s(r['brute']['seconds'])} → <b>{fmt_s(r['fast']['seconds'])}</b> ({times_x(r['speedup'])}), "
                                  f"{'identical' if r['identical'] else '<b class=bad>NOT identical</b>'}")]
        if w["runtime"]:
            facts.append(("Left to runtime", f"{w['runtime']} arm × arm pairs (moving links of {w['blocks']} robots)"))
        if w["closest_never_mm"] is not None:
            facts.append(("Closest Never pair", f"{w['closest_never_mm']:.1f} mm"))
        if name in moveit:
            facts.append(("vs MoveIt", moveit[name]))
        dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in facts)
        cards.append(f"""<article class="ex" id="{name}">
<div class="ex-head"><h2>{esc(title(name))} <code>{esc(name)}</code></h2><p>{esc(w['doc'])}</p></div>
<div class="ex-body"><div class="ex-info"><dl class="facts">{dl}</dl>
{code(f"python -m robot_collision view {name}", "bash")}
{''.join(stills.get(name, []))}</div>
<div class="mcard">{w['summary']}{w['matrix']}</div></div></article>""")
    return f"""<main class="wide">
<h1>Examples</h1>
<p class="lede">The {len(WORLDS)} example worlds that ship with the package (<code>python -m robot_collision examples</code>). The frozen ruler holds
every one of them to fast == brute. Each matrix is this build's analysis at {bench['samples']:,} samples, seed 0; hover a cell for its evidence.
To open one in the viewer from a checkout today: <code>{esc(LOCAL_VIEW)} &lt;name&gt;</code>.</p>
<nav class="chips" aria-label="Example worlds">{chips}</nav>
{''.join(cards)}
</main>"""


def docs_page(ctx: dict, P: str) -> str:
    data, meta = ctx["data"], ctx["meta"]
    M = P + "media/"
    cli = data["cli"]
    api_md = re.split(r"\*\*What comes out", readme_section("API"))[0]
    import robot_collision.viewer as viewer_mod

    # WHY the module docstring, not README's section: it is kept with the viewer's code (the layout changed on 6ba2829)
    viewer_md = (viewer_mod.__doc__ or "").split("\n", 1)[1]
    note = was_note(meta, data["worlds"]["ur_cell"])
    newer = f" The stills: {note}" if note else ""
    ha = pair_of(meta, "pair", ("left_forearm_link", "left_bin"))
    nar = step(meta, "narrow")
    nar_fit = (f" (page {nar['scroll_width']} px wide in a {nar['inner_width']} px window: no sideways scroll)"
               if nar.get("scroll_width") and nar.get("inner_width") and nar["scroll_width"] <= nar["inner_width"] else "")
    helps = "".join(f'<h3 id="cli-{sub}"><code>{sub}</code></h3>{term(f"python -m robot_collision {sub} --help", cli["help"][sub])}'
                    for sub in ("acm", "view", "bench", "examples"))
    article = f"""
<h1>Docs</h1>
<p class="lede">Use it: install, the Python API, the command line, the ACM type and the viewer. Every output on this page was produced by
running the command shown while the page was built.</p>

<h2 id="quickstart">Quickstart</h2>
<p>Once the repository is public (Source: coming soon):</p>
{code(INSTALL, "bash")}
<p class="note">robot_msgs comes from git first: its <code>AllowedCollisionMatrix</code> is in no PyPI release yet. The <code>viz</code> extra
(the viewer) needs <code>viser-3d-viewer</code>, which is not published yet; from a checkout today:
<code>{esc(LOCAL_VIEW)} ur_cell</code>.</p>
<p>A robot description in, the ACM out (run from a checkout; the Panda path is relative to it):</p>
{code(SNIPPET)}
<pre class="out"><code>{esc(cli['snippet_out'])}</code></pre>
<p>The same from the command line, with the MoveIt SRDF written out:</p>
{term(cli['acm_cmd'], cli['acm_out'])}
<pre class="out"><code>$ {"cat ur5.srdf" if cli['srdf_lines'] <= len(cli['srdf_head']) else f"head -n {len(cli['srdf_head'])} ur5.srdf"}
{esc(chr(10).join(cli['srdf_head']))}</code></pre>

<h2 id="api">Python API</h2>
<div class="prose">{md(api_md)}</div>
<p><b>Two robots</b>: <code>analyze(..., cross_robot="runtime")</code>, the default, leaves the moving links of two different robots to
runtime (Checked, never sampled); <code>cross_robot="sampled"</code> is MoveIt's rule. <a href="{P}how-it-works.html#two-robots">Why</a>.</p>
<h3>Reference</h3>
<p class="note">Signatures and first lines read from the code at <code>{esc(ctx['sha'])}</code>.</p>
{api_reference()}

<h2 id="cli">Command line</h2>
{term("python -m robot_collision --help", cli['help']['top'])}
{term("python -m robot_collision examples", cli['examples_out'])}
{term(cli['bench_cmd'], cli['bench_out'])}
{helps}

<h2 id="acm">The ACM type</h2>
<p>The output is a robot_msgs type, so any package that speaks robot_msgs can read it without importing robot_collision.</p>
{acm_reference()}

<h2 id="viewer">The viewer</h2>
<div class="prose">{md(viewer_md)}</div>
<p class="note">From <code>robot_collision/viewer.py</code>'s docstring at <code>{esc(ctx['sha'])}</code>.</p>
<p>From a checkout today: <code>{esc(LOCAL_VIEW)} ur_cell</code>. It prints a URL; open it in a browser.</p>
<div class="grid2">
{figure(M, "09-ur-evidence.jpg", f"The floating window's <b>Evidence</b> tab, on <code>{esc(ha[0])} × {esc(ha[1])}</code>: its verdict, how the fast "
                                 f"method settled it, the exact count over all samples and the pose shown, {witness(meta, 'ur-evidence')}.")}
{figure(M, "10-ur-legend.jpg", "The <b>Legend</b> tab: each verdict's colour, meaning and count on this world, the hatch for pairs left to "
                               "runtime, the amber ring and the dot; then what a click does.")}
{figure(M, "05-panda-finger.jpg", f"Panda, <b>Geometry → Both</b>: a finger pair, {witness(meta, 'panda-finger')}.")}
{figure(M, "06-panda-never.jpg", f"A Never pair, {witness(meta, 'panda-never')}.")}
{figure(M, "07-planar-scene.jpg", f"<code>planar_arm_scene</code>: the arm against the post it can hit, {witness(meta, 'planar-scene')}.")}
{figure(M, "08-narrow-900.jpg", f"<code>--matrix docked</code> at 900 px: the matrix inside the control panel, its cells "
                                f"scaled to the panel's width{nar_fit}.", cls="shot narrow")}
</div>
<p class="note">The hero recording as a GIF: <a href="{M}hero.gif">hero.gif</a>.{newer}</p>
"""
    return doc_page(P, "docs.html", article)


def linkages_section(data: dict, meta: dict, P: str) -> str:
    """Does it work? for linkages: the four-bar against its independent truth (tests/test_loops.py, run in this build)
    and the BAM FB arm's dated evidence (docs/bam_fb-<date>.json), with the viewer's before/after."""
    lp = data.get("loops")
    ev = bam_fb_evidence()
    if not lp and not ev:
        return ""
    loops_cases = [c for c in data["ruler"]["cases"] if c["file"] == "tests/test_loops.py"]
    ok = sum(c["outcome"] == "passed" for c in loops_cases)
    items = []
    if lp:
        items.append(f"<li><b>The four-bar</b> (<code>four_bar</code>): <code>tests/test_loops.py</code> holds its verdicts to an "
                     f"independent truth computed without FK or coal; in this build <b>{ok} of {len(loops_cases)}</b> of its tests passed. "
                     f"Sampled as an open tree, the same URDF gets {len(lp['differ'])} of its {lp['pairs']} pairs wrong "
                     f"(<a href=\"{P}how-it-works.html#closed-chains\">the table</a>).</li>")
    figs = ""
    if ev:
        pin = ev["oracles"]["pinocchio"]
        vc = ev["verdict_counts"]
        n = ev["samples"]
        fmt = lambda c: " · ".join(f"{v} {c[v]}" for v in ("Checked", "Never", "Adjacent", "Default", "Always"))  # noqa: E731
        same = ev.get("identical_fast_brute", {})
        items.append(
            f"<li><b>The BAM FB arm</b> (<code>docs/bam_fb-{DATE}.json</code>, where bam_ws is installed): the coupler pin closes to "
            f"<b>{pin['pin_gap_in_plane_m']['max'] * 1e9:.0f} nm</b> in the plane at worst over {pin['configurations']:,} configurations, "
            f"checked against {esc(pin['oracle'].split(' (')[0])}; the end effector agrees with it to {pin['ee_link_vs_ours']['position_m']:.0e} m. "
            f"{ev['sampler']['analysis_10000']['acceptance'] * 100:.0f} % of uniform motor draws close within the passive joints' limits. "
            f"Fast == brute on the closed world and on the open tree: {'yes, both' if same.get('closed') and same.get('open_tree') else '<b class=bad>NO</b>'}.</li>")
        rows = "".join(
            f"<tr><td><code>{esc(r['pair'][0])}</code> × <code>{esc(r['pair'][1])}</code></td>"
            f"<td>{esc(r['open_tree'])} ({r['open_tree_contacts_all_samples']:,} of {n:,} touch)</td>"
            f"<td><b>{esc(r['closed'])}</b> ({r['closed_contacts_all_samples']:,} of {n:,} touch)</td><td>{esc(r['why'])}</td></tr>"
            for r in ev.get("open_vs_closed", []))
        live = acm_line(meta, BAM_PAIRS[0][1])
        fresh = ""
        if live:
            agree = live == (vc["closed"]["Checked"], sum(vc["closed"].values()))
            fresh = (f'<p class="note">The viewer, recording the stills below from today\'s code, printed "{live[0]} of {live[1]} pairs '
                     f'checked" for the closed arm: {"the same as" if agree else "<b class=bad>NOT</b> the same as"} the evidence file.</p>')
        figs = (f'<div class="scroll"><table class="t"><tr><th>Pair</th><th>Open tree (what MoveIt samples)</th><th>Closed</th><th>Why</th></tr>'
                f'{rows}</table></div><p class="note">Every pair, open tree: {fmt(vc["open_tree"])}; closed: {fmt(vc["closed"])} '
                f'({n:,} samples, seed {ev["seed"]}).</p>{fresh}{bam_fb_figures(P + "media/", meta, why=False)}')
    return (f'<h2 id="linkages">Linkages</h2><p>Does closing the loop change the matrix, and is the closed linkage the real one? A URDF '
            f'writes a five-bar or a delta as a tree, so the answer is held against things computed another way:</p>'
            f'<ul>{"".join(items)}</ul>{figs}')


def evaluation_page(ctx: dict, P: str) -> str:
    bench, oracle, data = ctx["bench"], ctx["oracle"], ctx["data"]
    ruler, rm = data["ruler"], ctx["ruler_meta"]
    cross = data["cross"]
    suff = {s["world"]: s for s in bench["sufficiency"]}
    host = bench["host"]
    by_file: dict[str, list] = {}
    for c in ruler["cases"]:
        by_file.setdefault(c["file"], []).append(c)
    per_file = " · ".join(f"<code>{esc(f)}</code> {sum(c['outcome'] == 'passed' for c in cs)}/{len(cs)}" for f, cs in by_file.items())
    failed = [c for c in ruler["cases"] if c["outcome"] != "passed"]
    case_rows = "".join(f"<tr><td><code>{esc(c['file'])}</code></td><td><code>{esc(c['name'])}</code></td>"
                        f"<td>{'<span class=ok>passed</span>' if c['outcome'] == 'passed' else '<b class=bad>' + esc(c['outcome']) + '</b>'}</td></tr>"
                        for c in ruler["cases"])
    mutations = "".join(f"<li><code>{esc(name)}</code> (<code>{esc(path)}</code>): {esc(doc)}</li>" for name, (path, doc) in rm["mutations"].items())
    commits = "".join(f"<li><code>{esc(c)}</code></li>" for c in rm["commits"])
    srow = []
    for name in SUFFICIENCY:
        s = suff[name]
        q = s["first_hit_quantiles"]
        rare = s.get("rarest_checked")
        rare_txt = (f"<code>{esc(rare['a'])}</code> × <code>{esc(rare['b'])}</code>: first hit at sample "
                    f"{rare['first_hit']:,}, {rare['hits']} hits" if rare else "–")
        srow.append(f"<tr><td><code>{name}</code></td><td class=r>{s['checked_pairs']}</td>"
                    f"<td class=r>{q.get('50', '–')} / {q.get('90', '–')} / {q.get('99', '–')} / {q.get('100', '–')}</td>"
                    f"<td class=r>{s['checked_first_seen_after_half']}</td><td class=r>{s['checked_with_at_most_10_hits']}</td>"
                    f"<td>{rare_txt}</td><td class=r>{len(s['doubled']['verdicts_moved'])}</td></tr>")
    nv = suff["ur_cell"]["never"]
    lp = data.get("loops")
    loops_txt = (f" (the four-bar as an open tree differs from the closed one on {len(lp['differ'])} of its {lp['pairs']} pairs)" if lp else "")
    cell_w = data["worlds"]["ur_cell"]
    article = f"""
<h1>Does it work?</h1>
<p class="lede">Four questions, each answered by evidence this build runs or reads: is fast the same as brute, and faster? Does it agree
with MoveIt's own files? Are {bench['samples']:,} samples enough? Is a closed linkage judged as the real one? Then what it does not do.</p>

<h2 id="bench">Benchmark</h2>
<p>Brute vs fast on every example world at {bench['samples']:,} samples, seed {bench['seed']}, measured while this page was built
(<code>cli.run_bench</code>, the same function as <code>python -m robot_collision bench</code> and <code>docs/bench.py</code>).</p>
{bench_chart(bench)}
{bench_table(bench)}
<p class="note">Wall time on a shared, loaded workstation (nice {host['nice']}, CPUs {esc(','.join(map(str, host['cpus'])))}; Python
{esc(host['python'])}, numpy {esc(host['numpy'])}). "Narrowphase calls" counts shape-pair calls (a bin is five boxes), so a pair-sample can
cost several.</p>

<h2 id="fast-equals-brute">Fast == brute</h2>
<p><b>The ruler.</b> <code>{RULER[0]}</code> is frozen: written before the fast method existed, {rm['edited']}. On every registered example world at seeds {', '.join(map(str, rm['seeds']))} and {rm['samples']:,} samples it requires the same
samples, the same pairs, no verdict differing, the same ACM digest and reasons and the same default hits, and fewer narrowphase calls
wherever brute makes 1,000 or more. Its history:</p>
<ul class="refs">{commits}</ul>
<p><b>It can go red.</b> A ruler that cannot fail proves nothing:</p>
<ul>{mutations}</ul>
<p><b>This build ran it</b>, with the fast, two-robot and closed-chain tests (<code>{esc(ruler['cmd'])}</code>): <b>{len(ruler['cases']) - len(failed)} of
{len(ruler['cases'])} passed</b> ({per_file}){'' if not failed else '; <b class=bad>FAILED: ' + esc(', '.join(c['name'] for c in failed)) + '</b>'}.</p>
<details class="fold"><summary>Every test and its outcome</summary><div class="scroll"><table class="t"><tr><th>File</th><th>Test</th><th>Outcome</th></tr>{case_rows}</table></div></details>
<p><b>The benchmark's runs</b>: verdicts and ACM digest, brute vs fast, per world and seed.</p>
{seeds_table(bench)}

<h2 id="moveit">vs MoveIt</h2>
{oracle_section(oracle, ctx['oracle_fresh'])}

<h2 id="sampling">Are {bench['samples']:,} samples enough?</h2>
<p>For each Checked pair, the sample at which it was first seen touching and how many samples touch it (brute's exact counts), then the
same world at {suff['ur_cell']['doubled']['samples']:,} samples (the first {bench['samples']:,} are the same configurations) and which
verdicts move (<code>docs/bench.py</code>'s measure, run during this build, with the
{sum(suff[n].get('runtime_pairs', 0) for n in SUFFICIENCY)} pairs left to runtime set aside: they are never sampled).</p>
<div class="scroll"><table class="t"><tr><th>World</th><th class=r>Checked</th><th class=r>First hit: median / 90 % / 99 % / last</th>
<th class=r>First seen after {bench['samples'] // 2:,}</th><th class=r>≤ 10 hits</th><th>Rarest Checked</th>
<th class=r>Moved at {suff['ur_cell']['doubled']['samples']:,}</th></tr>{''.join(srow)}</table></div>
<p>Under the default rule, doubling the samples moves {sum(len(suff[n]['doubled']['verdicts_moved']) for n in SUFFICIENCY)} verdicts on these
worlds. Under MoveIt's rule it moves {len(cross['moved'])} on the cell, all arm × arm: the reason those pairs are
<a href="{P}how-it-works.html#two-robots">left to runtime</a>, where the discovery curve is.</p>

{linkages_section(data, ctx['meta'], P)}

<h2 id="limits">Limits</h2>
<ul class="limits">
<li><b>Arm against arm is not pre-cleared.</b> By design, the {cross['runtime_pairs']} pairs of the two arms' moving links in the cell are
left to the planner at runtime; the matrix does nothing to shorten that check.</li>
<li><b>Never is sampling evidence, not proof.</b> Within one robot, against the scene, and against another robot's grounded links, Never
means no touch in {bench['samples']:,} samples: MoveIt's rule. In the cell, {nv['far_apart']} of the {cell_w['counts']['Never']} Never pairs
also have their swept boxes apart (proven by geometry); the other {nv['by_sampling_same_group'] + nv['by_sampling_cross_group']} rest on
sampling alone ({nv['by_sampling_same_group']} within one arm or the scene, {nv['by_sampling_cross_group']} between an arm and the scene or the
other arm's grounded links).</li>
<li><b>A linkage needs its own loop closure.</b> A URDF is a tree: without the robot's <code>expand</code>, a five-bar or a delta is
sampled as an open tree, and that gets it wrong{loops_txt}. A closed World judges one assembly mode; another branch is a second World
(<a href="{P}how-it-works.html#closed-chains">closed chains</a>).</li>
<li><b>The viewer's layout is a prototype.</b> The matrix floats in its own viser window by default or docks in the control panel;
a temporary bottom-right switch picks one (the browser remembers it) until one layout is chosen.</li>
<li><b>No <code>.dae</code> visuals.</b> The vendored UR5 and Panda fixtures ship collision meshes only; their visual <code>.dae</code> files
(16 MB, and reading them needs pycollada) were left out, so the viewer draws those links with their collision meshes
(<code>world.meta["visual_fallback"]</code> says which).</li>
<li><b>Times are wall time on a loaded machine.</b> The speed-ups are ratios from one run each; the verdicts, not the seconds, are the contract.</li>
</ul>
"""
    return doc_page(P, "evaluation.html", article)


def report_handoff() -> str:
    if HANDOFF.exists():
        return f'<section class="handoff" id="handoff">{md(HANDOFF.read_text())}</section>'
    return ('<section class="handoff placeholder" id="handoff"><h3>Handoff</h3><p>The dispatcher\'s handoff '
            f'(<code>docs/handoff-{DATE}.md</code>) is not written yet; rebuild with <code>--report</code> once it is.</p></section>')


PAGES = {  # file -> (nav key, title, description, evidence named in the footer)
    "index.html": ("", "robot_collision", "A robot description in, a valid MoveIt-style Allowed Collision Matrix out: fast, proved equal to brute force, with a viewer that shows why each pair got its verdict.", [f"docs/oracle-{DATE}.json"]),
    "how-it-works.html": ("how", "How it works · robot_collision", "Every step from a robot description to an Allowed Collision Matrix, with figures computed from the code.", [f"docs/bam_fb-{DATE}.json"]),
    "examples.html": ("examples", "Examples · robot_collision", "Six example worlds, each with its collision matrix, counts and viewer command.", [f"docs/oracle-{DATE}.json"]),
    "docs.html": ("docs", "Docs · robot_collision", "Install, the Python API, the command line, the ACM type and the viewer.", []),
    "evaluation.html": ("evaluation", "Does it work? · robot_collision", "Benchmark, fast == brute, agreement with MoveIt's own SRDFs, sampling sufficiency, linkages and limits.", [f"docs/oracle-{DATE}.json", f"docs/bam_fb-{DATE}.json"]),
}


def build(report: bool, recompute: bool, encode: bool) -> list[Path]:
    if encode or not (MEDIA / "hero.mp4").exists():
        encode_media()
    global WORLDS
    data = computed(recompute)
    WORLDS = tuple(data["order"])
    oracle = json.loads(ORACLE.read_text())
    ctx = {"data": data, "bench": data["bench"], "oracle": oracle, "meta": media_meta(), "sha": code_sha(),
           "built": dt.datetime.now().isoformat(sep=" ", timespec="minutes"), "ruler_meta": ruler_meta(),
           "oracle_fresh": oracle_check(oracle, data)}
    written = []
    if not report or not all((SITE / f).exists() for f in PAGES):
        bodies = {"index.html": f'<main class="pt-landing" id="top">{landing(ctx, "")}</main>',
                  "how-it-works.html": how_page(ctx, ""), "examples.html": examples_page(ctx, ""),
                  "docs.html": docs_page(ctx, ""), "evaluation.html": evaluation_page(ctx, "")}
        for name, body in bodies.items():
            key, title, desc, evidence = PAGES[name]
            written.append(write(SITE / name, shell(title=title, description=desc, main=body, active=key, P="", ctx=ctx, evidence=evidence)))
    if report:
        main = f'<main class="pt-landing" id="top">{report_handoff()}{landing(ctx, "../site/")}</main>'
        written.append(write(REPORT, shell(title="robot_collision review", description=PAGES["index.html"][2], main=main, active="",
                                           P="../site/", ctx=ctx, evidence=[f"docs/oracle-{DATE}.json", f"docs/handoff-{DATE}.md"])))
    cross = data["cross"]
    print(json.dumps({"pages": {str(p): p.stat().st_size for p in written}, "timings": data.get("timings"),
                      "moved": [(m["a"], m["b"], m["first_hit_20k"]) for m in cross["moved"]],
                      "runtime_pairs": cross["runtime_pairs"], "ruler": data["ruler"]["summary"],
                      "oracle_fresh": ctx["oracle_fresh"], "media_before_rule": ctx["meta"].get("before_rule")}, indent=1))
    return written


def write(path: Path, page: str) -> Path:
    leftover = re.findall(r"@@[A-Z_]+@@", page)
    if leftover:
        raise SystemExit(f"{path.name}: unfilled placeholders {leftover}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    return path


# Copied from pidtuna-website @ 28c1f9b: site/.vitepress/theme/style.css "1 · Yellowfin" (tokens, light and dark exactly as
# pidtuna's) + components/Landing.vue's scoped rules, same --pt-* names, so a re-sync is a paste. Additions below them: the
# nav bar (VitePress' own, re-made), the doc layout and sidebar (VitePress' docs layout, re-made), and robot_collision's figures.
PT_CSS = r"""
:root{--pt-font-base:'Inter',ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;--pt-font-display:'Space Grotesk','Inter',ui-sans-serif,system-ui,sans-serif;--pt-font-mono:'JetBrains Mono',ui-monospace,'SFMono-Regular',Menlo,monospace;
--pt-bg:#ffffff;--pt-bg-soft:#f2f6fa;--pt-bg-deep:#0a1f33;--pt-on-deep:#e8f0f8;--pt-text:#0b1b2b;--pt-text-2:#3d5166;--pt-text-3:#6b7d90;--pt-line:#d9e2ec;
--pt-brand:#0f4c81;--pt-brand-2:#1763a6;--pt-brand-soft:rgba(15,76,129,.1);--pt-accent:#c98a00;--pt-accent-soft:rgba(229,165,0,.16);
--pt-rung-factory:#8c98a6;--pt-rung-analytic:#2f7fd8;--pt-rung-tuned:#d99500;--pt-rung-oracle:#7c3aed;--pt-warn:#d6402b;
--pt-radius:14px;--pt-radius-sm:8px;--pt-border-w:1px;--pt-shadow:0 1px 2px rgba(10,31,51,.06),0 8px 24px rgba(10,31,51,.06);
--pt-display-weight:700;--pt-display-tracking:-0.025em;--pt-logo-body:#0f4c81;--pt-logo-belly:#c9d6e3;--pt-logo-fin:#f0ad00;
--c-kw:#7c2fa8;--c-str:#2a7a2a;--c-num:#b35c00;--c-com:#6b7d90;--c-fn:#1763a6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--pt-bg:#07131f;--pt-bg-soft:#0c1d2e;--pt-bg-deep:#040c15;--pt-text:#e6edf5;--pt-text-2:#a9b8c8;--pt-text-3:#7a8b9c;--pt-line:#1b3046;
--pt-brand:#5fb0ff;--pt-brand-2:#8cc6ff;--pt-brand-soft:rgba(95,176,255,.14);--pt-accent:#ffc21a;--pt-accent-soft:rgba(255,194,26,.14);
--pt-rung-factory:#7b8794;--pt-rung-analytic:#5fa8ff;--pt-rung-tuned:#ffc21a;--pt-rung-oracle:#b38cff;--pt-warn:#ff6b57;
--pt-shadow:0 1px 2px rgba(0,0,0,.3),0 8px 24px rgba(0,0,0,.25);--pt-logo-body:#3d8fe0;--pt-logo-belly:#c9d6e3;--pt-logo-fin:#ffc21a;
--c-kw:#c792ea;--c-str:#9ece6a;--c-num:#ff9e64;--c-com:#7a8b9c;--c-fn:#8cc6ff}}
:root[data-theme="dark"]{--pt-bg:#07131f;--pt-bg-soft:#0c1d2e;--pt-bg-deep:#040c15;--pt-text:#e6edf5;--pt-text-2:#a9b8c8;--pt-text-3:#7a8b9c;--pt-line:#1b3046;
--pt-brand:#5fb0ff;--pt-brand-2:#8cc6ff;--pt-brand-soft:rgba(95,176,255,.14);--pt-accent:#ffc21a;--pt-accent-soft:rgba(255,194,26,.14);
--pt-rung-factory:#7b8794;--pt-rung-analytic:#5fa8ff;--pt-rung-tuned:#ffc21a;--pt-rung-oracle:#b38cff;--pt-warn:#ff6b57;
--pt-shadow:0 1px 2px rgba(0,0,0,.3),0 8px 24px rgba(0,0,0,.25);--pt-logo-body:#3d8fe0;--pt-logo-belly:#c9d6e3;--pt-logo-fin:#ffc21a;
--c-kw:#c792ea;--c-str:#9ece6a;--c-num:#ff9e64;--c-com:#7a8b9c;--c-fn:#8cc6ff}
*{box-sizing:border-box}
html{overflow-x:hidden;scroll-padding-top:80px}
body{margin:0;background:var(--pt-bg);color:var(--pt-text);font:16px/1.6 var(--pt-font-base);overflow-x:hidden;-webkit-font-smoothing:antialiased}
a{color:var(--pt-brand)}
h1,h2{font-family:var(--pt-font-display);font-weight:var(--pt-display-weight);letter-spacing:var(--pt-display-tracking);line-height:1.05;margin:0}
/* nav: VitePress' bar */
.nav{position:sticky;top:0;z-index:10;background:var(--pt-bg);border-bottom:1px solid var(--pt-line)}
.nav-in{max-width:1376px;margin:0 auto;min-height:64px;padding:0 32px;display:flex;align-items:center;gap:24px}
.brand{display:flex;align-items:center;gap:10px;color:var(--pt-text);text-decoration:none;font-weight:700;font-size:16px;letter-spacing:-.01em}
.brand .mark{width:30px;height:auto}
.nav-links{margin-left:auto;display:flex;align-items:center;gap:24px}
.nav-links a{color:var(--pt-text);text-decoration:none;font-size:14px;font-weight:500;white-space:nowrap}
.nav-links a:hover,.nav-links a.on{color:var(--pt-brand)}
.nav-links .soon{color:var(--pt-text-3);font-size:14px;white-space:nowrap}
.theme{margin-left:8px;width:40px;height:22px;border-radius:11px;border:1px solid var(--pt-line);background:var(--pt-bg-soft);cursor:pointer;position:relative;padding:0;flex:none}
.theme::after{content:"";position:absolute;top:2px;left:2px;width:16px;height:16px;border-radius:50%;background:var(--pt-bg);box-shadow:0 1px 2px rgba(0,0,0,.2);transition:transform .2s}
.is-dark .theme::after{transform:translateX(18px)}
/* landing (Landing.vue) */
.pt-landing{--gap:clamp(48px,7vw,96px);max-width:1180px;margin:0 auto;padding:24px 24px 96px}
.pt-landing section{margin-top:var(--gap)}
.pt-landing section.hero{margin-top:clamp(16px,4vw,48px)}
.section-head{max-width:760px;margin-bottom:24px}
.section-head h2{font-size:clamp(26px,3.4vw,38px)}
.section-head p{margin:10px 0 0;color:var(--pt-text-2);font-size:16px;line-height:1.6}
.hero{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);gap:clamp(24px,4vw,56px);align-items:center}
.eyebrow{margin:0 0 14px;color:var(--pt-accent);font-size:13px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
.tin-label{display:inline-block;margin-bottom:14px;padding:4px 12px;background:var(--pt-brand);color:var(--pt-bg);font-size:11.5px;font-weight:800;letter-spacing:.12em;text-transform:uppercase;border-radius:3px}
/* WHY this size: robot_collision is 15 characters; at pidtuna's 92px it wraps in the hero's copy column */
.wordmark{display:flex;align-items:center;gap:12px;font-size:clamp(28px,3.25vw,48px);min-width:0;white-space:nowrap}
.wordmark .mark{width:1.05em;height:auto;flex:none}
.wordmark .word{min-width:0}
.cursor{color:var(--pt-accent);margin-left:-10px;animation:blink 1.1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
@media (prefers-reduced-motion:reduce){.cursor{animation:none}}
.lead{margin:22px 0 0;font-size:clamp(19px,2vw,23px);line-height:1.45;font-weight:600}
.sub{margin:14px 0 0;color:var(--pt-text-2);font-size:16px;line-height:1.6}
.actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:28px}
.btn{display:inline-flex;align-items:center;padding:10px 18px;border:var(--pt-border-w) solid var(--pt-line);border-radius:var(--pt-radius-sm);color:var(--pt-text);font-weight:600;font-size:15px;text-decoration:none;transition:background .15s,border-color .15s}
.btn:hover{border-color:var(--pt-brand)}
.btn.primary{background:var(--pt-brand);border-color:var(--pt-brand);color:var(--pt-bg)}
.btn.primary:hover{background:var(--pt-brand-2)}
.btn.ghost{border-color:transparent;color:var(--pt-text-2)}
.btn.soon{cursor:default;font-weight:500}
.btn.soon:hover{border-color:transparent}
/* 1 · Yellowfin: the deep-ocean hero panel; the CH1/CH2 readout is Scope's, kept for its numbers */
.hero-stage{position:relative;min-width:0;padding:38px 14px 14px;border-radius:calc(var(--pt-radius) + 6px);background:radial-gradient(120% 90% at 85% 0%,rgba(255,194,26,.12),transparent 55%),linear-gradient(160deg,#0f4c81 0%,#0a1f33 70%);box-shadow:var(--pt-shadow)}
.hero-stage video{display:block;width:100%;height:auto;aspect-ratio:16/10;border-radius:var(--pt-radius-sm);background:#000}
.scope-readout{position:absolute;top:11px;left:16px;right:16px;display:flex;justify-content:space-between;gap:10px;font:12px/1.2 var(--pt-font-mono);white-space:nowrap}
.scope-readout .ch1{color:#b8c6d4}.scope-readout .ch2{color:#ffc21a;font-weight:600}.scope-readout .mid{color:rgba(232,240,248,.55);overflow:hidden;text-overflow:ellipsis}
.hero-stage .caption{color:rgba(232,240,248,.72);margin:10px 2px 0;font-size:13px;line-height:1.5}
.hero-stage .caption a{color:#ffc21a}
.hero-stage .caption code{background:rgba(255,255,255,.08);color:#e8f0f8}
.hero-stage .caption .was{display:block;margin-top:6px;color:rgba(255,194,26,.85)}
/* proof table */
.table{border:var(--pt-border-w) solid var(--pt-line);border-radius:var(--pt-radius);overflow:hidden}
.tr{display:grid;grid-template-columns:minmax(170px,1.5fr) 76px 76px 86px 92px 84px minmax(120px,1.5fr);gap:12px;align-items:center;padding:11px 16px;border-top:1px solid var(--pt-line);color:var(--pt-text);text-decoration:none}
a.tr:hover{background:var(--pt-bg-soft)}
.tr.head{border-top:0;background:var(--pt-bg-soft);color:var(--pt-text-3);font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
.tr.head>span{white-space:nowrap}.tr.head .short{display:none}
.tr.head .bars{display:block;height:auto;letter-spacing:.02em;text-transform:none;font-weight:600}
.tr.head .k{display:inline-block;width:10px;height:5px;border-radius:3px;margin:0 3px 1px 6px}
.k.brute,.b.brute{background:var(--pt-rung-factory)}.k.fast,.b.fast{background:var(--pt-rung-tuned)}
.name strong{display:block;font-size:15px}
.name small{color:var(--pt-text-3);font-size:12px}
.num{text-align:right;font-family:var(--pt-font-mono);font-variant-numeric:tabular-nums;font-size:14px}
.tr.head .num{font-family:var(--pt-font-base)}
.num.brute{color:var(--pt-text-3)}.num.fast{font-weight:700}.num.speed{color:var(--pt-text-2)}
.verdict{font-family:var(--pt-font-mono);font-size:13px;font-weight:700}
.tr.head .verdict{font-family:var(--pt-font-base);font-size:12px}
.verdict small{margin-left:4px;color:var(--pt-text-3);font-weight:400}
.verdict[data-pass='yes']{color:var(--pt-brand)}.verdict[data-pass='no']{color:var(--pt-warn)}
.verdict[data-pass='partial']{color:var(--pt-text-2)}.verdict.dim{color:var(--pt-text-3);font-weight:400}
.bars{display:grid;gap:3px}
.b{display:block;height:5px;border-radius:3px}
.footnote{margin-top:14px;max-width:820px;color:var(--pt-text-2);font-size:14px;line-height:1.6}
/* pipeline */
.stages{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:0;padding:0;list-style:none}
.stages li{border:var(--pt-border-w) solid var(--pt-line);border-radius:var(--pt-radius);background:var(--pt-bg);transition:border-color .15s,transform .15s}
.stages li:hover{border-color:var(--pt-brand);transform:translateY(-2px)}
.stages li a{display:block;height:100%;padding:14px;color:inherit;text-decoration:none}
.stages li.out{background:var(--pt-brand-soft);border-color:var(--pt-brand);grid-column:span 2}
.stages .n,.doc h2 .n{display:inline-grid;place-items:center;width:28px;height:28px;border-radius:50%;background:var(--pt-accent-soft);color:var(--pt-accent);font-family:var(--pt-font-mono);font-weight:700;font-size:14px;letter-spacing:0}
.stages strong{display:block;margin-top:10px;font-size:15px}
.stages p{margin:6px 0 0;color:var(--pt-text-2);font-size:13.5px;line-height:1.5}
.stages code{font-size:12px}
.more{margin-top:14px;font-size:14px}
/* code */
code{font-family:var(--pt-font-mono);font-size:.875em;background:var(--pt-bg-soft);padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}
.code{position:relative;margin:0 0 16px;background:var(--pt-bg-soft);border-radius:var(--pt-radius-sm)}
.code .lang{position:absolute;top:5px;right:12px;font-size:11px;line-height:1;color:var(--pt-text-3);font-family:var(--pt-font-base)}
.code pre,pre.out{margin:0;padding:20px 24px;overflow-x:auto;font:13.5px/1.7 var(--pt-font-mono)}
.code pre{padding-top:24px}
.code pre code,pre.out code{background:none;padding:0;font-size:inherit;overflow-wrap:normal}
pre.out{margin:-8px 0 16px;background:var(--pt-bg);border:1px solid var(--pt-line);border-radius:var(--pt-radius-sm);color:var(--pt-text-2);font-size:12.5px;padding:12px 24px}
.code .k,.code .kn,.code .kd,.code .kc,.code .ow,.code .nb,.code .bp{color:var(--c-kw)}
.code .s,.code .s1,.code .s2,.code .sd,.code .si,.code .sa{color:var(--c-str)}
.code .m,.code .mi,.code .mf{color:var(--c-num)}
.code .c,.code .c1,.code .cm{color:var(--c-com);font-style:italic}
.code .nf,.code .fm{color:var(--c-fn)}
.quick-code{max-width:860px}
/* promises */
.promises{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.promise{padding:20px;border-top:3px solid var(--pt-accent);background:var(--pt-bg-soft);border-radius:var(--pt-radius-sm)}
.promise strong{font-size:16px}
.promise p{margin:8px 0 0;color:var(--pt-text-2);font-size:14px;line-height:1.55}
.cta{display:flex;align-items:center;gap:16px;padding-top:32px;border-top:1px solid var(--pt-line);color:var(--pt-text-2)}
.cta .mark{width:56px;flex:none}
.cta p{margin:0;font-size:16px}
footer{border-top:1px solid var(--pt-line);padding:24px;display:flex;flex-direction:column;align-items:center;gap:4px;text-align:center;color:var(--pt-text-2);font-size:13.5px}
footer code{font-size:12px}
/* doc pages: VitePress' docs layout, re-made */
.doc-wrap{max-width:1376px;margin:0 auto;padding:32px 32px 96px;display:grid;grid-template-columns:232px minmax(0,1fr);gap:48px}
.side{position:sticky;top:88px;align-self:start;max-height:calc(100vh - 104px);overflow-y:auto;font-size:14px}
.side-menu>summary{display:none}
.side-group{padding:0 0 14px;margin-bottom:14px;border-bottom:1px solid var(--pt-line)}
.side-title{margin:0 0 6px;font-weight:700;font-size:14px}
.side ul{list-style:none;margin:0;padding:0}
.side li a{display:block;padding:3px 0;color:var(--pt-text-2);text-decoration:none;line-height:1.45}
.side li a:hover,.side li a.here{color:var(--pt-brand)}
.doc{min-width:0;max-width:980px}
.doc h1,main.wide h1{font-size:clamp(30px,4vw,40px);margin:0 0 14px}
.doc h2{font-size:clamp(22px,2.6vw,28px);margin:56px 0 14px;padding-top:24px;border-top:1px solid var(--pt-line);display:flex;align-items:center;gap:12px;line-height:1.2}
.doc h3{font-family:var(--pt-font-display);font-size:18px;margin:28px 0 8px;letter-spacing:-.01em}
.doc p,.doc li{max-width:820px}
.doc p{margin:0 0 14px}
.lede{font-size:17px;color:var(--pt-text-2);max-width:820px;margin:0 0 8px}
.note{color:var(--pt-text-3);font-size:13.5px;max-width:860px}
.prose table{display:block;overflow-x:auto;max-width:100%;border-collapse:collapse;font-size:13.5px;margin:8px 0 16px}
.prose th,.prose td{padding:7px 10px;border:1px solid var(--pt-line);text-align:left;vertical-align:top}
.prose th{background:var(--pt-bg-soft)}
.prose pre,.handoff pre{background:var(--pt-bg-soft);border-radius:var(--pt-radius-sm);padding:16px 20px;overflow-x:auto;font:13px/1.6 var(--pt-font-mono)}
.prose pre code,.handoff pre code{background:none;padding:0;overflow-wrap:normal}
.quote{margin:8px 0 18px;padding:14px 18px;border-left:4px solid var(--pt-accent);background:var(--pt-bg-soft);border-radius:0 var(--pt-radius-sm) var(--pt-radius-sm) 0;max-width:820px}
.quote p{margin:0;font-size:16px;line-height:1.6}
.quote cite{display:block;margin-top:6px;color:var(--pt-text-3);font-style:normal;font-size:13px}
.ref{padding:12px 0;border-top:1px solid var(--pt-line)}
.ref .sig code{font-size:13px;background:none;padding:0;color:var(--pt-text);font-weight:600}
.ref .where{color:var(--pt-text-3);font:12px var(--pt-font-mono);margin-top:2px}
.ref p{margin:6px 0 0;color:var(--pt-text-2);font-size:14.5px}
ul.refs{padding-left:18px}ul.refs li{margin:4px 0;font-size:14.5px;color:var(--pt-text-2)}
.limits li{margin:8px 0}
.legend-list{list-style:none;padding:0}.legend-list li{margin:6px 0}
details.fold{border:var(--pt-border-w) solid var(--pt-line);border-radius:var(--pt-radius);padding:0 18px;margin:8px 0 18px}
details.fold>summary{cursor:pointer;padding:12px 0;font-weight:600;color:var(--pt-brand)}
details.fold[open]>summary{border-bottom:1px solid var(--pt-line);margin-bottom:12px}
/* tables, figures, charts */
.scroll{overflow-x:auto;max-width:100%}
table.t{border-collapse:collapse;font-size:13.5px;background:var(--pt-bg);border:1px solid var(--pt-line);margin:8px 0 16px}
table.t th,table.t td{padding:7px 10px;border-bottom:1px solid var(--pt-line);text-align:left;vertical-align:top}
table.t th{background:var(--pt-bg-soft);color:var(--pt-text-2);font-weight:600;font-size:12.5px}
table.t td code{overflow-wrap:normal;white-space:nowrap}
.num-table td{font-variant-numeric:tabular-nums;white-space:nowrap}
td.r,th.r{text-align:right!important;font-variant-numeric:tabular-nums;white-space:nowrap}
td.nowrap{white-space:nowrap}
.ok{color:var(--pt-brand);font-weight:600}.bad{color:var(--pt-warn)}
.funnel .what{color:var(--pt-text-3);font-size:12px;max-width:440px}
.funnel .barcell{min-width:220px;white-space:nowrap}
.funnel .bar{display:inline-block;height:12px;border-radius:0 4px 4px 0;background:var(--pt-rung-factory);vertical-align:-1px;max-width:150px;margin-right:6px}
.funnel .bar.hot{background:var(--pt-rung-tuned)}.funnel .bar.rt{background:var(--pt-rung-analytic)}
.vs{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.vs.v-checked{background:#3d7fd9}.vs.v-never{background:rgba(140,150,165,.20);box-shadow:inset 0 0 0 1px rgba(140,150,165,.35)}
.vs.v-adjacent{background:rgba(140,150,165,.62)}.vs.v-default{background:rgba(155,135,210,.72)}.vs.v-always{background:rgba(80,170,145,.78)}
.vs.ring{box-shadow:inset 0 0 0 2px #e0a030}
.shot{margin:0;border:var(--pt-border-w) solid var(--pt-line);border-radius:var(--pt-radius);overflow:hidden;background:var(--pt-bg)}
.shot img,.shot video{display:block;width:100%;height:auto;background:#111;border-bottom:1px solid var(--pt-line)}
.shot.wide{margin:12px 0 20px;max-width:900px}
.shot.narrow img{max-height:560px;width:auto;max-width:100%;margin:0 auto}
.shot figcaption{padding:10px 14px 12px;color:var(--pt-text-2);font-size:13.5px;line-height:1.5}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:12px 0}
.mcard{background:var(--pt-bg);border:1px solid var(--pt-line);border-radius:var(--pt-radius);padding:12px 4px 6px;min-width:0;max-width:820px}
/* WHY: the widget's hover crosshair paints its label white (made for viser's dark panel); keep page ink here */
.mcard .rcm-lab,.mcard .rcm-num{color:var(--pt-text)!important}
.chart{overflow-x:auto;max-width:100%;margin:8px 0 4px}
.chart-svg{display:block;width:100%;min-width:560px;max-width:780px;height:auto}
.chart-svg text{font:12px var(--pt-font-base);fill:var(--pt-text)}
.chart-svg .axis{fill:var(--pt-text-3);font-size:11px}.chart-svg .val{fill:var(--pt-text-3);font-size:11.5px}.chart-svg .val.strong{fill:var(--pt-text);font-weight:600}
.chart-svg .grid{stroke:var(--pt-line);stroke-width:1}
.chart-svg .m-brute{fill:var(--pt-rung-factory)}.chart-svg .m-fast{fill:var(--pt-rung-tuned)}
.chart-svg .line{fill:none;stroke-width:2;stroke-linejoin:round}
.chart-svg .line.s1{stroke:var(--pt-rung-analytic)}.chart-svg .line.s2{stroke:var(--pt-rung-tuned)}.chart-svg .line.s3{stroke:var(--pt-rung-oracle)}
.chart-svg .dot{stroke:var(--pt-bg);stroke-width:2}.chart-svg .dot.s1{fill:var(--pt-rung-analytic)}.chart-svg .dot.s2{fill:var(--pt-rung-tuned)}.chart-svg .dot.s3{fill:var(--pt-rung-oracle)}
.chart-svg .mark10k{stroke:var(--pt-text-3);stroke-dasharray:4 4;stroke-width:1.2}
.legend-row{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;margin:6px 0 0}
.sw-l{display:inline-block}.sw-l i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.sw-l i.s1{background:var(--pt-rung-analytic)}.sw-l i.s2{background:var(--pt-rung-tuned)}.sw-l i.s3{background:var(--pt-rung-oracle)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:14px;margin:10px 0}
.card{background:var(--pt-bg-soft);border-radius:var(--pt-radius-sm);padding:14px 16px;font-size:14.5px}
.card h3{margin:0 0 6px}.card p{margin:4px 0}
/* examples */
main.wide{max-width:1240px;margin:0 auto;padding:32px 24px 96px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0 8px}
.chips a{padding:5px 12px;border:1px solid var(--pt-line);border-radius:999px;font-size:13.5px;text-decoration:none;color:var(--pt-text)}
.chips a:hover{border-color:var(--pt-brand);color:var(--pt-brand)}
.ex{margin-top:48px;padding-top:28px;border-top:1px solid var(--pt-line)}
.ex-head h2{font-size:clamp(22px,2.6vw,30px);display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 12px}
.ex-head h2 code{font-size:14px;font-weight:500}
.ex-head p{color:var(--pt-text-2);margin:8px 0 16px;max-width:820px}
.ex-body{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);gap:24px;align-items:start}
.ex-info{display:flex;flex-direction:column;gap:14px;min-width:0}
.ex-info .code{margin:0}
.facts{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:6px 14px;margin:0;font-size:14px}
.facts dt{color:var(--pt-text-3)}.facts dd{margin:0}
/* report */
.handoff{background:var(--pt-bg-soft);border-left:4px solid var(--pt-accent);border-radius:var(--pt-radius-sm);padding:6px 22px 14px;margin:8px 0 0}
.handoff h3{font-family:var(--pt-font-display);font-size:19px;margin:18px 0 6px}
.handoff li{margin:3px 0}.handoff p,.handoff li{max-width:900px}
@media (max-width:960px){.hero{grid-template-columns:1fr}.wordmark{font-size:clamp(28px,8.2vw,52px)}.stages{grid-template-columns:repeat(2,minmax(0,1fr))}.stages li.out{grid-column:1/-1}
.promises,.ex-body,.grid2{grid-template-columns:1fr}
.nav-in{flex-wrap:wrap;gap:6px 16px;padding:10px 16px 0;min-height:0}.theme{margin-left:auto}
.nav-links{order:3;width:100%;margin:0;gap:18px;overflow-x:auto;padding:4px 0 10px}.nav-links .soon{display:none}
html{scroll-padding-top:110px}
.doc-wrap{grid-template-columns:1fr;gap:16px;padding:20px 16px 80px}
.side{position:static;max-height:none;overflow:visible}
.side-menu{border:1px solid var(--pt-line);border-radius:var(--pt-radius-sm);padding:0 14px}
.side-menu>summary{display:block;cursor:pointer;padding:10px 0;font-weight:600;color:var(--pt-brand)}
.side-menu[open]>summary{border-bottom:1px solid var(--pt-line);margin-bottom:10px}}
@media (max-width:640px){.pt-landing{padding:12px 16px 80px}main.wide{padding:20px 16px 80px}
.tr{grid-template-columns:repeat(5,minmax(0,1fr));gap:4px 8px;padding:10px 12px}
.tr .name{grid-column:1/-1}.tr .bars,.tr.head .bars{display:none}
.tr.head{font-size:10px;letter-spacing:0}.tr.head .verdict{font-size:10px}
.verdict small{display:none}.num{font-size:13px}.tr.head .long{display:none}.tr.head .short{display:inline}.tr .num{text-align:left}
.stages{grid-template-columns:1fr}.code pre,pre.out{padding:14px 16px}.cta{flex-direction:column;align-items:flex-start}
.scope-readout .mid{display:none}.hero-stage{padding:34px 10px 10px}
.facts{grid-template-columns:1fr;gap:0 0}.facts dd{margin-bottom:8px}}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true", help=f"write {REPORT.relative_to(ROOT)} (handoff on top) instead")
    parser.add_argument("--recompute", action="store_true", help="ignore the tmpfs cache of computed evidence")
    parser.add_argument("--encode-media", action="store_true", help="re-encode site/media/ from the raw recording in tmpfs")
    args = parser.parse_args()
    build(args.report, args.recompute, args.encode_media)
    return 0


if __name__ == "__main__":
    sys.exit(main())
