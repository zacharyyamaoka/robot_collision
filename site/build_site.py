"""Build the robot_collision landing page (site/index.html) and, with --report, the review report.

    nice -n 10 taskset -c 2-5,16,17 uv run --no-sync --frozen --with markdown --project /home/bam/robot_collision python /home/bam/robot_collision/site/build_site.py
    nice -n 10 taskset -c 2-5,16,17 uv run --no-sync --frozen --with markdown --project /home/bam/robot_collision python /home/bam/robot_collision/site/build_site.py --report

Nothing on the page is a hand-typed number:

- the bench and the MoveIt oracle are read from the dated evidence files ``docs/bench-<date>.json`` and
  ``docs/oracle-<date>.json`` (written by ``docs/bench.py`` / ``docs/oracle_panda.py``);
- everything else is computed here, now, from the code: the matrices (`matrix_html`), each Never
  pair's closest approach, the cross-robot evidence (MoveIt's sampled rule at 10,000 and 20,000
  samples vs the default), the discovery curves (cross-checked against brute's first hits), and the
  CLI / Python output, which is captured by running the commands shown;
- the media come from the running viewer (``site/record_media.py``: headless Chrome, real clicks);
  when its raw recording is in tmpfs they are re-encoded into site/media/, else the committed media
  are reused.

`--report` writes reports/robot-collision-<date>.html: the same sections plus the dispatcher's
handoff (docs/handoff-<date>.md) on top, media referenced as ../site/media/ so both share files.
WHY `--no-sync --frozen`: a plain `uv run` would re-sync .venv to the default extras and drop the
viewer's (viser, trimesh); `--with markdown` layers the renderer on top without touching it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
MEDIA = SITE / "media"
RAW = Path("/dev/shm/robot_collision_site_raw")  # tmpfs: record_media.py's raw PNGs + webm, and this build's cache
DATE = "2026-11-23"  # the evidence files' date (and the report's)
BENCH = ROOT / "docs" / f"bench-{DATE}.json"
ORACLE = ROOT / "docs" / f"oracle-{DATE}.json"
HANDOFF = ROOT / "docs" / f"handoff-{DATE}.md"
README = ROOT / "README.md"
REPORT = ROOT / "reports" / f"robot-collision-{DATE}.html"
PYTHON = ROOT / ".venv" / "bin" / "python"
HERO_MAX_S = 18.0  # WHY: the brief's 8-20 s hero; the raw take is sped up only as much as needed
SNIPPET = '''from robot_collision import analyze
from robot_collision.urdf import world_from_urdf
arm = world_from_urdf("src/robot_collision/fixtures/example-robot-data/robots/panda_description/urdf/panda.urdf")
result = analyze(arm)  # 10,000 samples, seed 0, method="fast"
acm = result.acm()     # robot_msgs.manipulation.AllowedCollisionMatrix
print(result.counts(), "|", len(acm.checked_pairs()), "checked |", acm.reason("panda_link0", "panda_link2"))
'''
STILLS = {  # raw name -> what it shows (the caption's lead); the details come from steps.json
    "05-panda-finger": "panda",
    "06-panda-never": "never",
    "07-planar-scene": "planar",
    "08-narrow-900": "narrow",
}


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


def build_media() -> dict:
    """Re-encode the raw recording when it is there; return what the page can show."""
    MEDIA.mkdir(parents=True, exist_ok=True)
    steps_raw = RAW / "steps.json"
    if (RAW / "hero.webm").exists() and steps_raw.exists():
        from PIL import Image

        steps = json.loads(steps_raw.read_text())
        times = {s["step"]: s["t"] for s in steps if "t" in s and "step" in s}
        start, end = times["start"], times["end"] + 0.4
        speed = max(1.0, (end - start) / HERO_MAX_S)
        vf = f"setpts=PTS/{speed:.4f},scale=1280:-2"
        sh("nice", "-n", "10", "taskset", "-c", "2-5,16,17", "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start}",
           "-to", f"{end}", "-i", str(RAW / "hero.webm"), "-vf", vf, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "28", "-preset", "slow", "-movflags", "+faststart", str(MEDIA / "hero.mp4"))
        poster_t = max(0.0, (times.get("02-pair-witness", start + 4) - start) / speed - 0.2)
        sh("nice", "-n", "10", "taskset", "-c", "2-5,16,17", "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{poster_t:.2f}",
           "-i", str(MEDIA / "hero.mp4"), "-frames:v", "1", "-q:v", "4", str(MEDIA / "hero-poster.jpg"))
        sh("nice", "-n", "10", "taskset", "-c", "2-5,16,17", "ffmpeg", "-y", "-loglevel", "error", "-i", str(MEDIA / "hero.mp4"),
           "-vf", "fps=6,scale=640:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=80[p];"
           "[b][p]paletteuse=dither=bayer:bayer_scale=4", str(MEDIA / "hero.gif"))
        for raw in STILLS:
            png = RAW / f"{raw}.png"
            if png.exists():
                img = Image.open(png).convert("RGB")
                if img.width > 1200:
                    img = img.resize((1200, round(img.height * 1200 / img.width)), Image.LANCZOS)
                img.save(MEDIA / f"{raw}.jpg", quality=82, optimize=True, progressive=True)
        meta = {"steps": steps, "speed": speed, "raw_seconds": end - start,
                "recorded": dt.datetime.fromtimestamp((RAW / "hero.webm").stat().st_mtime).isoformat(timespec="minutes")}
        (MEDIA / "steps.json").write_text(json.dumps(meta, indent=1))
    meta = json.loads((MEDIA / "steps.json").read_text()) if (MEDIA / "steps.json").exists() else {"steps": []}
    duration = None
    if (MEDIA / "hero.mp4").exists():
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                              str(MEDIA / "hero.mp4")], capture_output=True, text=True).stdout.strip()
        duration = float(out) if out else None
    meta["duration"] = duration
    return meta


# ── computed evidence ─────────────────────────────────────────────────────────────────────────


def closest_map(world, analysis) -> dict:
    """Every no-touch pair's closest approach over the samples (m): exact, the viewer's own search."""
    from robot_collision.geometry import Narrowphase
    from robot_collision.matrix_html import no_touch_pairs
    from robot_collision.viewer import body_hull, closest_approach

    poses = world.poses(analysis.samples)
    narrow = Narrowphase(world, analysis.margin)
    hulls: dict[int, object] = {}
    names = analysis.body_names
    out = {}
    for k in no_touch_pairs(analysis):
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


def run_cli(workdir: Path) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    cmd = [str(PYTHON), "-m", "robot_collision", "acm", "ur5", "-o", "ur5.srdf"]
    out = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=True).stdout
    srdf = (workdir / "ur5.srdf").read_text().splitlines()
    snippet = workdir / "snippet.py"
    snippet.write_text(SNIPPET)
    snip_out = subprocess.run([str(PYTHON), str(snippet)], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return {"acm_cmd": "python -m robot_collision acm ur5 -o ur5.srdf", "acm_out": out.rstrip(),
            "srdf_head": srdf[:14], "srdf_lines": len(srdf), "snippet_out": snip_out.rstrip()}


def compute() -> dict:
    from robot_collision import analyze
    from robot_collision.cli import _examples
    from robot_collision.matrix_html import matrix_html, summary_html

    t0 = time.perf_counter()
    ex = _examples()
    cell, panda = ex["ur_cell"](), ex["panda"]()
    out: dict = {"timings": {}}

    # The matrices, as the default analysis gives them, with every no-touch pair's closest approach.
    for key, world in (("ur_cell", cell), ("panda", panda)):
        a = analyze(world)
        closest = closest_map(world, a)
        out[key] = {"counts": a.counts(), "pairs": len(a.verdict), "stats": {k: v for k, v in a.stats.items()
                                                                                 if isinstance(v, (int, float, str, bool))},
                    "summary": summary_html(a, closest), "matrix": matrix_html(a, interactive=False, closest=closest),
                    "closest_never_mm": min((d * 1000 for p, d in closest.items() if a.verdict_of(*p) == "Never"),
                                            default=None),
                    "kept": sum(1 for p in closest if a.verdict_of(*p) == "Checked"),
                    "kept_touching": sum(1 for p, d in closest.items() if a.verdict_of(*p) == "Checked" and d <= 0)}
    out["timings"]["matrices"] = time.perf_counter() - t0

    # Two robots: MoveIt's sampled rule at 10k and 20k vs the default at 10k (same seed, same samples).
    t = time.perf_counter()
    s10 = analyze(cell, 10_000, cross_robot="sampled")
    s20 = analyze(cell, 20_000, cross_robot="sampled")
    c10 = analyze(cell, 10_000)
    assert np.array_equal(s20.samples[:10_000], s10.samples), "20k must extend the 10k samples"
    v10, v20, vc = s10.verdict_map(), s20.verdict_map(), c10.verdict_map()
    moved = []
    for (a, b), v in v10.items():
        if v != v20[a, b]:
            k = s20.pair_index(a, b)
            moved.append({"a": a, "b": b, "sampled_10k": v, "sampled_20k": v20[a, b], "default_10k": vc[a, b],
                          "first_hit_20k": int(s20.first_hit[k]), "hits_20k": int(s20.hits[k]),
                          "independent": bool(s20.independent[k])})
    moved.sort(key=lambda m: m["first_hit_20k"])
    cross = [k for k in range(len(s10.verdict)) if s10.independent[k]]
    out["cross"] = {"moved": moved, "sampled_10k": s10.counts(), "sampled_20k": s20.counts(), "default_10k": c10.counts(),
                    "cross_pairs": len(cross),
                    "cross_never_sampled_10k": sum(s10.verdict[k] == "Never" for k in cross),
                    "cross_never_default_10k": sum(c10.verdict[k] == "Never" for k in cross),
                    "unproven": int(c10.stats.get("pairs_cross_robot_unproven", 0))}
    out["timings"]["cross"] = time.perf_counter() - t

    # Discovery curves: first hits over 20k samples (fast, sampled rule: it must find every hit, and
    # visits samples in order), cross-checked against brute's first hits over the first 10k.
    t = time.perf_counter()
    curves = {}
    for key, world, twenty in (("panda", panda, None), ("ur_cell", cell, s20)):
        twenty = twenty if twenty is not None else analyze(world, 20_000, cross_robot="sampled")
        brute = analyze(world, 10_000, method="brute")
        fh20, fhb = first_hits(twenty), first_hits(brute)
        agree = sum(1 for p, q in zip(fh20, fhb, strict=True)
                    if (q["first_hit"] >= 0 and p["first_hit"] == q["first_hit"])
                    or (q["first_hit"] < 0 and (p["first_hit"] < 0 or p["first_hit"] >= 10_000)))
        hit = [p for p in fh20 if p["first_hit"] >= 0 and p["verdict"] in ("Checked", "Always")]
        curves[key] = {"pairs": hit, "agree_with_brute": agree, "total_pairs": len(fh20),
                       "brute_seconds": brute.stats["seconds"]}
    out["curves"] = curves
    out["timings"]["curves"] = time.perf_counter() - t
    out["cli"] = run_cli(RAW / "cli")
    out["timings"]["total"] = time.perf_counter() - t0
    return out


def computed(recompute: bool) -> dict:
    """compute(), cached in tmpfs per code commit + builder version (re-styling the page is instant)."""
    key = hashlib.sha1((code_sha() + Path(__file__).read_text().split("# ── page")[0]).encode()).hexdigest()[:12]
    cache = RAW / f"computed-{key}.json"
    if cache.exists() and not recompute:
        return json.loads(cache.read_text())
    RAW.mkdir(parents=True, exist_ok=True)
    data = compute()
    cache.write_text(json.dumps(data, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)))
    return json.loads(cache.read_text())


# ── page pieces ───────────────────────────────────────────────────────────────────────────────


def fmt_s(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def bench_row(bench: dict, example: str) -> dict:
    return next(r for r in bench["rows"] if r["example"] == example)


def headline(bench: dict, oracle: dict) -> str:
    cell = bench_row(bench, "ur_cell")
    panda = oracle["panda"]
    moved = sum(len(s["doubled"]["verdicts_moved"]) for s in bench["sufficiency"])
    worlds = " and ".join("the two-UR cell" if s["world"] == "ur_cell" else s["world"].capitalize()
                          for s in bench["sufficiency"])  # the worlds docs/bench.py doubled
    doubled = bench["sufficiency"][0]["doubled"]["samples"]
    tiles = [
        (f"{cell['speedup']:.0f}×", "faster than brute force, same ACM",
         f"two-UR cell, {cell['pairs']} pairs: {fmt_s(cell['brute']['seconds'])} → {fmt_s(cell['fast']['seconds'])}, "
         f"{'identical' if cell['identical'] else 'NOT identical'} verdicts and ACM digest"),
        (f"{panda['agree_allowed']}/{panda['pairs']}", "Panda pairs agree with MoveIt",
         f"vs the panda.srdf MoveIt ships; reasons too ({panda['agree_reason']}/{panda['pairs']})"),
        (f"{moved}", "verdicts moved by doubling samples",
         f"{worlds}, {bench['samples']:,} → {doubled:,} samples, default rule"),
    ]
    return "".join(f'<div class="tile"><div class="num">{esc(n)}</div><div class="lab">{esc(l)}</div>'
                   f'<div class="src">{esc(s)}</div></div>' for n, l, s in tiles)


def bench_table(bench: dict) -> str:
    rows = sorted(bench["rows"], key=lambda r: r["pairs"])
    head = ("<tr><th>World</th><th>Bodies</th><th>Pairs</th><th>Brute</th><th>Fast</th><th>Speed-up</th>"
            "<th>Narrowphase calls, brute</th><th>… fast</th><th>Identical</th></tr>")
    body = "".join(
        f"<tr><td><code>{esc(r['example'])}</code></td><td>{r['bodies']}</td><td>{r['pairs']}</td>"
        f"<td>{fmt_s(r['brute']['seconds'])}</td><td>{fmt_s(r['fast']['seconds'])}</td><td><b>{r['speedup']:.1f}×</b></td>"
        f"<td>{r['brute']['narrowphase_calls']:,}</td><td>{r['fast']['narrowphase_calls']:,}</td>"
        f"<td>{'yes' if r['identical'] else '<b>NO</b>'}</td></tr>" for r in rows)
    return f'<div class="scroll"><table class="doc num-table">{head}{body}</table></div>'


def bench_chart(bench: dict) -> str:
    """Seconds per world, brute vs fast, on a log axis (inline SVG, no plotting dependency)."""
    rows = sorted(bench["rows"], key=lambda r: r["pairs"])
    w, left, right, top, row_h = 640, 150, 70, 34, 38
    h = top + row_h * len(rows) + 34
    lo, hi = 0.03, 30.0
    span = math.log10(hi) - math.log10(lo)

    def x(s: float) -> float:
        return left + (math.log10(max(s, lo)) - math.log10(lo)) / span * (w - left - right)

    parts = [f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Seconds per world, brute force vs fast, log scale">']
    for tick in (0.03, 0.1, 0.3, 1, 3, 10, 30):
        tx = x(tick)
        parts.append(f'<line class="grid" x1="{tx:.1f}" x2="{tx:.1f}" y1="{top - 6}" y2="{h - 28}"/>'
                     f'<text class="axis" x="{tx:.1f}" y="{h - 12}" text-anchor="middle">{tick:g} s</text>')
    parts.append(f'<g class="legend-g"><rect class="m-brute" x="{left}" y="6" width="12" height="12" rx="3"/>'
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
                     f'<text class="val strong" x="{x(f) + 6:.1f}" y="{y + 27}">{fmt_s(f)} · {r["speedup"]:.0f}×</text>')
    parts.append("</svg>")
    return f'<div class="chart">{"".join(parts)}</div>'


def shortcuts(bench: dict) -> str:
    """Where the two-UR cell's pair-samples went (fast_stats), as one row per shortcut."""
    r = bench_row(bench, "ur_cell")
    fs = r["fast_stats"]
    n = fs["samples"]
    total = fs["pair_samples"]
    swept = fs["pairs_pruned_by_swept_boxes"] * n
    rows = [
        ("Swept boxes apart", f"{fs['pairs_pruned_by_swept_boxes']} pairs never come near each other: Never, no narrowphase", swept),
        ("Per-sample boxes apart", "at that sample their two world boxes are apart: a certain miss", fs["samples_pruned_by_boxes"]),
        ("Oriented boxes apart", "each shape's own box, carried by the pose, separated (SAT)", fs["samples_pruned_by_obb"]),
        ("Early stop", f"{fs['pairs_stopped_early']} pairs stopped once more samples could not change the verdict",
         fs["pair_samples_skipped_by_early_stop"]),
        ("Narrowphase (coal)", "the only pair-samples actually tested", fs["pair_samples_narrowphase"]),
    ]
    settled = sum(v for _, _, v in rows)
    other = total - settled
    if other:
        rows.append(("Other", "not accounted for by the stats above", other))
    body = []
    for name, what, value in rows:
        share = value / total
        width = max(share * 100, 0.4)
        body.append(f'<tr><td><b>{esc(name)}</b><div class="what">{esc(what)}</div></td><td class="r">{value:,}</td>'
                    f'<td class="barcell"><div class="bar{" hot" if name.startswith("Narrow") else ""}" style="width:{width:.2f}%"></div>'
                    f'<span>{share * 100:.1f} %</span></td></tr>')
    note = (f"{r['pairs']} pairs: {fs['pairs_adjacent']} Adjacent and {fs['pairs_default']} Default are decided without "
            f"sampling, as in brute; {fs['pairs_static']} static pairs (both bodies fixed: one call answers every sample). "
            f"The other {fs['pairs_sampled']} pairs × {n:,} samples = {total:,} pair-samples:")
    return (f'<p class="note">{esc(note)}</p><div class="scroll"><table class="doc funnel"><tr><th>Shortcut</th>'
            f'<th class="r">Pair-samples</th><th>Share</th></tr>{"".join(body)}</table></div>')


def discovery_chart(curves: dict) -> tuple[str, dict]:
    """Cumulative share of the pairs found touching by 20,000 samples, against the sample index of
    each pair's first hit. Three series: Panda, the cell's one-arm pairs, the cell's arm × arm pairs."""
    series = []
    panda = [p["first_hit"] for p in curves["panda"]["pairs"]]
    cell = curves["ur_cell"]["pairs"]
    series.append(("Panda", "s1", sorted(panda)))
    series.append(("Two-UR cell, arm × arm", "s2", sorted(p["first_hit"] for p in cell if p["independent"])))
    series.append(("Two-UR cell, one arm (itself, scene)", "s3", sorted(p["first_hit"] for p in cell if not p["independent"])))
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
        last = hits[-1]
        after = sum(s >= 10_000 for s in hits)
        facts[name] = {"pairs": total, "last": last, "after_10k": after}
        parts.append(f'<path class="line {cls}" d="{d}"><title>{esc(name)}: {total} pairs, the last first touched at '
                     f'sample {last:,}; {after} after 10,000</title></path>')
        parts.append(f'<circle class="dot {cls}" cx="{x(last):.1f}" cy="{y(1.0):.1f}" r="4.5"><title>{esc(name)}: '
                     f'last new pair at sample {last:,}</title></circle>')
    parts.append("</svg>")
    svg = "".join(parts)
    # WHY a legend outside the SVG: three long labels do not fit one row at phone width.
    legend = "".join(f'<span class="sw-l"><i class="{cls}"></i>{esc(name)}: <b>{facts[name]["pairs"]}</b> pairs, '
                     f'last new one at sample <b>{facts[name]["last"]:,}</b>'
                     f'{f", {facts[name]["after_10k"]} after 10,000" if facts[name]["after_10k"] else ""}</span>'
                     for name, cls, _ in series if name in facts)
    return f'<div class="legend-row">{legend}</div><div class="chart">{svg}</div>', facts


def cross_table(cross: dict) -> str:
    head = ("<tr><th>Pair (left arm × right arm)</th><th>MoveIt's rule, 10,000</th><th>MoveIt's rule, 20,000</th>"
            "<th>First touch</th><th>Default rule, 10,000</th></tr>")
    body = "".join(
        f"<tr><td><code>{esc(m['a'])}</code> × <code>{esc(m['b'])}</code></td><td>{esc(m['sampled_10k'])}</td>"
        f"<td><b>{esc(m['sampled_20k'])}</b> ({m['hits_20k']} hit{'s' if m['hits_20k'] != 1 else ''})</td>"
        f"<td>sample {m['first_hit_20k']:,}</td><td><b>{esc(m['default_10k'])}</b></td></tr>" for m in cross["moved"])
    return f'<div class="scroll"><table class="doc">{head}{body}</table></div>'


def oracle_section(oracle: dict) -> str:
    panda, ur5 = oracle["panda"], oracle["ur5"]
    counted = [d for d in ur5["disagreements"] if d.get("in_srdf")]
    ee = [d for d in ur5["disagreements"] if not d.get("in_srdf")]
    rows = "".join(
        f"<tr><td><code>{esc(d['a'])}</code> × <code>{esc(d['b'])}</code></td><td>disabled (no reason given)</td>"
        f"<td><b>{esc(d['ours'])}</b></td><td>{d['hits']:,} of {ur5['samples']:,} ({100 * d['hits'] / ur5['samples']:.1f} %)</td>"
        f"<td>sample {d['first_hit']:,}: q = [{', '.join(f'{v:.0f}' for v in d['witness_q_deg'])}]°</td></tr>"
        for d in counted)
    ee_txt = "; ".join(f"<code>{esc(d['a'])}</code> × <code>{esc(d['b'])}</code>: ours {esc(d['ours'])}"
                       + (f" (closest {d['closest_approach_m'] * 1000:.1f} mm)" if d.get("closest_approach_m") else "")
                       for d in ee)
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
<div class="scroll"><table class="doc">
<tr><th>UR5 pair</th><th>ur5.srdf</th><th>Ours</th><th>Touching samples</th><th>First touch (joint angles)</th></tr>
{rows}</table></div>
<p class="note">Not counted: <code>ee_link</code> (the URDF's 1 cm box on wrist_3) is not named in ur5.srdf at all, so MoveIt
would check every <code>ee_link</code> pair; ours: {ee_txt}. From <code>docs/oracle-{DATE}.json</code>
(<code>docs/oracle_panda.py</code>).</p>"""


def readme_parts() -> dict:
    import markdown

    text = README.read_text()
    sections = re.split(r"(?m)^## ", text)
    by_name = {s.split("\n", 1)[0].strip(): "## " + s for s in sections[1:]}
    cli = re.search(r"```bash\n(.*?)```", sections[0], re.S).group(1).strip()

    def md(s: str) -> str:
        body = markdown.markdown(s.split("\n", 1)[1], extensions=["tables", "fenced_code"])
        return re.sub(r"<(/?)h2", r"<\1h3", body)

    api = md(by_name["API"])
    # WHY cut: "What comes out" (the verdict table) and the two-robot rule are sections of this page.
    api = re.split(r"<p><strong>What comes out", api)[0]
    return {"cli": cli, "api": api, "layout": md(by_name["Layout"])}


STOCK = [
    ("Narrowphase (does this pose touch?)", "Pinocchio's collision model (hpp-fcl), in <code>pin_utils/srdf.py</code> and <code>bam_collision/acm.py</code>",
     '<a href="https://github.com/coal-library/coal">coal</a> 3.x: the narrowphase MoveIt, Pinocchio and mplib use',
     "“collides” means what it means in MoveIt"),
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
    ("The fast method and the cross-robot rule", "none: the sampling loop only",
     "<b>ours</b> (<code>fast.py</code>, <code>analysis.never_allowed</code>)",
     "identical verdicts to brute (the frozen ruler); no two-robot pair allowed on sampling luck"),
]


def stock_table() -> str:
    head = "<tr><th>Element</th><th>Before (bam_ws)</th><th>Part used now</th><th>What must survive</th></tr>"
    body = "".join(f"<tr><td><b>{e}</b></td><td>{b}</td><td>{p}</td><td>{m}</td></tr>" for e, b, p, m in STOCK)
    return f'<div class="scroll"><table class="doc">{head}{body}</table></div>'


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


def figure(media: str, name: str, caption: str, cls: str = "shot") -> str:
    return (f'<figure class="{cls}"><a href="{media}{name}"><img src="{media}{name}" alt="{esc(re.sub("<[^>]+>", "", caption))}" '
            f'loading="lazy"></a><figcaption>{caption}</figcaption></figure>')


def step(meta: dict, name: str) -> dict:
    return next((s for s in meta.get("steps", []) if s.get("step") == name), {})


# ── page ──────────────────────────────────────────────────────────────────────────────────────


def build(report: bool, recompute: bool) -> Path:
    meta = build_media()
    data = computed(recompute)
    bench = json.loads(BENCH.read_text())
    oracle = json.loads(ORACLE.read_text())
    readme = readme_parts()
    sha = code_sha()
    media = "../site/media/" if report else "media/"
    cell_row = bench_row(bench, "ur_cell")
    curve_html, facts = discovery_chart(data["curves"])
    cross = data["cross"]
    cli = data["cli"]

    pair_step, row_step = step(meta, "pair"), step(meta, "row")
    hero = ""
    if (MEDIA / "hero.mp4").exists():
        dur = meta.get("duration")
        speed = meta.get("speed", 1.0)
        hero = f"""<figure class="hero"><video autoplay muted loop playsinline controls preload="auto" poster="{media}hero-poster.jpg">
<source src="{media}hero.mp4" type="video/mp4"><img src="{media}hero.gif" alt="the viewer, recorded"></video>
<figcaption>Recorded from the running viewer (<code>python -m robot_collision view ur_cell</code>, headless Chrome, real mouse clicks;
the yellow dot is the recorded pointer{f", {speed:.2f}× speed" if speed > 1.001 else ""}{f", {dur:.0f} s" if dur else ""}):
the two-UR cell and its matrix → a click on the <b>left_forearm_link × right_forearm_link</b> cell, a two-robot Checked pair: the
world jumps to its witness, {esc(pair_step.get("detail", "").replace("Shown: ", "")) or "its first touching sample"} →
<b>Frame selection</b> off and a click on the <b>left_wrist_1_link</b> row: every partner in its verdict colour
({esc(row_step.get("detail", "").split(": ", 1)[-1])}) → <b>Swept boxes → All</b>: the box each body swept over all
10,000 samples. <a href="{media}hero.gif">GIF version</a>.</figcaption></figure>"""

    panda_step, never_step = step(meta, "panda-finger"), step(meta, "panda-never")
    planar_pair = step(meta, "planar-scene").get("pair") or ["arm_link2", "post"]
    never_detail = (never_step.get("detail") or [""])[0]
    stills = "".join([
        figure(media, "05-panda-finger.jpg", "Panda, <b>Geometry → Both</b>, the finger pair <code>panda_link5 × panda_leftfinger</code> "
               "(Checked) at its first touching sample: the finger's box shapes inside the link-5 mesh. (These fixtures ship "
               "collision meshes only, so Both draws them twice: solid and as a wire shell.)"),
        figure(media, "06-panda-never.jpg", f"A Never pair, <code>panda_link2 × panda_link4</code>, posed where it came closest: "
               f"{esc(never_detail) or 'its closest approach'}. That distance is the margin the verdict has."),
        figure(media, "07-planar-scene.jpg", f"The planar arm scene (<code>planar_arm_scene</code>): an arm, its table, a post it "
               f"can hit and a far crate; <code>{esc(planar_pair[0])} × {esc(planar_pair[1])}</code> at its first touch."),
        figure(media, "08-narrow-900.jpg", "The same viewer at 900 px wide: the matrix scales with the panel (cells shrink, labels "
               "keep a middle ellipsis), no horizontal scroll.", cls="shot narrow"),
    ])

    moved_n = len(cross["moved"])
    cell_m, panda_m = data["ur_cell"], data["panda"]
    sufficiency = {s["world"]: s for s in bench["sufficiency"]}
    seeds = bench["extra_seeds"]
    seeds_ok = sum(c["identical"] for c in seeds)
    handoff = ""
    if report:
        if HANDOFF.exists():
            import markdown

            # WHY tab_length=2: the handoff nests lists (and their continuation paragraphs) two spaces deep,
            # as GitHub renders them; Python-Markdown's default of 4 flattens them into run-on paragraphs.
            body = markdown.markdown(list_breaks(HANDOFF.read_text()), extensions=["tables", "fenced_code"], tab_length=2)
            body = re.sub(r"<(/?)h2", r"<\1h3", body, count=0)
            handoff = f'<section class="handoff" id="handoff">{body}</section>'
        else:
            handoff = ('<section class="handoff placeholder" id="handoff"><h3>Handoff</h3><p>The dispatcher\'s handoff '
                       f'(<code>docs/handoff-{DATE}.md</code>) is not written yet; rebuild with <code>--report</code> once it is.</p></section>')

    sections = f"""
<h2 id="in-out">Robot description in, ACM out</h2>
<div class="prose">
<p>A URDF (or a bam <code>RobotDescription</code>, or your own pure FK function) goes in. Every pair of bodies gets MoveIt's verdict
from 10,000 sampled poses, and a <code>robot_msgs.manipulation.AllowedCollisionMatrix</code> comes out, with each allowed pair's
reason. The commands below ran during this build; the output is theirs.</p>
<pre class="cmd"><code>$ {esc(cli['acm_cmd'])}
{esc(cli['acm_out'])}</code></pre>
<pre class="out"><code>$ {"cat ur5.srdf" if cli['srdf_lines'] <= len(cli['srdf_head']) else f"head -n {len(cli['srdf_head'])} ur5.srdf"}
{esc(chr(10).join(cli['srdf_head']))}</code></pre>
<pre class="cmd"><code>{esc(SNIPPET.rstrip())}</code></pre>
<pre class="out"><code>{esc(cli['snippet_out'])}</code></pre>
</div>
<div class="scroll"><table class="doc verdicts">
<tr><th>Verdict</th><th>Meaning (MoveIt setup assistant's rules, read from its source)</th><th>In the ACM</th></tr>
<tr><td><span class="vs v-checked"></span><b>Checked</b></td><td>sometimes touching: the only pairs worth testing at runtime</td><td>checked</td></tr>
<tr><td><span class="vs v-never"></span>Never</td><td>touching in no sample (two robots: only if their swept boxes are apart, below)</td><td>allowed</td></tr>
<tr><td><span class="vs v-adjacent"></span>Adjacent</td><td>joined by a joint (links without geometry are bridged)</td><td>allowed</td></tr>
<tr><td><span class="vs v-default"></span>Default</td><td>already touching at the default pose (0, or mid-limit when 0 is outside)</td><td>allowed</td></tr>
<tr><td><span class="vs v-always"></span>Always</td><td>touching in more than 95 % of samples, or all</td><td>allowed</td></tr>
</table></div>

<h2 id="matrix">The matrix</h2>
<p class="prose">The viewer's own widget (<code>matrix_html(analysis, interactive=False)</code>), from this build's analysis. One cell per
pair, grouped by robot and scene. <b>Hover a cell</b> for its evidence: hits, swept boxes, and for a no-touch pair its closest approach
over all samples (computed here with the viewer's exact search). Striped: a two-robot pair kept Checked although no touch was
recorded (see <a href="#two-robots">Two robots</a>).</p>
<div class="matrices">
<div class="mcard"><h3>Two UR5s across a conveyor <code>ur_cell</code></h3>{cell_m['summary']}{cell_m['matrix']}</div>
<div class="mcard"><h3>Franka Panda <code>panda</code></h3>{panda_m['summary']}{panda_m['matrix']}</div>
</div>

<h2 id="fast">Fast, and proved the same</h2>
<div class="answer small">
<b>{cell_row['speedup']:.0f}× on the two-UR cell</b> ({fmt_s(cell_row['brute']['seconds'])} → {fmt_s(cell_row['fast']['seconds'])}), with
<b>{'identical' if bench['all_identical'] else 'NOT identical'}</b> verdicts and ACM digests on all {len(bench['rows'])} example worlds at
{bench['samples']:,} samples, and on {seeds_ok} of {len(seeds)} extra runs (seeds 1–3 at 2,000 samples).
Every shortcut skips only an answer that is already <b>certain</b> for those same samples, so fast is exact with respect to brute,
not an approximation. The frozen ruler <code>tests/test_acceptance.py</code> (written before fast existed, never edited) runs both
methods on every example world and fails on any verdict that differs.
</div>
{bench_chart(bench)}
{bench_table(bench)}
<p class="note">Wall time on a shared, loaded workstation (nice 10, 6 pinned cores), from <code>docs/bench-{DATE}.json</code>
(<code>docs/bench.py</code>). "Narrowphase calls" counts shape-pair calls (a bin is five boxes).</p>
<h3>Where the two-UR cell's work went</h3>
{shortcuts(bench)}

<h2 id="two-robots">Two robots: where sampling lies</h2>
<div class="prose">
<p><b>Two independent arms collide whenever their swept volumes meet.</b> But N paired samples (both arms posed together, sample by sample)
test only N of the N × N pose combinations, so "no hit in 10,000 samples" between two arms is luck, not proof. MoveIt's rule (any pair
with no hit is Never) allows such pairs anyway. This build ran the two-UR cell three ways on the same samples:</p>
<ul>
<li><b>MoveIt's rule, 10,000 samples</b> (<code>cross_robot="sampled"</code>): {cross['cross_never_sampled_10k']} of the {cross['cross_pairs']} arm × arm pairs Never.</li>
<li><b>MoveIt's rule, 20,000 samples</b> (the first 10,000 are the same poses): <b>{moved_n}</b> of those Never pairs now collide.</li>
<li><b>The default rule, 10,000 samples</b> (<code>cross_robot="checked"</code>): a two-robot pair is Never only when its swept boxes are
apart; {cross['cross_never_default_10k']} arm × arm pairs Never, and <b>none</b> of the {moved_n} allowed. The cost: {cross['unproven']} two-robot
pairs checked at runtime that sampling alone would have allowed; {cell_m['kept_touching']} of the {cell_m['kept']} with no touch recorded do touch in
samples fast left unresolved (the matrix's closest-approach search found them).</li>
</ul>
</div>
{cross_table(cross)}
<h3>Discovery curve: when each pair is first seen touching</h3>
<p class="prose">Each step is one pair, at the sample where it first touched (fast with MoveIt's rule over 20,000 samples, so every hit is
searched; over the first 10,000, the first hits match brute force's on {data['curves']['panda']['agree_with_brute']}/{data['curves']['panda']['total_pairs']}
Panda pairs and {data['curves']['ur_cell']['agree_with_brute']}/{data['curves']['ur_cell']['total_pairs']} cell pairs). One robot saturates early;
two robots keep finding new pairs.</p>
{curve_html}
<p class="note">Same story in <code>docs/bench-{DATE}.json</code>: Panda's rarest Checked pair is first hit at sample
{sufficiency['panda']['rarest_checked']['first_hit']:,}; the cell had {sufficiency['ur_cell']['checked_first_seen_after_half']} Checked pairs first seen
after sample 5,000, and doubling to 20,000 moved {len(sufficiency['ur_cell']['doubled']['verdicts_moved'])} verdicts under the default rule.</p>

<h2 id="moveit">Checked against MoveIt</h2>
{oracle_section(oracle)}

<h2 id="api">API, CLI, install</h2>
<div class="prose">
<pre><code>{esc(readme['cli'])}</code></pre>
<p>Install: the repo is local for now (<code>/home/bam/robot_collision</code>); <code>robot_msgs</code> comes from the local checkout until a release carries
<code>AllowedCollisionMatrix</code>. With <a href="https://docs.astral.sh/uv/">uv</a>, from anywhere:</p>
<pre><code>uv run --project /home/bam/robot_collision --extra viz python -m robot_collision view ur_cell</code></pre>
{readme['api']}
<h3>Layout</h3>
{readme['layout']}
</div>

<h2 id="stock">What's stock and what's ours</h2>
{stock_table()}
<p class="note">Prior art: MoveIt setup assistant (<a href="https://moveit.picknik.ai/main/doc/examples/setup_assistant/setup_assistant_tutorial.html">tutorial</a>,
<a href="https://github.com/moveit/moveit2">source</a>: <code>compute_default_collisions.cpp</code>); mplib's <code>generate_srdf</code>
(<a href="https://github.com/haosulab/MPlib">MPlib</a>); the earlier bam_ws ports <code>pin_utils/srdf.py</code> and <code>bam_collision/acm.py</code>,
left in place as donor code.</p>
"""

    page = TEMPLATE
    title = "robot_collision review" if report else "robot_collision"
    repl = {
        "@@TITLE@@": title,
        "@@SUB@@": (f"Allowed Collision Matrix for any robot, several robots, or robot + scene · numpy + robot_msgs + coal at runtime, "
                    f"viser to look · code <code>{esc(sha)}</code> · built {dt.date.today().isoformat()}"),
        "@@TILES@@": headline(bench, oracle),
        "@@HANDOFF@@": handoff,
        "@@HERO@@": hero,
        "@@STILLS@@": stills,
        "@@SECTIONS@@": sections,
        "@@FOOTER@@": (f"robot_collision · <code>/home/bam/robot_collision</code> · code <code>{esc(sha)}</code> · built "
                       f"{dt.datetime.now().isoformat(timespec='minutes')} · every number on this page is computed by "
                       f"<code>site/build_site.py</code> from the code at <code>{esc(sha)}</code>, or read from the dated evidence it names "
                       f"(<code>docs/bench-{DATE}.json</code>, <code>docs/oracle-{DATE}.json</code>, written by <code>docs/bench.py</code> and "
                       f"<code>docs/oracle_panda.py</code>); media recorded from the running viewer by <code>site/record_media.py</code>"
                       f"{' on ' + esc(meta['recorded']) if meta.get('recorded') else ''}."),
        "@@REPORT_LINK@@": ('<a href="../site/index.html">landing page</a>' if report else ""),
    }
    for k, v in repl.items():
        page = page.replace(k, v)
    leftover = re.findall(r"@@[A-Z_]+@@", page)
    if leftover:
        raise SystemExit(f"unfilled placeholders: {leftover}")
    dest = REPORT if report else SITE / "index.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page)
    if not report:  # only what the page shows is published (steps.json keeps the captions' provenance)
        for f in MEDIA.iterdir():
            if f.is_file() and f.name != "steps.json" and f"media/{f.name}" not in page:
                f.unlink()
    print(json.dumps({"page": str(dest), "bytes": dest.stat().st_size, "timings": data.get("timings"),
                      "moved": [(m["a"], m["b"], m["first_hit_20k"]) for m in cross["moved"]], "facts": facts}, indent=1))
    return dest


TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>@@TITLE@@</title>
<meta name="description" content="A robot description in, a valid MoveIt-style Allowed Collision Matrix out: fast, proved equal to brute force, with a viewer that shows why each pair got its verdict.">
<style>
:root{--bg:#fbfbfa;--fg:#1f2328;--muted:#656d76;--line:#e4e4e2;--card:#fff;--accent:#2f6fde;--code:#f3f3f1;--hot-bg:#e6effc;
--brute:#9aa1aa;--fast:#2a78d6;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--grid:#e9e9e6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#16181b;--fg:#e6e6e3;--muted:#9aa0a6;--line:#2c3036;--card:#1d2024;--accent:#7aa2f7;--code:#24272b;--hot-bg:#1c2a40;
--brute:#6f7680;--fast:#3987e5;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--grid:#2a2e34}}
:root[data-theme="dark"]{--bg:#16181b;--fg:#e6e6e3;--muted:#9aa0a6;--line:#2c3036;--card:#1d2024;--accent:#7aa2f7;--code:#24272b;--hot-bg:#1c2a40;
--brute:#6f7680;--fast:#3987e5;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--grid:#2a2e34}
*{box-sizing:border-box}
html{overflow-x:hidden}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;overflow-x:hidden}
main{max-width:1240px;margin:0 auto;padding:28px 16px 80px}
a{color:var(--accent)}
h1{font-size:28px;margin:0 0 4px} h2{font-size:21px;margin:44px 0 10px;padding-top:6px;border-top:1px solid var(--line)} h3{font-size:16px;margin:18px 0 6px}
.purpose{font-size:17px;margin:4px 0 6px;max-width:900px}
.sub{color:var(--muted);margin:0 0 14px;font-size:13px}
.toc{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13.5px;margin:0 0 16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:12px;margin:8px 0 4px}
.tile{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:12px 16px}
.tile .num{font-size:34px;font-weight:650;line-height:1.1;font-variant-numeric:tabular-nums}
.tile .lab{font-size:15px;font-weight:600;margin-top:2px}
.tile .src{font-size:12.5px;color:var(--muted);margin-top:4px}
.answer{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:14px 18px;font-size:15.5px;margin:10px 0}
.answer.small{font-size:14.5px}
.prose{max-width:960px} .prose p,.prose li{max-width:900px}
pre{margin:6px 0 12px;background:var(--code);border-radius:6px;padding:9px 11px;overflow-x:auto;font:12.5px/1.5 ui-monospace,Menlo,monospace;max-width:100%}
pre.cmd{border-left:3px solid var(--accent)} pre.out{background:var(--card);border:1px solid var(--line);margin-top:-6px}
code{font:12.5px ui-monospace,Menlo,monospace;background:var(--code);padding:1px 4px;border-radius:4px;overflow-wrap:anywhere}
pre code{background:none;padding:0;overflow-wrap:normal}
.hero{margin:20px 0 0} .hero video{width:100%;border-radius:8px;border:1px solid var(--line);background:#000;display:block;aspect-ratio:16/10}
figcaption{color:var(--muted);font-size:13px;margin-top:6px}
.scroll{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;font-size:13px}
table.doc,.prose table{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:6px 0 12px}
table.doc th,table.doc td,.prose th,.prose td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
table.doc th,.prose th{color:var(--muted);font-weight:500;font-size:12.5px}
.prose table{display:block;overflow-x:auto;max-width:100%}
.num-table td{font-variant-numeric:tabular-nums;white-space:nowrap}
/* WHY: a body name broken mid-word reads as noise; wide tables scroll inside their own box instead */
table.doc td code{overflow-wrap:normal;white-space:nowrap} table.verdicts td:first-child{white-space:nowrap}
td.r,th.r{text-align:right!important;font-variant-numeric:tabular-nums;white-space:nowrap}
.funnel .what{color:var(--muted);font-size:12px;max-width:440px}
.funnel .barcell{min-width:220px;white-space:nowrap} .funnel .bar{display:inline-block;height:12px;border-radius:0 4px 4px 0;background:var(--brute);vertical-align:-1px;max-width:150px;margin-right:6px}
.funnel .bar.hot{background:var(--fast)} .funnel .barcell span{font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(480px,100%),1fr));gap:18px;margin:14px 0}
.shot{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
.shot img{width:100%;height:auto;display:block;border-radius:6px;background:#111}
.shot.narrow img{max-height:520px;width:auto;max-width:100%;margin:0 auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:14px;margin:10px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;font-size:14px}
.card h3{margin:0 0 6px;font-size:15.5px} .card p{margin:4px 0}
.matrices{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:18px;margin:12px 0}
.mcard{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 6px 6px;min-width:0}
.mcard h3{margin:0 10px 6px;font-size:15px} .mcard h3 code{font-size:12px}
/* WHY: the widget's hover crosshair paints its label white (made for viser's dark panel); keep page ink here */
.mcard .rcm-lab,.mcard .rcm-num{color:var(--fg)!important}
.vs{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.vs.v-checked{background:#3d7fd9}.vs.v-never{background:rgba(140,150,165,.20);box-shadow:inset 0 0 0 1px rgba(140,150,165,.35)}
.vs.v-adjacent{background:rgba(140,150,165,.62)}.vs.v-default{background:rgba(155,135,210,.72)}.vs.v-always{background:rgba(80,170,145,.78)}
.chart{overflow-x:auto;max-width:100%;margin:8px 0 4px}
.chart-svg{display:block;width:100%;min-width:560px;max-width:780px;height:auto}
.chart-svg text{font:12px -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;fill:var(--fg)}
.chart-svg .axis{fill:var(--muted);font-size:11px} .chart-svg .val{fill:var(--muted);font-size:11.5px} .chart-svg .val.strong{fill:var(--fg);font-weight:600}
.chart-svg .grid{stroke:var(--grid);stroke-width:1}
.chart-svg .m-brute{fill:var(--brute)} .chart-svg .m-fast{fill:var(--fast)}
.chart-svg .line{fill:none;stroke-width:2;stroke-linejoin:round} .chart-svg .line.s1{stroke:var(--s1)} .chart-svg .line.s2{stroke:var(--s2)} .chart-svg .line.s3{stroke:var(--s3)}
.chart-svg .dot{stroke:var(--card);stroke-width:2} .chart-svg .dot.s1{fill:var(--s1)} .chart-svg .dot.s2{fill:var(--s2)} .chart-svg .dot.s3{fill:var(--s3)}
.chart-svg .mark10k{stroke:var(--muted);stroke-dasharray:4 4;stroke-width:1.2}
.legend-row{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;margin:6px 0 0}
.sw-l{display:inline-block} .sw-l i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.sw-l i.s1{background:var(--s1)} .sw-l i.s2{background:var(--s2)} .sw-l i.s3{background:var(--s3)}
.note{color:var(--muted);font-size:13px;max-width:960px}
.handoff{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:10px;padding:6px 20px 12px;margin:14px 0 8px}
.handoff h3{font-size:17px;margin:16px 0 6px} .handoff li{margin:3px 0} .handoff p,.handoff li{max-width:960px}
.handoff.placeholder{border-left-color:#e0a030}
footer{color:var(--muted);font-size:12.5px;margin-top:40px;border-top:1px solid var(--line);padding-top:12px}
@media (max-width:860px){h1{font-size:24px} .tile .num{font-size:28px}}
</style></head><body><main>
<h1>robot_collision</h1>
<p class="purpose">A robot description in, a valid Allowed Collision Matrix out — fast, and proved equal to brute force.</p>
<p class="sub">@@SUB@@ @@REPORT_LINK@@</p>
@@HANDOFF@@
<nav class="toc"><a href="#in-out">In and out</a><a href="#matrix">The matrix</a><a href="#fast">Fast = brute</a><a href="#two-robots">Two robots</a><a href="#moveit">vs MoveIt</a><a href="#api">API</a><a href="#stock">Stock vs ours</a></nav>
<div class="tiles">@@TILES@@</div>
@@HERO@@
<div class="grid">@@STILLS@@</div>
@@SECTIONS@@
<footer>@@FOOTER@@</footer>
</main></body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true", help=f"write {REPORT.relative_to(ROOT)} (handoff on top) instead")
    parser.add_argument("--recompute", action="store_true", help="ignore the tmpfs cache of computed evidence")
    args = parser.parse_args()
    build(args.report, args.recompute)
    return 0


if __name__ == "__main__":
    sys.exit(main())
