"""The Allowed Collision Matrix as self-contained HTML + inline CSS (no ``<script>``).

    html = matrix_html(analysis, selected_pair=("arm_link1", "post"))

One cell per body pair, coloured by its verdict, bodies grouped by `CollisionAnalysis.groups`
(robot / scene) with separators; a legend with counts; a tooltip on every cell that says WHY
("arm_link2 × post — Checked: 387 of 10,000 samples touch (3.9 %); swept boxes overlap").

The same function serves the viser panel (``interactive=True``: one delegated ``onclick`` on the
wrapper writes ``pair:a|b`` / ``body:a`` into the viser text widget labelled ``Selection`` through
viser-3d-viewer's ``window.__v3d.setWidget``) and a static page (``interactive=False``: no
handlers). viser 1.1.1 renders `gui.add_html` with React's ``dangerouslySetInnerHTML``, so inline
event attributes run while ``<script>`` would not; nothing here needs a script. ``setWidget`` looks
the label up in the whole document, not in the matrix's own panel, so the matrix may live in the
docked control panel or in a floating `add_panel()` window; exactly one mounted widget may carry
the label (the viewer keeps the Selection box in the same tab as the matrix, so both mount together).

Two robots (`analysis.CollisionAnalysis.independent`, ``cross_robot="runtime"``): a pair of moving
links from two different robots is Checked without being sampled — left to runtime. Its cell is
hatched, and its text says so instead of quoting sample counts it never had (`runtime_pair`).

Pure: numpy + stdlib, nothing from viser.
"""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Mapping

import numpy as np

from .analysis import VERDICTS, CollisionAnalysis

SELECTION_LABEL = "Selection"
"""The viser text widget the matrix writes into (and Python reads); also typed by hand."""
NEAR_MISS_M = 0.005
"""A Never pair whose closest approach over the samples is under this is flagged amber: it never
touched, but a slightly different sample set or a tolerance could make it touch."""
LABEL_CHARS = 22
"""Row labels longer than this get a middle ellipsis (the full name stays in the tooltip)."""

# WHY these colours: one calm answer first (Zach's dashboard rule). Checked is the answer a planner
# acts on, so it is the one saturated colour, and it is blue, not red: being checked is normal, not
# an alarm. The four allowed verdicts are muted and translucent, so they read on viser's dark panel
# and on a light static page alike. Amber is reserved for a problem (a Never pair that nearly
# touched); nothing here is red.
CELL_CSS = {
    "Checked": "#3d7fd9",
    "Never": "rgba(140,150,165,0.20)",
    "Adjacent": "rgba(140,150,165,0.62)",
    "Default": "rgba(155,135,210,0.72)",
    "Always": "rgba(80,170,145,0.78)",
}
VERDICT_RGB = {
    "Checked": (61, 127, 217),
    "Never": (120, 128, 140),
    "Adjacent": (128, 138, 155),
    "Default": (155, 135, 210),
    "Always": (80, 170, 145),
}
"""The same verdict colours as RGB for the 3D scene (Never is drawn ghosted there)."""
AMBER = "#e0a030"
LEGEND_ORDER = ("Checked", "Never", "Adjacent", "Default", "Always")
VERDICT_MEANING = {
    "Checked": "the planner tests it",
    "Never": "never touched in any sample",
    "Adjacent": "joined by a joint",
    "Default": "touching at the default pose",
    "Always": "touching in (almost) every sample",
}
RUNTIME_LABEL = "Checked at runtime (two robots' moving links)"
RUNTIME_MEANING = ("Two robots' moving links: the planner checks them at runtime, after both arms are "
                   "planned. Never sampled, never disabled.")
RUNTIME_HATCH = "repeating-linear-gradient(135deg,#3d7fd9 0 2px,rgba(61,127,217,.32) 2px 4px)"


# ── selection text (the contract between the matrix, the text box and Python) ────────────────


def selection_value(pair: tuple[str, str] | None = None, body: str | None = None) -> str:
    """``pair:a|b`` or ``body:a`` or ``""`` — what the Selection widget holds."""
    if pair is not None:
        return f"pair:{pair[0]}|{pair[1]}"
    if body is not None:
        return f"body:{body}"
    return ""


def parse_selection(text: str, names: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    """Read what a human or the matrix typed: ``("pair", (a, b))``, ``("body", (a,))`` or
    ``("none", ())``. Accepts ``pair:a|b``, ``a|b``, ``a × b``, ``body:a`` and a bare body name.
    Raises ValueError naming what is wrong (an unknown body, a pair of one body)."""
    known = set(names)
    raw = (text or "").strip()
    if not raw:
        return "none", ()
    kind = None
    for prefix in ("pair:", "body:"):
        if raw.startswith(prefix):
            kind, raw = prefix[:-1], raw[len(prefix):].strip()
    parts = None
    for sep in ("|", " × ", "×"):
        if sep in raw:
            parts = [p.strip() for p in raw.split(sep)]
            break
    if parts is None:
        if kind == "pair":
            raise ValueError(f"a pair needs two bodies, 'pair:a|b'; got {text!r}")
        if raw not in known:
            raise ValueError(f"no body named {raw!r}")
        return "body", (raw,)
    if kind == "body" or len(parts) != 2:
        raise ValueError(f"a pair is two bodies, 'pair:a|b'; got {text!r}")
    unknown = [p for p in parts if p not in known]
    if unknown:
        raise ValueError(f"no body named {unknown[0]!r}")
    if parts[0] == parts[1]:
        raise ValueError(f"a pair needs two different bodies; got {text!r}")
    return "pair", (parts[0], parts[1])


# ── pure helpers over one analysis ──────────────────────────────────────────────────────────


def paired_bodies(analysis: CollisionAnalysis) -> list[int]:
    """Indices of the bodies that appear in at least one pair (those with collision geometry)."""
    return sorted({int(x) for x in np.asarray(analysis.pairs).ravel()})


def matrix_order(analysis: CollisionAnalysis) -> list[tuple[str, list[int]]]:
    """The paired bodies grouped by `groups`, groups in order of first appearance, bodies in
    world order inside a group: ``[(group, [body index, ...]), ...]``."""
    out: dict[str, list[int]] = {}
    for i in paired_bodies(analysis):
        out.setdefault(analysis.groups[i], []).append(i)
    return list(out.items())


def canonical_pair(analysis: CollisionAnalysis, a: str, b: str) -> tuple[str, str]:
    """``(a, b)`` in world body order — the one spelling a pair has in the Selection text."""
    i, j = analysis.body_names.index(a), analysis.body_names.index(b)
    return (a, b) if i <= j else (b, a)


def swept_overlap(analysis: CollisionAnalysis, i: int, j: int) -> bool:
    """Do bodies i and j's swept boxes (the world box each swept over every sample) overlap?
    If not, no sample can have them touching."""
    box = np.asarray(analysis.swept_boxes)
    lo_i, hi_i = box[i]
    lo_j, hi_j = box[j]
    return bool(np.all(lo_i <= hi_j) and np.all(lo_j <= hi_i))


def runtime_pair(analysis: CollisionAnalysis, k: int) -> bool:
    """Pair ``k`` is left to runtime: moving links of two different robots (``independent[k]``) under
    ``cross_robot="runtime"`` (the default; Zach, 2026-11-23: "we would do that during runtime after
    planning both arms"). Checked, never sampled, never disabled. Under ``"sampled"`` (MoveIt's rule)
    the same pair is sampled like any other and is not a runtime pair."""
    independent = getattr(analysis, "independent", None)
    return (independent is not None and bool(np.asarray(independent)[k]) and analysis.verdict[k] == "Checked"
            and getattr(analysis, "cross_robot", "sampled") != "sampled")


def runtime_pairs(analysis: CollisionAnalysis) -> list[int]:
    """Every pair left to runtime (`runtime_pair`)."""
    return [k for k in range(len(analysis.verdict)) if runtime_pair(analysis, k)]


def no_touch_pairs(analysis: CollisionAnalysis) -> list[int]:
    """Pairs whose closest approach over the samples is the evidence: the Never pairs. (A runtime
    pair is never sampled, so the samples are no evidence for it.)"""
    return [k for k, v in enumerate(analysis.verdict) if v == "Never"]


def runtime_line(analysis: CollisionAnalysis) -> str:
    """"N pairs between the two arms' moving links are left to runtime" ("" when none)."""
    ks = runtime_pairs(analysis)
    if not ks:
        return ""
    count = int((analysis.stats or {}).get("pairs_left_to_runtime", len(ks)) or len(ks))
    groups = {analysis.groups[int(i)] for k in ks for i in analysis.pairs[k]}
    between = "the two arms'" if len(groups) == 2 else "different robots'"
    return (f"{count:,} pair{'s' if count != 1 else ''} between {between} moving links "
            f"{'are' if count != 1 else 'is'} left to runtime")


def middle_ellipsis(text: str, limit: int = LABEL_CHARS) -> str:
    """``text`` if it fits, else its start and end around an explicit "…" (never a silent clip)."""
    if len(text) <= limit:
        return text
    keep = limit - 1
    head = (keep + 1) // 2
    return text[:head] + "…" + text[len(text) - (keep - head):]


def _pct(hits: int, tested: int) -> str:
    if not tested:
        return "—"
    pct = 100.0 * hits / tested
    return f"{pct:.1f} %" if pct >= 0.1 or hits == 0 else f"{pct:.2f} %"


def pair_evidence(analysis: CollisionAnalysis, k: int, closest_m: float | None = None) -> str:
    """Why pair ``k`` got its verdict, in words (the tooltip after "a × b — Verdict: ")."""
    verdict = analysis.verdict[k]
    i, j = (int(x) for x in analysis.pairs[k])
    hits, tested = int(analysis.hits[k]), int(analysis.tested[k])
    boxes = "swept boxes overlap" if swept_overlap(analysis, i, j) else "swept boxes never overlap"
    if verdict == "Adjacent":
        return "joined by a joint, so never sampled"
    if verdict == "Default":
        return "touching at the default pose (default_hit), so never sampled"
    if verdict == "Never":
        text = f"0 of {tested:,} samples; {boxes}"
        if closest_m is not None:
            text += f"; closest approach {closest_m * 1000:.1f} mm"
        return text
    if runtime_pair(analysis, k):
        # WHY the rule, never a count: the pair was not sampled, so "0 of 10,000" would claim tests
        # that never ran. The planner checks it once both arms are planned.
        return "two robots' moving links: left to runtime, checked after both arms are planned; never sampled"
    if tested < analysis.n_samples:
        # WHY no percentage: a method that stops a pair once its verdict is settled (fast) leaves
        # lower-bound counts; "1 of 9,729 (0.0 %)" would read as a rare contact when it is not.
        method = (analysis.stats or {}).get("method", "the method")
        return (f"at least {hits:,} touching sample{'s' if hits != 1 else ''} among the {tested:,} resolved "
                f"({method} stopped once the verdict was settled); {boxes}")
    return f"{hits:,} of {tested:,} samples touch ({_pct(hits, tested)}); {boxes}"


def pair_title(analysis: CollisionAnalysis, row: str, col: str, k: int, closest_m: float | None = None) -> str:
    return f"{row} × {col} — {analysis.verdict[k]}: {pair_evidence(analysis, k, closest_m)}"


def _pair_lookup(analysis: CollisionAnalysis) -> dict[tuple[int, int], int]:
    return {(int(i), int(j)): k for k, (i, j) in enumerate(np.asarray(analysis.pairs).tolist())}


def _fmt_seconds(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def summary_html(analysis: CollisionAnalysis, closest: Mapping[tuple[str, str], float] | None = None,
                 *, near_miss: float = NEAR_MISS_M) -> str:
    """The calm one-line answer, then how it was found: "ACM: 5 of 21 pairs checked, 16 allowed",
    with two robots "36 pairs between the two arms' moving links are left to runtime", then method,
    samples, seed, time, narrowphase calls; the closest Never pair when known."""
    counts = analysis.counts()
    total = len(analysis.verdict)
    checked = counts.get("Checked", 0)
    stats = analysis.stats or {}
    how = [str(stats.get("method", "?")), f"{analysis.n_samples:,} samples", f"seed {analysis.seed}"]
    if "seconds" in stats:
        how.append(_fmt_seconds(float(stats["seconds"])))
    if "narrowphase_calls" in stats:
        how.append(f"{int(stats['narrowphase_calls']):,} narrowphase calls")
    parts = [
        '<div class="rcs">',
        f'<div class="rcs-head">ACM: <b>{checked} of {total}</b> pairs checked, '
        f'{total - checked} allowed</div>',
        f'<div class="rcs-how">{html.escape(" · ".join(how))}</div>',
    ]
    never_pairs = counts.get("Never", 0)
    names = analysis.body_names
    never_set = {(names[int(i)], names[int(j)]) for (i, j), v in zip(analysis.pairs.tolist(), analysis.verdict,
                                                                      strict=True) if v == "Never"}
    never_closest = {p: d for p, d in (closest or {}).items() if p in never_set}
    if never_closest:
        (a, b), dist = min(never_closest.items(), key=lambda item: item[1])
        flag = dist < near_miss
        done = len(never_closest)
        scope = "" if done >= never_pairs else f" (so far, {done} of {never_pairs})"
        parts.append(
            f'<div class="rcs-near{" rcs-amber" if flag else ""}" title="{html.escape(a)} × {html.escape(b)}">'
            f'Closest Never pair{scope}: <b>{dist * 1000:.1f} mm</b> — '
            f'{html.escape(middle_ellipsis(a, 18))} × {html.escape(middle_ellipsis(b, 18))}'
            f'{" — under " + format(near_miss * 1000, ".0f") + " mm" if flag else ""}</div>')
    elif never_pairs:
        parts.append('<div class="rcs-near">Closest Never pair: measuring…</div>')
    runtime = runtime_line(analysis)
    if runtime:
        parts.insert(2, f'<div class="rcs-run" title="Two robots\' moving links are checked at runtime, after '
                        f'both arms are planned: never sampled, never disabled">{html.escape(runtime)}</div>')
    unpaired = [n for i, n in enumerate(analysis.body_names) if i not in set(paired_bodies(analysis))]
    if unpaired:
        names = ", ".join(unpaired)
        parts.append(f'<div class="rcs-how" title="{html.escape(names)}">Not paired (no collision geometry): '
                     f'{html.escape(middle_ellipsis(names, 60))}</div>')
    parts.append("</div>")
    return _SUMMARY_CSS + "".join(parts)


_SUMMARY_CSS = """<style>
.rcs{font-size:12.5px;line-height:1.45;margin:2px 0 6px;padding:0 10px}
.rcs-head{font-size:14px}
.rcs-head b{font-weight:650}
.rcs-how{opacity:.68;font-size:11.5px}
.rcs-near{font-size:11.5px;opacity:.85}
.rcs-amber{color:#e0a030;opacity:1}
.rcs-run{font-size:11.5px;opacity:.85}
</style>"""


# ── the legend (a page of its own: the viewer's "Legend" tab) ─────────────────────────────────


def legend_html(analysis: CollisionAnalysis | None = None, *, near_miss: float = NEAR_MISS_M) -> str:
    """What every mark in the matrix means, with counts when `analysis` is given, then how to drive
    it. Self-contained (its own swatch CSS), so it renders in a tab the matrix is not in."""
    counts = analysis.counts() if analysis is not None else {}
    runtime = len(runtime_pairs(analysis)) if analysis is not None else None

    def row(swatch: str, name: str, meaning: str, count: int | None = None) -> str:
        n = f' <b>{count:,}</b>' if count is not None else ""
        return (f'<div class="rcl-row"><i class="rcl-sw" style="{swatch}"></i><div><b>{html.escape(name)}</b>{n}'
                f'<div class="rcl-m">{html.escape(meaning)}</div></div></div>')

    allowed = {"Never": "allowed: no sample touched",
               "Adjacent": "allowed: joined by a joint, never sampled",
               "Default": "allowed: touching at the default pose, never sampled",
               "Always": "allowed: touching in more than 95 % of the samples (a modelling artefact)"}
    rows = [row(f"background:{CELL_CSS['Checked']}", "Checked",
                "the planner tests it: some samples touch, some do not", counts.get("Checked"))]
    if runtime is None or runtime:
        rows.append(row(f"background:{RUNTIME_HATCH}", "Checked at runtime", RUNTIME_MEANING, runtime))
    rows += [row(f"background:{CELL_CSS[v]}", v, allowed[v], counts.get(v)) for v in ("Never", "Adjacent",
                                                                                     "Default", "Always")]
    rows.append(row(f"box-shadow:inset 0 0 0 2px {AMBER}", "Amber ring",
                    f"a Never pair that came within {near_miss * 1000:.0f} mm in some sample"))
    rows.append(row("background:radial-gradient(circle,#fff 0 35%,transparent 40%)", "Dot",
                    "a Checked pair touching at the pose shown"))
    how = ("Click a cell for the pair, a row label or column number for the body, or a body in 3D; "
           "type pair:a|b, a × b or a body name in Selection. Click the selection again to clear it. "
           "A pair poses the world at its witness: the first touching sample, the default pose, or for a "
           "Never pair the sample where it came closest. A runtime pair shows the default pose.")
    return ('<style>.rcl{font-size:12px;line-height:1.4;padding:2px 10px 8px}'
            '.rcl-row{display:flex;gap:8px;align-items:flex-start;margin:0 0 6px}'
            '.rcl-sw{flex:0 0 12px;width:12px;height:12px;border-radius:2px;margin-top:2px}'
            '.rcl-m{opacity:.72;font-size:11.5px}.rcl-how{opacity:.72;font-size:11.5px;margin-top:8px;'
            'border-top:1px solid rgba(150,160,175,.3);padding-top:6px}</style>'
            f'<div class="rcl">{"".join(rows)}<div class="rcl-how">{html.escape(how)}</div></div>')


# ── the matrix ──────────────────────────────────────────────────────────────────────────────


def matrix_html(
    analysis: CollisionAnalysis,
    *,
    selected_pair: tuple[str, str] | None = None,
    selected_body: str | None = None,
    interactive: bool = True,
    touching: Iterable[tuple[str, str]] = (),
    closest: Mapping[tuple[str, str], float] | None = None,
    near_miss: float = NEAR_MISS_M,
    widget_label: str = SELECTION_LABEL,
) -> str:
    """The matrix + legend as one HTML string.

    - `selected_pair` / `selected_body`: highlighted (the pair's cell, or the body's row and
      column); everything else dims.
    - `touching`: pairs drawn with a dot — those in contact at the pose the viewer shows.
    - `closest`: Never pairs' closest approach (m) where known — in the tooltip, and an amber
      ring when under `near_miss`.
    - `interactive`: a click on a cell / row label / column number writes the Selection widget
      (clicking the current selection again clears it).
    """
    names = analysis.body_names
    order = matrix_order(analysis)
    flat = [i for _, members in order for i in members]
    n = len(flat)
    lookup = _pair_lookup(analysis)
    closest = dict(closest or {})
    touch = {canonical_pair(analysis, a, b) for a, b in touching}
    sel_pair = canonical_pair(analysis, *selected_pair) if selected_pair else None
    sel_rows = set(sel_pair) if sel_pair else ({selected_body} if selected_body else set())
    current = selection_value(sel_pair, None if sel_pair else selected_body)
    group_start = {members[0] for _, members in order[1:]}  # first body of every group but the first
    pos = {i: p for p, i in enumerate(flat)}

    def data_s(value: str) -> str:
        return f' data-s="{html.escape(value)}"' if interactive else ""

    cells: list[str] = []
    near_any = False
    # Row 1: group bands over the columns.
    cells.append('<div class="rcm-corner"></div>')
    for group, members in order:
        cells.append(f'<div class="rcm-gcol" style="grid-column:span {len(members)}" '
                     f'title="{html.escape(group)}">{html.escape(group)}</div>')
    # Row 2: column numbers (the row list below is their key).
    cells.append('<div class="rcm-corner rcm-key">#</div>')
    for p, i in enumerate(flat):
        cls = ["rcm-num", f"H{p}"]
        if i in group_start:
            cls.append("gl")
        if names[i] in sel_rows:
            cls.append("on")
        cells.append(f'<div class="{" ".join(cls)}" title="{p + 1}: {html.escape(names[i])}"'
                     f'{data_s(selection_value(body=names[i]))}>{p + 1}</div>')
    # Body rows, a group label row before each group.
    for group, members in order:
        cells.append(f'<div class="rcm-grow" style="grid-column:1 / span {n + 1}" '
                     f'title="{html.escape(group)}">{html.escape(group)}</div>')
        for i in members:
            r = pos[i]
            row_on = names[i] in sel_rows
            label = middle_ellipsis(names[i])
            cls = ["rcm-lab", f"L{r}"] + (["on"] if row_on else [])
            cells.append(f'<div class="{" ".join(cls)}" title="{r + 1}: {html.escape(names[i])}"'
                         f'{data_s(selection_value(body=names[i]))}><span class="rcm-idx">{r + 1}</span>'
                         f'{html.escape(label)}</div>')
            for c, j in enumerate(flat):
                cls = ["rcm-c", f"r{r}", f"c{c}"]
                if j in group_start:
                    cls.append("gl")
                if i == j:
                    cls.append("diag")
                    cells.append(f'<div class="{" ".join(cls)}"></div>')
                    continue
                k = lookup[(min(i, j), max(i, j))]
                verdict = analysis.verdict[k]
                pair = (names[min(i, j)], names[max(i, j)])
                cls.append("v-" + verdict.lower())
                in_focus = bool(sel_rows) and (names[i] in sel_rows or names[j] in sel_rows)
                if sel_pair and pair == sel_pair:
                    cls.append("sel")
                elif sel_rows and not in_focus:
                    cls.append("dim")
                dist = closest.get(pair)
                if verdict == "Never" and dist is not None and dist < near_miss:
                    cls.append("near")
                    near_any = True
                if runtime_pair(analysis, k):
                    cls.append("runtime")
                if pair in touch:
                    cls.append("touch")
                title = pair_title(analysis, names[i], names[j], k, dist)
                cells.append(f'<div class="{" ".join(cls)}" title="{html.escape(title)}"'
                             f'{data_s(selection_value(pair=pair))}></div>')

    counts = analysis.counts()
    legend = ['<div class="rcm-legend">']
    for verdict in LEGEND_ORDER:
        legend.append(f'<span class="rcm-li" title="{html.escape(verdict)}: {VERDICT_MEANING[verdict]}">'
                      f'<i class="rcm-sw v-{verdict.lower()}"></i>{verdict} <b>{counts.get(verdict, 0)}</b></span>')
    legend.append("</div>")
    notes = []
    runtime = runtime_pairs(analysis)
    if runtime:
        notes.append(f'<span title="{html.escape(RUNTIME_MEANING)}"><i class="rcm-sw v-checked runtime"></i>'
                     f'{html.escape(RUNTIME_LABEL)} <b>{len(runtime)}</b></span>')
    if touch:
        notes.append('<span><i class="rcm-dot"></i>touching at the pose shown</span>')
    if near_any:  # only a Never pair is a near miss; a Checked pair close by is already checked
        notes.append(f'<span><i class="rcm-ring"></i>Never, but within {near_miss * 1000:.0f} mm</span>')
    if notes:
        legend.append('<div class="rcm-legend rcm-notes">' + "".join(notes) + "</div>")

    click = ""
    if interactive:
        # One delegated handler: the nearest [data-s] under the click goes to the Selection widget;
        # clicking what is already selected clears it. __v3d is viser-3d-viewer's shim (FIFO write).
        label = html.escape(json.dumps(widget_label))
        click = (f' data-cur="{html.escape(current)}" onclick="var t=event.target.closest(\'[data-s]\');'
                 f"if(!t||!window.__v3d)return;var v=t.getAttribute('data-s');"
                 f"if(v===this.getAttribute('data-cur'))v='';window.__v3d.setWidget({label},v)\"")
    longest = max((len(middle_ellipsis(names[i])) for i in flat), default=4)
    style = f"--n:{n};--lab:min(calc({longest + 1}ch + 2.3em),42%)"
    return (_matrix_css(n) + f'<div class="rcm{" rcm-i" if interactive else ""}"{click}>'
            f'<div class="rcm-grid" style="{style}">' + "".join(cells) + "</div>" + "".join(legend) + "</div>")


def _matrix_css(n: int) -> str:
    """The stylesheet. WHY a grid of 1fr columns with square cells: the matrix scales with the
    panel width (viser's docked panel can be dragged wider), cell size = (width - labels) / n."""
    colours = "".join(f".rcm .v-{v.lower()}{{background:{c}}}" for v, c in CELL_CSS.items())
    # Hover crosshair: a cell under the pointer lights its row label and column number (CSS :has,
    # no script).
    hover = "".join(f".rcm-grid:has(.r{p}:hover) .L{p},.rcm-grid:has(.c{p}:hover) .H{p}"
                    f"{{color:#fff;background:rgba(61,127,217,.35)}}" for p in range(n))
    return (
        "<style>"
        ".rcm{container-type:inline-size;font-size:11px;line-height:1.2;margin:2px 0 8px;padding:0 10px;user-select:none}"
        # WHY a definite label width (--lab, from the longest label, at most 42 %) and cells capped at
        # 26 px: a 7-body matrix stays compact, a 25-body one shrinks its cells to fit the panel (no
        # horizontal scroll). fit-content() lost to the cell tracks and clipped every label to "l…".
        ".rcm-grid{display:grid;grid-template-columns:var(--lab) repeat(var(--n),minmax(0,26px));gap:1px}"
        ".rcm-corner{min-width:0}"
        ".rcm-key{font-size:9px;opacity:.5;text-align:right;padding-right:3px;align-self:end}"
        ".rcm-gcol,.rcm-grow{font-size:9.5px;letter-spacing:.04em;text-transform:uppercase;opacity:.62;"
        "white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}"
        ".rcm-gcol{border-bottom:1px solid rgba(150,160,175,.45);padding:0 2px;text-align:center}"
        ".rcm-grow{padding:5px 0 1px;border-bottom:1px solid rgba(150,160,175,.30)}"
        ".rcm-num{font-size:clamp(6px,calc(60cqi / var(--n) * .58),10.5px);text-align:center;opacity:.72;"
        "overflow:hidden;min-width:0;align-self:end;padding-bottom:1px}"
        ".rcm-lab{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;padding-right:6px;"
        "align-self:center;opacity:.9;border-radius:2px}"
        ".rcm-idx{display:inline-block;min-width:1.9em;opacity:.5;font-size:.9em}"
        ".rcm-c{aspect-ratio:1/1;min-width:0;border-radius:1.5px;position:relative}"
        ".rcm-c.diag{background:transparent;box-shadow:inset 0 0 0 1px rgba(150,160,175,.12)}"
        ".rcm-c.gl,.rcm-num.gl{margin-left:3px}"
        ".rcm-c.dim{opacity:.30}"
        ".rcm-c.sel{outline:2px solid #fff;outline-offset:0;z-index:2}"
        ".rcm-c.near{box-shadow:inset 0 0 0 2px " + AMBER + "}"
        ".rcm-c.touch::after{content:'';position:absolute;left:30%;top:30%;width:40%;height:40%;"
        "border-radius:50%;background:#fff}"
        ".rcm-lab.on,.rcm-num.on{font-weight:700;opacity:1;color:#fff;background:rgba(61,127,217,.45)}"
        ".rcm-i .rcm-c:not(.diag),.rcm-i .rcm-lab,.rcm-i .rcm-num{cursor:pointer}"
        ".rcm-i .rcm-c:not(.diag):hover{outline:1px solid rgba(255,255,255,.85);z-index:1}"
        ".rcm-legend{display:flex;flex-wrap:wrap;gap:3px 10px;margin-top:6px;font-size:11px}"
        ".rcm-notes{opacity:.8;margin-top:2px}"
        ".rcm-li b{font-weight:650;margin-left:2px}"
        ".rcm-sw,.rcm-dot,.rcm-ring{display:inline-block;width:10px;height:10px;border-radius:2px;"
        "margin-right:4px;vertical-align:-1px}"
        ".rcm-dot{border-radius:50%;background:#fff;width:6px;height:6px;vertical-align:1px}"
        ".rcm-ring{box-shadow:inset 0 0 0 2px " + AMBER + "}"
        + colours + hover +
        # WHY a hatch of the Checked blue: a runtime pair IS checked (by the planner, later), so it
        # keeps the colour; the stripes say "not from samples".
        ".rcm .runtime{background:" + RUNTIME_HATCH + "}"
        "</style>"
    )


__all__ = [
    "AMBER",
    "CELL_CSS",
    "LEGEND_ORDER",
    "NEAR_MISS_M",
    "RUNTIME_LABEL",
    "RUNTIME_MEANING",
    "SELECTION_LABEL",
    "VERDICTS",
    "VERDICT_RGB",
    "canonical_pair",
    "legend_html",
    "matrix_html",
    "matrix_order",
    "middle_ellipsis",
    "no_touch_pairs",
    "pair_evidence",
    "pair_title",
    "paired_bodies",
    "parse_selection",
    "runtime_line",
    "runtime_pair",
    "runtime_pairs",
    "selection_value",
    "summary_html",
    "swept_overlap",
]
