"""The ACM analysis in viser: the collision matrix is the primary control, the bodies are in 3D.

    python -m robot_collision view planar_arm_scene
    python -m robot_collision view ur_cell --matrix docked          # the matrix inside the control panel
    python -m robot_collision view --urdf robot.urdf --samples 10000 --port 8080 --out ./acm

Zach, 2026-11-23: *"There should also 100% be like a collision matrix view ... when you highlight
the rows etc if the bodies in viser show up as well ... control over the visual and/or collision
mesh."* Goal: a clear, informative view of the analysis and the final ACM that gives confidence it
is right. So every verdict carries its evidence one click away:

- **Matrix** (`matrix_html`): a click on a cell selects the pair, on a row label / column number
  the body. Clicks write the visible ``Selection`` text widget through viser-3d-viewer's
  ``window.__v3d.setWidget`` bridge; typing ``pair:a|b`` / ``a × b`` / a body name there does the
  same (human/AI parity), and so does clicking a body in 3D.
- **Where the matrix lives** (Zach, 2026-11-23: "prototype making the ACM floating widget in
  viser"): ``floating`` (default) puts it in its own viser window (`gui.add_panel`, tabs Matrix /
  Evidence / Legend) that the user drags, resizes, minimises or docks; ``docked`` keeps it inside
  the control panel. A temporary bottom-right "Prototype" window switches the two live and the
  browser remembers the pick (viser's client localStorage); ``--matrix`` sets the default. The
  Selection box sits in the same tab as the matrix in both layouts, so the click bridge (which
  looks the label up in the whole page) always finds exactly one, mounted with the matrix.
- **Pair selected**: both bodies in two strong colours, everything else ghosted, the world posed at
  the pair's witness — the first touching sample (Checked / Always), the default pose (Default /
  Adjacent), or for a Never pair the sample where it came CLOSEST, with that distance in mm (exact:
  coal distance, branch-and-bound on the swept-box gap). A Never pair closer than
  `NEAR_MISS_M` is flagged amber. A pair left to runtime (two robots' moving links, never
  sampled) shows the default pose, plus its closest approach over the samples for scale.
- **Body selected**: it in a strong colour, every other body coloured by its verdict with it ("who
  can this link hit?"; Never partners ghosted).
- Geometry Visual / Collision / Both, swept-box wireframes, a sample scrubber (which checked pairs
  touch at sample k), ACM export (SRDF + JSON, written to ``--out`` and offered as a download), a
  world picker that swaps the scene without a restart.

Functional core first (numpy + coal, no viser), then the imperative shell that draws it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import coal
import numpy as np

from .analysis import CollisionAnalysis, analyze
from .geometry import Narrowphase, body_corners, world_boxes
from .matrix_html import (
    NEAR_MISS_M,
    SELECTION_LABEL,
    VERDICT_RGB,
    canonical_pair,
    legend_html,
    matrix_html,
    middle_ellipsis,
    no_touch_pairs,
    pair_evidence,
    paired_bodies,
    parse_selection,
    runtime_pair,
    selection_value,
    summary_html,
    swept_overlap,
)
from .world import World

# ======================================================================================
# Functional core — numpy + coal only.


def default_method() -> str:
    """``fast`` once lane A's fast.py is in the package, else the ``brute`` reference."""
    return "fast" if importlib.util.find_spec("robot_collision.fast") is not None else "brute"


def _transform(m: np.ndarray) -> coal.Transform3s:
    return coal.Transform3s(np.ascontiguousarray(m[:3, :3]), np.ascontiguousarray(m[:3, 3]))


def body_distance(geoms_i, geoms_j, pose_i: np.ndarray, pose_j: np.ndarray) -> float:
    """Smallest distance (m) between any collision shape of two bodies at their poses; <= 0 when
    touching. Thread-safe: a fresh coal request/result per call; the geometries are only read."""
    best = np.inf
    for geom_a, origin_a in geoms_i:
        tf_a = _transform(pose_i @ origin_a)
        for geom_b, origin_b in geoms_j:
            result = coal.DistanceResult()
            d = coal.distance(geom_a, tf_a, geom_b, _transform(pose_j @ origin_b), coal.DistanceRequest(), result)
            best = min(best, float(d))
    return best


def box_gaps(world: World, poses: np.ndarray, i: int, j: int) -> np.ndarray:
    """Per sample, the distance between the world boxes of bodies i and j ``(N,)``: a lower bound
    on their true distance, because each box contains its body (`geometry.world_boxes`)."""
    def bounds(k: int) -> tuple[np.ndarray, np.ndarray]:
        corners = body_corners(world.bodies[k])
        pts = np.einsum("nij,cj->nci", poses[:, k, :3, :3], corners) + poses[:, k, None, :3, 3]
        return pts.min(axis=1), pts.max(axis=1)

    lo_i, hi_i = bounds(i)
    lo_j, hi_j = bounds(j)
    gap = np.maximum(0.0, np.maximum(lo_j - hi_i, lo_i - hi_j))
    return np.linalg.norm(gap, axis=1)


def body_hull(body) -> coal.ConvexBase | None:
    """A convex hull CONTAINING the body's collision geometry, in its body frame: mesh vertices
    and the bounding-box corners of primitives (a primitive's own tessellation is inscribed, so it
    would not contain it). None when qhull cannot build one (flat or empty geometry)."""
    from robot_msgs.shape import Mesh

    from .geometry import local_corners

    chunks = []
    for shape in body.shapes:
        if isinstance(shape.geometry, Mesh):
            v = np.asarray(shape.geometry.vertices, float)
            chunks.append(v @ shape.origin[:3, :3].T + shape.origin[:3, 3])
        else:
            chunks.append(local_corners(shape))
    if not chunks:
        return None
    points = coal.StdVec_Vec3s()
    for p in np.concatenate(chunks):
        points.append(np.asarray(p, float))
    try:
        return coal.Convex.convexHull(points, False, "")
    except Exception:  # pragma: no cover - qhull refuses degenerate input
        return None


def hull_distance(hull_i, hull_j, pose_i: np.ndarray, pose_j: np.ndarray) -> float:
    """Distance between two bodies' hulls (GJK, a few us): a lower bound on the bodies' distance."""
    d = coal.distance(hull_i, _transform(pose_i), hull_j, _transform(pose_j), coal.DistanceRequest(),
                      coal.DistanceResult())
    return max(0.0, float(d))


def closest_approach(world: World, geoms, poses: np.ndarray, i: int, j: int,
                     cancelled: Callable[[], bool] = lambda: False,
                     hulls: tuple | None = None) -> tuple[float, int, int]:
    """The sample where bodies i and j come closest: ``(distance m, sample index, exact distance
    calls)``. Exact over the samples, branch and bound: samples are visited in order of their box
    gap (a lower bound) and the search stops once the next box gap cannot beat the best exact
    distance found; a sample whose hull distance (a tighter lower bound, `hulls` = (hull_i,
    hull_j)) cannot beat it either is skipped without the exact mesh distance."""
    lower = box_gaps(world, poses, i, j)
    best, best_sample, calls = np.inf, -1, 0
    use_hulls = hulls is not None and hulls[0] is not None and hulls[1] is not None
    for s in np.argsort(lower, kind="stable"):
        if lower[s] >= best or cancelled():
            break
        if use_hulls and hull_distance(hulls[0], hulls[1], poses[s, i], poses[s, j]) >= best:
            continue
        d = body_distance(geoms[i], geoms[j], poses[s, i], poses[s, j])
        calls += 1
        if d < best:
            best, best_sample = d, int(s)
    return float(best), best_sample, calls


def exact_hits(world: World, narrow: Narrowphase, poses: np.ndarray, i: int, j: int) -> int:
    """How many samples have bodies i and j touching, counted exactly (narrowphase only where
    their world boxes come within the margin: elsewhere they cannot touch)."""
    candidates = np.nonzero(box_gaps(world, poses, i, j) <= narrow.margin)[0]
    return int(sum(narrow.collide(i, j, poses[s, i], poses[s, j]) for s in candidates))


def first_touch(world: World, narrow: Narrowphase, poses: np.ndarray, i: int, j: int) -> int:
    """Index of the first sample where i and j touch, -1 if none (for a method that did not record
    one); narrowphase only where their boxes come within the margin."""
    for s in np.nonzero(box_gaps(world, poses, i, j) <= narrow.margin)[0]:
        if narrow.collide(i, j, poses[s, i], poses[s, j]):
            return int(s)
    return -1


def box_edges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The 12 edges of the axis box ``lo..hi`` as segments ``(12, 2, 3)``."""
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return np.stack([np.stack([c[a], c[b]]) for a, b in pairs])


def witness_rule(verdict: str) -> str:
    """Which pose proves a verdict: ``first_hit`` (Checked / Always), ``default`` (Default /
    Adjacent) or ``closest`` (Never)."""
    return {"Checked": "first_hit", "Always": "first_hit", "Never": "closest"}.get(verdict, "default")


def joint_readout(world: World, q: np.ndarray) -> list[tuple[str, str]]:
    """``[(joint, "12.3°"), ...]``: degrees for humans (data stays radians); a joint an adapter
    marked prismatic (``world.meta["joint_types"]``) in mm."""
    kinds = world.meta.get("joint_types") or {}
    if not isinstance(kinds, Mapping):
        kinds = dict(zip(world.joint_names, kinds, strict=False))
    out = []
    for name, value in zip(world.joint_names, np.asarray(q, float), strict=True):
        if str(kinds.get(name, "")).lower() == "prismatic":
            out.append((name, f"{value * 1000:.1f} mm"))
        else:
            out.append((name, f"{np.degrees(value):.1f}°"))
    return out


def world_bounds(analysis: CollisionAnalysis) -> tuple[np.ndarray, np.ndarray]:
    """The box every paired body stays inside over the samples (the swept boxes' union)."""
    boxes = np.asarray(analysis.swept_boxes)[paired_bodies(analysis)]
    finite = np.all(np.isfinite(boxes.reshape(len(boxes), -1)), axis=1)
    boxes = boxes[finite]
    if not len(boxes):
        return np.full(3, -0.5), np.full(3, 0.5)
    return boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)


# ======================================================================================
# Imperative shell — draws what the core decided.

SELECT_A = (255, 122, 217)  # the selected body / the pair's first body
SELECT_B = (92, 225, 230)  # the pair's second body
GHOST = (125, 132, 145)
GHOST_OPACITY = 0.14
OVERLAY = (170, 225, 255)  # the collision shell over visuals ("Both"), unselected
GROUP_PALETTE = ((150, 156, 166), (176, 160, 130), (120, 168, 160), (168, 140, 172), (140, 160, 190))
SWEPT_ALL = (150, 170, 200)
SELECTION_HINT = "pair:a|b, a × b or a body name; the matrix and 3D clicks write here"
GEOMETRY_MODES = ("Visual", "Collision", "Both")
SWEPT_MODES = ("Off", "Selection", "All")
PANEL_WIDTH_PX = 440  # WHY: ~25 bodies need ~11 px cells beside 36 % labels; viser's medium is 320 px
CONTROLS_WIDTH_PX = 340  # the control panel while the matrix floats: controls only
FLOAT_WIDTH_PX = 420  # the floating matrix window's default width (the cells scale with it)
FLOAT_AT = (16, 16)  # its default spot, px from the canvas' top-left (the view cube sits top-right)
FLOAT_COVERS = 0.40
"""While the matrix floats, "Frame selection" fits into the canvas right of this fraction. WHY a
fraction, not the window's pixels: viser never reports a window's position back (placement is
write-only), and the canvas' device pixels follow a DPR viser changes at run time; the window's
default spot covers the left ~40 % of the canvas on a 1440 px screen. A window the user moved
elsewhere is not followed: drag it aside, or turn Frame selection off."""
MATRIX_LAYOUTS = {"floating": "Floating window", "docked": "Docked in panel"}
"""Where the matrix lives: its own movable viser window, or inside the control panel."""
LAYOUT_KEY = "robot_collision.matrix_layout"
"""The browser's remembered pick (viser's client localStorage, per origin: host + port)."""


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def _lighten(rgb, amount: float = 0.45) -> tuple[int, int, int]:
    return tuple(int(c + (255 - c) * amount) for c in rgb)


def _esc(text: str) -> str:
    import html

    return html.escape(str(text))


@dataclass
class Loaded:
    """One world as the viewer holds it: its analysis plus caches for witnesses."""

    key: str
    world: World
    analysis: CollisionAnalysis
    narrow: Narrowphase
    gen: int
    _poses: np.ndarray | None = None
    closest: dict[tuple[str, str], tuple[float, int]] = field(default_factory=dict)
    first_hits: dict[int, int] = field(default_factory=dict)
    exact: dict[int, int] = field(default_factory=dict)
    _hulls: list | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def poses(self) -> np.ndarray:
        """FK of every sample ``(N, B, 4, 4)``, computed once on first use."""
        if self._poses is None:
            self._poses = self.world.poses(self.analysis.samples)
        return self._poses

    def pair_k(self, a: str, b: str) -> int:
        return self.analysis.pair_index(a, b)

    def hulls(self, i: int, j: int) -> tuple:
        """Both bodies' containing hulls, built once per body (read-only afterwards: thread-safe)."""
        with self.lock:
            if self._hulls is None:
                self._hulls = [body_hull(b) for b in self.world.bodies]
        return self._hulls[i], self._hulls[j]


class CollisionViewer:
    """The viewer: one viser server, one world shown at a time, swapped from the World dropdown.

    Read `state()` for what is applied right now (selection, pose, each body's colour); call
    `select("pair:a|b")` to drive it like the text box does.
    """

    def __init__(self, viewer, sources: dict[str, Callable[[], World]], initial: str, *,
                 samples: int = 10_000, seed: int = 0, method: str | None = None,
                 out_dir: str | Path | None = None, preloaded: Mapping[str, CollisionAnalysis] | None = None,
                 emit_state: bool = False, matrix: str = "floating"):
        if matrix not in MATRIX_LAYOUTS:
            raise ValueError(f"matrix must be one of {tuple(MATRIX_LAYOUTS)}, got {matrix!r}")
        self.viewer = viewer
        self.server = viewer.server
        self.sources = dict(sources)
        self.samples, self.seed = int(samples), int(seed)
        self.method = method or default_method()
        self.out_dir = Path(out_dir) if out_dir is not None else Path.cwd() / "acm"
        self.preloaded = dict(preloaded or {})
        self.emit_state = emit_state
        self._lock = threading.RLock()
        self._print_lock = threading.Lock()
        self._loaded: dict[str, Loaded] = {}
        self._gen = 0
        self.current: Loaded | None = None
        self.sel_kind, self.sel_names = "none", ()
        self.sel_error = ""
        self.pose_kind, self.sample_index = "default", 0
        self.pose_note = ""
        self.touching: list[tuple[str, str]] = []
        self.geometry_mode = "Visual"
        self.swept_mode = "Off"
        self._frames: list[Any] = []
        self._vis: list[list[Any]] = []
        self._col: list[list[Any]] = []
        self._base_rgb: list[list[tuple[int, int, int]]] = []
        self._applied: dict[str, dict[str, Any]] = {}
        self._centers: dict[str, list[float]] = {}
        self._last_matrix = ""
        self._sent: dict[int, str] = {}  # id(html handle) -> the content last sent to it
        self.matrix_layout = matrix
        self._swept_handle = None
        self._root = None
        self._suppress = False
        self._stopping = threading.Event()
        self._worker: threading.Thread | None = None
        self.exports: list[str] = []
        self._build_gui(initial)
        viewer.on_stop(self.close)
        self.set_matrix_layout(matrix)
        self.load(initial)
        self.server.on_client_connect(self._on_client_connect)

    # -- GUI ------------------------------------------------------------------------------
    def _build_gui(self, initial: str) -> None:
        import viser

        gui = self.server.gui
        self.world_dropdown = gui.add_dropdown("World", tuple(self.sources), initial_value=initial,
                                               hint="Swap the robot / cell shown; nothing restarts")
        # The docked layout: the matrix inside the control panel (shown only while it is picked).
        self.summary_docked = gui.add_html("")
        self.matrix_docked = gui.add_html("")
        self.selection_docked = gui.add_text(SELECTION_LABEL, initial_value="", hint=SELECTION_HINT)
        self.clear_docked = gui.add_button("Clear selection", color="gray")
        self.detail_docked = gui.add_html("")
        self._docked = (self.summary_docked, self.matrix_docked, self.selection_docked, self.clear_docked,
                        self.detail_docked)
        with gui.add_folder("View", expand_by_default=True):
            self.geometry = gui.add_dropdown("Geometry", GEOMETRY_MODES, initial_value="Visual",
                                             hint="Visual meshes, collision shapes, or both (collision translucent)")
            self.swept = gui.add_dropdown("Swept boxes", SWEPT_MODES, initial_value="Off",
                                          hint="The world box each body swept over every sample")
            self.witness = gui.add_checkbox("Pose at witness", True,
                                            hint="On a pair click, pose the world where its verdict is proved")
            self.follow = gui.add_checkbox("Frame selection", True,
                                           hint="On a click, zoom to the pair (or the body's swept box), "
                                                "keeping your view direction")
            self.slider = gui.add_slider("Sample", 0, max(self.samples - 1, 1), 1, 0,
                                         hint="Pose the world at sample k")
            self.default_button = gui.add_button("Default pose", color="gray")
            self.pose_html = gui.add_html("")
        with gui.add_folder("Export ACM", expand_by_default=False):
            self.srdf_button = gui.add_button("Export SRDF")
            self.json_button = gui.add_button("Export JSON")
            self.export_html = gui.add_html(f'<div style="font-size:11.5px;opacity:.75;padding:0 10px">Writes to '
                                            f'{_esc(self.out_dir)} and offers a download.</div>')
        self.viewer.camera.add_gui(bounds=self._bounds)
        self.about = gui.add_folder("About", expand_by_default=False)
        with self.about:
            gui.add_html(legend_html())

        # The floating layout: the matrix in its own window, tabs Matrix / Evidence / Legend. WHY the
        # Selection box in the Matrix tab, not the control panel: the click bridge finds the widget
        # by label anywhere in the page, but only while it is mounted, and a minimised (railed) control
        # panel unmounts its widgets (measured 2026-11-23: 20 inputs -> 0), which would leave the
        # matrix clicking into nothing. Same tab = mounted together.
        self.matrix_panel = gui.add_panel()
        with self.matrix_panel.add_tab("Matrix", viser.Icon.GRID_DOTS):
            self.summary_float = gui.add_html("")
            self.matrix_float = gui.add_html("")
            self.selection_float = gui.add_text(SELECTION_LABEL, initial_value="", hint=SELECTION_HINT)
            self.clear_float = gui.add_button("Clear selection", color="gray")
            self.caption_float = gui.add_html("")
        with self.matrix_panel.add_tab("Evidence", viser.Icon.FILE_SEARCH):
            self.detail_float = gui.add_html("")
        with self.matrix_panel.add_tab("Legend", viser.Icon.INFO_CIRCLE):
            self.legend_float = gui.add_html(legend_html())
        self.matrix_panel.float(x=FLOAT_AT[0], y=FLOAT_AT[1], width=FLOAT_WIDTH_PX)

        # The temporary prototype switch (Zach's rule for gated variants: an in-app drop-down,
        # bottom-right, remembered by the browser; never a URL flag). Delete with the losing layout.
        self.proto_panel = gui.add_panel()
        with self.proto_panel.add_tab("Prototype", viser.Icon.FLASK):
            gui.add_html('<div style="margin:0 10px 2px;padding:3px 8px;border:1px dashed rgba(224,160,48,.85);'
                         'border-radius:4px;font-size:11px;line-height:1.35;opacity:.85">Temporary: where the '
                         'collision matrix lives. This browser remembers the pick.</div>')
            self.layout_dropdown = gui.add_dropdown("Matrix layout", tuple(MATRIX_LAYOUTS.values()),
                                                    initial_value=MATRIX_LAYOUTS[self.matrix_layout],
                                                    hint="A floating window you can move, resize, minimise "
                                                         "and dock, or inside the control panel")
        self.proto_panel.float(x=-16, y=-16, width=260)

        def guarded(fn):
            def run(event):
                # WHY: viser swallows exceptions in GUI callbacks unless verbose.
                try:
                    fn(event)
                except Exception as error:  # pragma: no cover - surfaced on stderr
                    print(f"[robot_collision.viewer] {fn.__name__}: {error!r}", file=sys.stderr, flush=True)
                    raise
            return run

        self.world_dropdown.on_update(guarded(lambda e: self.load(self.world_dropdown.value)))
        for widget in (self.selection_docked, self.selection_float):
            widget.on_update(guarded(lambda e, w=widget: self._on_selection_widget(w)))
        for button in (self.clear_docked, self.clear_float):
            button.on_click(guarded(lambda e: self.select("")))
        self.layout_dropdown.on_update(guarded(self._on_layout_pick))
        self.geometry.on_update(guarded(lambda e: self._set_geometry(self.geometry.value)))
        self.swept.on_update(guarded(lambda e: self._set_swept(self.swept.value)))
        self.slider.on_update(guarded(lambda e: self._on_slider()))
        self.default_button.on_click(guarded(lambda e: self.show_default()))
        self.srdf_button.on_click(guarded(lambda e: self.export("srdf", e.client)))
        self.json_button.on_click(guarded(lambda e: self.export("json", e.client)))

    @property
    def selection(self):
        """The Selection text widget of the layout shown (the other one holds the same text)."""
        return self.selection_float if self.matrix_layout == "floating" else self.selection_docked

    # -- where the matrix lives -------------------------------------------------------------
    def set_matrix_layout(self, layout: str) -> None:
        """Show the matrix in its floating window (``"floating"``) or inside the control panel
        (``"docked"``), for every client; the content follows on the next render."""
        if layout not in MATRIX_LAYOUTS:
            raise ValueError(f"layout must be one of {tuple(MATRIX_LAYOUTS)}, got {layout!r}")
        with self._lock:
            self.matrix_layout = layout
            floating = layout == "floating"
            self._suppress = True
            try:
                if self.layout_dropdown.value != MATRIX_LAYOUTS[layout]:
                    self.layout_dropdown.value = MATRIX_LAYOUTS[layout]
            finally:
                self._suppress = False
            with self.server.atomic():
                for handle in self._docked:
                    handle.visible = not floating
                self.about.visible = not floating  # the Legend tab says the same while it floats
                self.matrix_panel.visible = floating
            # WHY re-assert the width on a switch: the docked matrix needs ~440 px, the controls alone
            # do not; it overrides a hand-dragged width only when the layout changes.
            self.server.gui.main_panel.set_width(CONTROLS_WIDTH_PX if floating else PANEL_WIDTH_PX)
            self.refresh(event="layout")

    def _on_layout_pick(self, event) -> None:
        if self._suppress:
            return
        layout = next(k for k, v in MATRIX_LAYOUTS.items() if v == self.layout_dropdown.value)
        self.set_matrix_layout(layout)
        if event.client is not None:
            event.client.local_storage.set_item(LAYOUT_KEY, layout)

    def _on_client_connect(self, client) -> None:
        """Apply the layout this browser picked last time (viser runs this in its thread pool)."""
        try:
            stored = client.local_storage.get_item(LAYOUT_KEY, timeout=5.0)
        except Exception:  # a browser that blocks storage, or one that left: keep the current layout
            return
        if stored in MATRIX_LAYOUTS and stored != self.matrix_layout:
            with self.viewer.writing() as ok:
                if ok:
                    self.set_matrix_layout(stored)

    def _bounds(self):
        if self.current is None:
            return (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)
        lo, hi = world_bounds(self.current.analysis)
        return tuple(lo), tuple(hi)

    # -- loading a world ------------------------------------------------------------------
    def load(self, key: str) -> None:
        """Show world `key` (analysing it first if it has not been yet)."""
        with self._lock:
            if self.current is not None and self.current.key == key:
                return
            self._gen += 1
            gen = self._gen
            loaded = self._loaded.get(key)
            if loaded is None:
                self.world_dropdown.disabled = True
                self._put(self.summary_float if self.matrix_layout == "floating" else self.summary_docked,
                          f'<div style="font-size:13px;padding:4px 10px">Analysing <b>{_esc(key)}</b> '
                          f'({self.samples:,} samples, {self.method})…</div>')
                try:
                    world = self.sources[key]()
                    analysis = self.preloaded.get(key)
                    if analysis is None:
                        analysis = analyze(world, samples=self.samples, seed=self.seed, method=self.method)
                    loaded = Loaded(key, world, analysis, Narrowphase(world, analysis.margin), gen)
                    self._loaded[key] = loaded
                finally:
                    self.world_dropdown.disabled = False
            loaded.gen = gen
            self.current = loaded
            self.sel_kind, self.sel_names, self.sel_error = "none", (), ""
            self._suppress = True
            try:
                if self.world_dropdown.value != key:
                    self.world_dropdown.value = key
                for widget in (self.selection_docked, self.selection_float):
                    widget.value = ""
                n = loaded.analysis.n_samples
                self.slider.max = max(n - 1, 1)
                self.slider.value = 0
            finally:
                self._suppress = False
            self.pose_kind, self.sample_index = "default", 0
            self._build_scene(loaded)
            self._frame_camera(loaded)
            self.refresh(event="load")
            self._start_worker(loaded)

    def _frame_camera(self, loaded: Loaded) -> None:
        # WHY the default pose, not the reach: the world opens in its default pose, and framing the
        # swept-box union left a Panda at ~10 % of the canvas. "Fit all" (Camera) frames the reach.
        boxes = world_boxes(loaded.world, loaded.world.poses(loaded.world.default_q)[None])[0]
        boxes = boxes[np.all(np.isfinite(boxes.reshape(len(boxes), -1)), axis=1)]
        lo, hi = (boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)) if len(boxes) else world_bounds(loaded.analysis)
        reach_lo, reach_hi = world_bounds(loaded.analysis)
        size = float(np.max(np.maximum(hi, reach_hi) - np.minimum(lo, reach_lo)))
        grid = self.viewer.grid
        # The grid is the floor under the default pose (the reach may dip below a robot's base).
        grid.position = (float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(lo[2]) - 1e-3)
        extent = max(1.0, float(np.ceil(size * 1.2)))
        grid.width = grid.height = extent
        grid.cell_size = extent / 20
        grid.section_size = extent / 4
        self.viewer.camera.fit_home(lo, hi, direction=(1.0, -1.2, 1.5), margin=1.3)
        self.viewer.camera.home()

    def _build_scene(self, loaded: Loaded) -> None:
        scene = self.server.scene
        if self._root is not None:
            self._root.remove()
        if self._swept_handle is not None:
            self._swept_handle.remove()
            self._swept_handle = None
        world = loaded.world
        root_name = f"/acm/w{loaded.gen}"
        self._root = scene.add_frame(root_name, show_axes=False)
        self._frames, self._vis, self._col, self._base_rgb = [], [], [], []
        groups = list(dict.fromkeys(world.groups))
        pose = world.poses(world.default_q)
        with self.server.atomic():
            for i, body in enumerate(world.bodies):
                frame = scene.add_frame(f"{root_name}/b{i}", show_axes=False, **self._pose_kw(pose[i]))
                fallback = GROUP_PALETTE[groups.index(body.group) % len(GROUP_PALETTE)]
                vis, col, base = [], [], []
                for k, shape in enumerate(body.visuals):
                    vis.append(self._add_mesh(f"{root_name}/b{i}/v{k}", shape, fallback, body.name))
                    base.append(self._shape_rgb(shape, fallback))
                for k, shape in enumerate(body.shapes):
                    col.append(self._add_mesh(f"{root_name}/b{i}/c{k}", shape, fallback, body.name))
                if not body.visuals:  # the collision shapes stand in as visuals
                    base = [self._shape_rgb(s, fallback) for s in body.shapes]
                self._frames.append(frame)
                self._vis.append(vis)
                self._col.append(col)
                self._base_rgb.append(base)
        self._applied = {}

    @staticmethod
    def _shape_rgb(shape, fallback) -> tuple[int, int, int]:
        if shape.rgba is None:
            return tuple(fallback)
        return tuple(int(round(255 * float(c))) for c in shape.rgba[:3])

    @staticmethod
    def _pose_kw(m: np.ndarray) -> dict[str, Any]:
        import viser.transforms as tf

        return {"position": tuple(float(v) for v in m[:3, 3]),
                "wxyz": tuple(float(v) for v in tf.SO3.from_matrix(m[:3, :3]).wxyz)}

    def _add_mesh(self, name: str, shape, rgb, body_name: str):
        from robot_msgs.shape import Mesh

        geometry = shape.geometry
        mesh = geometry if isinstance(geometry, Mesh) else geometry.to_mesh(32)
        handle = self.server.scene.add_mesh_simple(
            name, np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.uint32),
            color=tuple(rgb), flat_shading=False, side="double", **self._pose_kw(shape.origin))
        handle.on_click(lambda _event, body=body_name: self.select(selection_value(body=body)))
        return handle

    # -- selection ------------------------------------------------------------------------
    def select(self, text: str) -> None:
        """Select like the text box: ``pair:a|b``, ``a × b``, a body name, or "" to clear."""
        with self._lock:
            self._sync_selection_widgets(text)
            self._apply_selection(text)

    def _sync_selection_widgets(self, text: str, skip=None) -> None:
        """Both layouts' Selection boxes hold the same text (only one is shown)."""
        self._suppress = True
        try:
            for widget in (self.selection_docked, self.selection_float):
                if widget is not skip and widget.value != text:
                    widget.value = text
        finally:
            self._suppress = False

    def _on_selection_widget(self, widget) -> None:
        if self._suppress:
            return
        with self._lock:
            text = widget.value
            self._sync_selection_widgets(text, skip=widget)
            self._apply_selection(text)

    def _apply_selection(self, text: str) -> None:
        with self._lock:
            loaded = self.current
            if loaded is None:
                return
            try:
                kind, names = parse_selection(text, loaded.analysis.body_names)
                if kind != "none":
                    paired = {loaded.analysis.body_names[i] for i in paired_bodies(loaded.analysis)}
                    missing = [n for n in names if n not in paired]
                    if missing:
                        raise ValueError(f"{missing[0]!r} has no collision geometry, so it is never paired")
            except ValueError as error:
                # Keep what was applied (a half-typed name must not blank the view); say why.
                self.sel_error = f"{error}. Type pair:a|b, a × b or a body name."
                self._render_detail()
                return
            self.sel_error = ""
            if kind == "pair":
                names = canonical_pair(loaded.analysis, *names)
            self.sel_kind, self.sel_names = kind, tuple(names)
            if kind == "pair" and self.witness.value:
                self._pose_witness(loaded, names)
            self.refresh(event="select")

    def _pose_witness(self, loaded: Loaded, names: tuple[str, str]) -> None:
        k = loaded.pair_k(*names)
        verdict = loaded.analysis.verdict[k]
        if runtime_pair(loaded.analysis, k):
            # Never sampled, so no sample proves anything: show the default pose (Zach, 2026-11-23).
            self.pose_kind, self.pose_note = "default", "left to runtime, so no sample is its witness"
            return
        rule = witness_rule(verdict)
        if rule == "default":
            self.pose_kind, self.pose_note = "default", f"witness: the default pose ({verdict})"
            return
        if rule == "first_hit":
            sample = int(loaded.analysis.first_hit[k])
            if sample < 0:
                sample = loaded.first_hits.get(k, -2)
                if sample == -2:
                    i, j = (int(x) for x in loaded.analysis.pairs[k])
                    sample = first_touch(loaded.world, loaded.narrow, loaded.poses, i, j)
                    loaded.first_hits[k] = sample
            note = f"witness: first touching sample ({verdict})"
        else:
            dist, sample = self.closest(loaded, names)
            note = f"witness: closest approach, {dist * 1000:.1f} mm (Never)"
        if sample < 0:
            self.pose_kind, self.pose_note = "default", "no touching sample found; default pose"
            return
        self._set_sample(sample)
        self.pose_note = note

    def closest(self, loaded: Loaded, names: tuple[str, str]) -> tuple[float, int]:
        """A pair's closest approach over the samples (m, sample), cached."""
        names = canonical_pair(loaded.analysis, *names)
        hit = loaded.closest.get(names)
        if hit is None:
            i, j = (loaded.analysis.body_names.index(n) for n in names)
            dist, sample, _ = closest_approach(loaded.world, loaded.narrow.geoms, loaded.poses, i, j,
                                               hulls=loaded.hulls(i, j))
            hit = (dist, sample)
            loaded.closest[names] = hit
        return hit

    # -- pose -----------------------------------------------------------------------------
    def _set_sample(self, sample: int) -> None:
        self.pose_kind, self.sample_index = "sample", int(sample)
        self._suppress = True
        try:
            self.slider.value = int(sample)
        finally:
            self._suppress = False

    def _on_slider(self) -> None:
        if self._suppress:
            return
        with self._lock:
            self.pose_kind, self.sample_index = "sample", int(self.slider.value)
            self.pose_note = ""
            self.refresh(event="sample")

    def show_default(self) -> None:
        with self._lock:
            self.pose_kind, self.pose_note = "default", "the default pose"
            self.refresh(event="default")

    def current_q(self) -> np.ndarray:
        loaded = self.current
        if self.pose_kind == "sample" and loaded.analysis.n_samples:
            return np.asarray(loaded.analysis.samples[self.sample_index])
        return np.asarray(loaded.analysis.default_q)

    def _set_geometry(self, mode: str) -> None:
        with self._lock:
            self.geometry_mode = mode
            self.refresh(event="geometry")

    def _set_swept(self, mode: str) -> None:
        with self._lock:
            self.swept_mode = mode
            self.refresh(event="swept")

    # -- drawing --------------------------------------------------------------------------
    def refresh(self, event: str = "refresh") -> None:
        """Re-pose, re-colour and re-render everything from the current state."""
        with self._lock:
            loaded = self.current
            if loaded is None:
                return
            q = self.current_q()
            pose = loaded.world.poses(q)
            self.touching = self._touching(loaded, pose)
            with self.server.atomic():
                for i, frame in enumerate(self._frames):
                    kw = self._pose_kw(pose[i])
                    frame.position, frame.wxyz = kw["position"], kw["wxyz"]
                self._apply_styles(loaded)
                self._draw_swept(loaded)
            self._centers = {
                b.name: [round(float(v), 4) for v in (pose[i] @ (b.shapes or b.visuals)[0].origin)[:3, 3]]
                for i, b in enumerate(loaded.world.bodies) if b.shapes or b.visuals}
            self._render_panels(loaded, pose)
            if event == "select" and self.follow.value and self.sel_kind != "none":
                self._frame_selection(loaded, pose)
            self._emit(event, loaded)

    def _frame_selection(self, loaded: Loaded, pose: np.ndarray) -> None:
        """Zoom every client to the selection, keeping its own view direction: a pair at the pose
        shown (with room around it), a body over its swept box (everywhere it can reach)."""
        a = loaded.analysis
        idx = [a.body_names.index(n) for n in self.sel_names]
        if self.sel_kind == "pair":
            boxes = world_boxes(loaded.world, pose[None])[0][idx]
            margin = 1.5
        else:
            # A body: where it and everything it can hit (its Checked partners) ever go.
            chosen = idx[0]
            partners = [j for k, (p, q) in enumerate(a.pairs.tolist()) if chosen in (p, q)
                        and a.verdict[k] == "Checked" for j in (p, q) if j != chosen]
            boxes = np.asarray(a.swept_boxes)[[chosen, *partners]]
            margin = 1.2
        boxes = boxes[np.all(np.isfinite(boxes.reshape(len(boxes), -1)), axis=1)]
        if not len(boxes):
            return
        lo, hi = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
        for client in list(self.server.get_clients().values()):
            try:
                direction = np.asarray(client.camera.position) - np.asarray(client.camera.look_at)
            except AssertionError:  # a client whose camera has not reported yet
                continue
            if np.linalg.norm(direction) < 1e-9:
                continue
            if self.matrix_layout == "floating":
                self._fit_beside_window(client, lo, hi, direction, margin)
            else:
                self.viewer.camera.fit(lo, hi, direction=tuple(direction), client=client, margin=margin)

    @staticmethod
    def _fit_beside_window(client, lo, hi, direction, margin: float) -> None:
        """Fit the box into the canvas right of `FLOAT_COVERS` and centre it there, so a click in the
        floating matrix does not frame the pair behind the matrix (measured 2026-11-23: a Panda pair
        framed at the canvas centre sat mostly under the window)."""
        from viser_3d_viewer.camera import CameraPose, apply_pose, fit_pose, normalize

        try:
            fov_y, aspect = float(client.camera.fov), float(client.camera.aspect)
        except (AssertionError, ZeroDivisionError):
            return
        free = 1.0 - FLOAT_COVERS
        pose = fit_pose(lo, hi, direction, fov_y, aspect * free, margin)
        half_width = pose.distance * float(np.tan(np.arctan(np.tan(fov_y / 2) * aspect)))
        forward = -normalize(direction)
        right = normalize(np.cross(forward, np.asarray(pose.up, float)))
        # Moving the camera and its target left by s puts the box s to the right on screen; the free
        # part's centre is FLOAT_COVERS / 2 of the canvas width (= FLOAT_COVERS half-widths) right.
        shift = -FLOAT_COVERS * half_width * right
        apply_pose(client, CameraPose(tuple(np.asarray(pose.position) + shift),
                                      tuple(np.asarray(pose.look_at) + shift), pose.up))

    def _touching(self, loaded: Loaded, pose: np.ndarray) -> list[tuple[str, str]]:
        """Checked pairs in contact at this pose (what a planner would reject here)."""
        a = loaded.analysis
        out = []
        for k, (i, j) in enumerate(a.pairs.tolist()):
            if a.verdict[k] == "Checked" and loaded.narrow.collide(i, j, pose[i], pose[j]):
                out.append((a.body_names[i], a.body_names[j]))
        return out

    def body_style(self, loaded: Loaded, i: int) -> tuple[tuple[int, int, int] | None, float | None]:
        """``(rgb or None for the body's own colours, opacity or None for opaque)``."""
        a = loaded.analysis
        name = a.body_names[i]
        if self.sel_kind == "pair":
            if name == self.sel_names[0]:
                return SELECT_A, None
            if name == self.sel_names[1]:
                return SELECT_B, None
            return GHOST, GHOST_OPACITY
        if self.sel_kind == "body":
            chosen = self.sel_names[0]
            if name == chosen:
                return SELECT_A, None
            try:
                verdict = a.verdict_of(chosen, name)
            except KeyError:
                return GHOST, GHOST_OPACITY
            if verdict == "Never":
                return GHOST, GHOST_OPACITY
            return VERDICT_RGB[verdict], None
        return None, None

    def _apply_styles(self, loaded: Loaded) -> None:
        mode = self.geometry_mode
        applied = {}
        for i, body in enumerate(loaded.world.bodies):
            rgb, opacity = self.body_style(loaded, i)
            has_vis = bool(body.visuals)
            own = self._base_rgb[i]
            # Visual nodes (or the collision shapes standing in for missing visuals).
            vis_nodes = self._vis[i] if has_vis else self._col[i]
            show_vis = mode in ("Visual", "Both") or not has_vis
            for k, handle in enumerate(vis_nodes):
                colour = rgb if rgb is not None else own[k % len(own)] if own else GHOST
                self._style(handle, show_vis or (not has_vis and mode == "Collision"), colour, opacity)
            if has_vis:
                for handle in self._col[i]:
                    colour = rgb if rgb is not None else _lighten(own[0] if own else GHOST, 0.2)
                    if mode == "Collision":
                        self._style(handle, True, colour, opacity, wireframe=False)
                    elif mode == "Both":
                        # WHY a wireframe shell: a translucent tint of the same colour over the
                        # visual was invisible; edges show where the collision shape differs.
                        shell = OVERLAY if rgb is None else _lighten(colour, 0.55)
                        self._style(handle, True, shell, opacity, wireframe=True)
                    else:
                        self._style(handle, False, colour, opacity)
            shown = [h for h in self._vis[i] + self._col[i] if h.visible]
            applied[body.name] = {
                "color": _hex(shown[0].color) if shown else None,
                "opacity": shown[0].opacity if shown else None,
                "shown": len(shown),
                "wireframe": sum(bool(h.wireframe) for h in shown),
            }
        self._applied = applied

    @staticmethod
    def _style(handle, visible: bool, rgb, opacity: float | None, wireframe: bool | None = None) -> None:
        handle.visible = visible
        if visible:
            handle.color = tuple(int(c) for c in rgb)
            handle.opacity = opacity
            if wireframe is not None:
                handle.wireframe = wireframe

    def _draw_swept(self, loaded: Loaded) -> None:
        a = loaded.analysis
        if self.swept_mode == "All":
            chosen = [(i, SWEPT_ALL) for i in paired_bodies(a)]
        elif self.swept_mode == "Selection" and self.sel_kind != "none":
            colours = (SELECT_A, SELECT_B)
            chosen = [(a.body_names.index(n), colours[k]) for k, n in enumerate(self.sel_names)]
        else:
            chosen = []
        if not chosen:
            if self._swept_handle is not None:
                self._swept_handle.remove()
                self._swept_handle = None
            return
        boxes = np.asarray(a.swept_boxes)
        segments = np.concatenate([box_edges(*boxes[i]) for i, _ in chosen])
        colours = np.concatenate([np.broadcast_to(np.array(c, np.uint8), (12, 2, 3)) for _, c in chosen])
        self._swept_handle = self.server.scene.add_line_segments(
            "/acm/swept", segments.astype(np.float32), colours, thickness=1.6, thickness_units="screen")

    # -- panels ---------------------------------------------------------------------------
    def _closest_m(self, loaded: Loaded) -> dict[tuple[str, str], float]:
        return {pair: d for pair, (d, _) in dict(loaded.closest).items()}

    def _put(self, handle, content: str) -> None:
        """Send `content` to an html handle unless it already shows exactly that.
        WHY: the scrubber re-renders often, and the matrix is tens of kB."""
        if self._sent.get(id(handle)) != content:
            handle.content = content
            self._sent[id(handle)] = content

    def _render_panels(self, loaded: Loaded, pose: np.ndarray) -> None:
        a = loaded.analysis
        closest = self._closest_m(loaded)
        floating = self.matrix_layout == "floating"
        html_text = matrix_html(
            a, selected_pair=self.sel_names if self.sel_kind == "pair" else None,
            selected_body=self.sel_names[0] if self.sel_kind == "body" else None,
            touching=self.touching, closest=closest)
        self._last_matrix = html_text
        # Only the layout shown is written; a switch re-renders into the other one.
        self._put(self.summary_float if floating else self.summary_docked, summary_html(a, closest))
        self._put(self.matrix_float if floating else self.matrix_docked, html_text)
        if floating:
            self._put(self.legend_float, legend_html(a))
        self._render_detail(pose)
        self._render_pose(loaded)

    def _render_detail(self, pose: np.ndarray | None = None) -> None:
        """The selection's evidence: a calm head (who, verdict, why) and the detail under it. Docked:
        both under the matrix. Floating: the head under the matrix, everything in the Evidence tab."""
        loaded = self.current
        a = loaded.analysis
        head: list[str] = []
        more: list[str] = []
        if self.sel_error:
            head.append(f'<div style="opacity:.85">{_esc(self.sel_error)}</div>')
        if self.sel_kind == "none":
            head.append('<div style="opacity:.65">Click a cell (a pair), a row label (a body) or a body '
                        'in 3D.</div>')
        elif self.sel_kind == "pair":
            name_a, name_b = self.sel_names
            k = loaded.pair_k(name_a, name_b)
            verdict = a.verdict[k]
            runtime = runtime_pair(a, k)
            i, j = a.body_names.index(name_a), a.body_names.index(name_b)
            if pose is None:
                pose = loaded.world.poses(self.current_q())
            dist = body_distance(loaded.narrow.geoms[i], loaded.narrow.geoms[j], pose[i], pose[j])
            suffix = (" (allowed)" if verdict != "Checked" else " (left to runtime)" if runtime
                      else " (the planner checks it)")
            head.append(
                f'<div><span style="color:{_hex(SELECT_A)}">■</span> {_esc(name_a)} × '
                f'<span style="color:{_hex(SELECT_B)}">■</span> {_esc(name_b)} — <b>{verdict}</b>{suffix}</div>')
            head.append(f'<div style="opacity:.8">{_esc(pair_evidence(a, k))}</div>')
            if runtime:
                # For scale only: one pair, branch and bound over the samples' poses (cheap, cached).
                d, s = self.closest(loaded, (name_a, name_b))
                near = (f"they touch in some (e.g. sample {s:,})" if d <= 0
                        else f"they come within <b>{d * 1000:.1f} mm</b> (sample {s:,})")
                more.append(f'<div style="opacity:.85">For scale only: in the {a.n_samples:,} sampled poses '
                            f'(both arms at the same sample) {near}. The planner checks this pair at runtime, '
                            f'so no sample decides it.</div>')
            elif verdict in ("Checked", "Always") and int(a.tested[k]) < a.n_samples:
                # The method's counts are lower bounds (it stopped early); count exactly, once.
                if k not in loaded.exact:
                    loaded.exact[k] = exact_hits(loaded.world, loaded.narrow, loaded.poses, i, j)
                hits = loaded.exact[k]
                more.append(f'<div>Exact over all {a.n_samples:,} samples: <b>{hits:,}</b> touch '
                            f'({100.0 * hits / a.n_samples:.1f} %).</div>')
            closest = loaded.closest.get((name_a, name_b))
            if verdict == "Never" and closest is not None:
                d, s = closest
                amber = d < NEAR_MISS_M
                more.append(f'<div style="{"color:#e0a030" if amber else ""}">Closest approach over all '
                            f'{a.n_samples:,} samples: <b>{d * 1000:.1f} mm</b> at sample {s}'
                            f'{" — under %.0f mm: a near miss" % (NEAR_MISS_M * 1000) if amber else ""}</div>')
            where = f"sample {self.sample_index}" if self.pose_kind == "sample" else "the default pose"
            here = "touching" if dist <= 0 else f"{dist * 1000:.1f} mm apart"
            note = self.pose_note if self.pose_note and self.pose_note != where else ""
            more.append(f'<div>Shown: {_esc(where)}{" — " + _esc(note) if note else ""}'
                        f'; here they are <b>{here}</b>.</div>')
        else:
            name = self.sel_names[0]
            i = a.body_names.index(name)
            partners: dict[str, list[str]] = {}
            for k, (p, q) in enumerate(a.pairs.tolist()):
                if i in (p, q):
                    other = a.body_names[q if p == i else p]
                    partners.setdefault(a.verdict[k], []).append(other)
            counts = " · ".join(f"{v} {len(partners[v])}" for v in ("Checked", "Never", "Adjacent", "Default",
                                                                      "Always") if partners.get(v))
            head.append(f'<div><span style="color:{_hex(SELECT_A)}">■</span> <b>{_esc(name)}</b> '
                        f'<span style="opacity:.65">({_esc(a.groups[i])})</span> with the other bodies: '
                        f'{_esc(counts)}</div>')
            checked = partners.get("Checked", [])
            more.append(f'<div style="opacity:.85">Can hit (Checked): '
                        f'{_esc(", ".join(checked)) if checked else "nothing — every pair is allowed"}</div>')
            more.append('<div style="opacity:.65">3D: partners in their verdict colour; Never partners '
                        'ghosted.</div>')
        box = '<div style="font-size:12px;line-height:1.45;margin:2px 0 8px;padding:0 10px">'
        if self.matrix_layout == "floating":
            hint = ([] if self.sel_kind == "none" else
                    ['<div style="opacity:.55;font-size:11px">More in the Evidence tab: counts, closest '
                     'approach, the pose shown.</div>'])
            self._put(self.caption_float, box + "".join(head + hint) + "</div>")
            self._put(self.detail_float, box + "".join(head + more) + "</div>")
        else:
            self._put(self.detail_docked, box + "".join(head + more) + "</div>")

    def _render_pose(self, loaded: Loaded) -> None:
        a = loaded.analysis
        q = self.current_q()
        head = (f"Sample <b>{self.sample_index:,}</b> of {a.n_samples:,}" if self.pose_kind == "sample"
                else "<b>Default pose</b>")
        touch = ("; ".join(f"{middle_ellipsis(x, 18)} × {middle_ellipsis(y, 18)}" for x, y in self.touching)
                 if self.touching else "none")
        joints = " · ".join(f"{_esc(n)} {v}" for n, v in joint_readout(loaded.world, q))
        self.pose_html.content = (
            '<div style="font-size:11.5px;line-height:1.45;margin:2px 0 6px;padding:0 10px">'
            f'<div>{head}</div>'
            f'<div><span style="opacity:.7">Checked pairs touching here:</span> {_esc(touch)}</div>'
            f'<div style="opacity:.7">{joints}</div></div>')

    # -- Never pairs' closest approach, in the background ---------------------------------
    def _start_worker(self, loaded: Loaded) -> None:
        a = loaded.analysis
        todo = [(a.body_names[int(a.pairs[k][0])], a.body_names[int(a.pairs[k][1])]) for k in no_touch_pairs(a)]
        todo = [names for names in todo if names not in loaded.closest]
        if not todo:
            return
        gen = loaded.gen

        def run() -> None:
            last = time.monotonic()
            for names in todo:
                if self._stopping.is_set() or self._gen != gen:
                    return
                if names in loaded.closest:
                    continue
                i, j = (a.body_names.index(n) for n in names)
                dist, sample, _ = closest_approach(
                    loaded.world, loaded.narrow.geoms, loaded.poses, i, j,
                    cancelled=lambda: self._stopping.is_set() or self._gen != gen, hulls=loaded.hulls(i, j))
                if self._stopping.is_set() or self._gen != gen:
                    return
                loaded.closest[names] = (dist, sample)
                if time.monotonic() - last > 0.5 or names == todo[-1]:
                    last = time.monotonic()
                    self._publish_closest(gen)

        self._worker = threading.Thread(target=run, name="acm-closest", daemon=True)
        self._worker.start()

    def _publish_closest(self, gen: int) -> None:
        with self.viewer.writing() as ok:
            if not ok:
                return
            with self._lock:
                if self._gen != gen or self.current is None:
                    return
                loaded = self.current
                pose = loaded.world.poses(self.current_q())
                self._render_panels(loaded, pose)
                self._emit("closest", loaded)

    # -- export ---------------------------------------------------------------------------
    def export(self, kind: str, client=None) -> Path:
        """Write the ACM as SRDF or JSON to the out dir; offer it to `client` as a download."""
        from robot_msgs.manipulation import allowed_collision_matrix_to_srdf

        loaded = self.current
        acm = loaded.analysis.acm()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if kind == "srdf":
            text = allowed_collision_matrix_to_srdf(acm, robot_name=loaded.world.name)
            path = self.out_dir / f"{loaded.key}.acm.srdf"
        else:
            text = json.dumps(acm.to_dict(), indent=1, default=str)
            path = self.out_dir / f"{loaded.key}.acm.json"
        path.write_text(text)
        self.exports.append(str(path))
        if client is not None:
            # WHY save_immediately: "Export" should hand over the file, not a link in a toast.
            client.send_file_download(path.name, text.encode(), save_immediately=True)
        self.export_html.content = (f'<div style="font-size:11.5px;line-height:1.45;padding:0 10px">Wrote '
                                    f'<code style="word-break:break-all">{_esc(path)}</code> '
                                    f'({len(text):,} bytes){" and sent it as a download" if client else ""}.</div>')
        self._emit("export", loaded, path=str(path))
        return path

    # -- state ----------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        """What is applied now: the measured read-back the browser tests assert on."""
        loaded = self.current
        return {
            "world": loaded.key if loaded else None,
            "matrix_layout": self.matrix_layout,
            "selection": self.selection.value,
            "kind": self.sel_kind,
            "names": list(self.sel_names),
            "error": self.sel_error,
            "pose": "sample" if self.pose_kind == "sample" else "default",
            "sample": self.sample_index,
            "pose_note": self.pose_note,
            "geometry": self.geometry_mode,
            "swept": self.swept_mode,
            "swept_boxes": 0 if self._swept_handle is None else int(len(self._swept_handle.points) // 12),
            "touching": [list(p) for p in self.touching],
            "bodies": self._applied,
            "centers": self._centers,
            "closest_mm": {f"{a}|{b}": round(d * 1000, 3) for (a, b), (d, _) in
                           (dict(loaded.closest).items() if loaded else [])},
            "matrix_bytes": len(self._last_matrix),
            "matrix_selected_cells": len(re.findall(r'class="rcm-c [^"]*\bsel\b', self._last_matrix)),
        }

    def _emit(self, event: str, loaded: Loaded, **extra) -> None:
        if not self.emit_state:
            return
        record = {"event": event, **self.state(), **extra}
        with self._print_lock:
            print("STATE " + json.dumps(record, default=str), flush=True)

    def close(self) -> None:
        self._stopping.set()
        worker = self._worker
        if worker is not None and worker.is_alive():
            deadline = self.viewer.stop_deadline
            timeout = 2.0 if deadline is None else max(0.0, min(2.0, (deadline - time.monotonic()) / 2))
            worker.join(timeout)


# ======================================================================================
# Front doors.


def _sources(extra: Mapping[str, Callable[[], World]] | None = None) -> dict[str, Callable[[], World]]:
    from .examples import EXAMPLES

    try:  # registers the URDF example worlds when lane A's adapter and its fixtures are present
        from . import urdf  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name not in ("robot_collision.urdf", "trimesh"):
            raise
    out = dict(extra or {})
    for key, build in EXAMPLES.items():
        out.setdefault(key, build)
    return out


def _make_viewer(port: int, host: str, title: str):
    from viser_3d_viewer import Viewer, ViewerConfig

    # WHY dark_mode="auto": each tab follows its reader's light/dark scheme (<html data-theme> pins it); it
    # was viser-3d-viewer's dark default, a dark page under a light OS (Zach, 2026-11-30).
    viewer = Viewer(ViewerConfig(host=host, port=port, title=title, control_width="large",
                                 home_direction=(1.0, -1.2, 1.5), dark_mode="auto"))
    # WHY wider than viser's default: the matrix's cells scale with the panel (25 bodies need
    # ~440 px). viser 1.1.1 lets the user drag the docked region wider still (RegionResizer).
    viewer.server.gui.main_panel.set_width(PANEL_WIDTH_PX)
    return viewer


def view(world: World, analysis: CollisionAnalysis | None = None, *, samples: int = 10_000, seed: int = 0,
         port: int = 0, host: str = "127.0.0.1", method: str | None = None, out_dir: str | Path | None = None,
         emit_state: bool = False, matrix: str = "floating") -> CollisionViewer:
    """Open the viewer on `world` (analysed now unless `analysis` is given); returns at once with
    the running `CollisionViewer` (``.viewer.url``, ``.state()``, ``.select()``,
    ``.viewer.stop()``). The example worlds stay one dropdown away. `matrix`: ``"floating"`` (its
    own window) or ``"docked"`` (inside the control panel); the in-app Prototype switch changes it."""
    key = world.name
    viewer = _make_viewer(port, host, f"ACM · {key}")
    try:
        sources = _sources({key: lambda: world})
        return CollisionViewer(viewer, sources, key, samples=samples, seed=seed, method=method,
                               out_dir=out_dir, preloaded={key: analysis} if analysis is not None else None,
                               emit_state=emit_state, matrix=matrix)
    except BaseException:
        viewer.stop()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robot_collision view",
                                     description="View an ACM analysis in viser: the matrix, the bodies, the evidence.")
    parser.add_argument("example", nargs="?", default=None, help="an example world name (default planar_arm_scene)")
    parser.add_argument("--urdf", type=Path, help="a URDF file to analyse instead")
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=("fast", "brute"), default=None,
                        help="default: fast when fast.py is present, else brute")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="where Export writes the SRDF / JSON (default ./acm)")
    parser.add_argument("--matrix", choices=tuple(MATRIX_LAYOUTS), default="floating",
                        help="where the collision matrix starts: its own floating window (default) or docked "
                             "in the control panel; the in-app Prototype switch changes it live")
    parser.add_argument("--emit-state", action="store_true", help="print a STATE <json> line per change (tests)")
    args = parser.parse_args(argv)

    extra: dict[str, Callable[[], World]] = {}
    initial = args.example
    if args.urdf is not None:
        try:
            from .urdf import world_from_urdf
        except ModuleNotFoundError:
            parser.error("--urdf needs robot_collision.urdf (and trimesh), which is not installed here")
        path = args.urdf.resolve()
        key = f"urdf:{path.stem}"
        extra[key] = lambda: world_from_urdf(path)
        initial = initial or key
    sources = _sources(extra)
    initial = initial or ("planar_arm_scene" if "planar_arm_scene" in sources else next(iter(sources)))
    if initial not in sources:
        parser.error(f"unknown example {initial!r}; choose from {', '.join(sources)}")

    viewer = _make_viewer(args.port, args.host, f"ACM · {initial}")
    try:
        CollisionViewer(viewer, sources, initial, samples=args.samples, seed=args.seed, method=args.method,
                        out_dir=args.out, emit_state=args.emit_state, matrix=args.matrix)
    except BaseException:
        viewer.stop()
        raise
    viewer.print_ready()
    viewer.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
