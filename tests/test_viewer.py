"""The matrix HTML (pure) and the viewer's front door (a real viser server on port 0).

The browser behaviour — real clicks on cells, rows and bodies — is verified with the
headless-viser skill (Settings/Skills/headless-viser); these stay fast and headless.
"""

from __future__ import annotations

import re
import urllib.request

import numpy as np
import pytest

from robot_collision import analyze
from robot_collision.examples import EXAMPLES
from robot_collision.matrix_html import (
    matrix_html,
    matrix_order,
    middle_ellipsis,
    pair_title,
    parse_selection,
    selection_value,
    summary_html,
    swept_overlap,
)
from robot_collision.world import Body, Shape, World, combine, static_world
from robot_msgs.shape import SolidPrimitive


@pytest.fixture(scope="module")
def scene():
    world = EXAMPLES["planar_arm_scene"]()
    return world, analyze(world, samples=400, seed=0, method="brute")


def cells(html_text: str) -> list[dict[str, str]]:
    """Every pair cell: its classes, tooltip and selection value."""
    out = []
    for m in re.finditer(r'<div class="(rcm-c [^"]*)"(?: title="([^"]*)")?(?: data-s="([^"]*)")?>', html_text):
        out.append({"cls": m.group(1).split(), "title": m.group(2) or "", "s": m.group(3) or ""})
    return out


def unescape(text: str) -> str:
    import html

    return html.unescape(text)


def test_one_cell_per_ordered_pair_and_a_blank_diagonal(scene):
    _, a = scene
    n = len({int(x) for x in a.pairs.ravel()})
    found = cells(matrix_html(a))
    assert len(found) == n * n
    diag = [c for c in found if "diag" in c["cls"]]
    assert len(diag) == n and all(not c["title"] and not c["s"] for c in diag)
    # Both triangles: every pair appears twice, with the same verdict class.
    for verdict in ("Checked", "Never", "Adjacent", "Default"):
        cls = "v-" + verdict.lower()
        assert sum(cls in c["cls"] for c in found) == 2 * a.counts()[verdict]


def test_legend_counts_match_the_analysis(scene):
    _, a = scene
    text = matrix_html(a)
    for verdict, count in a.counts().items():
        assert re.search(rf"{verdict} <b>{count}</b>", text), verdict


def test_bodies_are_ordered_and_labelled_by_group():
    # Interleave groups on purpose: the matrix must still group them (robot first, as first seen).
    box = SolidPrimitive.box(0.1, 0.1, 0.1)
    bodies = [Body(n, g, (Shape(box),)) for n, g in (("r1", "robot"), ("s1", "scene"), ("r2", "robot"), ("s2", "scene"))]
    world = static_world([(b, _at(k)) for k, b in enumerate(bodies)], name="mixed")
    a = analyze(world, samples=4, method="brute")
    assert matrix_order(a) == [("robot", [0, 2]), ("scene", [1, 3])]
    text = matrix_html(a)
    labels = re.findall(r'class="rcm-lab L\d+[^"]*" title="\d+: ([^"]+)"', text)
    assert labels == ["r1", "r2", "s1", "s2"]
    assert re.findall(r'class="rcm-gcol"[^>]*>([^<]+)<', text) == ["robot", "scene"]
    assert re.findall(r'class="rcm-grow"[^>]*>([^<]+)<', text) == ["robot", "scene"]
    # The first column of the second group carries the separator.
    num_cls = re.findall(r'class="(rcm-num H\d+[^"]*)"', text)
    assert ["gl" in c.split() for c in num_cls] == [False, False, True, False]


def _at(k: int) -> np.ndarray:
    m = np.eye(4)
    m[0, 3] = 0.5 * k
    return m


def test_tooltips_give_the_evidence(scene):
    _, a = scene
    names = a.body_names
    by_title = {unescape(c["title"]).split(" — ")[0]: unescape(c["title"]) for c in cells(matrix_html(a))}
    k = a.pair_index("arm_link2", "post")
    assert a.verdict[k] == "Checked"
    hits, tested = int(a.hits[k]), int(a.tested[k])
    assert by_title["arm_link2 × post"] == (
        f"arm_link2 × post — Checked: {hits:,} of {tested:,} samples touch "
        f"({100 * hits / tested:.1f} %); swept boxes overlap")
    # The far crate: never touched, and its swept box never meets the arm's.
    k = a.pair_index("arm_link3", "crate")
    assert a.verdict[k] == "Never" and not swept_overlap(a, names.index("arm_link3"), names.index("crate"))
    assert by_title["crate × arm_link3"] == "crate × arm_link3 — Never: 0 of 400 samples; swept boxes never overlap"
    assert by_title["arm_base × table"].endswith("Default: touching at the default pose (default_hit), so never sampled")
    assert by_title["arm_base × arm_link1"].endswith("Adjacent: joined by a joint, so never sampled")
    assert pair_title(a, "arm_link1", "table", a.pair_index("arm_link1", "table"), 0.08).endswith(
        "; closest approach 80.0 mm")


def test_selected_pair_highlights_its_two_cells_and_dims_the_rest(scene):
    _, a = scene
    found = cells(matrix_html(a, selected_pair=("post", "arm_link2")))  # either order
    selected = [c for c in found if "sel" in c["cls"]]
    assert len(selected) == 2 and {c["s"] for c in selected} == {"pair:arm_link2|post"}
    # Cells in the two bodies' rows/columns stay lit; the others dim.
    lit = [c for c in found if "diag" not in c["cls"] and "dim" not in c["cls"]]
    assert all("arm_link2" in unescape(c["title"]) or "post" in unescape(c["title"]) for c in lit)
    assert any("dim" in c["cls"] for c in found)


def test_selected_body_highlights_its_row_and_column(scene):
    _, a = scene
    text = matrix_html(a, selected_body="table")
    assert re.search(r'class="rcm-lab L\d+ on" title="\d+: table"', text)
    assert re.search(r'class="rcm-num H\d+(?: gl)? on" title="\d+: table"', text)
    found = cells(text)
    assert not any("sel" in c["cls"] for c in found)
    lit = [c for c in found if "diag" not in c["cls"] and "dim" not in c["cls"]]
    assert len(lit) == 2 * (len({int(x) for x in a.pairs.ravel()}) - 1)
    assert all("table" in unescape(c["title"]) for c in lit)


def test_clicks_write_the_selection_widget_only_when_interactive(scene):
    _, a = scene
    live = matrix_html(a, selected_body="post")
    assert "window.__v3d.setWidget(&quot;Selection&quot;,v)" in live
    assert 'data-cur="body:post"' in live  # a second click on the selection clears it
    static = matrix_html(a, interactive=False)
    assert "onclick" not in static and "data-s=" not in static and "<script" not in static


def test_near_miss_rings_and_touch_dots(scene):
    _, a = scene
    text = matrix_html(a, closest={("arm_link1", "table"): 0.002, ("arm_link1", "crate"): 2.0},
                       touching=[("post", "arm_link2")])
    rings = [unescape(c["title"]) for c in cells(text) if "near" in c["cls"]]
    assert len(rings) == 2 and all("closest approach 2.0 mm" in t for t in rings)
    dots = [unescape(c["title"]) for c in cells(text) if "touch" in c["cls"]]
    assert len(dots) == 2 and all("arm_link2" in t and "post" in t for t in dots)
    assert "within 5 mm" in text and "touching at the pose shown" in text


def test_long_names_get_an_explicit_ellipsis_and_keep_the_full_name():
    long = "left_ur5e_wrist_3_link_with_a_very_long_tool_name"
    short = middle_ellipsis(long, 22)
    assert len(short) == 22 and "…" in short and short.startswith("left_ur5e_") and short.endswith("_name")
    assert middle_ellipsis("arm_link1", 22) == "arm_link1"
    box = SolidPrimitive.box(0.1, 0.1, 0.1)
    world = static_world([(Body(long, "robot", (Shape(box),)), np.eye(4)), (Body("b", "robot", (Shape(box),)), _at(3))])
    text = matrix_html(analyze(world, samples=2, method="brute"))
    row = re.search(r'class="rcm-lab L\d+[^"]*" title="\d+: ([^"]+)"[^>]*><span class="rcm-idx">\d+</span>([^<]+)<',
                    text)
    assert row.group(1) == long and unescape(row.group(2)) == short
    assert "text-overflow:ellipsis" in text  # and the CSS shows "…" if the panel is narrower still


def test_selection_text_round_trips_and_rejects_nonsense(scene):
    _, a = scene
    names = a.body_names
    assert parse_selection(selection_value(pair=("arm_link2", "post")), names) == ("pair", ("arm_link2", "post"))
    assert parse_selection("post × arm_link2", names) == ("pair", ("post", "arm_link2"))
    assert parse_selection("  table ", names) == ("body", ("table",))
    assert parse_selection("", names) == ("none", ())
    for bad in ("tabl", "pair:table", "post|post", "body:a|b", "pair:x|post"):
        with pytest.raises(ValueError):
            parse_selection(bad, names)


def test_summary_is_one_calm_line_then_how(scene):
    _, a = scene
    text = summary_html(a, {("arm_link1", "table"): 0.08})
    c = a.counts()
    total = sum(c.values())
    assert f"<b>{c['Checked']} of {total}</b> pairs checked, {total - c['Checked']} allowed" in text
    assert "brute · 400 samples · seed 0" in text and "narrowphase calls" in text
    assert "80.0 mm" in text and "rcs-near rcs-amber" not in text
    assert "rcs-near rcs-amber" in summary_html(a, {("arm_link1", "table"): 0.001})


def test_view_starts_on_port_zero_serves_and_stops(tmp_path):
    from robot_collision.viewer import view

    world = EXAMPLES["planar_arm_scene"]()
    handle = view(world, samples=300, method="brute", out_dir=tmp_path)
    try:
        assert handle.viewer.port > 0
        with urllib.request.urlopen(handle.viewer.url, timeout=10) as response:
            assert response.status == 200
        handle.select("pair:arm_link2|post")
        state = handle.state()
        assert state["kind"] == "pair" and state["pose"] == "sample"
        assert state["sample"] == int(handle.current.analysis.first_hit[handle.current.pair_k("arm_link2", "post")])
        assert state["bodies"]["arm_link2"]["color"] == "#ff7ad9" and state["bodies"]["post"]["color"] == "#5ce1e6"
        assert state["bodies"]["table"]["opacity"] < 0.5  # everything else ghosted
        assert state["matrix_selected_cells"] == 2
        handle.select("arm_link1 × crate")  # Never: posed where it came closest
        assert handle.state()["pose_note"].startswith("witness: closest approach")
        paths = [handle.export("srdf"), handle.export("json")]
        assert all(p.exists() and p.stat().st_size > 100 for p in paths)
        assert "<disable_collisions" in paths[0].read_text()
    finally:
        handle.viewer.stop()
    assert handle.viewer.stopped


def test_two_robots_moving_links_are_left_to_runtime_and_say_so():
    from robot_collision.matrix_html import legend_html, runtime_pair

    world = EXAMPLES["two_planar_arms"]()
    a = analyze(world, samples=300, seed=0, method="brute")
    runtime = [k for k in range(len(a.verdict)) if runtime_pair(a, k)]
    assert len(runtime) == a.stats["pairs_left_to_runtime"] > 0
    assert all(a.verdict[k] == "Checked" and a.independent[k] and a.tested[k] == 0 for k in runtime)
    k = runtime[0]
    i, j = (int(x) for x in a.pairs[k])
    text = matrix_html(a)
    titles = [unescape(c["title"]) for c in cells(text) if "runtime" in c["cls"]]
    assert len(titles) == 2 * len(runtime)  # both triangles, hatched
    assert (f"{a.body_names[i]} × {a.body_names[j]} — Checked: two robots' moving links: left to runtime, "
            f"checked after both arms are planned; never sampled") in titles
    assert not any("samples" in t.split("never sampled")[0] for t in titles)  # never quotes a sample count
    assert f"Checked at runtime (two robots&#x27; moving links) <b>{len(runtime)}</b>" in text
    # three robots here (left, right, far): "different robots'", the two-arm wording is for two
    summary = unescape(summary_html(a))
    assert f"{len(runtime)} pairs between different robots' moving links are left to runtime" in summary
    assert "pairs_cross_robot_unproven" not in a.stats and "reaches overlap" not in summary
    assert "Checked at runtime" in legend_html(a) and f"<b>{len(runtime)}</b>" in legend_html(a)
    # Grounded links of another robot are judged like scene: sampled, never left to runtime.
    bases = {a.body_names.index(n) for n in ("left_base", "right_base", "far_base")}
    assert not any(runtime_pair(a, k) for k, (p, q) in enumerate(a.pairs.tolist()) if p in bases or q in bases)
    # A single robot never has such pairs, and MoveIt's rule ("sampled") samples them all.
    single = analyze(EXAMPLES["planar_arm_scene"](), samples=100, method="brute")
    assert not any(runtime_pair(single, k) for k in range(len(single.verdict)))
    assert "left to runtime" not in summary_html(single) and "Checked at runtime" not in matrix_html(single)
    moveit = analyze(world, samples=300, seed=0, method="brute", cross_robot="sampled")
    assert not any(runtime_pair(moveit, k) for k in range(len(moveit.verdict)))
    assert "of 300 samples" in pair_title(moveit, a.body_names[i], a.body_names[j], k)


def test_two_arms_get_the_two_arm_wording():
    from robot_collision.matrix_html import runtime_line

    pytest.importorskip("trimesh")
    from robot_collision import urdf  # noqa: F401  (registers ur_cell)

    a = analyze(EXAMPLES["ur_cell"](), samples=200, seed=0)
    n = a.stats["pairs_left_to_runtime"]
    assert n > 0 and runtime_line(a) == f"{n} pairs between the two arms' moving links are left to runtime"


def test_closest_approach_is_the_exhaustive_minimum():
    from robot_collision.geometry import Narrowphase
    from robot_collision.viewer import body_distance, body_hull, closest_approach

    world = EXAMPLES["two_planar_arms"]()
    a = analyze(world, samples=200, seed=3, method="brute")
    narrow = Narrowphase(world)
    poses = world.poses(a.samples)
    hulls = [body_hull(b) for b in world.bodies]
    for names in (("left_link1", "bin"), ("left_link3", "far_link3"), ("bin", "floor")):
        i, j = (world.body_names.index(n) for n in names)
        every = [body_distance(narrow.geoms[i], narrow.geoms[j], poses[s, i], poses[s, j]) for s in range(200)]
        dist, sample, calls = closest_approach(world, narrow.geoms, poses, i, j, hulls=(hulls[i], hulls[j]))
        assert dist == pytest.approx(min(every), abs=1e-9) and every[sample] == pytest.approx(dist, abs=1e-9)
        assert calls <= 200


def test_a_runtime_pair_shows_the_default_pose_and_never_claims_samples(tmp_path):
    from robot_collision.matrix_html import runtime_pair
    from robot_collision.viewer import view

    handle = view(EXAMPLES["two_planar_arms"](), samples=300, method="brute", out_dir=tmp_path)
    try:
        a = handle.current.analysis
        k = next(k for k in range(len(a.verdict)) if runtime_pair(a, k))
        names = [a.body_names[int(x)] for x in a.pairs[k]]
        handle.select(f"pair:{names[0]}|{names[1]}")
        state = handle.state()
        assert state["kind"] == "pair" and state["pose"] == "default"
        assert state["pose_note"] == "left to runtime, so no sample is its witness"
        evidence = unescape(handle.detail_float.content)
        assert "left to runtime" in evidence and "never sampled" in evidence
        assert "Exact over all" not in evidence  # no exact count: the pair was never sampled
        assert "For scale only: in the 300 sampled poses" in evidence  # the cheap closest approach
        assert f"{names[0]}|{names[1]}" in state["closest_mm"]
        assert "Shown: the default pose — left to runtime, so no sample is its witness; here they are" in evidence
        caption = unescape(handle.caption_float.content)
        assert "(left to runtime)" in caption and "More in the Evidence tab" in caption
    finally:
        handle.viewer.stop()


def test_runtime_pair_text_never_quotes_samples_even_with_counts(scene):
    import dataclasses

    from robot_collision.matrix_html import pair_evidence, runtime_pair

    _, a = scene
    k = a.pair_index("arm_link1", "post")  # Never in the fixture; re-labelled as two robots' moving links
    independent = np.zeros(len(a.verdict), bool)
    independent[k] = True
    verdict = list(a.verdict)
    verdict[k] = "Checked"
    fake = dataclasses.replace(a, verdict=tuple(verdict), independent=independent, cross_robot="runtime")
    assert runtime_pair(fake, k)
    text = pair_evidence(fake, k, closest_m=0.004)
    assert text == "two robots' moving links: left to runtime, checked after both arms are planned; never sampled"
    assert "runtime" in [c["cls"] for c in cells(matrix_html(fake)) if "arm_link1 × post" in unescape(c["title"])][0]
    assert "1 pair between" in unescape(summary_html(fake))
    # Under MoveIt's rule the same flags mean nothing special: the pair is sampled like any other.
    sampled = dataclasses.replace(fake, cross_robot="sampled")
    assert not runtime_pair(sampled, k) and "samples" in pair_evidence(sampled, k)


def test_matrix_floats_by_default_and_the_layout_switch_moves_it(tmp_path):
    from robot_collision.viewer import CONTROLS_WIDTH_PX, MATRIX_LAYOUTS, view

    handle = view(EXAMPLES["planar_arm_scene"](), samples=300, method="brute", out_dir=tmp_path)
    try:
        assert handle.state()["matrix_layout"] == "floating"
        assert handle.matrix_panel.visible and not any(h.visible for h in handle._docked)
        assert handle.layout_dropdown.value == MATRIX_LAYOUTS["floating"]
        assert 'class="rcm rcm-i"' in handle.matrix_float.content and handle.summary_float.content
        assert "Checked" in handle.legend_float.content
        handle.select("pair:arm_link2|post")
        # One logical selection: both layouts' boxes hold it; the floating one is the one shown.
        assert handle.selection_float.value == handle.selection_docked.value == "pair:arm_link2|post"
        assert handle.selection is handle.selection_float
        assert handle.state()["matrix_selected_cells"] == 2
        assert "arm_link2" in handle.caption_float.content and "Shown: sample" in handle.detail_float.content
        # Typing in the box of the layout shown drives the same path as a click.
        handle.selection_float.value = "table"
        assert handle.state()["kind"] == "body" and handle.selection_docked.value == "table"

        handle.set_matrix_layout("docked")
        state = handle.state()
        assert state["matrix_layout"] == "docked" and handle.selection is handle.selection_docked
        assert not handle.matrix_panel.visible and all(h.visible for h in handle._docked)
        assert handle.layout_dropdown.value == MATRIX_LAYOUTS["docked"]
        # The newly shown layout got the current content at once (the selection survives the switch).
        assert 'data-cur="body:table"' in handle.matrix_docked.content
        assert "table" in handle.detail_docked.content and handle.summary_docked.content
        handle.layout_dropdown.value = MATRIX_LAYOUTS["floating"]  # the in-app switch, as a click sets it
        assert handle.state()["matrix_layout"] == "floating" and handle.matrix_panel.visible
        assert CONTROLS_WIDTH_PX < 440
        with pytest.raises(ValueError):
            handle.set_matrix_layout("sideways")
    finally:
        handle.viewer.stop()


def test_docked_layout_is_todays_panel(tmp_path):
    from robot_collision.viewer import view

    handle = view(EXAMPLES["planar_arm_scene"](), samples=300, method="brute", out_dir=tmp_path, matrix="docked")
    try:
        assert handle.state()["matrix_layout"] == "docked" and not handle.matrix_panel.visible
        handle.select("arm_link1 × crate")
        assert handle.state()["pose_note"].startswith("witness: closest approach")
        assert "Closest approach over all 300 samples" in handle.detail_docked.content
        assert handle.state()["matrix_selected_cells"] == 2
    finally:
        handle.viewer.stop()


def test_near_miss_legend_only_for_never_pairs(scene):
    _, a = scene
    k = a.pair_index("arm_link2", "post")
    assert a.verdict[k] == "Checked"
    text = matrix_html(a, closest={("arm_link2", "post"): 0.001})
    assert "within 5 mm" not in text and not any("near" in c["cls"] for c in cells(text))


def test_floating_frame_puts_the_selection_right_of_the_window():
    import contextlib
    import math
    from types import SimpleNamespace

    from robot_collision.viewer import FLOAT_COVERS, CollisionViewer

    camera = SimpleNamespace(fov=math.radians(75), aspect=1096 / 1000, position=(3.0, -3.0, 3.0),
                             look_at=(0.0, 0.0, 0.0), up_direction=(0.0, 0.0, 1.0))
    client = SimpleNamespace(camera=camera, atomic=contextlib.nullcontext)
    lo, hi = np.array([0.2, -0.1, 0.3]), np.array([0.5, 0.25, 0.6])
    CollisionViewer._fit_beside_window(client, lo, hi, np.array([1.0, -1.2, 1.5]), margin=1.5)
    position, look_at = np.asarray(camera.position), np.asarray(camera.look_at)
    forward = (look_at - position) / np.linalg.norm(look_at - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    tan_x = math.tan(math.atan(math.tan(camera.fov / 2) * camera.aspect))

    def ndc_x(point):  # -1 = the canvas' left edge, +1 its right edge
        v = np.asarray(point) - position
        return float(v @ right) / float(v @ forward) / tan_x

    assert ndc_x((lo + hi) / 2) == pytest.approx(FLOAT_COVERS, abs=0.02)  # mid-way across the free part
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    left_edge_of_free_part = -1 + 2 * FLOAT_COVERS
    assert min(ndc_x(c) for c in corners) > left_edge_of_free_part and max(ndc_x(c) for c in corners) < 1
