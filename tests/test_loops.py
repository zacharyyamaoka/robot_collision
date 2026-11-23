"""Closed chains (robot_collision.loops): a hidden analytic ground truth first, then the BAM FB arm.

The four-bar's truth is derived here without the module under test: the loop closed by Freudenstein's equation (not
loops' circle intersection), every link a rectangle in its layer, contact by the 2D separating-axis test (not coal),
over a dense sweep of the one actuated joint. A mechanism with one degree of freedom can be swept exhaustively, so
"which pairs can touch" is known, not sampled.
"""

import math
import sys

import numpy as np
import pytest

import robot_collision.urdf  # noqa: F401  registers the URDF and closed-chain example worlds
from robot_collision import analyze
from robot_collision.examples import EXAMPLES
from robot_collision.loops import (
    BAM_FB_HOME,
    FIVE_BAR_SRC,
    Closure,
    FourBar,
    bam_available,
    bam_fb_world,
    closure_adjacent,
    closure_offsets,
    rigid_bodies,
)

SWEEP = 7200  # crank angles, 0.05 deg apart

# ── the hidden ground truth ───────────────────────────────────────────────────────────────────


def freudenstein(fb: FourBar, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crank angle -> (A, B, rocker angle) on the branch with B above the ground line, by Freudenstein's equation
    K1 cos(psi) - K2 cos(theta) + K3 = cos(theta - psi) in its tan(psi/2) quadratic (Norton, Design of Machinery 4.10)."""
    a, b, c, d = fb.crank, fb.coupler, fb.rocker, fb.ground
    k1, k2, k3 = d / a, d / c, (a * a - b * b + c * c + d * d) / (2 * a * c)
    qa = np.cos(theta) - k1 - k2 * np.cos(theta) + k3
    qb = -2 * np.sin(theta)
    qc = k1 - (k2 + 1) * np.cos(theta) + k3
    root = np.sqrt(qb * qb - 4 * qa * qc)
    psis = np.stack([2 * np.arctan((-qb + root) / (2 * qa)), 2 * np.arctan((-qb - root) / (2 * qa))])
    bx, by = d + c * np.cos(psis), c * np.sin(psis)
    upper = np.argmax(by, axis=0)  # the root with B above the line O2-O4
    psi = psis[upper, np.arange(len(theta))]
    A = np.stack([a * np.cos(theta), a * np.sin(theta)], axis=1)
    B = np.stack([d + c * np.cos(psi), c * np.sin(psi)], axis=1)
    return A, B, psi


def rectangle(start, angle, length, width):
    """A link's box in the plane: centre, unit axes and half sizes, for a box running from `start` along `angle`,
    overhanging both pins by width/2 (as FourBar.urdf draws it)."""
    u = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    centre = start + u * (length / 2)
    v = np.stack([-u[..., 1], u[..., 0]], axis=-1)
    return centre, u, v, (length + width) / 2, width / 2


def fixed_rectangle(n, centre, size):
    return (np.broadcast_to(np.asarray(centre, float), (n, 2)), np.tile([1.0, 0.0], (n, 1)),
            np.tile([0.0, 1.0], (n, 1)), size[0] / 2, size[1] / 2)


def gap_2d(r1, r2) -> np.ndarray:
    """Separating-axis gap of two rectangles per sample (m): > 0 apart, < 0 overlapping."""
    c1, u1, v1, hu1, hv1 = r1
    c2, u2, v2, hu2, hv2 = r2
    best = np.full(len(c1), -np.inf)
    for axis in (u1, v1, u2, v2):
        span1 = hu1 * np.abs(np.sum(u1 * axis, 1)) + hv1 * np.abs(np.sum(v1 * axis, 1))
        span2 = hu2 * np.abs(np.sum(u2 * axis, 1)) + hv2 * np.abs(np.sum(v2 * axis, 1))
        best = np.maximum(best, np.abs(np.sum((c2 - c1) * axis, 1)) - span1 - span2)
    return best


def ground_truth(fb: FourBar) -> dict[tuple[str, str], str]:
    """Every pair's true verdict for the closed four-bar on its upper branch, default pose crank = 0."""
    theta = np.linspace(-math.pi, math.pi, SWEEP)
    theta = np.concatenate([[0.0], theta])  # index 0 is the default pose
    n = len(theta)
    A, B, psi = freudenstein(fb, theta)
    phi = np.arctan2(B[:, 1] - A[:, 1], B[:, 0] - A[:, 0])
    w, t, h = fb.width, fb.thickness, fb.layer
    plane = {
        "crank": rectangle(np.zeros((n, 2)), theta, fb.crank, w),
        "coupler": rectangle(A, phi, fb.coupler, w),
        "rocker": rectangle(np.tile([fb.ground, 0.0], (n, 1)), psi, fb.rocker, w),
        "post": fixed_rectangle(n, fb.post, (0.04, 0.04)),
        "bump": fixed_rectangle(n, fb.bump, (fb.bump_size, fb.bump_size)),
        "base": fixed_rectangle(n, (fb.ground / 2, 0.0), (fb.ground + 0.4, 0.5)),
    }
    height = {"crank": (-t / 2, t / 2), "coupler": (h - t / 2, h + t / 2), "rocker": (h - t / 2, h + t / 2),
              "post": (-0.02, 0.03), "bump": (h - t / 2, h + t / 2), "base": (-0.035, -0.025)}
    joined = {tuple(sorted(pair)) for pair in (("base", "crank"), ("base", "rocker"), ("crank", "coupler"),
                                               ("base", "post"), ("base", "bump"), ("coupler", "rocker"))}
    # by a joint; the last by the pin the URDF cannot hold
    truth = {}
    names = sorted(plane)
    for x, first in enumerate(names):
        for second in names[x + 1:]:
            pair = (first, second)
            if pair in joined:
                truth[pair] = "Adjacent"
                continue
            (lo1, hi1), (lo2, hi2) = height[first], height[second]
            z_gap = max(lo1 - hi2, lo2 - hi1)
            gap = np.maximum(gap_2d(plane[first], plane[second]), z_gap)
            touching = gap < 0
            # the design keeps every pair clearly in or clearly out: a pair that never touches clears by > 0.5 mm, one
            # that does overlaps by > 0.5 mm somewhere, and the default pose is not a grazing contact
            assert gap.min() > 5e-4 or gap.min() < -5e-4, (pair, float(gap.min()))
            assert abs(gap[0]) > 5e-4, (pair, float(gap[0]))
            truth[pair] = ("Default" if touching[0] else "Always" if touching[1:].all()
                           else "Checked" if touching[1:].any() else "Never")
    return truth


def by_name(result) -> dict[tuple[str, str], str]:
    return {tuple(sorted(pair)): verdict for pair, verdict in result.verdict_map().items()}


# ── the four-bar ──────────────────────────────────────────────────────────────────────────────


def test_ground_truth_is_what_the_layout_says():
    """The truth itself, read off the design: the coupler sweeps the bump, nothing reaches the post."""
    truth = ground_truth(FourBar())
    assert truth[("bump", "coupler")] == "Checked"
    assert truth[("post", "rocker")] == "Never"  # outside the rocker's swing (96-143 deg)
    assert truth[("bump", "rocker")] == "Never"
    assert truth[("coupler", "rocker")] == "Adjacent"


def test_closed_four_bar_matches_the_hidden_ground_truth_with_both_methods():
    world = FourBar().closed()
    truth = ground_truth(FourBar())
    fast = analyze(world, 10_000, seed=0)
    brute = analyze(world, 10_000, seed=0, method="brute")
    assert fast.verdict == brute.verdict
    assert by_name(fast) == truth


def test_the_open_tree_gets_the_four_bar_wrong():
    """MoveIt's view (every joint free, the loop open): its all-zero pose lays every link along +x, a pose the loop
    cannot take, so it disables a pair that really collides and never sees the pin."""
    truth = ground_truth(FourBar())
    got = by_name(analyze(FourBar().open_tree(), 10_000, seed=0))
    acm = analyze(FourBar().open_tree(), 10_000, seed=0).acm()
    assert truth[("bump", "coupler")] == "Checked" and got[("bump", "coupler")] == "Default"
    assert acm.is_allowed("coupler", "bump")  # a real collision the open-tree ACM never checks
    assert got[("coupler", "rocker")] != "Adjacent"
    assert truth[("bump", "rocker")] == "Never" and got[("bump", "rocker")] == "Checked"  # a wasted runtime check
    assert sum(got[p] != truth[p] for p in truth) == 4


def test_closure_is_closed_at_every_sample():
    world = FourBar().closed()
    q = world.sample(2000, 3)
    full = world.meta["expand_full"](q)
    closure = Closure("pin_B", "coupler_tip", "rocker_tip")
    gaps = closure_offsets(world.meta["closure_frames"], [closure], full)  # along the pin: same layer, 0
    frames = world.meta["closure_frames"](full)
    assert np.abs(frames[:, 0, :3, 3] - frames[:, 1, :3, 3]).max() < 1e-12
    assert np.abs(gaps).max() < 1e-12
    _, B, psi = freudenstein(FourBar(), q[:, 0])  # and on the branch the truth is about
    assert np.abs(full[:, world.meta["tree"].joint_names.index("rocker_joint")] - psi).max() < 1e-9


def test_the_sampler_yields_only_assemblable_poses_at_the_analytic_rate():
    """A crank too long for its coupler and rocker (|A O4| must stay <= b + c = 0.45 m): the loop closes for
    cos(theta) >= -0.40625 only, 63.3 % of the crank's turn."""
    fb = FourBar(coupler=0.30, rocker=0.15)
    world = fb.closed()
    q = world.sample(5000, 1)
    reach = np.hypot(fb.ground - fb.crank * np.cos(q[:, 0]), fb.crank * np.sin(q[:, 0]))
    assert np.all(reach <= fb.coupler + fb.rocker + 1e-12)
    expected = math.acos(-0.40625) / math.pi
    rate = world.meta["closed_chain"]["acceptance_probe"]["acceptance"]
    assert abs(rate - expected) < 3 * math.sqrt(expected * (1 - expected) / 4000)
    stats = world.meta["sampler"]
    assert stats["samples"] == 5000 and stats["cannot_close"] > 0
    assert abs(stats["acceptance"] - expected) < 0.03
    with pytest.raises(ValueError, match="cannot close"):
        world.poses(np.array([[math.pi]]))  # the crank pointing away from O4: no assembly
    assert by_name(analyze(world, 3000, 0)) == by_name(analyze(world, 3000, 0, method="brute"))


def test_a_passive_joint_outside_its_limits_is_rejected():
    """The rocker limited to [1.8, 3.14] rad cuts its swing (1.67-2.50 rad) short: those poses are not sampled, and
    the default (crank 0, rocker 1.77 rad) moves to the nearest admissible pose."""
    world = FourBar().closed(rocker_limits=(1.8, 3.14))
    q = world.sample(3000, 2)
    psi = world.meta["expand_full"](q)[:, world.meta["tree"].joint_names.index("rocker_joint")]
    assert psi.min() >= 1.8 - 1e-9 and psi.max() <= 3.14
    assert world.meta["sampler"]["passive_out_of_limits"] > 0
    assert "nearest" in world.meta["closed_chain"]["default_q_source"]
    assert world.meta["expand_full"](world.default_q[None])[0, 2] >= 1.8 - 1e-9


def test_a_wrong_expand_is_refused_not_believed():
    """A sign mistake in expand (the rocker mirrored) opens the loop by centimetres: the World refuses to exist."""
    fb = FourBar()
    right = fb.expand(1)

    def mirrored(q):
        out = right(q)
        return {**out, "rocker_joint": -out["rocker_joint"]}

    from robot_collision.loops import closed_world_from_urdf

    with pytest.raises(ValueError, match="open"):
        closed_world_from_urdf(fb.urdf(), ("crank_joint",), mirrored,
                               (Closure("pin_B", "coupler_tip", "rocker_tip"),), batched=True)


def test_the_other_assembly_mode_is_the_mirror_image():
    up, down = FourBar().closed(1), FourBar().closed(-1)
    assert "+1" in up.meta["closed_chain"]["assembly"] and "-1" in down.meta["closed_chain"]["assembly"]
    q = up.sample(500, 4)
    rocker = up.index("rocker")
    pu, pm = up.poses(q)[:, rocker, :2, 0], down.poses(-q)[:, rocker, :2, 0]  # the rocker's direction in the plane
    # mirrored through the ground line (the crank mirrored too): same x, y negated
    assert np.allclose(pu[:, 0], pm[:, 0]) and np.allclose(pu[:, 1], -pm[:, 1])
    assert np.all(pu[:, 1] > 0) and np.all(down.poses(q)[:, rocker, 1, 0] < 0)


def test_registered_and_judged_by_the_frozen_ruler():
    assert {"four_bar", "four_bar_open_tree"} <= set(EXAMPLES)
    world = EXAMPLES["four_bar"]()
    assert world.joint_names == ("crank_joint",)
    assert world.meta["closed_chain"]["closure_adjacent"] == [("coupler", "rocker")]


def test_closure_adjacency_rules():
    """MoveIt's bridging runs through every geometry-less link; the rigid rule stops at the first moving joint. They
    differ only when a loop passes geometry-less MOVING links (BamFbArmCad's coupler branch)."""
    links = ["ground", "crank", "coupler", "coupler_tip", "rocker", "rocker_tip"]
    edges = [("ground", "crank"), ("crank", "coupler"), ("coupler", "coupler_tip"), ("ground", "rocker"),
             ("rocker", "rocker_tip")]
    fixed = [("coupler", "coupler_tip"), ("rocker", "rocker_tip")]
    pin = [Closure("pin", "coupler_tip", "rocker_tip")]
    every = {"ground", "crank", "coupler", "rocker"}
    assert closure_adjacent(links, edges, every, pin, fixed=fixed) == {("coupler", "rocker")}
    assert closure_adjacent(links, edges, every, pin, bridge="moveit") == {("coupler", "rocker")}
    no_coupler = every - {"coupler"}  # the coupler drawn without collision geometry
    assert closure_adjacent(links, edges, no_coupler, pin, fixed=fixed) == frozenset()
    assert closure_adjacent(links, edges, no_coupler, pin, bridge="moveit") >= {("crank", "rocker")}
    assert rigid_bodies("coupler_tip", fixed, every) == ("coupler",)
    with pytest.raises(ValueError):
        closure_adjacent(links, edges, every, pin, bridge="nearest")


# ── the BAM FB arm (needs bam_ws on this machine) ─────────────────────────────────────────────

bam = pytest.mark.skipif(not bam_available(), reason="bam_ws (bam_robot_descriptions, five_bar) not on this machine")
UR_KINEMATICS_SRC = FIVE_BAR_SRC.parents[1] / "ur_kinematics" / "src"
BAM_FB_DH = (0.1565, -0.240, -0.299658, 0.0271, 0.077, 0.017)  # bam_fb_pick_and_place.BAM_FB_DH (UR-style DH)
VIRTUAL = ("shoulder_joint", "l1_joint", "l2_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


@pytest.fixture(scope="module")
def bam_fb():
    return bam_fb_world()


def frames_of(world, names):
    from robot_collision.urdf import _Kinematics, parse_urdf
    from bam_robot_descriptions import BamFbArmMesh

    model = parse_urdf(BamFbArmMesh().build().to_urdf_string())
    kinematics = _Kinematics(model)
    assert tuple(j.name for j in kinematics.actuated) == world.meta["tree"].joint_names
    return kinematics.poser(list(names), np.eye(4))


def pin_offset(frames: np.ndarray) -> np.ndarray:
    """``(N, 3)``: the c2 tip in the elbow tip's frame (x, y in the linkage plane, z along the pin)."""
    return np.einsum("nji,nj->ni", frames[:, 0, :3, :3], frames[:, 1, :3, 3] - frames[:, 0, :3, 3])


@bam
def test_bam_fb_loop_closes_on_the_urdf(bam_fb):
    """Five_bar's Craig maths places L2 and C2; the URDF's own frames (its joint origins, not five_bar's lengths)
    must then meet at the coupler pin: in-plane gap ~0, a constant 3 mm along the pin (C2's layer over the elbow)."""
    q = bam_fb.sample(2000, 11)
    full = bam_fb.meta["expand_full"](q)
    frames = bam_fb.meta["closure_frames"]
    local = pin_offset(frames(full))
    assert np.hypot(local[:, 0], local[:, 1]).max() < 1e-6
    assert abs(np.median(local[:, 2]) - 0.003) < 1e-6 and np.ptp(local[:, 2]) < 1e-6
    tree = bam_fb.meta["tree"]
    passive = [tree.joint_names.index(j) for j in ("l2_joint", "c2_joint")]
    assert np.all(full[:, passive] >= tree.lower[passive]) and np.all(full[:, passive] <= tree.upper[passive])
    # the open tree's all-zero pose is not one the linkage can take: its pin is centimetres open
    zero = pin_offset(frames(np.zeros((1, tree.dof))))
    assert np.hypot(zero[0, 0], zero[0, 1]) > 0.05


@bam
@pytest.mark.skipif(not (UR_KINEMATICS_SRC / "ur_kinematics").is_dir(), reason="ur_kinematics not in bam_ws")
def test_bam_fb_tool_pose_matches_the_arms_own_dh_fk(bam_fb):
    """The arm's own closed-form FK (UR-style DH, bam_fb_pick_and_place.BAM_FB_DH over the virtual chain, L2 from
    the closed loop) against this World's ee_link: positions to 1 um; rotations to 1e-5, because the URDF writes
    pi/2 as 1.570796 (3.3e-7 rad short at each of several joints) and the DH model uses pi/2 exactly."""
    if str(UR_KINEMATICS_SRC) not in sys.path:
        sys.path.append(str(UR_KINEMATICS_SRC))
    from ur_kinematics.ur_kinematics import ur_forward_kinematics

    q = bam_fb.sample(300, 12)
    full = bam_fb.meta["expand_full"](q)
    tree = bam_fb.meta["tree"]
    ee = frames_of(bam_fb, ["ee_link"])(full)[:, 0]
    for k in range(len(q)):
        virtual = [float(full[k, tree.joint_names.index(j)]) for j in VIRTUAL]
        expected = np.array(ur_forward_kinematics(virtual, list(BAM_FB_DH)))
        assert np.abs(ee[k, :3, 3] - expected[:3, 3]).max() < 1e-6
        assert np.abs(ee[k, :3, :3] - expected[:3, :3]).max() < 1e-5


@bam
def test_bam_fb_home_is_on_the_working_branch():
    from bam_robot_descriptions import BamFbArmCad
    from robot_collision.loops import BamFbFiveBar

    expand = BamFbFiveBar(BamFbArmCad().five_bar_params)
    motors = expand.motors(BAM_FB_HOME)
    assert motors is not None
    assert abs(expand(motors)["l2_joint"] - BAM_FB_HOME[2]) < 1e-9
    assert BamFbFiveBar(BamFbArmCad().five_bar_params, closure_branch=1).motors(BAM_FB_HOME) is None


@bam
def test_bam_fb_fast_equals_brute_and_the_loop_changes_what_it_should(bam_fb):
    closed = analyze(bam_fb, 10_000, seed=0)
    assert closed.verdict == analyze(bam_fb, 10_000, seed=0, method="brute").verdict
    open_tree = analyze(bam_fb_world(closed=False), 10_000, seed=0)
    c, o = by_name(closed), by_name(open_tree)
    assert c[("c2_link", "elbow_link")] == "Adjacent" and o[("c2_link", "elbow_link")] != "Adjacent"  # the pin
    assert c[("c1_link", "elbow_link")] == "Never" and o[("c1_link", "elbow_link")] == "Checked"
    assert c[("c2_link", "l2_link")] == "Never" and o[("c2_link", "l2_link")] == "Checked"
    assert c[("c2_link", "l1_link")] == "Checked"  # apart at the home, touching in 64 % of assemblable poses


@bam
def test_bam_fb_cad_and_its_mirror_close_and_keep_a_real_contact_checked():
    from bam_robot_descriptions import BamFbArmCad

    for reflect in (1, -1):
        world = bam_fb_world(BamFbArmCad(reflect=reflect))  # refuses to build if its loop stays open
        assert world.meta["closed_chain"]["closure_adjacent"] == []  # C1, C2, elbow have no collision geometry
        result = analyze(world, 3000, 0, method="brute")
        assert result.verdict_of("shoulder_link", "l2_link") == "Checked"
        assert result.hits[result.pair_index("shoulder_link", "l2_link")] > 0
    moveit = bam_fb_world(BamFbArmCad(), bridge="moveit")
    assert ("l2_link", "shoulder_link") in moveit.meta["closed_chain"]["closure_adjacent"]  # would hide those hits


@bam
def test_bam_fb_is_registered():
    assert {"bam_fb", "bam_fb_open_tree"} <= set(EXAMPLES)
