"""fast's shortcuts are exact: per sample, not only per verdict. The frozen ruler
(test_acceptance.py) checks verdicts; these check the evidence under them and the edge cases."""

import numpy as np
import pytest

from robot_msgs.shape import SolidPrimitive

import robot_collision.urdf  # noqa: F401  registers the URDF example worlds
from robot_collision import analyze, brute
from robot_collision import fast as fast_module
from robot_collision.examples import EXAMPLES
from robot_collision.fast import fast
from robot_collision.world import Body, Shape, World, combine, static_world

WORLDS = sorted(EXAMPLES)


def both(world, n=400, seed=5, **kw):
    q = world.sample(n, seed)
    return brute(world, q, seed=seed, **kw), fast(world, q, seed=seed, **kw)


@pytest.mark.parametrize("name", WORLDS)
def test_no_filter_ever_drops_a_hit(name):
    """With early stop off, fast counts every hit of every pair exactly as brute does: the box,
    oriented-box and static shortcuts only ever skip certain misses."""
    world = EXAMPLES[name]()
    q = world.sample(400, 5)
    ref = brute(world, q, seed=5)
    got = fast(world, q, seed=5, early_stop=False)
    assert np.array_equal(got.hits, ref.hits)
    assert np.array_equal(got.tested, ref.tested)
    assert np.array_equal(got.first_hit, ref.first_hit)
    assert got.verdict == ref.verdict


@pytest.mark.parametrize("name", WORLDS)
def test_early_stop_keeps_the_true_first_hit_and_brutes_swept_boxes(name):
    ref, got = both(EXAMPLES[name]())
    assert got.verdict == ref.verdict
    # samples are visited in index order, so a first hit fast found is brute's first hit. Since the
    # cross-robot rule (2026-11-23), a two-robot pair whose swept boxes meet is Checked at 0 hits, so
    # fast settles it without looking for a witness (first_hit -1); every other pair matches exactly.
    found = got.first_hit >= 0
    assert np.array_equal(got.first_hit[found], ref.first_hit[found])
    unproven = got.independent & np.array([v == "Checked" for v in got.verdict])
    assert np.array_equal(got.first_hit[~unproven], ref.first_hit[~unproven])
    assert np.all(got.hits <= ref.hits) and np.all(got.tested <= ref.tested)
    assert np.array_equal(got.swept_boxes, ref.swept_boxes)  # bit for bit, not just close
    for key in ("method", "seconds", "narrowphase_calls", "pairs_pruned_by_swept_boxes", "samples_pruned_by_boxes",
                "pairs_stopped_early", "seconds_fk", "seconds_boxes", "seconds_narrowphase"):
        assert key in got.stats


@pytest.mark.parametrize("name", ["two_planar_arms", "ur5", "panda"])
def test_a_safety_margin_moves_the_boxes_too(name):
    for margin in (0.02, 0.08):
        ref, got = both(EXAMPLES[name](), 300, margin=margin)
        assert got.verdict == ref.verdict
        full = fast(EXAMPLES[name](), ref.samples, margin=margin, early_stop=False)
        assert np.array_equal(full.hits, ref.hits)


def test_an_unsafe_box_test_is_caught():
    """Mutation: shrink every box test by 2 cm and grazing hits disappear; the per-sample comparison
    above must see it (a ruler that cannot go red proves nothing)."""
    world = EXAMPLES["two_planar_arms"]()
    q = world.sample(400, 5)
    ref = brute(world, q)
    eps = fast_module.EPS
    try:
        fast_module.EPS = -0.02
        broken = fast(world, q, early_stop=False)
    finally:
        fast_module.EPS = eps
    assert not np.array_equal(broken.hits, ref.hits)


def _box(name, size, group="scene"):
    return Body(name, group, (Shape(SolidPrimitive.box(*size)),))


def _translate(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def slider_world():
    """One box slides along x through a fixed box: the hit fraction is set by the joint range, so
    every verdict threshold can be put exactly where a test wants it."""
    def fk(q):
        out = np.broadcast_to(np.eye(4), (len(q), 1, 4, 4)).copy()
        out[:, 0, 0, 3] = q[:, 0]
        return out

    slider = World(bodies=(_box("slider", (0.1, 0.1, 0.1), "robot"),), joint_names=("x",), lower=[0.0], upper=[3.0],
                   fk=fk, name="slider")  # default x = 0: away from the wall, so nothing is Default
    scene = static_world([(_box("wall", (0.1, 1, 1)), _translate(2.0))])
    return combine(slider, scene, name="slider_world")


@pytest.mark.parametrize("fraction", [0.05, 0.5, 0.95, 1.0])
def test_every_verdict_threshold(fraction):
    """The slider touches the wall when |x - 2| <= 0.1: a set fraction of evenly spaced samples, so
    Always / Checked flip exactly at always_fraction; fast must flip with brute."""
    world = slider_world()
    for touching in (0, 1, 5, 50, 94, 95, 96, 100):
        n = 100
        x = np.concatenate([np.full(touching, 2.0), np.full(n - touching, 1.2)])
        q = x[np.random.default_rng(touching).permutation(n)][:, None]
        ref = brute(world, q, always_fraction=fraction)
        got = fast(world, q, always_fraction=fraction)
        assert got.verdict == ref.verdict, (touching, fraction, got.verdict, ref.verdict)
        assert np.array_equal(got.first_hit, ref.first_hit)


def test_no_samples_and_one_sample():
    for n in (0, 1):
        world = EXAMPLES["planar_arm_scene"]()
        q = world.sample(n, 0)
        ref, got = brute(world, q), fast(world, q)
        assert got.verdict == ref.verdict
        assert np.array_equal(got.swept_boxes, ref.swept_boxes)


def test_static_pair_costs_one_call():
    """A sphere off a box's corner: their boxes overlap but they do not touch, and neither moves,
    so one narrowphase call answers every sample."""
    def fk(q):
        out = np.broadcast_to(np.eye(4), (len(q), 1, 4, 4)).copy()
        out[:, 0, 0, 3] = 5.0 + q[:, 0]
        return out

    mover = World(bodies=(_box("far_mover", (0.1, 0.1, 0.1), "robot"),), joint_names=("x",), lower=[0.0],
                  upper=[1.0], fk=fk, name="mover")
    sphere = Body("ball", "scene", (Shape(SolidPrimitive.sphere(0.1)),))
    scene = static_world([(_box("block", (0.2, 0.2, 0.2)), np.eye(4)), (sphere, _translate(0.18, 0.18, 0.18))])
    world = combine(mover, scene, name="static")
    q = world.sample(500, 0)
    ref, got = brute(world, q), fast(world, q)
    assert got.verdict == ref.verdict
    assert got.verdict_of("ball", "block") == "Never"
    assert got.stats["pairs_static"] == 1
    calls_at_default = 1  # default_hits asks every non-adjacent pair once, as brute does
    assert got.stats["narrowphase_calls"] == calls_at_default * 3 + 1
    assert ref.stats["narrowphase_calls"] == 3 + 3 * 500  # brute: every pair at every sample


def test_explicit_configurations_and_analyze_front_door():
    world = EXAMPLES["ur5"]()
    q = np.repeat(world.sample(30, 2), 3, axis=0)  # duplicated samples are fine
    a = analyze(world, q=q, method="brute")
    b = analyze(world, q=q, method="fast")
    assert a.verdict == b.verdict and b.stats["method"] == "fast"
