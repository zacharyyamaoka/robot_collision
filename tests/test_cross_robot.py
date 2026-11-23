"""Two robots: a pair is Never only when its swept boxes are apart (cross_robot="checked", default).

Measured 2026-11-23 on ur_cell: six left x right arm pairs had no hit in 10,000 paired samples and hit
at 20,000. Paired samples test N of the N x N pose combinations two independent arms can take.
"""

import numpy as np
import pytest

import robot_collision.urdf  # noqa: F401  (registers ur_cell)
from robot_collision import analyze
from robot_collision.examples import EXAMPLES


@pytest.fixture(scope="module")
def cell():
    return EXAMPLES["ur_cell"]()


def test_blocks_mark_the_two_arms_and_the_static_scene(cell):
    by_group: dict[str, set[int]] = {}
    for group, block in zip(cell.groups, cell.blocks, strict=True):
        by_group.setdefault(group, set()).add(block)
    moving = [blocks for blocks in by_group.values() if blocks != {-1}]
    assert len(moving) == 2 and all(len(b) == 1 and min(b) >= 0 for b in moving)  # two arms
    assert moving[0] != moving[1]
    assert {-1} in by_group.values()  # the scene never moves


def test_no_pair_allowed_at_n_collides_at_2n(cell):
    """The property that makes an ACM valid: what it skips can't collide. Under "checked", nothing
    allowed at 10k is seen colliding at 20k; under MoveIt's "sampled" rule it is (the regression)."""
    big = analyze(cell, 20_000, seed=0, method="fast", cross_robot="sampled")
    collides = {pair for pair, v in big.verdict_map().items() if v in ("Checked", "Always")}
    safe = analyze(cell, 10_000, seed=0, method="fast")
    moveit = analyze(cell, 10_000, seed=0, method="fast", cross_robot="sampled")
    assert {p for p, v in safe.verdict_map().items() if v == "Never"} & collides == set()
    missed = {p for p, v in moveit.verdict_map().items() if v == "Never"} & collides
    assert missed, "the 10k MoveIt rule no longer misses any pair: re-measure before relaxing the default"
    blocks = dict(zip(cell.body_names, cell.blocks, strict=True))
    assert all(blocks[a] >= 0 and blocks[b] >= 0 and blocks[a] != blocks[b] for a, b in missed)  # arm x arm


def test_far_apart_robots_are_still_never(cell):
    """The rule costs nothing where the boxes prove it: two_planar_arms' far arm stays Never."""
    r = analyze(EXAMPLES["two_planar_arms"](), 2000, seed=0)
    for (a, b), v in r.verdict_map().items():
        if a.startswith("far_") != b.startswith("far_") and "floor" not in (a, b):
            assert v == "Never", (a, b, v)


@pytest.mark.parametrize("policy", ["checked", "sampled"])
def test_both_policies_hold_fast_equal_to_brute(policy):
    world = EXAMPLES["two_planar_arms"]()
    a = analyze(world, 800, seed=3, method="fast", cross_robot=policy)
    b = analyze(world, 800, seed=3, method="brute", cross_robot=policy)
    assert a.verdict == b.verdict and a.acm().digest() == b.acm().digest()
    assert a.stats["pairs_cross_robot_unproven"] == b.stats["pairs_cross_robot_unproven"]
    assert np.array_equal(a.independent, b.independent)


def test_policy_is_recorded_in_the_acm():
    r = analyze(EXAMPLES["two_planar_arms"](), 500, seed=0)
    assert "cross_robot checked" in r.acm().why
    with pytest.raises(ValueError, match="cross_robot"):
        analyze(EXAMPLES["two_planar_arms"](), 10, cross_robot="maybe")
