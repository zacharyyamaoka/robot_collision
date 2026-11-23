"""Two robots (Zach, 2026-11-23): "We are not interested in two arm to arm collision ... any kinda like
grounded links we should check against, but not things that change. So like the scene of course,
within yourself of course, and then within the elements of other robot descriptions that are fixed
to the scene."

Default `cross_robot="runtime"`: a moving link of one robot against a moving link of another is left to
runtime (Checked, never sampled, never disabled). Everything else, the other robot's grounded links
included, is judged by sampling like MoveIt.
"""

import numpy as np
import pytest

import robot_collision.urdf  # noqa: F401  (registers ur_cell)
from robot_collision import analyze
from robot_collision.analysis import moving_bodies
from robot_collision.examples import EXAMPLES


@pytest.fixture(scope="module")
def cell():
    return EXAMPLES["ur_cell"]()


@pytest.fixture(scope="module")
def cell_runs(cell):
    return {m: analyze(cell, 2000, seed=0, method=m) for m in ("fast", "brute")}


def test_blocks_mark_the_two_arms_and_the_static_scene(cell):
    by_group: dict[str, set[int]] = {}
    for group, block in zip(cell.groups, cell.blocks, strict=True):
        by_group.setdefault(group, set()).add(block)
    moving = [blocks for blocks in by_group.values() if blocks != {-1}]
    assert len(moving) == 2 and all(len(b) == 1 and min(b) >= 0 for b in moving)  # two arms
    assert moving[0] != moving[1]
    assert {-1} in by_group.values()  # the scene never moves


def test_grounded_links_are_found_from_the_poses(cell):
    moving = dict(zip(cell.body_names, moving_bodies(cell.poses(cell.sample(50, 0))), strict=True))
    assert not moving["left_base_link"] and not moving["right_base_link"]  # bolted to the cell
    assert moving["left_shoulder_link"] and moving["right_wrist_3_link"]
    assert not moving["conveyor"]


def test_moving_links_of_two_robots_are_left_to_runtime(cell, cell_runs):
    for method, r in cell_runs.items():
        moving = moving_bodies(cell.poses(r.samples))
        blocks, names = cell.blocks, r.body_names
        for k, (i, j) in enumerate(r.pairs.tolist()):
            cross = moving[i] and moving[j] and blocks[i] >= 0 and blocks[j] >= 0 and blocks[i] != blocks[j]
            assert bool(r.independent[k]) == bool(cross), (names[i], names[j])
            if cross:
                assert r.verdict[k] == "Checked" and r.tested[k] == 0, (method, names[i], names[j])
        assert r.stats["pairs_left_to_runtime"] == int(r.independent.sum()) > 0


def test_the_other_robots_grounded_links_are_judged_like_scene(cell, cell_runs):
    """left links vs right_base_link: sampled, so some are disabled (e.g. Never) like any scene pair."""
    r = cell_runs["fast"]
    against_right_base = {a: v for (a, b), v in r.verdict_map().items() if b == "right_base_link" and a.startswith("left_")}
    against_right_base.update({b: v for (a, b), v in r.verdict_map().items() if a == "right_base_link" and b.startswith("left_")})
    assert against_right_base and "Never" in against_right_base.values()
    sampled = analyze(cell, 2000, seed=0, cross_robot="sampled")
    for link, v in against_right_base.items():
        pair = ("left_" + link[5:], "right_base_link")
        assert v == sampled.verdict_of(*pair), pair  # grounded pairs: identical to MoveIt's rule


def test_moveit_sampling_misses_arm_x_arm_hits_the_reason_for_the_rule(cell):
    """Why arm x arm pairs are not sampled: MoveIt's rule at 10k calls some Never that 20k sees hit."""
    big = analyze(cell, 20_000, seed=0, method="fast", cross_robot="sampled")
    collides = {pair for pair, v in big.verdict_map().items() if v in ("Checked", "Always")}
    moveit = analyze(cell, 10_000, seed=0, method="fast", cross_robot="sampled")
    missed = {p for p, v in moveit.verdict_map().items() if v == "Never"} & collides
    assert missed, "MoveIt's 10k rule no longer misses any pair: re-measure the rule's motivation"
    ours = analyze(cell, 10_000, seed=0, method="fast")
    assert {p for p, v in ours.verdict_map().items() if v == "Never"} & collides == set()


@pytest.mark.parametrize("policy", ["runtime", "sampled"])
def test_both_policies_hold_fast_equal_to_brute(policy):
    world = EXAMPLES["two_planar_arms"]()
    a = analyze(world, 800, seed=3, method="fast", cross_robot=policy)
    b = analyze(world, 800, seed=3, method="brute", cross_robot=policy)
    assert a.verdict == b.verdict and a.acm().digest() == b.acm().digest()
    assert a.stats["pairs_left_to_runtime"] == b.stats["pairs_left_to_runtime"]
    assert np.array_equal(a.independent, b.independent)


def test_policy_is_recorded_and_the_old_name_still_works():
    world = EXAMPLES["two_planar_arms"]()
    r = analyze(world, 300, seed=0)
    assert "cross_robot runtime" in r.acm().why
    assert analyze(world, 300, seed=0, cross_robot="checked").verdict == r.verdict
    with pytest.raises(ValueError, match="cross_robot"):
        analyze(world, 10, cross_robot="maybe")
