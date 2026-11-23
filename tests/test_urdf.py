"""The URDF adapter: FK against an independent model, MoveIt's Adjacent rule, mimic joints, mesh and
visual handling, and the example cell's layout."""

import numpy as np
import pytest

from robot_msgs.shape import Mesh, SolidPrimitive

from robot_collision import analyze
from robot_collision.examples import EXAMPLES
from robot_collision.urdf import (
    PANDA_SRDF,
    PANDA_URDF,
    UR5_URDF,
    moveit_adjacent,
    parse_urdf,
    world_from_description,
    world_from_urdf,
)

UR5_DH = {  # Universal Robots' published UR5 Denavit-Hartenberg parameters (m, rad)
    "d": [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823],
    "a": [0.0, -0.425, -0.39225, 0.0, 0.0, 0.0],
    "alpha": [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0],
}


def dh_flange(q):
    """Flange position in UR's "Base" frame from the DH table, written out independently of urdf.py."""
    frame = np.eye(4)
    for i in range(6):
        ct, st = np.cos(q[i]), np.sin(q[i])
        ca, sa = np.cos(UR5_DH["alpha"][i]), np.sin(UR5_DH["alpha"][i])
        a, d = UR5_DH["a"][i], UR5_DH["d"][i]
        frame = frame @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                                  [0.0, sa, ca, d], [0.0, 0.0, 0.0, 1.0]])
    return frame[:3, 3]


def test_ur5_fk_matches_the_published_dh_model():
    world = world_from_urdf(UR5_URDF)
    q = world.sample(50, 3)
    flange = world.poses(q)[:, world.index("ee_link"), :3, 3]
    # the URDF's base_link is UR's "Base" turned 180 deg about z (its own comment says so)
    expected = np.array([dh_flange(row) for row in q]) * np.array([-1.0, -1.0, 1.0])
    assert np.abs(flange - expected).max() < 1e-9  # the URDF writes pi/2 to 11 digits


def test_ur5_bodies_joints_and_adjacency():
    world = world_from_urdf(UR5_URDF)
    assert world.joint_names == ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                 "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
    assert world.body_names == ("base_link", "shoulder_link", "upper_arm_link", "forearm_link",
                                "wrist_1_link", "wrist_2_link", "wrist_3_link", "ee_link")
    assert all(isinstance(s.geometry, Mesh) for b in world.bodies[:-1] for s in b.shapes)
    assert isinstance(world.bodies[-1].shapes[0].geometry, SolidPrimitive)
    chain = [*world.body_names[:-1], "ee_link"]  # base ... wrist_3, then ee_link fixed to wrist_3
    expected = {tuple(sorted(pair)) for pair in zip(chain[:-1], chain[1:], strict=True)}
    assert world.adjacent == frozenset(expected)
    assert np.allclose(world.lower[0], -2 * np.pi) and np.allclose(world.upper[2], np.pi)
    assert world.meta["links_without_collision"] == ["base", "tool0", "world"]


def test_panda_adjacent_pairs_are_moveits():
    """The Adjacent rows MoveIt's setup assistant wrote into panda.srdf are exactly ours (link7 and the
    hand are joined through the geometry-less panda_link8, the fingers hang from the hand)."""
    import xml.etree.ElementTree as ET

    world = world_from_urdf(PANDA_URDF)
    srdf = ET.parse(PANDA_SRDF).getroot()
    moveit = {tuple(sorted((e.get("link1"), e.get("link2")))) for e in srdf.iter("disable_collisions")
              if e.get("reason") == "Adjacent"}
    assert world.adjacent == frozenset(moveit)


def test_panda_mimic_finger_follows_its_master():
    world = world_from_urdf(PANDA_URDF)
    assert "panda_finger_joint2" not in world.joint_names
    assert world.meta["mimic_joints"] == ["panda_finger_joint2"]
    q = world.default_q.copy()
    hand, left, right = (world.index(n) for n in ("panda_hand", "panda_leftfinger", "panda_rightfinger"))
    gaps = []
    for opening in (0.0, 0.02, 0.04):
        q[-1] = opening
        pose = world.poses(q)
        inv = np.linalg.inv(pose[hand])
        gaps.append(((inv @ pose[left])[:3, 3], (inv @ pose[right])[:3, 3]))
    for opening, (l, r) in zip((0.0, 0.02, 0.04), gaps, strict=True):
        assert np.allclose(l, [0, opening, 0.0584]) and np.allclose(r, [0, -opening, 0.0584])


URDF_TREE = """<robot name="tree">
  <link name="a"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <link name="b"/>
  <link name="c"><collision><geometry><sphere radius="0.05"/></geometry></collision></link>
  <link name="d"/>
  <link name="e"><collision><origin xyz="0 0 0.1"/><geometry><cylinder radius="0.02" length="0.2"/></geometry>
    </collision><visual><geometry><box size="1 1 1"/></geometry><material name="red"><color rgba="1 0 0 1"/></material></visual></link>
  <link name="f"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <joint name="ab" type="continuous"><parent link="a"/><child link="b"/><axis xyz="0 0 1"/></joint>
  <joint name="bc" type="revolute"><parent link="b"/><child link="c"/><origin xyz="0.5 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="2"/></joint>
  <joint name="bd" type="fixed"><parent link="b"/><child link="d"/><origin xyz="0 0.5 0"/></joint>
  <joint name="de" type="prismatic"><parent link="d"/><child link="e"/><axis xyz="0 0 2"/><limit lower="0" upper="0.3"/></joint>
  <joint name="cf" type="revolute"><parent link="c"/><child link="f"/><origin xyz="0.3 0 0"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1"/><mimic joint="bc" multiplier="-2" offset="0.1"/></joint>
</robot>"""


def test_moveit_adjacency_bridges_every_geometry_less_link():
    world = world_from_urdf(URDF_TREE)
    # b and d carry no geometry: a, c and e all meet through them; f hangs straight off c
    assert world.adjacent == frozenset({("a", "c"), ("a", "e"), ("c", "e"), ("c", "f")})
    # the rule alone, on a chain a - x - y - b with two empty links in a row
    assert moveit_adjacent("axyb", [("a", "x"), ("x", "y"), ("y", "b")], {"a", "b"}) == {("a", "b")}


def test_joint_kinds_limits_mimic_and_shapes():
    world = world_from_urdf(URDF_TREE, prefix="t_", group="g")
    assert world.joint_names == ("t_ab", "t_bc", "t_de")  # the mimic joint cf follows bc
    assert np.allclose(world.lower, [-np.pi, -1, 0]) and np.allclose(world.upper, [np.pi, 2, 0.3])
    assert world.body_names == ("t_a", "t_c", "t_e", "t_f") and set(world.groups) == {"g"}
    e = world.bodies[2]
    assert e.shapes[0].geometry.type == SolidPrimitive.CYLINDER
    assert np.allclose(e.shapes[0].geometry.dimensions, [0.2, 0.02])  # ROS order: height, radius
    assert e.visuals[0].rgba == (1.0, 0.0, 0.0, 1.0)
    q = np.array([[0.0, 0.5, 0.1], [np.pi / 2, 0.0, 0.3]])
    pose = world.poses(q)
    assert np.allclose(pose[0, 2, :3, 3], [0, 0.5, 0.1])  # prismatic along a non-unit axis, normalised
    assert np.allclose(pose[1, 1, :3, 3], [0, 0.5, 0])  # b turned 90 deg moves c onto +y
    # f's joint is -2 * bc + 0.1 about z, at c's frame + 0.3 x
    f_relative = np.linalg.inv(pose[0, 1]) @ pose[0, 3]
    angle = np.arctan2(f_relative[1, 0], f_relative[0, 0])
    assert np.isclose(angle, -2 * 0.5 + 0.1) and np.allclose(f_relative[:3, 3], [0.3, 0, 0])


def test_text_and_path_and_description_give_the_same_world():
    from_path = world_from_urdf(UR5_URDF)
    text = UR5_URDF.read_text()

    class Description:  # duck-typed like bam RobotDescription / SceneDocument
        def to_urdf_string(self):
            return text

    package = [UR5_URDF.parents[4]]
    from_text = world_from_urdf(text, package_dirs=package)
    from_desc = world_from_description(Description(), package_dirs=package)
    q = from_path.sample(20, 0)
    assert np.array_equal(from_path.poses(q), from_text.poses(q))
    assert np.array_equal(from_path.poses(q), from_desc.poses(q))
    assert from_desc.adjacent == from_path.adjacent
    with pytest.raises(TypeError):
        world_from_description(object())


def test_placed_and_prefixed_copies():
    base = np.eye(4)
    base[:3, 3] = (1.0, 2.0, 0.5)
    plain = world_from_urdf(UR5_URDF)
    moved = world_from_urdf(UR5_URDF, prefix="left_", base=base)
    q = plain.sample(10, 1)
    assert np.allclose(moved.poses(q), base @ plain.poses(q))
    assert moved.body_names == tuple("left_" + n for n in plain.body_names)
    assert all(a.startswith("left_") and b.startswith("left_") for a, b in moved.adjacent)
    assert moved.name == "left_ur5"


def test_constant_links_are_bitwise_constant():
    """A link no joint moves has the same pose bits in every sample (fast's static-pair shortcut)."""
    world = world_from_urdf(UR5_URDF)
    pose = world.poses(world.sample(100, 0))
    base = world.index("base_link")
    assert np.all(pose[:, base] == pose[0, base])
    assert not np.all(pose[:, 1] == pose[0, 1])


def test_unreadable_visual_falls_back_to_collision_and_says_so():
    world = world_from_urdf(UR5_URDF)
    fallback = world.meta["visual_fallback"]
    assert set(fallback) == {"base_link", "shoulder_link", "upper_arm_link", "forearm_link",
                             "wrist_1_link", "wrist_2_link", "wrist_3_link"}
    body = world.bodies[0]
    assert [v.geometry for v in body.visuals] == [s.geometry for s in body.shapes]
    assert body.visuals[0].rgba == (0.7, 0.7, 0.7, 1.0)  # the URDF's LightGrey survives
    assert not world_from_urdf(UR5_URDF, visuals=False).meta["visual_fallback"]


def test_missing_collision_mesh_is_an_error():
    text = UR5_URDF.read_text()  # as text it has no folder, so package:// cannot resolve
    with pytest.raises(FileNotFoundError):
        world_from_urdf(text)


def test_not_a_urdf():
    with pytest.raises(ValueError):
        parse_urdf("<sdf/>")


# ── the cell ──────────────────────────────────────────────────────────────────────────────────


def test_cell_default_pose_touches_only_what_stands_on_what():
    """MoveIt never checks a Default pair again, so the cell must not overlap at q = 0 except where
    things stand on things."""
    result = analyze(EXAMPLES["ur_cell"](), 300, seed=0)
    default = {pair for pair, verdict in result.verdict_map().items() if verdict == "Default"}
    assert default == {
        ("left_base_link", "left_pedestal"), ("right_base_link", "right_pedestal"),
        ("floor", "left_pedestal"), ("floor", "right_pedestal"), ("floor", "conveyor"),
        ("floor", "left_bin"), ("floor", "right_bin"),
    }


def test_cell_arms_meet_over_the_belt_and_reach_their_bins():
    result = analyze(EXAMPLES["ur_cell"](), 2000, seed=0)
    verdicts = result.verdict_map()
    cross = [pair for pair, v in verdicts.items() if v == "Checked"
             and {pair[0].split("_")[0], pair[1].split("_")[0]} == {"left", "right"}]
    assert cross, "the two arms' reaches must meet, or the cell is two separate problems"
    assert verdicts[("left_wrist_3_link", "conveyor")] == "Checked"
    assert verdicts[("left_wrist_3_link", "left_bin")] == "Checked"
    assert verdicts[("left_base_link", "right_base_link")] == "Never"


def test_a_description_recipe_is_built_first():
    """bam_robot_descriptions' parameter dataclasses are recipes: .build() gives the value with
    to_urdf_string(). Duck-typed, so a stand-in proves it without importing the sibling package."""
    from robot_collision.urdf import world_from_description

    urdf = '<robot name="r"><link name="a"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link></robot>'

    class Built:
        def to_urdf_string(self):
            return urdf

    class Recipe:
        def build(self):
            return Built()

    assert world_from_description(Recipe()).body_names == ("a",)
    with pytest.raises(TypeError, match="neither"):
        world_from_description(object())
