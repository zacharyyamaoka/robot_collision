# robot_collision

**The Allowed Collision Matrix for any robot, several robots, or robots + scene.** A robot description
goes in; a `robot_msgs` `AllowedCollisionMatrix` comes out. Pairs that can never touch are not
checked. A fast method is held to give exactly the same matrix as the brute-force reference, and a
viser viewer shows why each pair got its verdict.

<!-- numbers:start -->
<!-- numbers:end -->

```bash
python -m robot_collision acm robot.urdf -o robot.srdf        # counts per verdict + the SRDF
python -m robot_collision view ur_cell                         # the viewer on an example world
python -m robot_collision bench                                # fast vs brute on every example
```

## API

```python
from robot_collision import analyze, combine, static_world
from robot_collision.urdf import world_from_urdf, world_from_description

arm = world_from_urdf("ur5e.urdf")                  # or world_from_description(desc) for a bam RobotDescription
result = analyze(arm)                               # 10,000 samples, seed 0, method="fast"
acm = result.acm()                                  # robot_msgs.manipulation.AllowedCollisionMatrix
acm.checked_pairs()                                 # what a planner must test
result.verdict_of("shoulder_link", "wrist_3_link")  # "Checked"
```

**What goes in: a `World`.** Bodies (robot links and scene objects, each with robot_msgs
`SolidPrimitive` / `Mesh` collision shapes and optional visuals) plus **one pure, batched FK function**
`q (N, dof) -> (N, B, 4, 4)`, the joint limits, and which bodies are joined by a joint. The URDF adapter
builds one from a file or a `RobotDescription`. Your own FK works the same way:

```python
from robot_collision import World, Body, Shape
world = World(bodies=bodies, joint_names=names, lower=lo, upper=hi, fk=my_fk, adjacent={("base", "link1")})
```

**Robot + scene, several robots:** worlds compose. A cell of two arms over a conveyor is

```python
left = arm.prefixed("left_").placed(T_left)
right = arm.prefixed("right_").placed(T_right)
scene = static_world([(conveyor, T_conveyor), (bin_a, T_a), (bin_b, T_b)])
cell = combine(left, right, scene)
analyze(cell).acm()   # every pair: link-link, arm-arm, arm-scene
```

**What comes out: a verdict per body pair.** These are MoveIt setup assistant's rules, read from its source:

| Verdict | Meaning | In the ACM |
|---|---|---|
| Adjacent | joined by a joint (links without geometry are bridged, as MoveIt does) | allowed |
| Default | already touching at the default pose (0, or mid-limit when 0 is outside) | allowed |
| Always | touching in more than 95 % of samples, or all (a modelling artefact) | allowed |
| Never | touching in no sample | allowed |
| Checked | sometimes touching: the only pairs worth testing at runtime | checked |

## Fast, and provably the same

`method="brute"` is the coarse reference. It runs a narrowphase on every pair at every sample, like
MoveIt and mplib. `method="fast"` (the default) skips work only where the skipped answer is already
certain for those same samples:

1. **Swept boxes.** Each body's world bounding box over all samples. Two bodies whose swept boxes never
   overlap cannot touch at any sample: Never, with zero narrowphase calls. In a multi-robot cell this
   removes most pairs.
2. **Per-sample boxes.** At a sample where two bodies' boxes don't overlap, they don't touch. That miss is
   free.
3. **Early stop.** The verdict depends only on the hit count. A pair stops being sampled the moment its
   verdict can't change.

`tests/test_acceptance.py` is frozen. It runs both methods on every example world at several seeds and
requires identical verdicts, an identical ACM digest and fewer narrowphase calls.

## Layout

| File | What |
|---|---|
| `world.py` | `World`, `Body`, `Shape`, `combine`, `static_world`: the input contract |
| `geometry.py` | robot_msgs shapes → coal objects, conservative world boxes, the shared narrowphase |
| `analysis.py` | `analyze`, MoveIt's `classify`, the `brute` reference, `CollisionAnalysis` → ACM, save/load |
| `fast.py` | the exact speed-ups |
| `urdf.py` | URDF / `RobotDescription` → `World`; the UR5, Panda and two-UR cell examples |
| `viewer.py`, `matrix_html.py` | the viser viewer and its clickable collision-matrix widget |

Dependencies: numpy, [robot_msgs](https://github.com/zacharyyamaoka/robot_msgs), and
[coal](https://github.com/coal-library/coal) (the narrowphase behind MoveIt, Pinocchio and mplib).
`[urdf]` adds trimesh for mesh files; `[viz]` adds viser 1.1.1 via viser-3d-viewer.

Prior art: MoveIt setup assistant's `computeDefaultCollisions`; mplib's `generate_srdf`; bam_ws
`pin_utils/srdf.py` and `bam_collision/acm.py` (the earlier ports this replaces as the reusable piece).
