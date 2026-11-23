# robot_collision

**The Allowed Collision Matrix for any robot, several robots, or robots + scene.** A robot description
goes in; a `robot_msgs` `AllowedCollisionMatrix` comes out. Pairs that can never touch are not
checked. A fast method is held to give exactly the same matrix as the brute-force reference, and a
viser viewer shows why each pair got its verdict.

<!-- numbers:start -->
- **Same ACM as brute force, faster:** a two-UR conveyor cell (22 bodies, 231 pairs) at MoveIt's
  10,000 samples takes 17.2 s brute and 0.47 s fast
  (36×, 3,858,776 vs 6,957
  narrowphase calls). Verdicts are identical on every example world at every seed tried
  (`docs/bench-2026-11-23.json`).
- **Agrees with MoveIt's own files:** Panda matches MoveIt's shipped `panda.srdf` on 55 of 55 pairs,
  reasons included (`docs/oracle-2026-11-23.json`).
- **Two robots, by your rule:** moving links of two different robots are left to runtime (never
  sampled, never disabled); bases, the scene and self pairs are sampled (`tests/test_cross_robot.py`).
- **Closed linkages:** the BAM FB five-bar samples only poses its loop can take; closing it turns two
  open-tree "Checked" pairs into Never and marks the coupler pin Adjacent (`docs/loops.md`).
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

**Two robots (`cross_robot="runtime"`, the default; Zach, 2026-11-23).** "We are not interested in two
arm to arm collision ... any kinda like grounded links we should check against, but not things that
change." A moving link of one robot against a moving link of another is left to runtime: Checked, never
sampled, never disabled. Grounded links (a base, a pedestal: any body whose pose never changes across
the samples), the scene and self pairs are sampled like MoveIt. Sampling would also be wrong for two
independent arms: N paired samples test only N of the N × N pose combinations, and on the two-UR cell
MoveIt's rule at 10,000 samples calls arm × arm pairs Never that 20,000 sees hit.
`cross_robot="sampled"` is MoveIt's rule.

## Closed linkages (parallel robots)

A URDF can't close a loop, so a five-bar's or delta's passive joints look free and uniform sampling
poses the linkage where it can never go. `robot_collision.loops` takes the tree World, the actuated
joints and the robot's own `expand(q)` (bam_robot_descriptions' kinematics plug-in contract), and gives
a World over the actuated joints only: it samples poses that close, fills the passive joints, and marks
the bodies joined at each closure Adjacent.

```python
from robot_collision.loops import Closure, closed_world_from_description
world = closed_world_from_description(desc, actuated=motors, expand=arm.expand,
                                      closures=[Closure("coupler_pin", "elbow_tip", "c2_tip", axis=(0, 0, 1))])
```

Proved on a crank-rocker with an independently computed answer (the open tree gets 4 of 15 pairs wrong,
one of them dangerously), then on the BAM FB arm (`docs/bam_fb-2026-11-23.json`). The pin closes to
5e-8 m against Pinocchio, and 72 % of uniform draws close. A delta needs only its `expand` and three
ball closures (`docs/loops.md`). Floating bases (Digit) are on the roadmap.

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

## The viewer

```bash
/home/bam/robot_collision/.venv/bin/python -m robot_collision view ur_cell
```

The collision matrix floats in its own viser window (`gui.add_panel`: drag, resize, minimise, dock),
with tabs Matrix / Evidence / Legend; `--matrix docked` puts it back in the side panel. It is grouped by
robot and scene and coloured by verdict:

- **Click a cell** to highlight both bodies in 3D and pose the world at the pair's witness: the first
  touching sample, the default pose, or, for a Never pair, its closest approach with the distance in mm.
- **Click a row**, or a body in 3D, to colour every other body by its verdict with that one ("who can
  this link hit?").
- **Controls:** Visual / Collision / Both geometry, swept boxes, a sample scrubber (joint angles in
  degrees), SRDF / JSON export, and a world picker.
- **API:** `from robot_collision.viewer import view; view(world)`.

## Layout

| File | What |
|---|---|
| `world.py` | `World`, `Body`, `Shape`, `combine`, `static_world`: the input contract |
| `geometry.py` | robot_msgs shapes → coal objects, conservative world boxes, the shared narrowphase |
| `analysis.py` | `analyze`, MoveIt's `classify`, the `brute` reference, `CollisionAnalysis` → ACM, save/load |
| `fast.py` | the exact speed-ups |
| `urdf.py` | URDF / `RobotDescription` → `World`; the UR5, Panda and two-UR cell examples |
| `loops.py` | closed chains: actuated joints + the robot's `expand` → a World that only takes poses its loops can close |
| `viewer.py`, `matrix_html.py` | the viser viewer and its clickable collision-matrix widget |

Dependencies: numpy, [robot_msgs](https://github.com/zacharyyamaoka/robot_msgs), and
[coal](https://github.com/coal-library/coal) (the narrowphase Pinocchio and mplib use; a fork of FCL, which MoveIt uses).
`[urdf]` adds trimesh for mesh files; `[viz]` adds viser 1.1.1 via viser-3d-viewer.

Prior art: MoveIt setup assistant's `computeDefaultCollisions`; mplib's `generate_srdf`; bam_ws
`pin_utils/srdf.py` and `bam_collision/acm.py` (the earlier ports this replaces as the reusable piece).
