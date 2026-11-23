# Closed chains: parallel robots and linkages

A URDF is a tree, so a five-bar or a delta is written with each loop cut open: the passive joints are free.
Sampled as a tree (what MoveIt does), the passive links take poses the real linkage never can, the cut joint
(a coupler pin) is not Adjacent, and the all-zero default pose may be one the loop cannot take at all.
`robot_collision.loops` closes the loop with the robot's own kinematics plug-in and hands back an ordinary
`World` whose configuration space is the actuated joints only. The `World` contract is unchanged.

```python
from robot_collision.loops import Closure, closed_world_from_description

world = closed_world_from_description(
    description,                      # a bam RobotDescription (or its recipe), a URDF path or its text
    actuated=plugin.joint_names,      # the motors; every other joint is passive
    expand=plugin.expand,             # q (motors) -> {urdf joint: value}, None / NaN / ValueError: no assembly
    closures=[Closure("coupler_pin", "elbow_tip", "c2_tip", axis=(0, 0, 1))],  # where the URDF cuts the loop
    assembly="closure_branch -1",     # the name of the branch expand closes on
)
analyze(world).acm()                  # as for any World: fast == brute
```

`close_loops(tree, actuated, expand, ...)` is the same on any tree `World`. `bam_fb_world()` builds the BAM FB
arm this way. The examples `four_bar` and `bam_fb` are registered, so the frozen ruler holds fast == brute on
them; `four_bar_open_tree` and `bam_fb_open_tree` are the same robots as MoveIt sees them.

## What the closed World is

| Part | Closed World |
|---|---|
| joints | the actuated ones, with their URDF limits |
| FK | the tree's FK at `expand`'s full configuration; a configuration that cannot close, or that `expand` leaves open by more than `tolerance` (1 µm), is an error, never a wrong pose |
| sampler | uniform over the actuated limits, keeping draws whose loop closes and whose passive joints lie inside their own URDF limits (a revolute angle counts modulo a turn). `meta["closed_chain"]["acceptance_probe"]` gives the rate |
| default_q | the robot's home if given, else MoveIt's 0 when it closes, else the closable sample nearest it. `meta["closed_chain"]["default_q_source"]` says which |
| Adjacent | the tree's pairs, plus the bodies rigidly attached to each side of a cut (`closure_adjacent`) |
| assembly | `expand` picks the branch; the World records its name |

**Adjacent across a cut: `bridge="rigid"`, the default.** From each closure frame, the rule walks through
geometry-less links over fixed joints to the first links with geometry, and joins those. This is MoveIt's
bridging of geometry-less frames, stopped at the first moving joint. MoveIt's literal rule (`bridge="moveit"`)
also bridges through moving geometry-less links. The two rules agree on the BAM FB mesh arm (C2 × elbow) and
on a delta (forearm × platform). They disagree on `BamFbArmCad`, whose C1, C2 and elbow have no collision
geometry: MoveIt's rule calls shoulder × L2 Adjacent, but they touch in 76 of 10,000 assemblable poses.

## Evidence

- **Synthetic crank-rocker, hidden ground truth** (`tests/test_loops.py`). The truth is derived without the
  module under test: Freudenstein's equation, links as rectangles in their layers, 2D separating axes, and a
  sweep of 7,200 crank angles. The closed World matches it on all 15 pairs, with fast == brute. The open tree
  gets 4 pairs wrong. One of them is dangerous: coupler × bump is Default (allowed) because the all-zero tree pose
  lays the coupler on the bump, yet the real coupler hits it in about 15 % of crank angles.
- **BAM FB** (`docs/bam_fb-2026-11-23.json`, SRDF beside it): measured at 2,000 closed poses.
  - Pin gap: 4.9e-8 m, both by our FK and by Pinocchio 3.8. The cause is the URDF's 1.570796 for π/2.
  - Offset along the pin: a constant 3.000 mm, the layer of C2's plate.
  - ee_link: equal to Pinocchio's to 1e-15, and to the arm's DH FK to 3.4e-7 m.
  - Sampler acceptance: 72 %.
  - fast == brute at 10,000 samples.
  - Changed by closing the loop: C2 × elbow becomes Adjacent (it was Default), and C1 × elbow and C2 × L2 become
    Never (they were Checked).

## How a delta plugs in

The same contract with three closures. `bam_robot_descriptions.benchmark.amp_delta` already has every part:

- **actuated**: the three hips, `DeltaKinematics.joint_names`.
- **expand**: `DeltaKinematics.expand`. It returns every passive joint: the platform's three slides and each
  elbow's two hinges. It raises `ValueError` when there is no assembly, which the sampler treats as "cannot close".
  Its branch is "knees out" (`choose`), and the platform below the base is `platform_positions(q)[0]`.
- **closures**: three ball joints, `Closure(f"loop{leg}", f"forearm{leg}_end", f"platform_attach{leg}", axis=None)`.
  Each one is a forearm's end on its platform attach point, the same frames its MuJoCo spec connects.
- **Adjacent**: the rigid rule joins each forearm with the platform, because the end and attach frames are fixed to them.

```python
plugin = DeltaKinematics(...)
world = closed_world_from_description(delta_description, plugin.joint_names, plugin.expand,
                                      [Closure(f"loop{k}", f"forearm{k}_end", f"platform_attach{k}", axis=None)
                                       for k in range(3)], assembly="knees out, platform below")
```

Nothing in the mechanism is planar or five-bar specific:

- the closure residual is 3D (a pin's axis or a ball's point);
- `expand` can be per configuration or batched (`batched=True`);
- `combine` / `prefixed` / `placed` work on the result as on any `World`.

A moving base (Agility's Digit) is a separate step: `world_from_urdf` still holds floating joints at their origin.
