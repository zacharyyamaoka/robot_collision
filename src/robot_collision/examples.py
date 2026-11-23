"""Example worlds, by name: `EXAMPLES[name]()` builds one. The acceptance tests run every entry,
so a world added here is automatically held to "fast == brute".

Primitive worlds (no files, numpy FK written out) come first; URDF worlds (UR5e, Panda, a two-arm
conveyor cell) are registered by `robot_collision.urdf` when its fixtures are present.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from robot_msgs.shape import SolidPrimitive

from .world import Body, Shape, World, combine, static_world

EXAMPLES: dict[str, Callable[[], World]] = {}


def register(name: str):
    def wrap(fn: Callable[[], World]) -> Callable[[], World]:
        EXAMPLES[name] = fn
        return fn

    return wrap


def _translate(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _rot_z(theta: np.ndarray) -> np.ndarray:
    """Batched rotation about z: ``(N,) -> (N, 4, 4)``."""
    c, s = np.cos(theta), np.sin(theta)
    m = np.zeros((len(theta), 4, 4))
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = c, -s, s, c
    m[:, 2, 2] = m[:, 3, 3] = 1.0
    return m


def planar_arm(name: str = "arm", lengths=(0.40, 0.32, 0.22), width: float = 0.06,
               base=None, limit_deg: float = 165.0) -> World:
    """A planar arm of boxes: a base block and ``len(lengths)`` links, each turning about z at the
    end of the last. Link boxes overlap their neighbour's end, as real links do (Adjacent)."""
    base = np.eye(4) if base is None else np.asarray(base, float)
    rgba = (0.55, 0.58, 0.62, 1.0)
    bodies = [Body(f"{name}_base", name, (Shape(SolidPrimitive.box(0.16, 0.16, 0.10), _translate(z=-0.06)),))]
    for k, length in enumerate(lengths):
        box = SolidPrimitive.box(length + width, width, width * (1.0 - 0.12 * k))
        bodies.append(Body(f"{name}_link{k + 1}", name, (Shape(box, _translate(x=length / 2), rgba),)))
    joints = tuple(f"{name}_j{k + 1}" for k in range(len(lengths)))
    lim = np.radians(limit_deg)
    offsets = [_translate()] + [_translate(x=length) for length in lengths[:-1]]

    def fk(q: np.ndarray) -> np.ndarray:
        n = q.shape[0]
        out = np.empty((n, len(lengths) + 1, 4, 4))
        out[:, 0] = base
        frame = np.broadcast_to(base, (n, 4, 4))
        for k in range(len(lengths)):
            frame = frame @ offsets[k] @ _rot_z(q[:, k])
            out[:, k + 1] = frame
        return out

    names = [b.name for b in bodies]
    adjacent = frozenset(zip(names[:-1], names[1:], strict=True))
    return World(bodies=tuple(bodies), joint_names=joints, lower=np.full(len(lengths), -lim),
                 upper=np.full(len(lengths), lim), fk=fk, adjacent=adjacent, name=name)


def _scene_box(name: str, size, at) -> tuple[Body, np.ndarray]:
    return Body(name, "scene", (Shape(SolidPrimitive.box(*size), rgba=(0.35, 0.5, 0.75, 1.0)),)), _translate(*at)


@register("planar_arm")
def example_planar_arm() -> World:
    """One 3-link planar arm alone: self-collision only."""
    return planar_arm()


@register("planar_arm_scene")
def example_planar_arm_scene() -> World:
    """The arm plus a table it stands on (Default), a post it can hit (Checked) and a far crate."""
    scene = static_world([
        _scene_box("table", (1.6, 1.6, 0.04), (0.0, 0.0, -0.13)),
        _scene_box("post", (0.08, 0.08, 0.30), (0.0, 0.55, 0.0)),
        _scene_box("crate", (0.3, 0.3, 0.3), (2.5, 2.5, 0.2)),
    ])
    return combine(planar_arm(), scene, name="planar_arm_scene")


@register("two_planar_arms")
def example_two_planar_arms() -> World:
    """Two arms whose reach overlaps a shared bin, plus a third far enough away to never meet them:
    the case where swept boxes prune most pairs."""
    # WHY both arms point +y at q = 0, a metre apart: MoveIt calls a pair touching at the default
    # pose "Default" and never checks it again, so a cell whose default pose overlaps hides real
    # collisions. Their reaches (0.94 m) still meet over the bin between them.
    turn = _rot_z(np.array([np.pi / 2]))[0]
    left = planar_arm("left", base=_translate(-0.5, 0, 0) @ turn)
    right = planar_arm("right", base=_translate(0.5, 0, 0) @ turn)
    far = planar_arm("far", base=_translate(0, 3.2, 0) @ turn)
    scene = static_world([_scene_box("bin", (0.25, 0.25, 0.12), (0.0, 0.45, 0.0)),
                          _scene_box("floor", (6.0, 6.0, 0.02), (0.0, 1.0, -0.12))])
    return combine(left, right, far, scene, name="two_planar_arms")
