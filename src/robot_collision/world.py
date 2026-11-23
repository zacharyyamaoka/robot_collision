"""World — the input contract: named bodies, their geometry, and one pure batched FK function.

    world = World(bodies=..., joint_names=..., lower=..., upper=..., fk=my_fk, adjacent=...)
    poses = world.poses(q)            # (N, dof) -> (N, B, 4, 4), each body's frame in the world

Zach, 2026-11-23: *"Take in I think like a pure FK function. and then also like A URDF or
RobotDescription and SceneDescription etc."* So the core never parses anything: a URDF, a bam
``RobotDescription`` (``to_urdf_string()``) or a scene becomes a `World` in an adapter
(`robot_collision.urdf`), and robots and scenes compose with `combine` (a cell of two arms over a
conveyor is three worlds combined). One robot alone, robot + scene and several robots are the same
problem: every pair of bodies gets a verdict.

Geometry is robot_msgs' (`SolidPrimitive`, `Mesh`): a body's collision `shapes` are what is checked,
its `visuals` only what the viewer draws.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from robot_msgs.shape import Mesh, SolidPrimitive

Geometry = SolidPrimitive | Mesh
FK = Callable[[np.ndarray], np.ndarray]
"""Pure, batched forward kinematics: ``q (N, dof) -> (N, B, 4, 4)``, body frames in the world,
in `World.bodies` order. Pure means same q, same answer, no state the caller can see."""
Sampler = Callable[[int, np.random.Generator], np.ndarray]
"""``(n, rng) -> q (n, dof)``: where the robot may be. Default: uniform inside the joint limits."""

IDENTITY = np.eye(4)
IDENTITY.setflags(write=False)


def _matrix(value) -> np.ndarray:
    m = np.array(IDENTITY if value is None else value, dtype=float)
    if m.shape != (4, 4):
        raise ValueError(f"a pose must be a 4x4 matrix, got shape {m.shape}")
    m.setflags(write=False)
    return m


@dataclass(frozen=True, eq=False)
class Shape:
    """One piece of geometry, placed in its body's frame by `origin` (4x4).
    `rgba` (0-1) is a display colour for visuals; collision shapes ignore it."""

    geometry: Geometry
    origin: np.ndarray = field(default_factory=lambda: IDENTITY)
    rgba: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, (SolidPrimitive, Mesh)):
            raise TypeError(f"Shape.geometry must be a robot_msgs SolidPrimitive or Mesh, "
                            f"got {type(self.geometry).__name__}")
        object.__setattr__(self, "origin", _matrix(self.origin))


@dataclass(frozen=True, eq=False)
class Body:
    """A rigid body: a robot link or a scene object.

    - `name`: unique in its world; it becomes an ACM entry name.
    - `group`: which robot or scene it belongs to ("left_ur5e", "scene"), for grouping and colour.
    - `shapes`: collision geometry, in the body frame. A body with none is never paired (MoveIt
      considers only links with collision geometry).
    - `visuals`: display geometry for the viewer; empty means "draw the collision shapes".
    """

    name: str
    group: str
    shapes: tuple[Shape, ...] = ()
    visuals: tuple[Shape, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip():
            raise ValueError(f"Body.name must be non-empty without surrounding spaces: {self.name!r}")
        object.__setattr__(self, "shapes", tuple(self.shapes))
        object.__setattr__(self, "visuals", tuple(self.visuals))


@dataclass(frozen=True, eq=False)
class World:
    """Bodies, the joints that move them, and the pure FK that places them.

    - `joint_names`, `lower`, `upper` (rad / m): the configuration space; dof may be 0 (a scene).
    - `fk`: see `FK`.
    - `adjacent`: body-name pairs joined by a joint, MoveIt's rule (a link without geometry is
      skipped, so its neighbours become adjacent to each other). Their verdict is ``Adjacent``.
    - `default_q`: MoveIt's default state — 0, or the middle of the limits when 0 is outside them.
      A pair touching here is ``Default``.
    - `sampler`: see `Sampler`; None samples uniformly in the limits.
    - `meta`: free notes from the adapter (source file, mesh notes).
    - `blocks`: per body, which independently moving part it belongs to (``-1``: never moves). Two
      bodies in different moving blocks (two robots) can be anywhere in their own reach at the same
      time; `combine` fills this. None: one block (0), or all ``-1`` when there are no joints.
    """

    bodies: tuple[Body, ...]
    joint_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    fk: FK
    adjacent: frozenset[tuple[str, str]] = frozenset()
    default_q: np.ndarray | None = None
    sampler: Sampler | None = None
    name: str = "world"
    meta: dict = field(default_factory=dict)
    blocks: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        bodies = tuple(self.bodies)
        names = [b.name for b in bodies]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"World {self.name!r} names bodies twice: {duplicates}")
        joints = tuple(str(j) for j in self.joint_names)
        lower = np.asarray(self.lower, dtype=float).reshape(-1)
        upper = np.asarray(self.upper, dtype=float).reshape(-1)
        if lower.shape != (len(joints),) or upper.shape != (len(joints),):
            raise ValueError(f"World {self.name!r}: {len(joints)} joints but limits {lower.shape}, {upper.shape}")
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) or np.any(lower > upper):
            raise ValueError(f"World {self.name!r}: limits must be finite with lower <= upper")
        known = set(names)
        adjacent = frozenset(_canonical(a, b) for a, b in self.adjacent)
        unknown = sorted({n for pair in adjacent for n in pair} - known)
        if unknown:
            raise ValueError(f"World {self.name!r}: adjacent names unknown bodies {unknown}")
        default = moveit_default(lower, upper) if self.default_q is None else np.asarray(self.default_q, float)
        if default.shape != (len(joints),):
            raise ValueError(f"World {self.name!r}: default_q has shape {default.shape}")
        for label, value in (("lower", lower), ("upper", upper), ("default_q", default)):
            value.setflags(write=False)
            object.__setattr__(self, label, value)
        object.__setattr__(self, "bodies", bodies)
        object.__setattr__(self, "joint_names", joints)
        object.__setattr__(self, "adjacent", adjacent)
        blocks = ((0 if joints else -1,) * len(bodies) if self.blocks is None
                  else tuple(int(b) for b in self.blocks))
        if len(blocks) != len(bodies):
            raise ValueError(f"World {self.name!r}: {len(blocks)} blocks for {len(bodies)} bodies")
        object.__setattr__(self, "blocks", blocks)

    # ── reading ───────────────────────────────────────────────────────────────────────────────

    @property
    def dof(self) -> int:
        return len(self.joint_names)

    @property
    def body_names(self) -> tuple[str, ...]:
        return tuple(b.name for b in self.bodies)

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(b.group for b in self.bodies)

    def index(self, name: str) -> int:
        return self.body_names.index(name)

    def poses(self, q) -> np.ndarray:
        """Body frames in the world: ``(dof,) -> (B, 4, 4)`` or ``(N, dof) -> (N, B, 4, 4)``."""
        q = np.asarray(q, dtype=float)
        single = q.ndim == 1
        batch = q.reshape(1, -1) if single else q
        if batch.shape[1] != self.dof:
            raise ValueError(f"World {self.name!r} has {self.dof} joints, q has {batch.shape[1]}")
        out = np.asarray(self.fk(batch), dtype=float)
        expected = (batch.shape[0], len(self.bodies), 4, 4)
        if out.shape != expected:
            raise ValueError(f"World {self.name!r}: fk returned {out.shape}, expected {expected}")
        return out[0] if single else out

    def sample(self, n: int, seed: int | np.random.Generator = 0) -> np.ndarray:
        """``n`` configurations ``(n, dof)`` from `sampler` (uniform in the limits by default)."""
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        if self.sampler is not None:
            q = np.asarray(self.sampler(n, rng), dtype=float)
        else:
            q = rng.uniform(self.lower, self.upper, size=(n, self.dof))
        if q.shape != (n, self.dof):
            raise ValueError(f"World {self.name!r}: sampler returned {q.shape}, expected {(n, self.dof)}")
        return q

    def collision_bodies(self) -> tuple[int, ...]:
        """Indices of bodies that have collision geometry (the only ones paired)."""
        return tuple(i for i, b in enumerate(self.bodies) if b.shapes)

    def pairs(self) -> np.ndarray:
        """Every unordered pair ``(i, j)``, ``i < j``, of bodies with collision geometry: ``(P, 2)``."""
        idx = self.collision_bodies()
        out = [(a, b) for k, a in enumerate(idx) for b in idx[k + 1:]]
        return np.array(out, dtype=np.int64).reshape(-1, 2)

    def is_adjacent(self, a: str, b: str) -> bool:
        return _canonical(a, b) in self.adjacent

    def independent(self, i: int, j: int) -> bool:
        """True when bodies `i` and `j` move, and move independently (two robots): any pose of one
        can meet any pose of the other, so sampled pairs of poses prove little about them."""
        a, b = self.blocks[i], self.blocks[j]
        return a >= 0 and b >= 0 and a != b

    # ── modified copies ───────────────────────────────────────────────────────────────────────

    def placed(self, base) -> World:
        """The same world with every body moved by the 4x4 `base` (a robot's mount in a cell)."""
        base = _matrix(base)
        fk = self.fk
        return _replace(self, fk=lambda q: base @ np.asarray(fk(q), float))

    def prefixed(self, prefix: str, group: str | None = None) -> World:
        """Bodies and joints renamed ``prefix + name`` (two copies of one arm in one cell); every
        body's group becomes `group` when given."""
        rename = {b.name: prefix + b.name for b in self.bodies}
        bodies = tuple(Body(rename[b.name], group if group is not None else b.group, b.shapes, b.visuals)
                       for b in self.bodies)
        return _replace(self, bodies=bodies, joint_names=tuple(prefix + j for j in self.joint_names),
                        adjacent=frozenset((rename[a], rename[b]) for a, b in self.adjacent),
                        name=prefix + self.name)


def _replace(world: World, **changes) -> World:
    values = {f: getattr(world, f) for f in World.__dataclass_fields__}
    values.update(changes)
    return World(**values)


def _canonical(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def moveit_default(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """MoveIt's ``setToDefaultValues``: 0, or the middle of the limits when 0 is outside them."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    inside = (lower <= 0.0) & (0.0 <= upper)
    return np.where(inside, 0.0, 0.5 * (lower + upper))


def static_world(placed: Iterable[tuple[Body, Sequence]], name: str = "scene") -> World:
    """A scene that does not move: each body at its fixed 4x4 world pose; zero joints."""
    items = [(body, _matrix(pose)) for body, pose in placed]
    stack = np.stack([pose for _, pose in items]) if items else np.zeros((0, 4, 4))

    def fk(q: np.ndarray) -> np.ndarray:
        return np.broadcast_to(stack, (q.shape[0], *stack.shape))

    return World(bodies=tuple(b for b, _ in items), joint_names=(), lower=np.zeros(0), upper=np.zeros(0),
                 fk=fk, name=name)


def combine(*worlds: World, name: str = "cell") -> World:
    """One world from several (robots and scenes): bodies, joints and limits concatenated, FK and
    samplers run block by block. Body and joint names must already be unique (see `prefixed`)."""
    worlds = tuple(worlds)
    if not worlds:
        raise ValueError("combine needs at least one world")
    dofs = [w.dof for w in worlds]
    cuts = np.cumsum([0, *dofs])

    def fk(q: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(w.fk(q[:, cuts[k]:cuts[k + 1]]), float)
                               for k, w in enumerate(worlds)], axis=1)

    def sampler(n: int, rng: np.random.Generator) -> np.ndarray:
        return np.concatenate([w.sample(n, rng) for w in worlds], axis=1)

    custom = any(w.sampler is not None for w in worlds)
    blocks: list[int] = []
    for w in worlds:  # each part's moving blocks get fresh ids; static bodies stay -1
        fresh = {b: max(blocks + [-1]) + 1 + rank for rank, b in enumerate(sorted({x for x in w.blocks if x >= 0}))}
        blocks.extend(fresh.get(b, -1) for b in w.blocks)
    return World(
        bodies=tuple(b for w in worlds for b in w.bodies),
        joint_names=tuple(j for w in worlds for j in w.joint_names),
        lower=np.concatenate([w.lower for w in worlds]),
        upper=np.concatenate([w.upper for w in worlds]),
        fk=fk,
        adjacent=frozenset().union(*(w.adjacent for w in worlds)),
        default_q=np.concatenate([w.default_q for w in worlds]),
        sampler=sampler if custom else None,
        name=name,
        meta={"parts": [w.name for w in worlds]},
        blocks=tuple(blocks),
    )
