"""Closed kinematic chains (parallel robots, linkages): a tree `World` plus the robot's `expand` gives a
`World` whose configuration space is the ACTUATED joints only.

    closed = closed_world_from_description(BamFbArmMesh(), actuated, expand, closures)   # or close_loops(tree, ...)
    analyze(closed).acm()

Zach, 2026-11-23: *"can you please test this on the Bam FB arm ... it would be good to see that it kinda deals with
parallel robots/linkages correctly."* A URDF is a tree, so a five-bar or a delta is written with each loop cut open:
the passive joints are free (no ``<mimic>`` can express a loop closure). Sampled as a tree, the passive links take
poses the real linkage never can, the cut joint (a coupler pin) is not Adjacent, and MoveIt's all-zero default pose
need not be a pose the linkage can take at all. What closes the loop is the robot's own kinematics plug-in
(``bam_robot_descriptions.kinematics``): ``expand(q) -> {urdf joint: value}``, which exists "so a closed chain (a
delta) can place its passive links for collision checks".

What the closed `World` is (the `World` contract is unchanged; world.py is not touched):

- **configuration space**: the actuated joints, in the order given, with their URDF limits;
- **FK**: the tree's FK at ``expand``'s full configuration. A configuration whose loop cannot close is an error, never
  a silently wrong pose, and every configuration it poses is checked closed (`Closure`, `tolerance`);
- **sampler**: uniform over the actuated limits, keeping only the draws whose loop closes AND whose every passive joint
  lies inside its own URDF limits (a revolute joint's angle counts modulo a turn). ``meta["closed_chain"]
  ["acceptance_probe"]`` states the rejection rate; ``meta["sampler"]`` the last call's counts;
- **default_q**: a pose the linkage can take, and ``meta["closed_chain"]["default_q_source"]`` says which: the one
  given (a robot's home), else MoveIt's default (0, or mid-limits) when its loop closes, else the closable sample
  nearest it;
- **adjacent**: the tree's, plus the bodies the cut joint joins, with MoveIt's geometry-less-link bridging applied
  through it (`closure_adjacent`): the closing joint is one more edge of MoveIt's link graph.

**Assembly mode.** A five-bar has two ways to close for the same motor angles, a delta two platform heights: ``expand``
decides which, and the World records the name it was given (``meta["closed_chain"]["assembly"]``). To judge another
branch, build a second World with that branch's ``expand``.

**A delta** plugs in unchanged: three hip motors actuated, ``expand`` its closed form (``DeltaKinematics.expand``),
three ball `Closure`\\ s (``axis=None``), each forearm end to its platform attach point. See docs/loops.md.

Example worlds registered here (the frozen ruler runs them): ``four_bar`` and ``four_bar_open_tree`` (a synthetic
crank-rocker of boxes whose verdicts are known analytically, tests/test_loops.py), and, when bam_ws is on this machine,
``bam_fb`` and ``bam_fb_open_tree`` (the BAM FB arm, `BamFbArmMesh`, closed by its five-bar maths).
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import examples
from .urdf import _Kinematics, _read, moveit_adjacent, world_from_urdf
from .world import World, _canonical, moveit_default

Expand = Callable[[np.ndarray], "Mapping[str, float] | Mapping[str, np.ndarray] | None"]
"""The robot's loop closure. Per configuration (``batched=False``, the plug-in contract): ``q (n_actuated,) ->
{urdf joint: value}`` holding at least every passive joint; ``None``, a NaN value or ``ValueError`` means the loop
cannot close there (out of reach, or not on this assembly mode). Batched (``batched=True``): ``q (N, n_actuated) ->
{urdf joint: (N,) array}``, NaN where it cannot close."""

CLOSURE_TOLERANCE = 1e-6
"""Metres a closed loop may stay open (the cut joint's two frames apart) before a configuration is refused. WHY 1 um:
the BAM FB's URDF writes its right angles as 1.570796 (5e-8 m of gap over its links, measured 2026-11-23); a sign
or offset mistake in an ``expand`` opens the loop by centimetres."""
TURN = 2.0 * math.pi
PROBE_DRAWS = 4000  # draws at construction that measure the acceptance rate (seed 0)
DEFAULT_SEARCH = 4096  # closable samples searched for the default pose when MoveIt's does not close
MAX_DRAWS_PER_SAMPLE = 200  # the sampler gives up (an error) when fewer than 1 draw in 200 is accepted
OK, OPEN, OUT_OF_LIMITS = 0, 1, 2


@dataclass(frozen=True)
class Closure:
    """A joint the URDF tree cannot hold: the loop's cut, between URDF frame `a` and URDF frame `b`.

    - `axis` (in `a`'s frame): a pin. `b`'s origin must lie on the line through `a`'s origin along `axis` (a planar
      linkage's layers sit at different heights along the pin; that offset is free). ``None``: a ball joint, the two
      origins coincide (a delta's forearm ends).
    """

    name: str
    a: str
    b: str
    axis: tuple[float, float, float] | None = (0.0, 0.0, 1.0)

    def prefixed(self, prefix: str) -> Closure:
        return Closure(self.name, prefix + self.a, prefix + self.b, self.axis)


# ── the mechanism, on any tree World ──────────────────────────────────────────────────────────


def close_loops(tree: World, actuated: Sequence[str], expand: Expand, *, batched: bool = False,
                adjacent: Iterable[tuple[str, str]] = (), residual: Callable[[np.ndarray], np.ndarray] | None = None,
                revolute: Collection[str] = (), default_q: Sequence[float] | None = None,
                default_source: str | None = None, assembly: str | None = None,
                tolerance: float = CLOSURE_TOLERANCE, name: str | None = None, meta: Mapping | None = None) -> World:
    """The closed-chain `World` of `tree` (module docstring for what it is).

    - `actuated`: the motors, by tree joint name; every other tree joint is passive and `expand` must place it.
    - `adjacent`: body pairs the cut joints join (from `closure_adjacent`), added to the tree's Adjacent pairs.
    - `residual`: ``full q (N, tree.dof) -> (N,)`` metres the loops stay open; every configuration the World poses
      must be within `tolerance` of closed, else the World refuses it (a wrong `expand` fails loudly).
    - `revolute`: passive joints whose angle counts modulo a turn when checked against their limits.
    - `default_q`: the robot's home, if it has one (actuated order); `default_source` says where it came from.
    - `assembly`: the name of the branch `expand` closes on, recorded in ``meta``.
    """
    actuated = tuple(str(j) for j in actuated)
    unknown = [j for j in actuated if j not in tree.joint_names]
    if unknown or len(set(actuated)) != len(actuated):
        raise ValueError(f"actuated joints {list(actuated)}: unknown or repeated {unknown} "
                         f"(the tree's joints: {list(tree.joint_names)})")
    a_idx = np.array([tree.joint_names.index(j) for j in actuated], np.int64)
    passive = tuple(j for j in tree.joint_names if j not in actuated)
    p_idx = np.array([tree.joint_names.index(j) for j in passive], np.int64)
    lower_a, upper_a = tree.lower[a_idx], tree.upper[a_idx]
    lower_p, upper_p = tree.lower[p_idx], tree.upper[p_idx]
    periodic = np.array([j in set(revolute) for j in passive], bool)
    names = set(tree.body_names)
    extra = frozenset(_canonical(a, b) for a, b in adjacent)
    if any(n not in names for pair in extra for n in pair):
        raise ValueError(f"closure adjacent pairs name unknown bodies: {sorted(extra)}")

    def passive_values(qa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(N, n_passive)`` values (NaN where open) and ``(N,)`` status, before the limit check."""
        n = qa.shape[0]
        values = np.full((n, len(passive)), np.nan)
        if batched:
            out = expand(qa)
            if out is not None and n:
                for k, joint in enumerate(passive):
                    values[:, k] = _passive(out, joint, actuated).reshape(n)
                _check_echo(out, actuated, qa)
        else:
            for row in range(n):
                try:
                    out = expand(qa[row])
                except ValueError:  # the plug-in contract's "no assembly" (bam_robot_descriptions' delta raises it)
                    continue
                if out is None:
                    continue
                values[row] = [float(_passive(out, joint, actuated)) for joint in passive]
                _check_echo(out, actuated, qa[row:row + 1])
        status = np.where(np.all(np.isfinite(values), axis=1), OK, OPEN).astype(np.int8)
        return values, status

    def solve(qa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(N, tree.dof)`` full configurations (NaN rows where not OK) and the ``(N,)`` status."""
        qa = np.asarray(qa, float).reshape(-1, len(actuated))
        values, status = passive_values(qa)
        inside = (values >= lower_p - 1e-9) & (values <= upper_p + 1e-9)
        # a revolute joint's angle and that angle plus whole turns are the same pose: use a turn that fits its limits
        turns = np.ceil((lower_p - 1e-9 - values) / TURN)
        wrapped = values + TURN * turns
        fits = periodic & ~inside & (wrapped <= upper_p + 1e-9)
        values = np.where(fits, wrapped, values)
        within = np.all(inside | fits, axis=1)
        status = np.where((status == OK) & ~within, OUT_OF_LIMITS, status).astype(np.int8)
        full = np.full((qa.shape[0], tree.dof), np.nan)
        full[:, a_idx] = qa
        full[:, p_idx] = values
        full[status != OK] = np.nan
        return full, status

    def check_closed(full: np.ndarray, qa: np.ndarray) -> None:
        if residual is None or not len(full):
            return
        gap = np.asarray(residual(full), float).reshape(-1)
        worst = int(np.argmax(gap))
        if not gap[worst] <= tolerance:
            raise ValueError(f"{name or tree.name}: expand closes the loop at q={qa[worst].tolist()} but it is "
                             f"{gap[worst]:.3g} m open (tolerance {tolerance:g} m): a sign, offset or branch mistake "
                             "in expand, or a URDF that does not match its kinematics")

    memo: dict = {}  # WHY: analyze poses exactly the configurations the sampler just expanded (and default_q)

    def remember(qa: np.ndarray, full: np.ndarray) -> None:
        memo.pop((qa.shape, qa.tobytes()), None)
        memo[(qa.shape, qa.tobytes())] = full
        while len(memo) > 4:
            memo.pop(next(iter(memo)))

    def full_q(qa: np.ndarray) -> np.ndarray:
        """Actuated ``(N, a)`` -> the tree's ``(N, tree.dof)``; raises when a loop cannot close."""
        qa = np.asarray(qa, float)
        hit = memo.get((qa.shape, qa.tobytes()))
        if hit is not None:
            return hit
        full, status = solve(qa)
        bad = np.nonzero(status != OK)[0]
        if len(bad):
            k = int(bad[0])
            why = "cannot close" if status[k] == OPEN else "closes only with a passive joint outside its limits"
            raise ValueError(f"{name or tree.name}: {len(bad)} of {len(qa)} configurations cannot be posed; "
                             f"the first, q={qa[k].tolist()}, {why}")
        check_closed(full, qa)
        remember(qa, full)
        return full

    def fk(qa: np.ndarray) -> np.ndarray:
        return tree.fk(full_q(qa))

    rate = {"value": 1.0}
    last: dict = {}

    def draw(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
        """`n` accepted actuated samples, their full configurations, and the draw counts."""
        kept_q, kept_full = [], []
        have = draws = opened = limited = 0
        while have < n:
            m = int(min(max(math.ceil((n - have) / max(rate["value"], 1e-3) * 1.1) + 16, 64), 1 << 16))
            qa = rng.uniform(lower_a, upper_a, size=(m, len(actuated)))
            full, status = solve(qa)
            ok = status == OK
            check_closed(full[ok], qa[ok])
            kept_q.append(qa[ok])
            kept_full.append(full[ok])
            have += int(ok.sum())
            draws += m
            opened += int((status == OPEN).sum())
            limited += int((status == OUT_OF_LIMITS).sum())
            if draws > MAX_DRAWS_PER_SAMPLE * max(n, 1) + PROBE_DRAWS:
                raise ValueError(f"{name or tree.name}: only {have} of {draws} uniform draws close the loop within "
                                 f"the joint limits ({opened} cannot close, {limited} leave a passive joint's limits)")
        q = np.concatenate(kept_q)[:n] if kept_q else np.zeros((0, len(actuated)))
        full = np.concatenate(kept_full)[:n] if kept_full else np.zeros((0, tree.dof))
        counts = {"samples": n, "draws": draws, "accepted": have, "cannot_close": opened,
                  "passive_out_of_limits": limited, "acceptance": have / draws if draws else 1.0}
        return q, full, counts

    def sampler(n: int, rng: np.random.Generator) -> np.ndarray:
        q, full, counts = draw(n, rng)
        remember(q, full)
        last.clear()
        last.update(counts)
        return q

    # the acceptance rate, measured once (it also sizes the sampler's batches)
    probe_q = np.random.default_rng(0).uniform(lower_a, upper_a, size=(PROBE_DRAWS, len(actuated)))
    _, probe_status = solve(probe_q)
    probe = {"draws": PROBE_DRAWS, "seed": 0, "closes": int((probe_status != OPEN).sum()),
             "closes_within_limits": int((probe_status == OK).sum())}
    probe["acceptance"] = probe["closes_within_limits"] / PROBE_DRAWS
    probe["rejection"] = 1.0 - probe["acceptance"]
    if probe["closes_within_limits"] == 0:
        raise ValueError(f"{name or tree.name}: none of {PROBE_DRAWS} uniform draws over {list(actuated)} closes the "
                         "loop within the joint limits; check expand and the actuated joints")
    rate["value"] = probe["acceptance"]

    if default_q is not None:
        default = np.asarray(default_q, float).reshape(len(actuated))
        source = default_source or "given (the robot's home)"
    else:
        default = moveit_default(lower_a, upper_a)
        source = "MoveIt's default (0, or mid-limits when 0 is outside them): its loop closes"
    _, status = solve(default[None])
    if status[0] != OK:
        if default_q is not None:
            raise ValueError(f"{name or tree.name}: the given default_q {default.tolist()} cannot close its loop")
        candidates, _, _ = draw(DEFAULT_SEARCH, np.random.default_rng(0))
        nearest = int(np.argmin(np.linalg.norm(candidates - default, axis=1)))
        default = candidates[nearest]
        source = (f"the closable sample nearest MoveIt's default (0 or mid-limits, which cannot close): nearest of "
                  f"{DEFAULT_SEARCH} drawn with seed 0")
    full_q(default[None])  # checked closed, or this raises

    info = {
        "actuated": list(actuated),
        "passive": list(passive),
        "assembly": assembly or "unnamed (expand's own branch)",
        "closure_adjacent": sorted(extra - tree.adjacent),
        "tolerance_m": tolerance,
        "default_q_source": source,
        "acceptance_probe": probe,
    }
    return World(
        bodies=tree.bodies,
        joint_names=actuated,
        lower=lower_a,
        upper=upper_a,
        fk=fk,
        adjacent=tree.adjacent | extra,
        default_q=default,
        sampler=sampler,
        name=name or tree.name,
        meta={**tree.meta, **dict(meta or {}), "closed_chain": info, "sampler": last, "tree": tree,
              "expand_full": full_q},
        blocks=tree.blocks,
    )


def _passive(out: Mapping, joint: str, actuated: Sequence[str]):
    if joint not in out:
        raise ValueError(f"expand returned {sorted(out)}, without the passive joint {joint!r} (it must place every "
                         f"tree joint that is not actuated: {list(actuated)} are)")
    return np.asarray(out[joint], float)


def _check_echo(out: Mapping, actuated: Sequence[str], qa: np.ndarray) -> None:
    """An actuated joint `expand` echoes back must be the value it was given (modulo a turn): a different one is a
    convention mismatch between the plug-in and the tree."""
    for k, joint in enumerate(actuated):
        if joint in out:
            given = np.asarray(out[joint], float).reshape(-1)
            gap = np.abs((given - qa[:, k] + math.pi) % TURN - math.pi)
            if np.any(np.isfinite(given) & (gap > 1e-9)):
                raise ValueError(f"expand returned {joint!r} = {given.tolist()} for the given {qa[:, k].tolist()}")


BRIDGES = ("rigid", "moveit")


def closure_adjacent(links: Iterable[str], edges: Iterable[tuple[str, str]], has_geometry: Collection[str],
                     closures: Iterable[Closure], *, bridge: str = "rigid",
                     fixed: Iterable[tuple[str, str]] = ()) -> frozenset[tuple[str, str]]:
    """The Adjacent pairs the cut joints add, minus the tree's own.

    - ``"rigid"`` (default): a cut joins the bodies rigidly attached to its two frames: from each frame, through
      geometry-less links over FIXED joints (`fixed`, parent-child pairs), to the first links with geometry. MoveIt's
      bridging of geometry-less frames, stopped at the first moving joint.
    - ``"moveit"``: MoveIt's link graph (`urdf.moveit_adjacent`) with each cut as one more edge, every geometry-less
      link bridged, across moving joints too.

    WHY rigid by default (2026-11-23): the two agree on the BAM FB mesh arm (C2 x elbow) and on a delta (each forearm x
    the platform), but on BamFbArmCad, whose C1, C2 and elbow have no collision geometry, MoveIt's rule bridges the
    whole coupler branch and calls shoulder x L2 Adjacent, though they touch in 76 of 10,000 assemblable poses. A tree
    has no such path for MoveIt to bridge, so this is a choice MoveIt never made, and the rigid rule never disables a
    pair the cut does not physically join."""
    if bridge not in BRIDGES:
        raise ValueError(f"bridge must be one of {BRIDGES}, got {bridge!r}")
    links, edges, closures = list(links), list(edges), list(closures)
    has_geometry = set(has_geometry)
    tree = moveit_adjacent(links, edges, has_geometry)
    if bridge == "moveit":
        closed = moveit_adjacent(links, edges + [(c.a, c.b) for c in closures], has_geometry)
        return frozenset(closed - tree)
    added = {_canonical(x, y) for c in closures for x in rigid_bodies(c.a, fixed, has_geometry)
             for y in rigid_bodies(c.b, fixed, has_geometry) if x != y}
    return frozenset(added - tree)


def rigid_bodies(frame: str, fixed: Iterable[tuple[str, str]], has_geometry: Collection[str]) -> tuple[str, ...]:
    """The links with geometry rigidly attached to `frame`: `frame` itself if it has geometry, else the first links
    with geometry reached through geometry-less links over fixed joints (sorted)."""
    neighbours: dict[str, set[str]] = {}
    for a, b in fixed:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    found, seen, queue = set(), {frame}, [frame]
    while queue:
        link = queue.pop()
        if link in has_geometry:
            found.add(link)
            continue
        for other in neighbours.get(link, ()):
            if other not in seen:
                seen.add(other)
                queue.append(other)
    return tuple(sorted(found))


def residual_function(poser: Callable[[np.ndarray], np.ndarray], closures: Sequence[Closure]):
    """``full q (N, dof) -> (N,)``: the largest gap over `closures` (m), from `poser` placing frames
    ``[a0, b0, a1, b1, ...]``. A pin's gap is `b`'s origin's distance from `a`'s axis line; a ball's, the distance
    between the origins."""
    axes = [None if c.axis is None else np.asarray(c.axis, float) / np.linalg.norm(c.axis) for c in closures]

    def residual(full: np.ndarray) -> np.ndarray:
        frames = poser(full)
        gaps = []
        for k, axis in enumerate(axes):
            a, b = frames[:, 2 * k], frames[:, 2 * k + 1]
            local = np.einsum("nji,nj->ni", a[:, :3, :3], b[:, :3, 3] - a[:, :3, 3])  # b's origin in a's frame
            if axis is not None:
                local = local - (local @ axis)[:, None] * axis[None, :]
            gaps.append(np.linalg.norm(local, axis=1))
        return np.max(np.stack(gaps, axis=1), axis=1) if gaps else np.zeros(len(full))

    return residual


def closure_offsets(poser: Callable[[np.ndarray], np.ndarray], closures: Sequence[Closure],
                    full: np.ndarray) -> np.ndarray:
    """``(N, C)``: for each pin, how far along its axis `b` sits from `a` (m; a planar linkage's layer offset, which
    a pin leaves free); NaN for a ball."""
    frames = poser(full)
    out = np.full((len(full), len(closures)), np.nan)
    for k, c in enumerate(closures):
        if c.axis is None:
            continue
        axis = np.asarray(c.axis, float) / np.linalg.norm(c.axis)
        a, b = frames[:, 2 * k], frames[:, 2 * k + 1]
        out[:, k] = np.einsum("nji,nj->ni", a[:, :3, :3], b[:, :3, 3] - a[:, :3, 3]) @ axis
    return out


# ── the URDF front doors ──────────────────────────────────────────────────────────────────────


def closed_world_from_urdf(source, actuated: Sequence[str], expand: Expand, closures: Sequence[Closure], *,
                           batched: bool = False, default_q: Sequence[float] | None = None,
                           default_source: str | None = None, assembly: str | None = None,
                           tolerance: float = CLOSURE_TOLERANCE, bridge: str = "rigid",
                           name: str | None = None, package_dirs: Sequence = (), base=None, group: str | None = None,
                           visuals: bool = True) -> World:
    """A closed-chain `World` from a URDF path, XML text or anything with ``to_urdf_string()``: `world_from_urdf`'s
    tree, closed by `expand` at `closures` (`close_loops`); `bridge`: see `closure_adjacent`. Names are the URDF's;
    for a second copy in a cell use ``.prefixed(...)`` / ``.placed(...)`` on the result."""
    model, _ = _read(source)
    tree = world_from_urdf(source, package_dirs=package_dirs, name=name, group=group, base=base, visuals=visuals)
    kinematics = _Kinematics(model)
    if tuple(j.name for j in kinematics.actuated) != tree.joint_names:
        raise AssertionError("the tree World's joints and the URDF's movable joints disagree")
    frames = [f for c in closures for f in (c.a, c.b)]
    missing = sorted(set(frames) - set(model.links))
    if missing:
        raise ValueError(f"closure frames {missing} are not links of {model.name!r}")
    poser = kinematics.poser(frames, np.eye(4) if base is None else np.asarray(base, float))
    geometry = set(tree.body_names)
    fixed = [(j.parent, j.child) for j in model.joints if j.kind == "fixed"]
    added = closure_adjacent(model.links, ((j.parent, j.child) for j in model.joints), geometry, closures,
                             bridge=bridge, fixed=fixed)
    revolute = {j.name for j in model.joints if j.kind in ("revolute", "continuous")}
    return close_loops(
        tree, actuated, expand, batched=batched, adjacent=added, residual=residual_function(poser, closures),
        revolute=revolute, default_q=default_q, default_source=default_source, assembly=assembly,
        tolerance=tolerance, name=name,
        meta={"closures": [{"name": c.name, "a": c.a, "b": c.b, "axis": None if c.axis is None else list(c.axis),
                            "bodies_a": list(rigid_bodies(c.a, fixed, geometry)),
                            "bodies_b": list(rigid_bodies(c.b, fixed, geometry))} for c in closures],
              "bridge": bridge,
              "closure_frames": poser,
              "joint_types": {j.name: j.kind for j in model.joints if j.name in set(actuated)}},
    )


def closed_world_from_description(desc, actuated: Sequence[str], expand: Expand, closures: Sequence[Closure],
                                  **kw) -> World:
    """`closed_world_from_urdf` for a bam ``RobotDescription`` or its recipe (``.build()`` first, as
    `urdf.world_from_description` does)."""
    if not hasattr(desc, "to_urdf_string") and callable(getattr(desc, "build", None)):
        desc = desc.build()
    if not hasattr(desc, "to_urdf_string"):
        raise TypeError(f"{type(desc).__name__} has neither to_urdf_string() nor build()")
    return closed_world_from_urdf(desc, actuated, expand, closures, **kw)


# ── a synthetic four-bar: hidden ground truth ─────────────────────────────────────────────────


@dataclass(frozen=True)
class FourBar:
    """A planar crank-rocker of boxes, metres. Ground pivots O2 = (0, 0) (the crank) and O4 = (`ground`, 0) (the
    rocker); the coupler joins the crank's tip A to the rocker's tip B. Grashof (shortest + longest <= the other
    two, the crank shortest and grounded), so the crank turns fully and the rocker swings through a sector.

    Layers (z): the base plate under everything, the crank at 0, the coupler and rocker together at `layer` (so they
    overlap at their pin B, as pinned links do). Two ground-fixed bodies make the verdicts worth knowing:

    - `post`, beside O4 where the rocker would point if it could swing to 0 deg: only an UNASSEMBLED rocker reaches it;
    - `bump`, in the coupler's layer on the line O2-O4: the coupler sweeps through it as the crank turns below the
      line, and the all-zero tree pose (every link along +x, a pose the loop cannot take) puts the coupler on it.
    """

    ground: float = 0.40
    crank: float = 0.10
    coupler: float = 0.35
    rocker: float = 0.25
    width: float = 0.02
    thickness: float = 0.008
    layer: float = 0.012
    post: tuple[float, float] = (0.55, 0.0)
    bump: tuple[float, float] = (0.15, 0.0)
    bump_size: float = 0.03

    def urdf(self, rocker_limits: tuple[float, float] = (-math.pi, math.pi)) -> str:
        d, a, b, c, w, t, h = self.ground, self.crank, self.coupler, self.rocker, self.width, self.thickness, self.layer

        def box(size, xyz):
            return (f'<collision><origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}"/><geometry><box size="{size[0]} {size[1]} '
                    f'{size[2]}"/></geometry></collision>')

        def joint(name, kind, parent, child, xyz, limits=(-math.pi, math.pi)):
            limit = f'<axis xyz="0 0 1"/><limit lower="{limits[0]}" upper="{limits[1]}"/>' if kind != "fixed" else ""
            return (f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
                    f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}"/>{limit}</joint>')

        return "".join([
            '<robot name="four_bar">',
            f'<link name="base">{box((d + 0.4, 0.5, 0.01), (d / 2, 0.0, -0.03))}</link>',
            f'<link name="crank">{box((a + w, w, t), (a / 2, 0.0, 0.0))}</link>',
            f'<link name="coupler">{box((b + w, w, t), (b / 2, 0.0, 0.0))}</link>',
            f'<link name="rocker">{box((c + w, w, t), (c / 2, 0.0, 0.0))}</link>',
            '<link name="coupler_tip"/><link name="rocker_tip"/>',
            f'<link name="post">{box((0.04, 0.04, 0.05), (0.0, 0.0, 0.005))}</link>',
            f'<link name="bump">{box((self.bump_size, self.bump_size, t), (0.0, 0.0, h))}</link>',
            joint("crank_joint", "revolute", "base", "crank", (0.0, 0.0, 0.0)),
            joint("coupler_joint", "revolute", "crank", "coupler", (a, 0.0, h)),
            joint("rocker_joint", "revolute", "base", "rocker", (d, 0.0, h), rocker_limits),
            joint("coupler_tip_joint", "fixed", "coupler", "coupler_tip", (b, 0.0, 0.0)),
            joint("rocker_tip_joint", "fixed", "rocker", "rocker_tip", (c, 0.0, 0.0)),
            joint("post_joint", "fixed", "base", "post", (*self.post, 0.0)),
            joint("bump_joint", "fixed", "base", "bump", (*self.bump, 0.0)),
            "</robot>",
        ])

    def expand(self, branch: int = 1) -> Expand:
        """Batched: crank angle -> coupler and rocker joint angles, by intersecting the circles of radius `coupler`
        about A and `rocker` about O4. `branch` +1 puts B on the left of A -> O4 (above the ground line for this
        crank-rocker), -1 its mirror; NaN where |A O4| is outside [|b - c|, b + c]."""
        if branch not in (-1, 1):
            raise ValueError(f"branch must be +1 or -1, got {branch!r}")
        d, a, b, c = self.ground, self.crank, self.coupler, self.rocker

        def expand(q: np.ndarray) -> dict[str, np.ndarray]:
            theta = np.asarray(q, float)[:, 0]
            ax, ay = a * np.cos(theta), a * np.sin(theta)
            ux, uy = d - ax, -ay  # A -> O4
            r = np.hypot(ux, uy)
            along = (b * b - c * c + r * r) / (2.0 * r)
            with np.errstate(invalid="ignore"):
                across = np.sqrt(b * b - along * along)  # NaN when the circles do not meet
            bx = ax + (along * ux - branch * across * uy) / r
            by = ay + (along * uy + branch * across * ux) / r
            coupler = np.arctan2(by - ay, bx - ax) - theta
            return {"coupler_joint": (coupler + math.pi) % TURN - math.pi,
                    "rocker_joint": np.arctan2(by, bx - d)}

        return expand

    def closed(self, branch: int = 1, name: str = "four_bar", rocker_limits=(-math.pi, math.pi)) -> World:
        side = "above" if branch == 1 else "below"
        return closed_world_from_urdf(
            self.urdf(rocker_limits), ("crank_joint",), self.expand(branch),
            (Closure("pin_B", "coupler_tip", "rocker_tip", axis=(0.0, 0.0, 1.0)),), batched=True,
            assembly=f"branch {branch:+d}: the pin B on the left of A -> O4 ({side} the ground line)", name=name)

    def open_tree(self, name: str = "four_bar_open_tree") -> World:
        return world_from_urdf(self.urdf(), name=name)


@examples.register("four_bar")
def example_four_bar() -> World:
    """A planar crank-rocker of boxes closed by its analytic loop closure (one actuated joint, the crank): the
    synthetic ground truth for closed chains (tests/test_loops.py)."""
    return FourBar().closed()


@examples.register("four_bar_open_tree")
def example_four_bar_open_tree() -> World:
    """The same four-bar as a plain URDF tree (three free joints, the loop left open): what MoveIt would sample."""
    return FourBar().open_tree()


# ── the BAM FB arm (a five-bar), when bam_ws is on this machine ───────────────────────────────

BAM_WS_SRC = Path(os.environ.get("BAM_WS_SRC", Path.home() / "bam_ws" / "src"))
BAM_DESCRIPTIONS_SRC = BAM_WS_SRC / "core" / "bam_robot_descriptions" / "src"
FIVE_BAR_SRC = BAM_WS_SRC / "core" / "mdp" / "agent" / "actor" / "trajectory_generation" / "five_bar_kin_dyn" / "src"
BAM_FB_ACTUATED = ("shoulder_joint", "l1_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint", "c1_joint")
"""The BAM FB's motors (builders.five_bar_arm: "L1 (motor), L2 (passive)", "C1 crank (motor), C2 (passive)")."""
BAM_FB_CLOSURE = Closure("coupler_pin", "elbow_tip", "c2_tip", axis=(0.0, 0.0, 1.0))
"""Where the loop is cut in the URDF: the coupler C2's tip meets the elbow lever's tip on a pin along their z."""
PASSIVE_URDF_SIGN = -1.0
"""bam_traj_gen examples/bam_fb_pick_and_place.py (R3, 2026-11-11): the BamFbArmMesh URDF's C1/C2 axes oppose
L1/L2, so (c1, c2)_urdf = -(c1, c2) of the shared Arm400v1 adapter (bam_fb_arm_to_five_bar)."""
BAM_FB_HOME = (0.114, 0.044, -1.313, -0.248, -2.008, 1.697)
"""The BAM FB's home, its virtual chain (shoulder, l1, l2, wrist_1, wrist_2, wrist_3), radians: bam_traj_gen
examples/bam_fb_pick_and_place.py ``_DEFAULT_HOME_SEED`` (R3, 2026-11-11), "the valid-region branch at the native
home (J2 inside the stop)". The descriptions carry no named pose; this is the pose the pick runner starts from."""


def bam_available() -> bool:
    """bam_robot_descriptions and the five_bar maths are on this machine (bam_ws); robot_collision never needs them."""
    return (BAM_DESCRIPTIONS_SRC / "bam_robot_descriptions").is_dir() and (FIVE_BAR_SRC / "five_bar").is_dir()


def _bam_imports() -> None:
    """Put the two zero-dependency bam_ws packages' ``src`` on ``sys.path`` (never a robot_collision dependency)."""
    if not bam_available():
        raise ModuleNotFoundError(f"bam_ws not found under {BAM_WS_SRC} (set BAM_WS_SRC)")
    for path in (BAM_DESCRIPTIONS_SRC, FIVE_BAR_SRC):
        if str(path) not in sys.path:
            sys.path.append(str(path))


class BamFbFiveBar:
    """The BAM FB's loop closure: motors (l1, c1) -> passive (l2, c2), by the five_bar package's ``fk_position``
    (Craig; "physical motors j2/c1 solve j3/c2") on `closure_branch`. Per configuration, the bam plug-in contract:
    ``expand(q) -> {joint: value}`` (`joint_names` order).

    The angle map is bam_ws's, not re-derived: URDF (UR, +y zero) -> Craig (+x zero) is bam_fb_arm_to_five_bar's
    +pi/2 on j2 and c1, with `PASSIVE_URDF_SIGN` on c1/c2; a mirrored arm (``reflect=-1``) reads its right twin's
    joints negated (bam_pick_worlds.mount_rack: "On bam_fb_rack's own reflect -1 convention those joints read
    negated"; measured closing BamFbArmCad(reflect=-1) to 7e-8 m, 2026-11-23)."""

    def __init__(self, params: Mapping[str, float], *, closure_branch: int = -1, reflect: int = 1, prefix: str = ""):
        _bam_imports()
        from five_bar import FivebarConfig

        if reflect not in (-1, 1):
            raise ValueError(f"reflect must be 1 or -1, got {reflect!r}")
        self.config = FivebarConfig(**dict(params), closure_branch=closure_branch)
        self.reflect = float(reflect)
        self.prefix = prefix
        self.joint_names = tuple(prefix + j for j in BAM_FB_ACTUATED)
        self._l1 = self.joint_names.index(prefix + "l1_joint")
        self._c1 = self.joint_names.index(prefix + "c1_joint")
        working = " (the bench's working branch, bam_fb_valid_region.json 'assembly')" if closure_branch == -1 else ""
        self.assembly = f"five_bar closure_branch {closure_branch:+d}{working}"

    @staticmethod
    def to_craig(l1: float, l2: float, c1: float, c2: float) -> tuple[float, float, float, float]:
        """A right arm's URDF (l1, l2, c1, c2) -> Craig (j2, j3, c1, c2)."""
        return l1 + math.pi / 2, l2, PASSIVE_URDF_SIGN * c1 + math.pi / 2, PASSIVE_URDF_SIGN * c2

    @staticmethod
    def from_craig(j2: float, j3: float, c1: float, c2: float) -> tuple[float, float, float, float]:
        """Craig (j2, j3, c1, c2) -> a right arm's URDF (l1, l2, c1, c2)."""
        return j2 - math.pi / 2, j3, PASSIVE_URDF_SIGN * (c1 - math.pi / 2), PASSIVE_URDF_SIGN * c2

    def __call__(self, q: Sequence[float]) -> dict[str, float] | None:
        from five_bar import FivebarData, PerJointData
        from five_bar.five_bar_kinematics import fk_position

        sign = self.reflect  # a mirrored arm is its right twin at the negated joints
        l1, c1 = sign * float(q[self._l1]), sign * float(q[self._c1])
        j2, _, craig_c1, _ = self.to_craig(l1, 0.0, c1, 0.0)
        result = fk_position(FivebarData(j2=PerJointData(q=j2), c1=PerJointData(q=craig_c1)), self.config)
        if not result:
            return None  # the coupler and the elbow lever cannot reach each other: no assembly
        _, l2, _, c2 = self.from_craig(j2, result.value.j3.q, craig_c1, result.value.c2.q)
        return {self.prefix + "l2_joint": sign * l2, self.prefix + "c2_joint": sign * c2}

    def motors(self, virtual: Sequence[float]) -> np.ndarray | None:
        """The motors (`joint_names` order) of a virtual-chain pose (shoulder, l1, l2, wrist_1..3), by five_bar's
        ``ik_position`` (virtual j2/j3 -> c1); None when the pose is not on this World's assembly branch (its motors
        would close to another l2)."""
        from five_bar import FivebarConfig, FivebarData, PerJointData
        from five_bar.five_bar_kinematics import add_theta_elbow, ik_position

        sign = self.reflect
        shoulder, l1, l2, w1, w2, w3 = (float(v) for v in virtual)
        j2, j3, _, _ = self.to_craig(sign * l1, sign * l2, 0.0, 0.0)
        config = FivebarConfig(**{k: getattr(self.config, k) for k in
                                  ("L_l1", "L_l2", "L_c1", "L_c2", "L_shoulder", "L_elbow", "theta_elbow_offset")})
        data = add_theta_elbow(FivebarData(j2=PerJointData(q=j2), j3=PerJointData(q=j3)), config)
        result = ik_position(data, config)
        if not result:
            return None
        c1 = sign * self.from_craig(j2, j3, result.value.c1.q, 0.0)[2]
        c1 = (c1 + math.pi) % TURN - math.pi
        out = np.array([shoulder, l1, w1, w2, w3, c1])
        back = self(out)
        if back is None or abs(back[self.prefix + "l2_joint"] - l2) > 1e-9:
            return None
        return out


def bam_fb_world(description=None, *, closed: bool = True, closure_branch: int = -1, default: str = "home",
                 name: str | None = None, **kw) -> World:
    """The BAM FB arm (default `BamFbArmMesh()`; `BamFbArmCad(...)`, mirrored or not, works alike) as a closed-chain
    World over its six motors, or its plain URDF tree (``closed=False``: eight free joints, what MoveIt samples).

    - The five-bar's lengths are the description's ``five_bar_params``; the mesh model has none and is the CAD
      model's joint tree exactly (BamFbArmCad's docstring), so it takes ``BamFbArmCad().five_bar_params``, as the
      BAM FB pick-and-place runner does. The loop closes within 0.1 um on the URDF (tests/test_loops.py).
    - `default`: ``"home"`` poses MoveIt's Default check at `BAM_FB_HOME` (mirrored for a left arm), when it lies on
      `closure_branch`; ``"moveit"`` at the motors' zero (it closes, but L1 crosses C2 there, so MoveIt's rule would
      call L1 x C2 Default, though they are apart in 36 % of assemblable poses: measured 2026-11-23)."""
    _bam_imports()
    from bam_robot_descriptions import BamFbArmCad, BamFbArmMesh

    from .urdf import world_from_description

    if default not in ("home", "moveit"):
        raise ValueError(f"default must be 'home' or 'moveit', got {default!r}")
    desc = BamFbArmMesh() if description is None else description
    if not closed:
        return world_from_description(desc, name=name or "bam_fb_open_tree", **kw)
    params = getattr(desc, "five_bar_params", None) or BamFbArmCad().five_bar_params
    prefix = getattr(desc, "prefix", "")
    expand = BamFbFiveBar(params, closure_branch=closure_branch, reflect=getattr(desc, "reflect", 1), prefix=prefix)
    mirrored = tuple(expand.reflect * v for v in BAM_FB_HOME)  # a left arm's home is its right twin's, negated
    home = expand.motors(mirrored) if default == "home" else None
    source = ("the BAM FB's home: bam_fb_pick_and_place _DEFAULT_HOME_SEED, its motors by five_bar ik_position"
              if home is not None else None)
    return closed_world_from_description(desc, expand.joint_names, expand, (BAM_FB_CLOSURE.prefixed(prefix),),
                                         default_q=home, default_source=source, assembly=expand.assembly,
                                         name=name or "bam_fb", **kw)


if bam_available():

    @examples.register("bam_fb")
    def example_bam_fb() -> World:
        """The BAM FB arm (BamFbArmMesh) closed by its five-bar maths: six motors, the passive L2 and C2 placed."""
        return bam_fb_world()

    @examples.register("bam_fb_open_tree")
    def example_bam_fb_open_tree() -> World:
        """The BAM FB arm as its plain URDF tree (L2 and C2 free): what MoveIt would sample."""
        return bam_fb_world(closed=False)
