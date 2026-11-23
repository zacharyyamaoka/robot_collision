"""analyze(world) -> CollisionAnalysis -> .acm(): every body pair gets MoveIt's verdict.

    result = analyze(world, samples=10_000, seed=0)          # method="fast" (default) or "brute"
    acm = result.acm()                                        # robot_msgs AllowedCollisionMatrix

The verdicts are MoveIt setup assistant's (prior art; its source read 2026-11-23):

- ``Adjacent`` — `World.adjacent` (joined by a joint, geometry-less links skipped);
- ``Default`` — touching at `World.default_q`;
- ``Always``  — touching in more than `always_fraction` of the samples (MoveIt: > 95 %), or in all;
- ``Never``   — touching in none of the samples;
- ``Checked`` — everything else (MoveIt's "Not Disabled"): the only pairs a planner must test.

**Two robots (`cross_robot="runtime"`, the default; Zach, 2026-11-23).** "We are not interested in two
arm to arm collision ... we would do that during runtime after planning both arms ... any kinda like
grounded links we should check against, but not things that change." So a pair of MOVING links from two
independently moving robots (`World.blocks`; moving = its pose changes across the samples) is left to
runtime: ``Checked``, never sampled, never disabled. A robot's grounded links (its base, a pedestal) are
judged like the scene: the other robot is sampled against them like any pair. Why sampling would have
been wrong there anyway: two independent arms meet whenever their swept volumes do, and N paired
samples test only N of the N x N pose combinations (ur_cell, 2026-11-23: six arm x arm pairs with no
hit in 10,000 samples hit at 20,000). ``cross_robot="sampled"`` is MoveIt's rule (every pair sampled).

One sample set serves both Always and Never (MoveIt runs a separate 200-sample loop for Always), so
both verdicts rest on the same evidence. Samples come from `World.sample(samples, seed)`, so two
methods given the same world, count and seed see the SAME configurations.

The contract between methods (`tests/test_acceptance.py`, frozen): ``fast`` returns exactly
``brute``'s verdict for every pair, on every example world, at any seed. ``brute`` is the coarse
reference (every non-adjacent, non-default pair, narrowphase, every sample, as MoveIt and mplib do);
``fast`` may skip work only where the skipped answer is already certain.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robot_msgs.manipulation import AllowedCollisionMatrix

from .geometry import Narrowphase, world_boxes
from .world import World

VERDICTS = ("Adjacent", "Default", "Always", "Never", "Checked")
"""Per-pair verdicts, in the order they are decided. All but ``Checked`` are allowed in the ACM."""
SCHEMA = "robot_collision/analysis/1"
DEFAULT_SAMPLES = 10_000  # MoveIt setup assistant's default sampling density
DEFAULT_ALWAYS_FRACTION = 0.95  # MoveIt's default "min. collisions for always-colliding pairs"
SWEPT_SLACK = 1e-4  # m added to `margin` before two boxes count as apart (never call apart what coal calls touching)
CROSS_ROBOT = ("runtime", "sampled")
_CROSS_ROBOT_ALIASES = {"checked": "runtime"}  # the rule's name for an afternoon (2026-11-23), still accepted


def classify(adjacent: bool, default_hit: bool, hits: int, n: int, always_fraction: float,
             runtime: bool = False) -> str:
    """The verdict for one pair from its evidence; both methods must call this, nothing else.
    `runtime` True (moving links of two robots, see the module docstring): ``Checked``, whatever the
    samples say, because it is never disabled."""
    if adjacent:
        return "Adjacent"
    if runtime:
        return "Checked"
    if default_hit:
        return "Default"
    if n and (hits == n or hits > always_fraction * n):
        return "Always"
    if hits == 0:
        return "Never"
    return "Checked"


@dataclass(frozen=True, eq=False)
class CollisionAnalysis:
    """Everything one run found, pair by pair, plus how it was found.

    Per pair ``k`` (`pairs[k] = (i, j)`, body indices, ``i < j``):

    - `verdict[k]` — one of `VERDICTS`;
    - `hits[k]` / `tested[k]` — collisions seen / samples whose answer is known. ``brute`` tests
      every sample of every sampled pair. ``fast`` stops a pair once its verdict cannot change, so
      its counts are lower bounds; the verdicts are what must agree;
    - `first_hit[k]` — index into `samples` of the first configuration seen touching (-1: none):
      the witness the viewer poses the robot in;
    - `default_hit[k]` — touching at `default_q`.

    `samples` ``(N, dof)`` are the configurations used; `swept_boxes` ``(B, 2, 3)`` the world box
    each body swept over them (the "boxes around the FK samples"); `stats` how the time went
    (``method``, ``seconds``, ``narrowphase_calls``, and whatever a method adds).
    """

    world_name: str
    body_names: tuple[str, ...]
    groups: tuple[str, ...]
    pairs: np.ndarray
    verdict: tuple[str, ...]
    hits: np.ndarray
    tested: np.ndarray
    first_hit: np.ndarray
    default_hit: np.ndarray
    samples: np.ndarray
    default_q: np.ndarray
    swept_boxes: np.ndarray
    seed: int
    always_fraction: float
    margin: float
    stats: dict = field(default_factory=dict)
    cross_robot: str = "runtime"
    independent: np.ndarray | None = None  # (P,) bool: moving links of two different robots (left to runtime by default)

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    def pair_index(self, a: str, b: str) -> int:
        i, j = sorted((self.body_names.index(a), self.body_names.index(b)))
        hit = np.nonzero((self.pairs[:, 0] == i) & (self.pairs[:, 1] == j))[0]
        if not len(hit):
            raise KeyError(f"no pair ({a!r}, {b!r}): one of them has no collision geometry")
        return int(hit[0])

    def verdict_of(self, a: str, b: str) -> str:
        return self.verdict[self.pair_index(a, b)]

    def counts(self) -> dict[str, int]:
        return {v: self.verdict.count(v) for v in VERDICTS}

    def verdict_map(self) -> dict[tuple[str, str], str]:
        names = self.body_names
        return {(names[i], names[j]): v for (i, j), v in zip(self.pairs.tolist(), self.verdict, strict=True)}

    def acm(self, why: str | None = None) -> AllowedCollisionMatrix:
        """The robot_msgs ACM: every analysed body an entry; every pair but ``Checked`` allowed,
        with its verdict as the SRDF reason."""
        names = tuple(self.body_names[i] for i in sorted({int(x) for x in self.pairs.ravel()}))
        allowed = [(a, b, v) for (a, b), v in self.verdict_map().items() if v != "Checked"]
        why = why or (f"robot_collision {self.stats.get('method', '?')}: {self.n_samples} samples, "
                      f"seed {self.seed}, always > {self.always_fraction:g}, margin {self.margin:g} m, "
                      f"cross_robot {self.cross_robot}")
        return AllowedCollisionMatrix.from_pairs(names, allowed, why=why)

    # ── persistence (pickle-free: one npz + one json) ─────────────────────────────────────────

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "analysis.npz", pairs=self.pairs, hits=self.hits, tested=self.tested,
                            first_hit=self.first_hit, default_hit=self.default_hit, samples=self.samples,
                            default_q=self.default_q, swept_boxes=self.swept_boxes,
                            independent=np.zeros(len(self.pairs), bool) if self.independent is None
                            else self.independent)
        meta = {"schema": SCHEMA, "world_name": self.world_name, "body_names": list(self.body_names),
                "groups": list(self.groups), "verdict": list(self.verdict), "seed": self.seed,
                "always_fraction": self.always_fraction, "margin": self.margin, "stats": self.stats,
                "cross_robot": self.cross_robot}
        (folder / "analysis.json").write_text(json.dumps(meta, indent=1, default=_json_default))
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> CollisionAnalysis:
        folder = Path(folder)
        meta = json.loads((folder / "analysis.json").read_text())
        if meta.get("schema") != SCHEMA:
            raise ValueError(f"{folder} holds {meta.get('schema')!r}, this code reads {SCHEMA!r}")
        with np.load(folder / "analysis.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return cls(world_name=meta["world_name"], body_names=tuple(meta["body_names"]),
                   groups=tuple(meta["groups"]), verdict=tuple(meta["verdict"]), seed=meta["seed"],
                   always_fraction=meta["always_fraction"], margin=meta["margin"], stats=meta["stats"],
                   cross_robot=meta.get("cross_robot", "sampled"), **arrays)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


# ── the front door ────────────────────────────────────────────────────────────────────────────


def analyze(world: World, samples: int = DEFAULT_SAMPLES, seed: int = 0, *, method: str = "fast",
            always_fraction: float = DEFAULT_ALWAYS_FRACTION, margin: float = 0.0,
            q: Sequence | np.ndarray | None = None, cross_robot: str = "runtime") -> CollisionAnalysis:
    """Give every body pair of `world` its verdict from `samples` configurations drawn with `seed`
    (or the explicit configurations `q`, ``(N, dof)``). `method` is ``"fast"`` or ``"brute"``;
    both return the same verdicts (the frozen contract). `cross_robot`: see the module docstring."""
    cross_robot = _CROSS_ROBOT_ALIASES.get(cross_robot, cross_robot)
    if cross_robot not in CROSS_ROBOT:
        raise ValueError(f"cross_robot must be one of {CROSS_ROBOT}, got {cross_robot!r}")
    if not 0.0 < always_fraction <= 1.0:
        raise ValueError(f"always_fraction must be in (0, 1], got {always_fraction}")
    configs = world.sample(samples, seed) if q is None else np.asarray(q, float).reshape(-1, world.dof)
    if method == "brute":
        return brute(world, configs, seed=seed, always_fraction=always_fraction, margin=margin,
                     cross_robot=cross_robot)
    if method == "fast":
        from .fast import fast  # the speed-up lives apart from the reference it must equal

        return fast(world, configs, seed=seed, always_fraction=always_fraction, margin=margin,
                    cross_robot=cross_robot)
    raise ValueError(f"method must be 'fast' or 'brute', got {method!r}")


def default_hits(world: World, narrow: Narrowphase, pairs: np.ndarray, adjacent: np.ndarray) -> np.ndarray:
    """Which non-adjacent pairs touch at `World.default_q` (shared by every method)."""
    pose = world.poses(world.default_q)
    return np.array([(not adj) and narrow.collide(i, j, pose[i], pose[j])
                     for (i, j), adj in zip(pairs.tolist(), adjacent, strict=True)], dtype=bool)


def moving_bodies(poses: np.ndarray) -> np.ndarray:
    """``(B,)`` bool: the body's pose changes across the samples (``(N, B, 4, 4)``). A body whose pose
    is bitwise the same at every sample is grounded (a base, a pedestal, the scene)."""
    if not len(poses):
        return np.zeros(poses.shape[1] if poses.ndim == 4 else 0, bool)
    return ~np.all(poses == poses[:1], axis=(0, 2, 3))


def cross_moving(world: World, pairs: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """``(P,)`` bool: both bodies move, and they belong to two different robots (`World.blocks`)."""
    return np.array([bool(moving[i] and moving[j]) and world.independent(i, j) for i, j in pairs.tolist()],
                    dtype=bool)


def left_to_runtime(world: World, pairs: np.ndarray, moving: np.ndarray, cross_robot: str) -> np.ndarray:
    """``(P,)`` bool: pairs never sampled nor disabled (moving links of two robots) under "runtime";
    none under "sampled" (MoveIt)."""
    if cross_robot == "sampled":
        return np.zeros(len(pairs), bool)
    return cross_moving(world, pairs, moving)


def swept_apart(swept: np.ndarray, i: int, j: int, margin: float) -> bool:
    """Bodies `i` and `j`'s swept boxes are apart by more than `margin` + `SWEPT_SLACK` on some axis."""
    gap = np.max(np.maximum(swept[i, 0] - swept[j, 1], swept[j, 0] - swept[i, 1]))
    return bool(gap > max(float(margin), 0.0) + SWEPT_SLACK)


def adjacency(world: World, pairs: np.ndarray) -> np.ndarray:
    names = world.body_names
    return np.array([world.is_adjacent(names[i], names[j]) for i, j in pairs.tolist()], dtype=bool)


def brute(world: World, configs: np.ndarray, *, seed: int = 0,
          always_fraction: float = DEFAULT_ALWAYS_FRACTION, margin: float = 0.0,
          cross_robot: str = "runtime") -> CollisionAnalysis:
    """The coarse reference: narrowphase every pair that is not Adjacent, Default or left to runtime
    at every sample, no shortcuts (MoveIt's and mplib's loop). Slow on purpose; it is the ruler."""
    t0 = time.perf_counter()
    pairs = world.pairs()
    narrow = Narrowphase(world, margin)
    adjacent = adjacency(world, pairs)
    default_hit = default_hits(world, narrow, pairs, adjacent)
    poses = world.poses(configs)
    n = len(configs)
    moving = moving_bodies(poses)
    runtime = left_to_runtime(world, pairs, moving, cross_robot)
    hits = np.zeros(len(pairs), np.int64)
    tested = np.zeros(len(pairs), np.int64)
    first_hit = np.full(len(pairs), -1, np.int64)
    for k, (i, j) in enumerate(pairs.tolist()):
        if adjacent[k] or default_hit[k] or runtime[k]:
            continue
        for s in range(n):
            if narrow.collide(i, j, poses[s, i], poses[s, j]):
                hits[k] += 1
                if first_hit[k] < 0:
                    first_hit[k] = s
        tested[k] = n
    boxes = world_boxes(world, poses)
    swept = np.stack([boxes[:, :, 0].min(axis=0), boxes[:, :, 1].max(axis=0)], axis=1) if n else \
        np.zeros((len(world.bodies), 2, 3))
    verdict = tuple(classify(bool(adjacent[k]), bool(default_hit[k]), int(hits[k]), n, always_fraction,
                             bool(runtime[k])) for k in range(len(pairs)))
    return CollisionAnalysis(
        world_name=world.name, body_names=world.body_names, groups=world.groups, pairs=pairs,
        verdict=verdict, hits=hits, tested=tested, first_hit=first_hit, default_hit=default_hit,
        samples=configs, default_q=np.asarray(world.default_q), swept_boxes=swept, seed=seed,
        always_fraction=always_fraction, margin=margin, cross_robot=cross_robot,
        independent=cross_moving(world, pairs, moving),
        stats={"method": "brute", "seconds": time.perf_counter() - t0,
               "narrowphase_calls": narrow.calls, "pairs": len(pairs), "samples": n,
               "pairs_left_to_runtime": int(runtime.sum())})
