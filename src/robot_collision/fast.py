"""fast — brute's verdicts from the same samples, with only the narrowphase calls whose answer is
not already certain.

Zach, 2026-11-23: *"draw boxes or something around the FK samples poses and if they are completely
zero overlap ... can greatly reduce the number of things we need to sample ... do the most coarse
thing, then your speed-up algorithm and verify it gives the same ACM."* The coarse thing is
`analysis.brute`; this is the speed-up, held to "same verdict for every pair" by the frozen ruler
(tests/test_acceptance.py). Every shortcut below skips only answers that are CERTAIN given the
samples, so it is exact, not a heuristic:

1. **Adjacent / Default** — decided exactly as brute (`analysis.adjacency`, `analysis.default_hits`).
2. **Swept boxes** — the union of a body's per-sample world boxes (`geometry.world_boxes`) contains
   it at every sample. Two swept boxes that do not overlap (inflated by `margin` + `EPS`) mean the
   pair touches at no sample: Never, with zero narrowphase calls.
3. **Static pairs** — both bodies bitwise in the same pose at every sample (scene against scene, a
   robot base against the floor): one narrowphase call answers all samples.
4. **Per-sample boxes** — the same test per sample, vectorised: a sample whose two boxes are apart
   is a certain miss.
5. **Oriented boxes** — each collision shape's own bounding box, carried by the pose (an OBB), tested
   with the separating-axis theorem (Ericson, *Real-Time Collision Detection* 4.4.1), vectorised over
   a block of samples; one side is inflated by `margin` + `EPS`. Apart means a certain miss; for a
   body of several shapes (a bin of five plates, a finger of four boxes) it also skips the shape
   pairs that are apart inside the narrowphase call.
6. **Early stop** — the verdict is a step function of the hit count (0 → Never, ``> always_fraction
   * N`` or all → Always, else Checked, `analysis.classify`). With ``hits`` seen so far (a lower
   bound) and ``hits + samples still possible`` (an upper bound), a pair stops the moment both bounds
   give the same verdict: a Checked pair usually ends at its first hit.

Samples are visited in index order, so `first_hit` is the true first colliding sample. `hits` and
`tested` are lower bounds once a pair stops early (``early_stop=False`` counts everything, which is
how the tests prove the filters never drop a hit). The narrowphase is brute's own: the same
`Narrowphase`, the same transforms computed the same way, so a sample it answers it answers alike.
"""

from __future__ import annotations

import dataclasses
import time

import coal
import numpy as np

from .analysis import (
    DEFAULT_ALWAYS_FRACTION,
    SWEPT_SLACK,
    CollisionAnalysis,
    adjacency,
    classify,
    default_hits,
    independence,
    never_allowed,
)
from .geometry import Narrowphase, world_boxes
from .world import Body, World

EPS = SWEPT_SLACK  # one number for every box test, brute's cross-robot rule included
"""Metres added to every box test on top of `margin`. WHY 0.1 mm: coal's GJK decides contact to
~1e-6 m and the box arithmetic rounds at ~1e-15 m; a box test must never call apart what coal calls
touching, and 0.1 mm of extra box costs nothing measurable in pruning."""
ABS_R_EPS = 1e-6
"""Added to |R| in the separating-axis test so near-parallel edges (a near-zero cross axis) never
separate by rounding (Ericson's fix); it only ever makes the test more conservative."""
FIRST_BLOCK, MAX_BLOCK = 64, 4096
"""Samples per oriented-box block, doubling: a Checked pair that hits early costs one small block."""


def fast(world: World, configs: np.ndarray, *, seed: int = 0,
         always_fraction: float = DEFAULT_ALWAYS_FRACTION, margin: float = 0.0,
         early_stop: bool = True, cross_robot: str = "checked") -> CollisionAnalysis:
    """Every pair's verdict from `configs` ``(N, dof)``, identical to `analysis.brute`'s (module
    docstring for how). ``early_stop=False`` keeps every shortcut but counts every hit."""
    clock = time.perf_counter
    t_start = clock()
    configs = np.asarray(configs, float)
    pairs = world.pairs()
    narrow = Narrowphase(world, margin)
    adjacent = adjacency(world, pairs)
    default_hit = default_hits(world, narrow, pairs, adjacent)
    t_default = clock()

    poses = world.poses(configs)
    n = len(configs)
    t_fk = clock()

    obbs = [_body_obbs(body) for body in world.bodies]
    static = np.all(poses == poses[:1], axis=(0, 2, 3)) if n else np.zeros(len(world.bodies), bool)
    boxes = _sample_boxes(poses, obbs)
    swept = _swept_boxes(world, poses, boxes, static)
    low = np.ascontiguousarray(boxes[:, :, 0].transpose(1, 0, 2))  # (B, N, 3): one body's boxes in a row
    high = np.ascontiguousarray(boxes[:, :, 1].transpose(1, 0, 2))
    pad = max(float(margin), 0.0) + EPS
    never_ok = never_allowed(world, pairs, swept, margin, cross_robot)  # analysis' rule, as brute
    t_boxes = clock()

    always_min = _always_min(n, always_fraction)

    def bucket(h: int, never: bool = True) -> int:
        """The verdict as a step function of hits (0 Never, 1 Checked, 2 Always); a pair that may not
        be Never (two robots whose swept boxes meet) is Checked at 0 hits too."""
        return (0 if never else 1) if h == 0 else 2 if h >= always_min else 1

    hits = np.zeros(len(pairs), np.int64)
    tested = np.zeros(len(pairs), np.int64)
    first_hit = np.full(len(pairs), -1, np.int64)
    stats = {"pairs_adjacent": int(adjacent.sum()), "pairs_default": int(default_hit.sum()),
             "pairs_pruned_by_swept_boxes": 0, "pairs_static": 0, "pairs_stopped_early": 0,
             "samples_pruned_by_boxes": 0, "samples_pruned_by_obb": 0, "pair_samples_narrowphase": 0,
             "pair_samples_skipped_by_early_stop": 0}
    seconds_obb = seconds_narrow = 0.0

    for k, (i, j) in enumerate(pairs.tolist()):
        if adjacent[k] or default_hit[k]:
            continue
        if n == 0 or _box_gap(swept[i], swept[j]) > pad:
            stats["pairs_pruned_by_swept_boxes"] += int(n > 0)
            tested[k] = n
            continue
        if static[i] and static[j]:
            # every sample is bitwise the same pose pair, so sample 0 answers for all of them
            stats["pairs_static"] += 1
            t = clock()
            keep, shape_pairs = _obb_filter(poses, np.array([0]), i, j, obbs, pad)
            seconds_obb += clock() - t
            t = clock()
            hit = bool(keep[0]) and _collide(narrow, i, j, poses[0, i], poses[0, j], shape_pairs[0])
            seconds_narrow += clock() - t
            stats["pair_samples_narrowphase"] += int(keep[0])
            hits[k], tested[k], first_hit[k] = (n if hit else 0), n, (0 if hit else -1)
            continue

        gap = np.maximum(low[i] - high[j], low[j] - high[i]).max(axis=1)
        candidates = np.flatnonzero(gap <= pad)
        stats["samples_pruned_by_boxes"] += n - len(candidates)
        h, first = 0, -1
        known = n - len(candidates)  # certain misses so far
        possible = len(candidates)  # samples that may still hit
        position, block = 0, FIRST_BLOCK
        never = bool(never_ok[k])
        stop = early_stop and bucket(h, never) == bucket(h + possible, never)
        while not stop and position < len(candidates):
            chunk = candidates[position:position + block]
            position += len(chunk)
            block = min(2 * block, MAX_BLOCK)
            t = clock()
            keep, shape_pairs = _obb_filter(poses, chunk, i, j, obbs, pad)
            seconds_obb += clock() - t
            culled = len(chunk) - int(keep.sum())
            stats["samples_pruned_by_obb"] += culled
            known += culled
            possible -= culled
            stop = early_stop and bucket(h, never) == bucket(h + possible, never)
            t = clock()
            for s, allowed in zip(chunk[keep].tolist(), shape_pairs[keep], strict=True):
                if stop:
                    break
                stats["pair_samples_narrowphase"] += 1
                known += 1
                possible -= 1
                if _collide(narrow, i, j, poses[s, i], poses[s, j], allowed):
                    h += 1
                    if first < 0:
                        first = s
                stop = early_stop and bucket(h, never) == bucket(h + possible, never)
            seconds_narrow += clock() - t
        if possible > 0:
            stats["pairs_stopped_early"] += 1
            stats["pair_samples_skipped_by_early_stop"] += possible
        hits[k], tested[k], first_hit[k] = h, known, first

    verdict = tuple(classify(bool(adjacent[k]), bool(default_hit[k]), int(hits[k]), n, always_fraction,
                             bool(never_ok[k])) for k in range(len(pairs)))
    sampled = int((~adjacent & ~default_hit).sum())
    stats.update({
        "method": "fast",
        "seconds": clock() - t_start,
        "narrowphase_calls": narrow.calls,
        "pairs": len(pairs),
        "samples": n,
        "pairs_sampled": sampled,
        "pair_samples": sampled * n,  # what brute narrowphases, one body-pair call per sample
        "seconds_default": t_default - t_start,
        "seconds_fk": t_fk - t_default,
        "seconds_boxes": t_boxes - t_fk,
        "seconds_obb": seconds_obb,
        "seconds_narrowphase": seconds_narrow,
        "early_stop": early_stop,
        "eps": EPS,
        "cross_robot": cross_robot,
        # sampled pairs whose "no hit" would not have been enough (two robots, swept boxes meet)
        "pairs_cross_robot_unproven": int((~never_ok & ~adjacent & ~default_hit).sum()),
    })
    return CollisionAnalysis(
        world_name=world.name, body_names=world.body_names, groups=world.groups, pairs=pairs,
        verdict=verdict, hits=hits, tested=tested, first_hit=first_hit, default_hit=default_hit,
        samples=configs, default_q=np.asarray(world.default_q), swept_boxes=swept, seed=seed,
        always_fraction=always_fraction, margin=margin, stats=stats, cross_robot=cross_robot,
        independent=independence(world, pairs))


# ── pieces ────────────────────────────────────────────────────────────────────────────────────


def _always_min(n: int, always_fraction: float) -> int:
    """The fewest hits `classify` calls Always (n + 1 when there are no samples), found by asking
    classify itself so the step function can never drift from it."""
    if n == 0:
        return 1
    h = max(1, int(always_fraction * n) - 2)
    while classify(False, False, h, n, always_fraction) != "Always":
        h += 1
    return h


def _sample_boxes(poses: np.ndarray, obbs) -> np.ndarray:
    """Each body's world box at each sample ``(N, B, 2, 3)``, as the union of its shapes' oriented
    boxes' world boxes (centre +- |R| half). The same box as `geometry.world_boxes` (the box of the
    transformed corners) up to rounding, at a fraction of the cost; bodies without shapes get the
    empty box (+inf, -inf) as there."""
    n, b = poses.shape[:2]
    out = np.empty((n, b, 2, 3))
    out[:, :, 0] = np.inf
    out[:, :, 1] = -np.inf
    for k, (centres, axes, halves) in enumerate(obbs):
        rotation, origin = poses[:, k, :3, :3], poses[:, k, :3, 3]
        for centre, axis, half in zip(centres, axes, halves, strict=True):
            middle = rotation @ centre + origin
            reach = np.abs(rotation @ axis) @ half
            np.minimum(out[:, k, 0], middle - reach, out=out[:, k, 0])
            np.maximum(out[:, k, 1], middle + reach, out=out[:, k, 1])
    return out


def _swept_boxes(world: World, poses: np.ndarray, boxes: np.ndarray, static: np.ndarray) -> np.ndarray:
    """Exactly brute's swept boxes (min / max of `geometry.world_boxes` over all samples), with
    `world_boxes` run only where a body's extreme can be.

    WHY exact and cheap: `boxes` differs from `world_boxes` by rounding only (|difference| <= delta),
    so the sample where brute's box of a body is lowest has a `boxes` value within 2 delta of the
    lowest; `world_boxes` on those samples (the other bodies emptied, so the arrays keep brute's
    layout) gives brute's numbers bit for bit. On all N it was ~40 % of the whole run on the UR cell
    at 10k samples. A `static` body has the same box in every sample, so sample 0 holds it; a body
    whose extreme ties across most samples (a shoulder turning about z keeps its height) is read on
    all of them, without a copy."""
    n, b = poses.shape[:2]
    if n == 0:
        return np.zeros((b, 2, 3))
    swept = np.empty((b, 2, 3))
    swept[:, 0], swept[:, 1] = np.inf, -np.inf
    solid = [k for k, body in enumerate(world.bodies) if body.shapes]
    if not solid:
        return swept
    delta = 1e-9 * (1.0 + float(np.abs(boxes[:, solid]).max()))
    groups: dict[str, tuple[list[int], set[int]]] = {"static": ([], {0}), "few": ([], set()), "all": ([], set())}
    for k in solid:
        if static[k]:
            groups["static"][0].append(k)
            continue
        low, high = boxes[:, k, 0], boxes[:, k, 1]
        near = np.flatnonzero(np.any(low <= low.min(axis=0) + 2 * delta, axis=1)
                              | np.any(high >= high.max(axis=0) - 2 * delta, axis=1))
        group = "all" if 4 * len(near) > n else "few"
        groups[group][0].append(k)
        groups[group][1].update(near.tolist())
    for name, (members, near) in groups.items():
        if not members:
            continue
        keep = set(members)
        alone = dataclasses.replace(world, bodies=tuple(
            body if k in keep else Body(body.name, body.group) for k, body in enumerate(world.bodies)))
        exact = world_boxes(alone, poses if name == "all" else poses[sorted(near)])[:, members]
        swept[members, 0], swept[members, 1] = exact[:, :, 0].min(axis=0), exact[:, :, 1].max(axis=0)
    return swept


def _box_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Largest per-axis gap between two world boxes ``(2, 3)``; <= 0 means they overlap."""
    return float(np.max(np.maximum(a[0] - b[1], b[0] - a[1])))


def _body_obbs(body) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each collision shape's bounding box as an oriented box in the BODY frame:
    centres ``(S, 3)``, axes ``(S, 3, 3)`` (columns), half extents ``(S, 3)``."""
    centres, axes, halves = [], [], []
    for shape in body.shapes:
        low, high = (np.asarray(p.as_array(), float) for p in shape.geometry.bounding_box())
        rotation = shape.origin[:3, :3]
        centres.append(rotation @ ((low + high) / 2.0) + shape.origin[:3, 3])
        axes.append(rotation)
        halves.append((high - low) / 2.0)
    return (np.array(centres).reshape(-1, 3), np.array(axes).reshape(-1, 3, 3), np.array(halves).reshape(-1, 3))


def _obb_filter(poses: np.ndarray, samples: np.ndarray, i: int, j: int, obbs, pad: float):
    """For `samples` ``(K,)``: ``keep (K,)`` — some shape pair's oriented boxes overlap — and
    ``shape_pairs (K, Si, Sj)`` — which ones (the only shape pairs that can touch)."""
    pose_i, pose_j = poses[samples, i], poses[samples, j]
    world_i = [_world_obb(pose_i, c, r) for c, r in zip(*obbs[i][:2], strict=True)]
    world_j = [_world_obb(pose_j, c, r) for c, r in zip(*obbs[j][:2], strict=True)]
    halves_i, halves_j = obbs[i][2] + pad, obbs[j][2]
    overlap = np.empty((len(samples), len(world_i), len(world_j)), bool)
    for a, (centre_a, axes_a) in enumerate(world_i):
        for b, (centre_b, axes_b) in enumerate(world_j):
            overlap[:, a, b] = _obb_overlap(centre_a, axes_a, halves_i[a], centre_b, axes_b, halves_j[b])
    return overlap.any(axis=(1, 2)), overlap


def _world_obb(pose: np.ndarray, centre: np.ndarray, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = pose[:, :3, :3]
    return rotation @ centre + pose[:, :3, 3], rotation @ axes


def _obb_overlap(ca, ra, ha, cb, rb, hb) -> np.ndarray:
    """Separating-axis test of two oriented boxes over K samples (Ericson 4.4.1): centres ``(K, 3)``,
    axes ``(K, 3, 3)`` as columns, half extents ``(3,)``. True where no axis separates them."""
    rot = np.einsum("kji,kjl->kil", ra, rb)  # B's axes in A's frame
    abs_rot = np.abs(rot) + ABS_R_EPS
    t = np.einsum("kji,kj->ki", ra, cb - ca)  # centre offset in A's frame
    apart = np.any(np.abs(t) > ha + abs_rot @ hb, axis=1)
    apart |= np.any(np.abs(np.einsum("ki,kil->kl", t, rot)) > np.einsum("i,kil->kl", ha, abs_rot) + hb, axis=1)
    for x in range(3):
        x1, x2 = (x + 1) % 3, (x + 2) % 3
        for y in range(3):
            y1, y2 = (y + 1) % 3, (y + 2) % 3
            radius = (ha[x1] * abs_rot[:, x2, y] + ha[x2] * abs_rot[:, x1, y]
                      + hb[y1] * abs_rot[:, x, y2] + hb[y2] * abs_rot[:, x, y1])
            apart |= np.abs(t[:, x2] * rot[:, x1, y] - t[:, x1] * rot[:, x2, y]) > radius
    return ~apart


def _collide(narrow: Narrowphase, i: int, j: int, pose_i: np.ndarray, pose_j: np.ndarray,
             allowed: np.ndarray) -> bool:
    """`Narrowphase.collide` restricted to the shape pairs `allowed` ``(Si, Sj)`` (the others are
    apart by their oriented boxes). Same order, same transforms, same coal call as brute's."""
    if allowed.size == 1:
        return narrow.collide(i, j, pose_i, pose_j)
    for a, (geom_a, origin_a) in enumerate(narrow.geoms[i]):
        if not allowed[a].any():
            continue
        ta = pose_i @ origin_a
        tf_a = coal.Transform3s(ta[:3, :3], ta[:3, 3])
        for b, (geom_b, origin_b) in enumerate(narrow.geoms[j]):
            if not allowed[a, b]:
                continue
            tb = pose_j @ origin_b
            narrow.result.clear()
            narrow.calls += 1
            if coal.collide(geom_a, tf_a, geom_b, coal.Transform3s(tb[:3, :3], tb[:3, 3]),
                            narrow.request, narrow.result):
                return True
    return False
