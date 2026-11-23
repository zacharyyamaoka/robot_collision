"""``python -m robot_collision acm | bench | examples`` (``view`` is the viewer's, in __main__).

    python -m robot_collision acm robot.urdf -o robot.srdf          # MoveIt <disable_collisions>
    python -m robot_collision acm ur_cell --json cell.json          # an example world by name
    python -m robot_collision bench --samples 10000                 # brute vs fast, every example
    python -m robot_collision examples                              # the example worlds

`run_bench` is the benchmark's logic; docs/bench.py calls it to write the dated evidence JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from robot_msgs.manipulation import allowed_collision_matrix_to_srdf

from .analysis import DEFAULT_ALWAYS_FRACTION, DEFAULT_SAMPLES, VERDICTS, CollisionAnalysis, analyze
from .world import World


def _examples() -> dict:
    from . import urdf  # noqa: F401  registers the URDF example worlds
    from .examples import EXAMPLES

    return EXAMPLES


def load_world(source: str, package_dirs=()) -> World:
    """An example world by name, or a URDF file."""
    examples = _examples()
    if source in examples and not Path(source).exists():
        return examples[source]()
    from .urdf import world_from_urdf

    return world_from_urdf(source, package_dirs=package_dirs)


def analysis_json(result: CollisionAnalysis) -> dict:
    """Everything a tool downstream needs, JSON-safe: the robot_msgs ACM, every pair's verdict with
    its evidence, the counts and how the time went."""
    names = result.body_names
    pairs = [{"a": names[i], "b": names[j], "verdict": v, "hits": int(h), "tested": int(t),
              "first_hit": int(f), "default_hit": bool(d)}
             for (i, j), v, h, t, f, d in zip(result.pairs.tolist(), result.verdict, result.hits, result.tested,
                                               result.first_hit, result.default_hit, strict=True)]
    return {"world": result.world_name, "samples": result.n_samples, "seed": result.seed,
            "always_fraction": result.always_fraction, "margin": result.margin, "counts": result.counts(),
            "stats": _plain(result.stats), "acm": result.acm().to_dict(), "pairs": pairs}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# ── acm ───────────────────────────────────────────────────────────────────────────────────────


def cmd_acm(args) -> int:
    t0 = time.perf_counter()
    world = load_world(args.source, args.package_dir)
    built = time.perf_counter() - t0
    result = analyze(world, args.samples, args.seed, method=args.method, always_fraction=args.always,
                     margin=args.margin)
    counts = result.counts()
    stats = result.stats
    print(f"{world.name}: {len(world.bodies)} bodies, {len(result.pairs)} pairs, {world.dof} joints, "
          f"{result.n_samples} samples (seed {result.seed}), method {stats['method']}")
    for verdict in VERDICTS:
        print(f"  {verdict:<9} {counts[verdict]:>6}")
    print(f"  {stats['seconds']:.3f} s analysis (+ {built:.3f} s loading), "
          f"{stats['narrowphase_calls']} narrowphase calls")
    acm = result.acm()
    if args.output:
        Path(args.output).write_text(allowed_collision_matrix_to_srdf(acm, robot_name=world.name))
        print(f"  SRDF -> {args.output}")
    if args.json:
        Path(args.json).write_text(json.dumps(analysis_json(result), indent=1))
        print(f"  JSON -> {args.json}")
    return 0


# ── bench ─────────────────────────────────────────────────────────────────────────────────────


def bench_world(world: World, samples: int, seed: int, *, methods=("brute", "fast")) -> dict:
    """One world at one (samples, seed): each method's seconds, narrowphase calls and verdict counts,
    and whether their verdicts (and ACM digest) are identical."""
    runs = {method: analyze(world, samples, seed, method=method) for method in methods}
    row = {"world": world.name, "bodies": len(world.bodies), "dof": world.dof,
           "pairs": int(len(next(iter(runs.values())).pairs)), "samples": samples, "seed": seed}
    for method, result in runs.items():
        row[method] = {"seconds": result.stats["seconds"], "narrowphase_calls": result.stats["narrowphase_calls"],
                       "counts": result.counts(), "acm_digest": result.acm().digest()}
    if {"brute", "fast"} <= set(runs):
        brute, fast = runs["brute"], runs["fast"]
        row["identical"] = brute.verdict == fast.verdict and brute.acm().digest() == fast.acm().digest()
        row["speedup"] = brute.stats["seconds"] / max(fast.stats["seconds"], 1e-12)
        row["fast_stats"] = _plain({k: v for k, v in fast.stats.items() if k != "method"})
    row["_results"] = runs  # stripped before JSON; lets a caller reuse the analyses
    return row


def run_bench(names=None, samples: int = DEFAULT_SAMPLES, seed: int = 0, extra_seeds=(1, 2, 3),
              extra_samples: int = 2000, log=print, keep_results: bool = False) -> dict:
    """Brute vs fast on every example world (or `names`) at `samples`, seed `seed`, plus
    `extra_seeds` at `extra_samples` for identical-ness. Returns the JSON-ready report
    (`keep_results` leaves each row's analyses under ``"_results"`` for the caller to use and drop)."""
    examples = _examples()
    names = sorted(examples) if not names else list(names)
    rows, checks = [], []
    for name in names:
        world = examples[name]()
        row = {"example": name, **bench_world(world, samples, seed)}
        if not keep_results:
            row.pop("_results")
        rows.append(row)
        log(_row_line(row))
        for s in extra_seeds:
            check = bench_world(world, extra_samples, s)
            check.pop("_results")
            checks.append({"world": name, "samples": extra_samples, "seed": s, "identical": check["identical"],
                           "brute_seconds": check["brute"]["seconds"], "fast_seconds": check["fast"]["seconds"]})
            log(f"    seed {s} @ {extra_samples}: identical={check['identical']}")
    return {"samples": samples, "seed": seed, "always_fraction": DEFAULT_ALWAYS_FRACTION, "rows": rows,
            "extra_seeds": checks, "all_identical": all(r["identical"] for r in rows) and all(c["identical"] for c in checks)}


def _row_line(row: dict) -> str:
    b, f = row["brute"], row["fast"]
    return (f"{row.get('example', row['world']):<18} {row['bodies']:>4} {row['pairs']:>6} {b['seconds']:>9.2f} {f['seconds']:>8.3f} "
            f"{row['speedup']:>8.1f}x {b['narrowphase_calls']:>11} {f['narrowphase_calls']:>9}  {row['identical']}")


BENCH_HEADER = (f"{'world':<18} {'B':>4} {'pairs':>6} {'brute s':>9} {'fast s':>8} {'speedup':>9} "
                f"{'brute calls':>11} {'fast calls':>9}  identical")


def cmd_bench(args) -> int:
    print(BENCH_HEADER)
    report = run_bench(args.worlds, args.samples, args.seed, tuple(args.extra_seeds), args.extra_samples)
    if args.json:
        Path(args.json).write_text(json.dumps(_plain(report), indent=1))
        print(f"JSON -> {args.json}")
    return 0 if report["all_identical"] else 1


def cmd_examples(args) -> int:
    for name, build in sorted(_examples().items()):
        doc = (build.__doc__ or "").strip().splitlines()
        print(f"{name:<18} {doc[0] if doc else ''}")
    return 0


# ── entry ─────────────────────────────────────────────────────────────────────────────────────


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m robot_collision",
                                  description="Allowed Collision Matrix for any robot, robots, or robot + scene.")
    sub = top.add_subparsers(dest="command", required=True)

    acm = sub.add_parser("acm", help="compute the ACM of a URDF (or an example world by name)")
    acm.add_argument("source", help="URDF file (xacro expanded) or an example name (see `examples`)")
    acm.add_argument("-o", "--output", help="write MoveIt SRDF <disable_collisions> here")
    acm.add_argument("--json", help="write the ACM, every pair's verdict and the stats as JSON here")
    acm.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    acm.add_argument("--seed", type=int, default=0)
    acm.add_argument("--method", choices=("fast", "brute"), default="fast")
    acm.add_argument("--always", type=float, default=DEFAULT_ALWAYS_FRACTION,
                     help="fraction of samples above which a pair is Always (MoveIt: 0.95)")
    acm.add_argument("--margin", type=float, default=0.0, help="contact distance, m (MoveIt: 0)")
    acm.add_argument("--package-dir", action="append", default=[], help="root for package:// meshes (repeatable)")
    acm.set_defaults(run=cmd_acm)

    bench = sub.add_parser("bench", help="brute vs fast on the example worlds")
    bench.add_argument("worlds", nargs="*", help="example names (default: all)")
    bench.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    bench.add_argument("--seed", type=int, default=0)
    bench.add_argument("--extra-seeds", type=int, nargs="*", default=[1, 2, 3])
    bench.add_argument("--extra-samples", type=int, default=2000)
    bench.add_argument("--json", help="write the report here")
    bench.set_defaults(run=cmd_bench)

    examples = sub.add_parser("examples", help="list the example worlds")
    examples.set_defaults(run=cmd_examples)
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.run(args)
