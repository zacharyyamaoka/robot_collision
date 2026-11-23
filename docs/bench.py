"""Evidence: brute vs fast on every example world, and whether 10,000 samples are enough.

    nice -n 10 .venv/bin/python docs/bench.py            # writes docs/bench-<today>.json

1. Every `EXAMPLES` world at 10,000 samples (MoveIt setup assistant's default), seed 0: brute and fast
   seconds, narrowphase calls, verdict counts, and whether every verdict and the ACM are identical;
   then seeds 1-3 at 2,000 samples, identical-ness only. Same logic as ``python -m robot_collision
   bench`` (`robot_collision.cli.run_bench`).
2. Sampling sufficiency for ``panda`` and ``ur_cell``: for each Checked pair, the sample index of its
   first collision and its hit count at 10k (brute's exact counts); then 20,000 samples (fast, proven
   equal to brute by the ruler; the first 10,000 are the same configurations) and which verdicts move.
"""

from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

from robot_collision import analyze
from robot_collision.cli import BENCH_HEADER, _plain, _examples, run_bench

SAMPLES = 10_000
DOUBLED = 20_000
SUFFICIENCY_WORLDS = ("panda", "ur_cell")


def sufficiency(name: str, ref) -> dict:
    """First-hit indices and hit counts of the Checked pairs at 10k, and what 20k changes."""
    names = ref.body_names
    # WHY skip runtime pairs (two robots' moving links, Zach 2026-11-23): they are Checked by rule and
    # never sampled, so they have no first hit to measure sampling sufficiency with.
    runtime = ref.independent if ref.independent is not None else np.zeros(len(ref.pairs), bool)
    checked = [k for k, v in enumerate(ref.verdict) if v == "Checked" and not runtime[k]]
    first = np.array([int(ref.first_hit[k]) for k in checked])
    hits = np.array([int(ref.hits[k]) for k in checked])
    pairs = sorted(({"a": names[ref.pairs[k, 0]], "b": names[ref.pairs[k, 1]], "first_hit": int(ref.first_hit[k]),
                     "hits": int(ref.hits[k])} for k in checked), key=lambda p: -p["first_hit"])
    t = time.perf_counter()
    doubled = analyze(_examples()[name](), DOUBLED, seed=ref.seed, method="fast")
    seconds = time.perf_counter() - t
    assert np.array_equal(doubled.samples[:SAMPLES], ref.samples), "20k must extend the 10k samples"
    before, after = ref.verdict_map(), doubled.verdict_map()
    group = dict(zip(ref.body_names, ref.groups, strict=True))
    moved = [{"a": a, "b": b, "at_10k": before[a, b], "at_20k": after[a, b], "cross_group": group[a] != group[b],
              "hits_20k": int(doubled.hits[doubled.pair_index(a, b)]),
              "first_hit_20k": int(doubled.first_hit[doubled.pair_index(a, b)])}
             for (a, b) in before if before[a, b] != after[a, b]]
    rarest = min(pairs, key=lambda p: p["hits"]) if pairs else None
    # WHY split Never: a pair whose swept boxes never meet is far apart by geometry; one whose boxes
    # meet is Never only because no sample happened to collide, the class more samples can flip.
    groups = ref.groups
    never = {"far_apart": 0, "by_sampling_same_group": 0, "by_sampling_cross_group": 0}
    for k, verdict in enumerate(ref.verdict):
        if verdict != "Never":
            continue
        i, j = ref.pairs[k]
        a, b = ref.swept_boxes[i], ref.swept_boxes[j]
        if np.max(np.maximum(a[0] - b[1], b[0] - a[1])) > 0:
            never["far_apart"] += 1
        else:
            never["by_sampling_same_group" if groups[i] == groups[j] else "by_sampling_cross_group"] += 1
    return {
        "world": name, "samples": SAMPLES, "seed": ref.seed, "checked_pairs": len(checked),
        "left_to_runtime": int(np.asarray(runtime).sum()),
        "first_hit_quantiles": {q: int(np.quantile(first, q / 100)) for q in (50, 90, 99, 100)} if len(first) else {},
        "checked_first_seen_after_half": int((first >= SAMPLES // 2).sum()),
        "checked_with_at_most_10_hits": int((hits <= 10).sum()),
        "rarest_checked": rarest,
        "never": never,
        "pairs": pairs,
        "doubled": {"samples": DOUBLED, "fast_seconds": seconds, "counts": doubled.counts(),
                    "verdicts_moved": moved},
    }


def main() -> int:
    out = Path(__file__).parent / f"bench-{datetime.date.today().isoformat()}.json"
    print(BENCH_HEADER)
    report = run_bench(samples=SAMPLES, seed=0, extra_seeds=(1, 2, 3), extra_samples=2000, keep_results=True)
    report["sufficiency"] = []
    for row in report["rows"]:
        results = row.pop("_results")
        if row["example"] in SUFFICIENCY_WORLDS:
            s = sufficiency(row["example"], results["brute"])
            report["sufficiency"].append(s)
            print(f"{row['example']}: {s['checked_pairs']} Checked, first hit at sample "
                  f"{s['first_hit_quantiles']} (quantile: index), rarest {s['rarest_checked']}, never {s['never']}, "
                  f"20k moves {len(s['doubled']['verdicts_moved'])}: {s['doubled']['verdicts_moved']}")
    report["host"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                      "note": "shared workstation under load (nice 10, 6 cores pinned); seconds are wall time"}
    out.write_text(json.dumps(_plain(report), indent=1))
    print(f"-> {out}  all identical: {report['all_identical']}")
    return 0 if report["all_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
