"""Independent oracle: our ACM against the ACMs MoveIt users actually ship.

    nice -n 10 .venv/bin/python docs/oracle_panda.py     # writes docs/oracle-<today>.json

- ``panda``: our 10,000-sample ACM vs example-robot-data's ``panda.srdf`` (written by MoveIt's setup
  assistant for franka_description, reasons included).
- ``ur5``: vs ``ur5.srdf`` (hand-written by ros-industrial, no reasons, no ``ee_link``).

A pair is "allowed" when the SRDF has a ``<disable_collisions>`` for it, else MoveIt checks it. Both
files were made from other meshes / settings and edited by hand, so 100 % is not expected: every
disagreement is listed with both verdicts and our evidence (hits, the first colliding sample, and
for a pair we call Never the closest approach over all samples, by coal distance), so it can be
explained rather than averaged away.
"""

from __future__ import annotations

import datetime
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import coal
import numpy as np

from robot_collision import analyze
from robot_collision.geometry import coal_geometry
from robot_collision.urdf import PANDA_SRDF, PANDA_URDF, UR5_SRDF, UR5_URDF, world_from_urdf

SAMPLES = 10_000


def srdf_pairs(path: Path) -> dict[tuple[str, str], str]:
    root = ET.parse(path).getroot()
    return {tuple(sorted((e.get("link1"), e.get("link2")))): e.get("reason", "(none)")
            for e in root.iter("disable_collisions")}


def closest_approach(world, result, a: str, b: str) -> tuple[float, int]:
    """Smallest coal distance between bodies `a` and `b` over every sample (m), and where."""
    i, j = world.index(a), world.index(b)
    poses = world.poses(result.samples)
    request, out = coal.DistanceRequest(), coal.DistanceResult()
    shapes_a = [(coal_geometry(s.geometry), s.origin) for s in world.bodies[i].shapes]
    shapes_b = [(coal_geometry(s.geometry), s.origin) for s in world.bodies[j].shapes]
    best, where = np.inf, -1
    for s in range(len(poses)):
        for ga, oa in shapes_a:
            ta = poses[s, i] @ oa
            for gb, ob in shapes_b:
                tb = poses[s, j] @ ob
                out.clear()
                d = coal.distance(ga, coal.Transform3s(ta[:3, :3], ta[:3, 3]), gb,
                                  coal.Transform3s(tb[:3, :3], tb[:3, 3]), request, out)
                if d < best:
                    best, where = float(d), s
    return best, where


def compare(name: str, urdf: Path, srdf: Path, explain) -> dict:
    world = world_from_urdf(urdf, visuals=False)
    result = analyze(world, SAMPLES, seed=0, method="brute")  # brute: exact hit counts as evidence
    moveit = srdf_pairs(srdf)
    ours = result.verdict_map()
    in_srdf = {n for pair in moveit for n in pair}
    rows, disagreements = [], []
    for (a, b), verdict in ours.items():
        k = result.pair_index(a, b)
        theirs = moveit.get((a, b)) or moveit.get((b, a))
        their_allowed = theirs is not None
        our_allowed = verdict != "Checked"
        row = {"a": a, "b": b, "ours": verdict, "moveit": theirs if their_allowed else "Checked",
               "agree_allowed": our_allowed == their_allowed,
               "agree_reason": our_allowed == their_allowed and (not our_allowed or theirs in (verdict, "(none)")),
               "hits": int(result.hits[k]), "first_hit": int(result.first_hit[k]),
               "in_srdf": a in in_srdf and b in in_srdf}
        rows.append(row)
        if not row["agree_allowed"] or not row["agree_reason"]:
            if verdict == "Never":
                distance, at = closest_approach(world, result, a, b)
                row["closest_approach_m"], row["closest_at_sample"] = distance, at
            if row["first_hit"] >= 0:
                row["witness_q_deg"] = np.degrees(result.samples[row["first_hit"]]).round(1).tolist()
            row["explanation"] = explain(row, result.n_samples)
            disagreements.append(row)
    comparable = [r for r in rows if r["in_srdf"]]
    return {
        "robot": name, "urdf": str(urdf.relative_to(urdf.parents[4])), "srdf": str(srdf.relative_to(srdf.parents[4])),
        "samples": SAMPLES, "seed": 0, "pairs": len(rows), "pairs_both_name": len(comparable),
        "agree_allowed": sum(r["agree_allowed"] for r in comparable),
        "agree_reason": sum(r["agree_reason"] for r in comparable),
        "counts_ours": result.counts(),
        "disagreements": disagreements,
        "pairs_detail": rows,
    }


def explain_panda(row: dict, n: int) -> str:
    return "unexplained"  # none so far: the panda agrees on every pair


def explain_ur5(row: dict, n: int) -> str:
    """Why ur5.srdf and we differ, from the evidence in the row (checked against the files)."""
    if not row["in_srdf"]:
        evidence = (f"closest approach over {n} samples {row['closest_approach_m'] * 1000:.1f} mm"
                    if "closest_approach_m" in row else "joined by a fixed joint")
        return (f"ee_link (the URDF's 1 cm box on wrist_3) is not named in ur5.srdf, so MoveIt checks every "
                f"ee_link pair; ours: {row['ours']} ({evidence}). Not counted in the agreement.")
    if row["ours"] == "Checked":
        return (f"ur5.srdf is hand-written (no reasons; its header says it provides 'the set of interesting "
                f"collision pairs'), not setup-assistant output. Its entry disables a pair whose collision meshes touch in "
                f"{row['hits']} of {n} samples ({100 * row['hits'] / n:.1f} %) inside this URDF's limits (+-360 deg on "
                f"all but the elbow), first at q = {row['witness_q_deg']} deg: a real self-collision a planner "
                f"using that SRDF would never check. The setup assistant would leave it Checked.")
    return "unexplained"


def main() -> int:
    out = Path(__file__).parent / f"oracle-{datetime.date.today().isoformat()}.json"
    report = {"panda": compare("panda", PANDA_URDF, PANDA_SRDF, explain_panda),
              "ur5": compare("ur5", UR5_URDF, UR5_SRDF, explain_ur5)}
    for name, r in report.items():
        print(f"{name}: {r['agree_allowed']}/{r['pairs_both_name']} pairs agree on allowed-vs-checked, "
              f"{r['agree_reason']}/{r['pairs_both_name']} on the reason too; ours {r['counts_ours']}")
        for d in r["disagreements"]:
            extra = (f", closest {d['closest_approach_m'] * 1000:.1f} mm at sample {d['closest_at_sample']}"
                     if "closest_approach_m" in d else "")
            print(f"  {d['a']} - {d['b']}: ours {d['ours']} (hits {d['hits']}, first {d['first_hit']}{extra}), "
                  f"MoveIt {d['moveit']}\n    {d['explanation']}")
    out.write_text(json.dumps(report, indent=1))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
