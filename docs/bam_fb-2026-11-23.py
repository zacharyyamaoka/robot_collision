"""BAM FB evidence for closed chains (robot_collision.loops): the five-bar closed by its own maths, checked against
independent oracles, analysed fast and brute, and compared with the open URDF tree MoveIt would sample.

    nice -n 10 taskset -c 2-5,16,17 .venv/bin/python docs/bam_fb-2026-11-23.py
    # writes docs/bam_fb-2026-11-23.json (evidence) and docs/bam_fb-2026-11-23.srdf (the closed arm's ACM)

Oracles, none of them the code under test:

- **the URDF's own frames** (`urdf.py`'s tree FK): the coupler pin (C2's tip on the elbow lever's tip) must close at
  five_bar's L2/C2 - two descriptions of one linkage (five_bar's lengths vs the URDF's joint origins) must agree;
- **Pinocchio 3.8** (bam_robot_descriptions' venv, a separate process): the same frames by an independent tree FK,
  and the tool frame;
- **the arm's own closed-form FK**: UR-style DH with bam_fb_pick_and_place.BAM_FB_DH over the virtual chain.
"""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from robot_msgs.manipulation import allowed_collision_matrix_to_srdf

from robot_collision import analyze
from robot_collision.geometry import Narrowphase
from robot_collision.loops import BAM_FB_HOME, FIVE_BAR_SRC, _bam_imports, bam_fb_world
from robot_collision.urdf import _Kinematics, parse_urdf

SAMPLES = 10_000
ORACLE_SAMPLES = 2000
DOCS = Path(__file__).resolve().parent
STEM = "bam_fb-2026-11-23"
BAM_VENV_PYTHON = Path.home() / "bam_ws/src/core/bam_robot_descriptions/.venv/bin/python"
UR_KINEMATICS_SRC = FIVE_BAR_SRC.parents[1] / "ur_kinematics" / "src"
BAM_FB_DH = (0.1565, -0.240, -0.299658, 0.0271, 0.077, 0.017)  # bam_fb_pick_and_place.BAM_FB_DH
VIRTUAL = ("shoulder_joint", "l1_joint", "l2_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")

WHY = {  # each verdict change, explained from the evidence beside it in the JSON
    ("c2_link", "elbow_link"): "The coupler pin joins them, a joint the URDF tree cannot hold. Open, the pin is free, "
    "so they touch only by chance (834 of 10,000 tree samples) and their all-zero touch makes them Default; closed, "
    "they are joined by the cut joint: Adjacent (and they do touch at every closed sample).",
    ("c1_link", "elbow_link"): "The crank reaches the elbow lever only in poses the loop cannot take: Checked open "
    "(177 tree hits), no hit in 10,000 assemblable poses closed: Never.",
    ("c2_link", "l2_link"): "The coupler meets the L2 tube only with the loop open: Checked open (295 tree hits), "
    "Never closed.",
    ("c2_link", "l1_link"): "With MoveIt's default (the motors at 0, which closes) L1 crosses C2, so MoveIt's rule "
    "calls them Default although they are apart in 36 % of assemblable poses; at the arm's home they are apart, and "
    "the samples call them Checked (64 % of assemblable poses touch).",
}


def pin_local(frames: np.ndarray) -> np.ndarray:
    """``(N, 3)``: the C2 tip in the elbow tip's frame (x, y in the linkage plane, z along the pin)."""
    return np.einsum("nji,nj->ni", frames[:, 0, :3, :3], frames[:, 1, :3, 3] - frames[:, 0, :3, 3])


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values, float)
    return {"max": float(values.max()), "p99": float(np.percentile(values, 99)), "median": float(np.median(values))}


def run(world, method: str) -> tuple:
    t0 = time.perf_counter()
    result = analyze(world, SAMPLES, seed=0, method=method)
    return result, time.perf_counter() - t0


def pairs_by_name(result) -> dict:
    return {tuple(sorted(pair)): verdict for pair, verdict in result.verdict_map().items()}


def hits_of(result, pair) -> int:
    return int(result.hits[result.pair_index(*pair)])


def contacts(world, samples: np.ndarray, pair) -> int:
    """Narrowphase hits of one pair over `samples` (what Default/Adjacent leave unsampled)."""
    narrow = Narrowphase(world, 0.0)
    poses = world.poses(samples)
    i, j = world.index(pair[0]), world.index(pair[1])
    return int(sum(narrow.collide(i, j, poses[s, i], poses[s, j]) for s in range(len(samples))))


def pinocchio_oracle(urdf_text: str, joint_names: list[str], full: np.ndarray, ours: dict) -> dict:
    """Run Pinocchio in bam_robot_descriptions' venv on the same URDF and configurations."""
    code = r'''
import json, sys
import numpy as np, pinocchio as pin
folder = sys.argv[1]
model = pin.buildModelFromXML(open(folder + "/arm.urdf").read())
data = model.createData()
z = np.load(folder + "/q.npz")
names, full = json.load(open(folder + "/names.json")), z["full"]
gap, along, ee = [], [], []
for row in full:
    q = pin.neutral(model)
    for name, value in zip(names, row):
        q[model.joints[model.getJointId(name)].idx_q] = value
    pin.framesForwardKinematics(model, data, q)
    a, b = data.oMf[model.getFrameId("elbow_tip")], data.oMf[model.getFrameId("c2_tip")]
    local = a.rotation.T @ (b.translation - a.translation)
    gap.append(float(np.hypot(local[0], local[1]))); along.append(float(local[2]))
    ee.append(data.oMf[model.getFrameId("ee_link")].homogeneous)
np.savez(folder + "/out.npz", gap=np.array(gap), along=np.array(along), ee=np.array(ee))
print(pin.__version__)
'''
    with tempfile.TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None) as folder:
        Path(folder, "arm.urdf").write_text(urdf_text)
        Path(folder, "names.json").write_text(json.dumps(joint_names))
        np.savez(Path(folder, "q.npz"), full=full)
        done = subprocess.run([str(BAM_VENV_PYTHON), "-I", "-c", code, folder], capture_output=True, text=True,
                              timeout=600, check=True)
        with np.load(Path(folder, "out.npz")) as out:
            gap, along, ee = out["gap"], out["along"], out["ee"]
    return {
        "oracle": f"Pinocchio {done.stdout.strip()} (bam_robot_descriptions venv), buildModelFromXML on the same URDF",
        "configurations": len(full),
        "pin_gap_in_plane_m": stats(gap),
        "pin_offset_along_axis_m": {"median": float(np.median(along)), "spread": float(np.ptp(along))},
        "ee_link_vs_ours": {"position_m": float(np.abs(ee[:, :3, 3] - ours["ee"][:, :3, 3]).max()),
                            "rotation": float(np.abs(ee[:, :3, :3] - ours["ee"][:, :3, :3]).max())},
    }


def main() -> None:
    _bam_imports()  # bam_ws' src on sys.path (never a robot_collision dependency)
    from bam_robot_descriptions import BamFbArmCad, BamFbArmMesh

    t0 = time.perf_counter()
    closed = bam_fb_world()
    build_s = time.perf_counter() - t0
    tree = bam_fb_world(closed=False)
    zero_default = bam_fb_world(default="moveit", name="bam_fb_zero_default")
    info = closed.meta["closed_chain"]

    # ── analyses: closed (fast, brute), open tree (fast, brute), closed with MoveIt's zero default
    closed_fast, t_closed_fast = run(closed, "fast")
    closed_brute, t_closed_brute = run(closed, "brute")
    open_fast, t_open_fast = run(tree, "fast")
    open_brute, t_open_brute = run(tree, "brute")
    zero_fast, _ = run(zero_default, "fast")
    sampler = dict(closed.meta["sampler"])
    assert closed_fast.verdict == closed_brute.verdict and open_fast.verdict == open_brute.verdict
    c, o, z = pairs_by_name(closed_brute), pairs_by_name(open_brute), pairs_by_name(zero_fast)
    changed = []
    for pair in sorted(c):
        if c[pair] != o[pair]:
            changed.append({"pair": list(pair), "open_tree": o[pair], "closed": c[pair],
                            "open_tree_hits": hits_of(open_brute, pair), "closed_hits": hits_of(closed_brute, pair),
                            "open_tree_contacts_all_samples": contacts(tree, open_brute.samples, pair),
                            "closed_contacts_all_samples": contacts(closed, closed_brute.samples, pair),
                            "why": WHY.get(pair, "")})
    default_changes = [{"pair": list(p), "home_default": c[p], "zero_default": z[p],
                        "closed_contacts_all_samples": contacts(closed, closed_brute.samples, p),
                        "why": WHY.get(p, "")} for p in sorted(c) if c[p] != z[p]]

    # ── oracles
    q = closed.sample(ORACLE_SAMPLES, 101)
    full = closed.meta["expand_full"](q)
    names = list(tree.joint_names)
    urdf_text = BamFbArmMesh().build().to_urdf_string()
    kinematics = _Kinematics(parse_urdf(urdf_text))
    frames = kinematics.poser(["elbow_tip", "c2_tip", "ee_link"], np.eye(4))(full)
    ours_local = pin_local(frames[:, :2])
    ours = {"ee": frames[:, 2]}
    zero_local = pin_local(kinematics.poser(["elbow_tip", "c2_tip"], np.eye(4))(np.zeros((1, len(names)))))
    if str(UR_KINEMATICS_SRC) not in sys.path:
        sys.path.append(str(UR_KINEMATICS_SRC))
    from ur_kinematics.ur_kinematics import ur_forward_kinematics

    dh = np.array([ur_forward_kinematics([float(full[k, names.index(j)]) for j in VIRTUAL], list(BAM_FB_DH))
                   for k in range(len(full))])
    passive = [names.index(j) for j in info["passive"]]
    oracle = {
        "configurations": ORACLE_SAMPLES,
        "seed": 101,
        "urdf_frames": {
            "oracle": "robot_collision.urdf tree FK of the URDF's own frames elbow_tip and c2_tip",
            "pin_gap_in_plane_m": stats(np.hypot(ours_local[:, 0], ours_local[:, 1])),
            "pin_offset_along_axis_m": {"median": float(np.median(ours_local[:, 2])),
                                        "spread": float(np.ptp(ours_local[:, 2])),
                                        "note": "C2's plate sits 3 mm along the pin from the elbow's: a layer "
                                                "offset the pin leaves free (Closure axis z)"},
        },
        "pinocchio": pinocchio_oracle(urdf_text, names, full, ours),
        "arm_dh_fk": {
            "oracle": "ur_kinematics.ur_forward_kinematics(virtual chain, BAM_FB_DH), L2 from the closed loop",
            "ee_link_position_m": float(np.abs(frames[:, 2, :3, 3] - dh[:, :3, 3]).max()),
            "ee_link_rotation": float(np.abs(frames[:, 2, :3, :3] - dh[:, :3, :3]).max()),
            "note": "the URDF writes pi/2 as 1.570796 (3.3e-7 rad short at several joints); DH uses pi/2 exactly",
        },
        "passive_within_urdf_limits": bool(np.all(full[:, passive] >= tree.lower[passive])
                                           and np.all(full[:, passive] <= tree.upper[passive])),
        "open_tree_zero_pose_pin_gap_m": float(np.hypot(zero_local[0, 0], zero_local[0, 1])),
    }

    # ── BamFbArmCad: C1, C2 and the elbow have no collision geometry; what each bridging rule does there
    cad_rows = {}
    for label, desc in (("right", BamFbArmCad()), ("left (reflect -1)", BamFbArmCad(reflect=-1))):
        for bridge in ("rigid", "moveit"):
            world = bam_fb_world(desc, bridge=bridge, name=f"bam_fb_cad_{bridge}")
            result = analyze(world, SAMPLES, seed=0, method="brute")
            cad_rows[f"{label}, bridge={bridge}"] = {
                "bodies": list(world.body_names),
                "closure_adjacent": [list(p) for p in world.meta["closed_chain"]["closure_adjacent"]],
                "shoulder_x_l2": result.verdict_of("shoulder_link", "l2_link"),
                "shoulder_x_l2_contacts": contacts(world, result.samples, ("shoulder_link", "l2_link")),
                "verdicts": result.counts(),
            }

    srdf = allowed_collision_matrix_to_srdf(closed_brute.acm(), robot_name="bam_fb_arm_mesh")
    (DOCS / f"{STEM}.srdf").write_text(srdf)
    evidence = {
        "schema": "robot_collision/bam_fb_loops/1",
        "date": datetime.date.today().isoformat(),
        "robot": "BamFbArmMesh() (bam_robot_descriptions), closed by robot_collision.loops.bam_fb_world()",
        "actuated": info["actuated"],
        "passive": info["passive"],
        "assembly": info["assembly"],
        "closure": closed.meta["closures"],
        "closure_adjacent": [list(p) for p in info["closure_adjacent"]],
        "default_q": closed.default_q.tolist(),
        "default_q_deg": np.degrees(closed.default_q).round(2).tolist(),
        "default_q_source": info["default_q_source"],
        "home_virtual_chain": list(BAM_FB_HOME),
        "sampler": {"acceptance_probe": info["acceptance_probe"], f"analysis_{SAMPLES}": sampler,
                    "rule": "uniform over the six motors' URDF limits (+-3.14 rad); kept when the loop closes on "
                            "the working branch AND L2, C2 lie inside their URDF limits"},
        "oracles": oracle,
        "verdict_counts": {"closed": closed_brute.counts(), "open_tree": open_brute.counts(),
                           "closed_with_zero_default": zero_fast.counts()},
        "identical_fast_brute": {"closed": closed_fast.verdict == closed_brute.verdict,
                                 "open_tree": open_fast.verdict == open_brute.verdict},
        "seconds": {"build_closed_world": round(build_s, 3),
                    "closed_fast": round(t_closed_fast, 3), "closed_brute": round(t_closed_brute, 3),
                    "open_tree_fast": round(t_open_fast, 3), "open_tree_brute": round(t_open_brute, 3),
                    "closed_fast_stats": {k: closed_fast.stats[k] for k in
                                          ("seconds_fk", "narrowphase_calls") if k in closed_fast.stats},
                    "closed_brute_narrowphase_calls": closed_brute.stats["narrowphase_calls"]},
        "open_vs_closed": changed,
        "default_home_vs_zero": default_changes,
        "verdicts": {"closed": {f"{a} x {b}": v for (a, b), v in sorted(c.items())},
                     "open_tree": {f"{a} x {b}": v for (a, b), v in sorted(o.items())}},
        "cad_bridging": cad_rows,
        "srdf": f"docs/{STEM}.srdf",
        "samples": SAMPLES,
        "seed": 0,
    }
    (DOCS / f"{STEM}.json").write_text(json.dumps(evidence, indent=1) + "\n")
    print(json.dumps({k: evidence[k] for k in ("verdict_counts", "identical_fast_brute", "seconds")}, indent=1))
    print(json.dumps(changed, indent=1))


if __name__ == "__main__":
    main()
