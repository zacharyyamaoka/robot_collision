"""FROZEN acceptance ruler (written before the fast method, 2026-11-23). Implementers must not edit
this file; a lane that cannot pass it reports FAIL.

Zach, 2026-11-23: *"you can always test this but just like doing the most coarse thing, but then you
can do you speed up algoritim and verify it gives the same ACM. so if you can reliably give the same
ACM faster than its better."* So: on every registered example world and several seeds, ``fast``
gives exactly ``brute``'s verdict for every pair and the same ACM, from the same samples, with
fewer narrowphase calls.
"""

import numpy as np
import pytest

from robot_collision import VERDICTS, CollisionAnalysis, analyze
from robot_collision.examples import EXAMPLES

try:  # URDF worlds register themselves when their adapter and fixtures exist
    import robot_collision.urdf  # noqa: F401
except ImportError:
    pass

SAMPLES = 1200
SEEDS = (0, 7)
WORLDS = sorted(EXAMPLES)


def run(name, seed, method, **kw):
    return analyze(EXAMPLES[name](), SAMPLES, seed=seed, method=method, **kw)


def differences(a: CollisionAnalysis, b: CollisionAnalysis) -> list:
    """Every pair whose verdict differs, by name; [] means the two agree everywhere."""
    va, vb = a.verdict_map(), b.verdict_map()
    if va.keys() != vb.keys():
        return [("pair sets differ", sorted(set(va) ^ set(vb)))]
    return [(pair, va[pair], vb[pair]) for pair in va if va[pair] != vb[pair]]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", WORLDS)
def test_fast_gives_brutes_verdicts_and_acm(name, seed):
    ref = run(name, seed, "brute")
    got = run(name, seed, "fast")
    assert np.array_equal(got.samples, ref.samples), "both methods must judge the same configurations"
    assert np.array_equal(got.pairs, ref.pairs)
    assert differences(got, ref) == []
    assert got.acm().digest() == ref.acm().digest()
    assert got.acm().reasons == ref.acm().reasons
    assert np.array_equal(got.default_hit, ref.default_hit)


@pytest.mark.parametrize("name", WORLDS)
def test_fast_does_less_narrowphase_work(name):
    ref = run(name, 0, "brute")
    got = run(name, 0, "fast")
    assert got.stats["method"] == "fast" and ref.stats["method"] == "brute"
    if ref.stats["narrowphase_calls"] >= 1000:
        assert got.stats["narrowphase_calls"] < ref.stats["narrowphase_calls"]


def test_far_apart_bodies_cost_fast_no_narrowphase_at_all():
    """The swept-box idea: two arms 3 m apart never need a single narrowphase call.

    Amended 2026-11-23 (spec change, Zach): "We are not interested in two arm to arm collision ... any
    kinda like grounded links we should check against, but not things that change." So a moving link
    of one robot against a moving link of another is left to runtime (Checked, never sampled); against
    a grounded body (a base, the scene) it is judged like any pair, here Never by its swept box."""
    got = run("two_planar_arms", 0, "fast")
    ref = run("two_planar_arms", 0, "brute")
    assert ref.stats["narrowphase_calls"] >= 3 * got.stats["narrowphase_calls"]
    names = got.body_names
    runtime = got.independent
    assert runtime is not None and runtime.any()
    for k, ((i, j), verdict) in enumerate(zip(got.pairs.tolist(), got.verdict, strict=True)):
        a, b = names[i], names[j]
        if a.startswith("far_") != b.startswith("far_") and "floor" not in (a, b):
            assert verdict == ("Checked" if runtime[k] else "Never"), (a, b)
    assert got.stats.get("pairs_pruned_by_swept_boxes", 0) > 0


def test_the_comparison_can_fail():
    """A ruler that cannot go red proves nothing: flip one verdict and it must be caught; change the
    evidence (a 5 cm safety margin) and the verdicts must move."""
    ref = run("two_planar_arms", 0, "brute")
    flipped = list(ref.verdict)
    k = flipped.index("Never")
    flipped[k] = "Checked"
    broken = CollisionAnalysis(**{**ref.__dict__, "verdict": tuple(flipped)})
    assert len(differences(broken, ref)) == 1
    assert broken.acm().digest() != ref.acm().digest()
    padded = run("two_planar_arms", 0, "brute", margin=0.05)
    assert differences(padded, ref) != []


def test_acm_is_the_verdicts():
    result = run("planar_arm_scene", 0, "fast")
    acm = result.acm()
    for (a, b), verdict in result.verdict_map().items():
        assert acm.is_allowed(a, b) == (verdict != "Checked"), (a, b, verdict)
        assert acm.reason(a, b) == (None if verdict == "Checked" else verdict)
    assert set(result.verdict) <= set(VERDICTS)


def test_known_geometry():
    """Facts readable off the layout, independent of either method."""
    r = run("planar_arm_scene", 0, "brute")
    assert r.verdict_of("arm_base", "arm_link1") == "Adjacent"
    assert r.verdict_of("arm_base", "table") == "Default"  # the base stands on it
    assert r.verdict_of("arm_link1", "crate") == "Never"  # 3.5 m away
    assert r.verdict_of("arm_link3", "post") == "Checked"  # the tip can swing into it
    assert r.verdict_of("arm_link1", "arm_link3") == "Checked"  # folding back


def test_save_and_load_round_trip(tmp_path):
    result = run("planar_arm_scene", 0, "fast")
    back = CollisionAnalysis.load(result.save(tmp_path / "r"))
    assert back.verdict == result.verdict and back.acm().digest() == result.acm().digest()
    assert np.array_equal(back.samples, result.samples)
