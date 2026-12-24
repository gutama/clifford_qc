"""The ZZ confirmatory declaration is consistent and its runner cannot start early."""
import copy
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import sccg_zz_confirmatory as conf  # noqa: E402


def fake(cohort, decl, gain, covered=0.95, pull=1.0):
    """Synthetic case in which the candidate's MSE is lower by about `gain` than every other arm."""
    n, rng = cohort["n_families"], np.random.default_rng(0)
    rows = {}
    for arm in ("sector/joint", "sector/none", "hf1/none", "sector/edge", "sector/oracle", "site/joint"):
        square = np.full(n, 1.0) if arm == "sector/joint" else 1.0 + gain * rng.uniform(0.9, 1.1, n)
        rows[arm] = [dict(family=i, draw=float(np.sqrt(s)), half_width=1.0, covered=i < covered * n,
                          pop_error=0.0, loss=0.0, shot=0.0, cal=0.0, mse=float(s)) for i, s in enumerate(square)]
    probe = [dict(family=i, error=[np.sqrt(pull)] * 28, register=[0.0] * 28, z_probe=[0.0] * 28,
                  probe=[1.0] * 28, probe_shots_only=[1.0] * 28) for i in range(n)]
    return dict(rows=rows, families=conf.families(cohort), joint_probe=probe)


def decide(decl, gain=1000.0, **kw):
    small = dict(decl, bootstrap_resamples=500)
    return conf.finalize(small, {k: conf.evaluate(fake(c, small, gain, **kw), c, small)
                                 for k, c in conf.cohorts(decl).items()})


def test_declared_families_are_unused_and_disjoint():
    decl = conf.load()
    conf.check_families(decl)
    bad = copy.deepcopy(decl)
    bad["primary"].update(family_start=4200, family_end=4279)
    with pytest.raises(ValueError, match="used families"):
        conf.check_families(bad)
    bad = copy.deepcopy(decl)
    bad["secondary"][0].update(family_start=5000, family_end=5079)
    with pytest.raises(ValueError, match="another cohort"):
        conf.check_families(bad)


def test_draft_and_changed_sources_are_refused():
    decl = conf.load()
    with pytest.raises(RuntimeError, match="reviewed and frozen"):
        conf.require_frozen(dict(decl, status="draft"))
    with pytest.raises(ValueError, match="differs"):
        conf.check_sources(dict(source_sha256={"benchmarks/sccg_zz_stress.py": "0" * 64}))


def test_every_gate_can_fail_and_secondaries_need_the_primary():
    decl = conf.load()
    good = decide(decl)
    assert good["primary_passed"] and all(v["claimed"] for v in good["secondary"].values())
    for kw, gate in ((dict(gain=0.05), "beats_every_comparator"), (dict(covered=0.8), "coverage"),
                     (dict(pull=1.5), "probe_calibration")):
        out = decide(decl, **kw)
        assert not out["primary_gates"][gate] and not out["primary_passed"]
        assert not any(v["claimed"] for v in out["secondary"].values())


def test_one_strong_comparator_blocks_the_claim():
    decl = conf.load()
    small = dict(decl, bootstrap_resamples=500)
    case = fake(decl["primary"], small, 1000.0)
    case["rows"]["hf1/none"] = case["rows"]["sector/joint"]
    out = conf.evaluate(case, decl["primary"], small)
    assert out["tests"]["sector/none"]["passes_all_ucls"] and not out["beats_all"] and out["p_value"] > 0.5


def test_committed_verdict_follows_from_the_family_rows():
    decl, results = conf.load(), {}
    for name, cohort in conf.cohorts(decl).items():
        part = json.loads(conf.part_path(name).read_bytes())
        assert part["declaration_sha256"] == conf.sha256(conf.DECLARATION)
        assert part["case"]["families"] == conf.families(cohort)
        results[name] = conf.evaluate(part["case"], cohort, decl)
    new, old = conf.finalize(decl, results), json.loads(conf.OUTPUT.read_bytes())
    assert new["primary_gates"] == old["primary_gates"] and new["primary_passed"] and old["primary_passed"]
    for name, claim in old["secondary"].items():
        assert new["secondary"][name] == pytest.approx(claim)
    for name, result in old["cohorts"].items():
        assert all(results[name]["coverage"][k]["hits"] == v["hits"] for k, v in result["coverage"].items())
        for arm, stats in result["tests"].items():
            assert results[name]["tests"][arm]["ucl975_bca"] == pytest.approx(stats["ucl975_bca"], rel=1e-6)
