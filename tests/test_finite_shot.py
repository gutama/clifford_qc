"""Measured-only estimator transport, conditional sector shifts and CS guards."""
from dataclasses import replace
import gzip

import numpy as np
import pytest

from benchmarks.run_sampled_ratio import JointShotSimulator
from benchmarks.run_finite_shot_framework import encode_groups, summarize
from clifford_qc.dense_reference import to_matrix
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import (FiniteShotPolicy, PrecisionAcquisitionConfig,
                                   SectorAssumption, anytime_pencil_interval,
                                   partitioned_pencil, trimmed_gaussian_posterior)
from clifford_qc.subspace.sampled import SampledProjectedProvider
from clifford_qc.workflows import run_workflow


def fixture(*, conserving=False, draw=None):
    state = np.array([0, 0.6, 0.8j, 0], complex) if conserving else np.array([1, 0, 0, 0], complex)
    if conserving:
        h = MV.from_terms(2, {"ZI": .5, "IZ": -.2, "XX": .3, "YY": .3})
        a = MV.from_terms(2, {"XX": .5, "YY": .5})
    else:
        h = MV.from_terms(2, {"ZI": .5, "XI": .3, "IZ": .1, "XX": .2, "YY": -.1})
        a = MV.from_terms(2, {"XI": 1., "IZ": .2})
    ref = PreparedSampledReference(2, "finite-shot-test", draw or JointShotSimulator(state, 2).draw)
    provider = SampledProjectedProvider(ref, h, [("I", MV.scalar(2, 1)), ("A", a)], block_size=2)
    vectors = np.column_stack([to_matrix(provider.bank.generator(i).mv)@state for i in range(2)])
    frame, _ = np.linalg.qr(vectors)
    truth = np.linalg.eigvalsh(frame.conj().T@to_matrix(h)@frame)[0]
    return provider, truth


def forbidden(*args, **kwargs):
    pytest.fail("exact oracle or unexpected sampling call")


def config(policy, **kwargs):
    return replace(PrecisionAcquisitionConfig(800, (2000, 4000), 10.,
                       bootstrap_replicates=6, estimation=policy), **kwargs)


@pytest.mark.parametrize("policy", [FiniteShotPolicy("raw"), FiniteShotPolicy("repair"),
    FiniteShotPolicy("rotation", angle=.05), FiniteShotPolicy("repair_rotation", angle=.05),
    FiniteShotPolicy("ratio", ratio_error_budget=10.)])
def test_nonlinear_point_matches_direct_replay(policy, monkeypatch):
    if policy.method == "ratio":
        pytest.importorskip("scipy")
    p, truth = fixture()
    monkeypatch.setattr(p.bank, "matrices", forbidden)
    monkeypatch.setattr(p.session, "exact_matrices", forbidden)
    monkeypatch.setattr("clifford_qc.states.ket_density", forbidden)
    opts = {} if policy.method == "ratio" else {"tau_s": .001}
    run = p.acquire_precision(config(policy), seed=1729, solve_options=opts)
    assert run.status == "target_met", (run.error, run.looks)
    acquired = run.acquisition
    assert acquired.interval.evidence == "heuristic"
    assert acquired.energy == pytest.approx(truth, abs=.3)
    assert run.bootstrap_solve_attempts == 6*len(run.looks)
    assert run.confirmed_shots == 800*len(p.plan.settings)+2000
    cache = p.session.new_cache()
    for observation in run.observations:
        cache.add_batch(observation.batch)
    independent = p.session.solve(cache, **policy.solver_options(opts))
    assert independent.ground_energy == pytest.approx(acquired.energy, abs=1e-10)
    assert acquired.schedule["uncertainty_policy"].endswith("heuristic")


def test_conditional_sector_correction_and_workflow_report(monkeypatch):
    p, truth = fixture(conserving=True)
    monkeypatch.setattr(p.session, "exact_matrices", forbidden)
    monkeypatch.setattr("clifford_qc.subspace.symmetry_shifts._reference_density", forbidden)
    policy = FiniteShotPolicy("raw", sector=SectorAssumption(1), confidence_delta=.05)
    doc = run_workflow(p, path="sampled_precision", problem="number sector", unit="Ha",
                       precision_config=config(policy), seed=7, solve_options={"tau_s": .001}).as_dict()
    out = doc["outcome"]
    assert out["status"] == "target_met", out["method_details"]
    details = out["method_details"]
    assert details["schedule"]["sector_control_variates"]["status"] == "conditional_on_preparation_sector"
    assert details["schedule"]["sector_control_variates"]["reference_identity"] == p.reference_identity
    assert out["energies"][0] == details["reported_root_estimate"]
    assert out["energies"][0] == pytest.approx(truth, abs=.3)
    assert out["uncertainty"]["energy_interval"]["evidence"] == "heuristic"
    assert not out["uncertainty"]["certified"]
    assert details["control_variate"]["raw_energy"] == details["uncorrected_energies"][0]
    # The corrected root keeps its index; uncorrected roots are never mixed in.
    assert len(out["energies"]) == len(details["uncorrected_energies"])
    assert all(e is None for i, e in enumerate(out["energies"]) if i != out["uncertainty"]["root"])


def test_sector_control_variates_require_the_raw_estimator():
    for method, extra in (("repair", {}), ("rotation", {"angle": .05}),
                          ("repair_rotation", {"angle": .05}),
                          ("ratio", {"ratio_error_budget": 1.})):
        with pytest.raises(ValueError, match="raw estimator"):
            FiniteShotPolicy(method, sector=SectorAssumption(1), **extra)


def test_excited_root_keeps_the_energies_index_contract():
    p, _ = fixture()
    doc = run_workflow(p, path="sampled_precision", problem="excited root", unit="Ha",
                       precision_config=config(FiniteShotPolicy("repair"), root=1), seed=7,
                       solve_options={"tau_s": .001}).as_dict()
    out = doc["outcome"]
    root = out["uncertainty"]["root"]
    assert root == 1
    assert out["energies"] == out["method_details"]["uncorrected_energies"]
    assert out["energies"][root] == out["method_details"]["reported_root_estimate"]
    assert out["energies"][0] <= out["energies"][root]


@pytest.mark.parametrize("target, expected", [(10., [2000, 4000]), (1e-9, [1000, 2000])])
def test_unresolved_rank_without_margin_functional_is_measured_uniformly(monkeypatch, target, expected):
    """As in acquire_ritz: half of each round (all once the SE passes) goes to an
    unresolved rank, uniformly when rank_margin returns no functional."""
    import clifford_qc.subspace.finite_shot as fs

    p, _ = fixture()
    unresolved = {"required_rank": 2, "live_rank": 1, "resolved": False, "comparisons": [],
                  "lower_margin": None, "weakest": None, "evidence": "heuristic"}
    monkeypatch.setattr(fs, "rank_margin", lambda *args, **kwargs: (dict(unresolved), None))
    uniform = []
    real_uniform = fs.uniform_group_plan
    monkeypatch.setattr(fs, "uniform_group_plan",
                        lambda groups, count: uniform.append(count) or real_uniform(groups, count))
    run = p.acquire_precision(config(FiniteShotPolicy("repair"), target_std_error=target), seed=19,
                              solve_options={"tau_s": .001})
    assert run.status == "schedule_exhausted"
    assert [look["next_rank_budget"] for look in run.looks[:-1]] == expected
    assert all(count in uniform for count in expected)
    assert run.confirmed_shots == 800*len(p.plan.settings)+6000


def test_sector_violation_and_policy_incompatibility_refuse_before_shots():
    p, _ = fixture(draw=forbidden)
    with pytest.raises(ValueError, match="not preserved"):
        p.acquire_precision(config(FiniteShotPolicy(sector=SectorAssumption(1))), seed=1)
    with pytest.raises(ValueError, match="nondefault overlap"):
        p.acquire_precision(config(FiniteShotPolicy("ratio", ratio_error_budget=1.)),
                            seed=1, solve_options={"tau_s": .1})
    with pytest.raises(ValueError, match="bootstrap_replicates"):
        p.acquire_precision(config(FiniteShotPolicy("repair"), bootstrap_replicates=None), seed=1)
    with pytest.raises(ValueError, match="rotation"):
        FiniteShotPolicy(angle=.1)


def test_anytime_full_span_bound_contains_exact_and_refuses_unresolved_overlap():
    p, truth = fixture()
    observations = p.reference.sample(p.plan.settings, 100000, seed=41)
    cache = p.reconstruct(observations).cache
    ci = anytime_pencil_interval(p.session, cache, delta=.05)
    assert ci["status"] == "bounded"
    assert ci["interval"]["lower"] <= truth <= ci["interval"]["upper"]
    tiny = p.reconstruct(p.reference.sample(p.plan.settings, 1, seed=41)).cache
    assert anytime_pencil_interval(p.session, tiny)["interval"] is None


def test_confidence_guard_never_promotes_small_bootstrap_alone():
    p, _ = fixture()
    policy = FiniteShotPolicy("repair", confidence_delta=.05, confidence_half_width=1e-10)
    run = p.acquire_precision(config(policy), seed=19, solve_options={"tau_s": .001})
    assert run.status == "schedule_exhausted"
    assert run.confirmed_shots == 800*len(p.plan.settings)+6000
    assert all(not look["confidence_width_passed"] for look in run.looks)
    assert run.looks[0]["next_confidence_budget"] == 1000
    assert run.looks[1]["next_confidence_budget"] == 4000


def test_bootstrap_failure_never_passes_stop_and_preserves_cost(monkeypatch):
    p, _ = fixture()
    solve = p.session.solve
    def selective_fail(cache, **options):
        if cache.total_shots and calls[0] % 2 == 1:
            calls[0] += 1
            raise ValueError("failed replica")
        calls[0] += 1
        return solve(cache, **options)
    calls = [0]
    monkeypatch.setattr(p.session, "solve", selective_fail)
    run = p.acquire_precision(config(FiniteShotPolicy("repair")), seed=19)
    assert run.status == "schedule_exhausted"
    assert run.confirmed_shots == 800*len(p.plan.settings)+6000
    assert run.bootstrap_solve_attempts == 3
    assert all("bootstrap_failure" in look for look in run.looks)
    assert run.acquisition.interval is None


def test_fixed_data_partition_and_posterior_comparators():
    p, truth = fixture()
    cache = p.reconstruct(p.reference.sample(p.plan.settings, 10000, seed=81)).cache
    full = partitioned_pencil(p.session, cache, [(0, 1)])
    split = partitioned_pencil(p.session, cache, [(0,), (1,)])
    assert full["energy"] == pytest.approx(p.session.solve(cache).ground_energy)
    assert split["energy"] >= full["energy"]-1e-10
    with pytest.raises(ValueError, match="cover"):
        partitioned_pencil(p.session, cache, [(0,)])
    posterior = trimmed_gaussian_posterior(p.session, cache, draws=32, seed=8)
    assert posterior["status"] == "completed"
    assert posterior["accepted"]+sum(posterior["rejections"].values()) == 32
    assert posterior["posterior_interval"]["median"] == pytest.approx(truth, abs=.1)
    assert posterior == trimmed_gaussian_posterior(p.session, cache, draws=32, seed=8)
    assert posterior["additional_shots"] == split["additional_shots"] == 0


def test_posterior_abstains_if_no_positive_overlap(monkeypatch):
    p, _ = fixture()
    cache = p.reconstruct(p.reference.sample(p.plan.settings, 200, seed=81)).cache
    monkeypatch.setattr(p.session, "matrices", lambda cache: (-np.eye(2), np.eye(2)))
    monkeypatch.setattr(p.session, "entry_covariance", lambda cache: np.zeros((8, 8)))
    result = trimmed_gaussian_posterior(p.session, cache, draws=12, minimum_accepted=2)
    assert result["status"] == "insufficient_accepted_draws"
    assert result["posterior_interval"] is None
    assert result["rejections"]["nonpositive_overlap"] == 12


def test_comparison_receipt_retains_histograms_and_unconditional_denominators():
    import json
    p, _ = fixture()
    cache = p.reconstruct(p.reference.sample(p.plan.settings, 17, seed=13)).cache
    rows = json.loads(json.dumps(encode_groups(cache), allow_nan=False))
    assert sum(row["shots"] for row in rows) == cache.total_shots
    assert all(sum(row["hist"].values()) == row["shots"] for row in rows)
    task = {"system": "fixture", "shot_budget": 17}
    good = {"estimator": "raw", "status": "ok", "ground_error_mHa": 1.,
            "below_ground": False, "bootstrap": {"span_coverage": {"0.68": True, "0.95": True}}}
    bad = {"estimator": "raw", "status": "failed", "bootstrap": None}
    summary = summarize([{"task": task, "arms": [good]}, {"task": task, "arms": [bad]}])[0]
    assert summary["failed"] == 1
    assert summary["span_coverage_all_cells"] == {"0.68": .5, "0.95": .5}


def test_record_writes_are_whole_or_absent_and_never_overwrite(tmp_path, monkeypatch):
    from benchmarks import run_finite_shot_framework as runner

    output = tmp_path/"cell.json.gz"
    runner.write_record(output, {"a": 1})
    assert runner.load_record(output) == {"a": 1}
    with pytest.raises(FileExistsError):
        runner.write_record(output, {"a": 2})
    assert runner.load_record(output) == {"a": 1}

    def interrupt(descriptor):
        raise KeyboardInterrupt
    interrupted = tmp_path/"interrupted.json.gz"
    monkeypatch.setattr(runner.os, "fsync", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.write_record(interrupted, {"a": 3})
    assert not interrupted.exists()
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("content", [b"", gzip.compress(b'{"task": "complete"}', mtime=0)[:-6]])
def test_resume_reports_an_unreadable_record(tmp_path, content):
    from benchmarks import run_finite_shot_framework as runner

    path = tmp_path/"cell.json.gz"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="cannot resume from unreadable record"):
        runner.load_record(path)


def test_source_guard_covers_every_imported_benchmark_module():
    from benchmarks import run_finite_shot_framework as runner

    files = runner.scientific_files()
    for path in ("benchmarks/run_finite_shot_framework.py", "benchmarks/run_prd_case_finite_shot.py",
                 "benchmarks/run_prd_case_paper_suite.py", "benchmarks/run_preconditioned_expansion.py",
                 *runner.CONFIG_FILES):
        assert path in files
    assert not any(path.startswith("clifford_qc/") for path in files)
