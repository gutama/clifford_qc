"""Stretched H2O: plain-QWC naive baseline against the covariance-aware endpoint.

One frozen seven-direction PRD bank (stretched H2O, 10 qubits), ideal joint
shots, no readout or gate noise and no calibration. Each family draws one
complete-bank pilot on the current k=2 graph-state settings and freezes the
raw pilot Ritz direction. Two endpoints then measure that same direction on
fresh, independent shots at the same total budget per arm, the shared pilot
included: the current covariance-aware endpoint (``acquire_readout_ritz`` with
``direct="raw"``, protected allocation on assigned coefficients) and plain QWC
with uniform shots and assigned reading. Both use the same Hoeffding rectangle
and quotient rule. Exact quantities are assessment only: nothing exact enters
planning, selection or estimation.

Default is a dry run; ``--execute`` requires committed, unchanged sources and
the declared numerical environment.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_finite_shot_framework as framework
from benchmarks import run_prd_case_finite_shot as prd
from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.measurement.calibrated_readout import (
    MAX_SPLIT_WORDS, assigned_readout_estimates, readout_moments, split_capacity,
)
from clifford_qc.measurement.ratio import uniform_setting_plan
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import JointRiskPolicy, acquire_readout_ritz
from clifford_qc.subspace.pencil import _HermitianLayout
from clifford_qc.subspace.sampled import SampledProjectedProvider

DECL = "docs/restart/h2o_naive_baseline_declaration.json"
SCHEMA = "clifford_qc.h2o_naive_baseline_results.v1"
SYSTEM = {}


def declaration(path=DECL):
    return json.loads((ROOT/path).read_text())


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_identity(d):
    from benchmarks.ci_gates import dependencies

    files = set(dependencies(ROOT, [["benchmarks/run_h2o_naive_baseline.py"]]))
    files |= {DECL, *framework.CONFIG_FILES}
    files = sorted(f for f in files if not f.startswith("clifford_qc/"))
    if git("status", "--porcelain", "--untracked-files=all", "--", "clifford_qc", *files):
        raise ValueError("execute only committed, unchanged scientific sources")
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "threads": 1}
    if env != d["environment"] or any(os.environ.get(k) != "1" for k in
                                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError(f"numerical environment mismatch: {env}")
    return {"commit": git("rev-parse", "HEAD"), "package_tree": git("rev-parse", "HEAD:clifford_qc"),
            "environment": env,
            "sha256": {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}}


def seed(d, replica, stream):
    return int(np.random.SeedSequence([d["seed_root"], replica, stream]).generate_state(1, np.uint64)[0])


def encode(a):
    a = np.asarray(a)
    return np.stack((a.real, a.imag), axis=-1).tolist()


def _exact_entry_means(provider, simulator):
    """Exact S/H coordinates from the sampled device's own outcome tables.

    Precondition only: checks that the dense reference the simulator samples
    is the state of the exact bank. Never used by inference.
    """
    n = provider.bank.n
    outcomes = np.arange(1 << n)
    bits = ((outcomes[:, None] >> (n-1-np.arange(n))[None, :]) & 1).astype(float)
    z = 1.-2.*bits
    words = {}
    for setting in provider.plan.settings:
        probabilities = simulator.probabilities(setting)
        for code in setting.assigned_word_codes:
            sign, positions = setting.readouts[code]
            words[code] = float(sign*(probabilities@np.prod(z[:, list(positions)], axis=1)))
    means = [f.constant+sum(c*words[w] for w, c in f.coefficients.items())
             for f in provider.session.entry_functionals()]
    m = len(provider.session.indices)
    layout = _HermitianLayout(m)
    k = m*m
    return layout.matrix(np.array(means[:k])), layout.matrix(np.array(means[k:]))


def build(d):
    """Frozen PRD bank, exact assessment matrices and the two sampled providers."""
    system = d["system"]["id"]
    manifest = prd.suite.load_manifest(prd.DEFAULT_CONFIG)
    frozen = prd.load_frozen_bases(prd.DEFAULT_CONFIG, manifest)
    context = prd._prepare_system(system, manifest, frozen)
    declared = frozen["systems"][system]
    bank = context["session"].bank
    S_exact, H_exact = context["session"].exact_matrices()
    n = int(declared["n_qubits"])
    occupied = set(declared["reference_occupied"])
    index = int("".join("1" if q in occupied else "0" for q in range(n)), 2)
    state = np.zeros(1 << n, complex)
    state[index] = 1.
    simulator = JointShotSimulator(state, n)
    reference = PreparedSampledReference(n, f"{system}-hf-ideal-v1", simulator.draw,
                                         spin_ordering=declared["spin_ordering"])
    generators = [bank.generator(i) for i in range(len(bank))]
    providers, meta = {}, {}
    for name, arm in d["providers"].items():
        provider = SampledProjectedProvider(reference, bank.hamiltonian, generators,
                                            block_size=arm["block_size"], grouping=arm["grouping"],
                                            method=arm["method"])
        S, H = _exact_entry_means(provider, simulator)
        words, readers = split_capacity(provider.plan.settings, provider.session.entry_functionals())
        providers[name] = provider
        meta[name] = {"settings": len(provider.plan.settings), "words": len(provider.session.words),
                      "split_capacity": {"active_words": words, "alternate_readers": readers,
                                         "max_split_words": MAX_SPLIT_WORDS},
                      "circuit_identity": provider.circuit_identity,
                      "reference_identity": provider.reference_identity,
                      "sampling_defect": float(max(np.max(np.abs(S-S_exact)), np.max(np.abs(H-H_exact))))}
        if meta[name]["sampling_defect"] > 1e-9:
            raise AssertionError(f"{name}: sampled reference does not reproduce the exact bank")
    root = float(context["exact_packet_energy"])
    if abs(root-d["system"]["exact_bank_root"]) > 1e-7:
        raise AssertionError("frozen bank root changed")
    record = {"id": system, "n_qubits": n, "directions": len(bank),
              "labels": [g.label for g in generators], "basis_sha256": context["basis_sha256"],
              "exact_bank_root": root, "exact_ground": float(context["exact_energy"]),
              "exact_overlap": encode(S_exact), "exact_hamiltonian": encode(H_exact),
              "hf_index": index, "providers": meta}
    return {"providers": providers, "S": S_exact, "H": H_exact, "record": record}


def quotient(S, H, coefficients):
    c = np.asarray(coefficients)
    return float((c.conj()@H@c).real/(c.conj()@S@c).real)


def span_root(S, H, frame):
    F = np.asarray(frame)
    s, h = F.conj().T@S@F, F.conj().T@H@F
    w, v = np.linalg.eigh((s+s.conj().T)/2)
    if w[0] <= 1e-12:
        raise ValueError("selected span lost rank")
    X = v/np.sqrt(w)
    return float(np.linalg.eigvalsh(X.conj().T@h@X)[0].real)


def plan_record(plan):
    if plan is None:
        return None
    return {"identity": plan.identity, "circuit_identity": plan.circuit_identity, "counts": list(plan.counts),
            "prior_seeds": list(plan.prior_seeds), "prior_observations": list(plan.prior_observations),
            "prior_shots": plan.prior_shots, "allocation": plan.allocation,
            "split_identity": plan.split.identity, "split_variables": plan.split.variables,
            "delta": plan.delta, "confidence_bound": plan.confidence_bound}


def eval_record(ev):
    if ev is None:
        return None
    return {"plan_identity": ev.plan_identity, "observation_identity": ev.observation_identity,
            "seed": ev.seed, "shots": ev.shots, "prior_shots": ev.prior_shots,
            "means": ev.means.tolist(), "shot_covariance": ev.shot_covariance.tolist(),
            "intervals": ev.intervals.tolist(), "shot_radii": ev.shot_radii.tolist(),
            "scope": ev.scope}


def endpoint_from(ev, shift, floor, z):
    """The quotient rule of ``evaluate_readout_endpoint``, on given estimates."""
    r, s = (float(x) for x in ev.means)
    ri, si = tuple(ev.intervals[0]), tuple(ev.intervals[1])
    raw = float(shift+r/s) if s != 0 else None
    if s-z*math.sqrt(max(0., float(ev.covariance[1, 1]))) > floor or si[0] > floor:
        bounded = si[0] > floor
        corners = [shift+x/y for x in ri for y in si] if bounded else []
        g = np.array([1/s, -r/s**2])
        return {"status": "resolved" if bounded else "point_only", "estimate": raw,
                "interval": [float(min(corners)), float(max(corners))] if bounded else None,
                "shot_variance": max(0., float(g@ev.shot_covariance@g)), "denominator": s,
                "denominator_interval": list(si), "shift": float(shift)}
    return {"status": "denominator_unresolved", "estimate": None, "interval": None,
            "shot_variance": None, "denominator": s, "denominator_interval": list(si),
            "shift": float(shift), "raw_ratio": raw}


def naive_endpoint(d, provider, direction, budget, stream_seed):
    """Plain QWC, uniform shots over every setting, assigned reading."""
    settings = provider.plan.settings
    counts = uniform_setting_plan(settings, budget, minimum=d["minimum_shots"])
    observations = provider.reference.sample(settings, counts, seed=stream_seed)
    moments = readout_moments(settings, observations, None, include_overlaps=False)
    ev = assigned_readout_estimates(moments, (direction.residual, direction.denominator), delta=d["delta"])
    end = endpoint_from(ev, direction.shift, d["denominator_floor"], d["z"])
    return {"counts": list(counts), "circuit_identity": provider.circuit_identity,
            "evaluation": eval_record(ev), "endpoint": end, "shots": int(sum(counts))}


def evaluate(task):
    d, replica = task
    current, naive = SYSTEM["providers"]["current"], SYSTEM["providers"]["naive"]
    S, H = SYSTEM["S"], SYSTEM["H"]
    root = SYSTEM["record"]["exact_bank_root"]
    budget = d["budget_per_arm"]
    streams = {name: seed(d, replica, stream) for name, stream in d["streams"].items()}
    run = acquire_readout_ritz(
        current, None, budget, pilot_seed=streams["pilot"], validation_seed=streams["validation_unused"],
        endpoint_seed=streams["covariance_endpoint"], joint_risk=JointRiskPolicy(*d["joint_risk"]),
        solver_options=d["solver"], direct="raw", split=False, endpoint_allocation="protected",
        validation_allocation="protected", range_fraction=d["range_fraction"], minimum=d["minimum_shots"],
        pilot_fraction=d["pilot_fraction"], delta=d["delta"], denominator_floor=d["denominator_floor"],
        z=d["z"], recenter=True, confidence_bound="hoeffding", bias_weight=0.)
    pp = run.pilot_pencil
    pilot_shots = pp.evaluation.shots
    candidates = []
    for c in run.family.candidates:
        candidates.append({"label": c.label, "identity": c.identity, "coefficients": encode(c.coefficients),
                           "frame": encode(c.frame), "rank": int(c.frame.shape[1]), "shift": float(c.shift),
                           "exact_fixed_quotient": quotient(S, H, c.coefficients),
                           "exact_selected_root": span_root(S, H, c.frame)})
    row = {"replica": replica, "streams": streams, "status": run.status,
           "pilot": {"seed": pp.evaluation.seed, "observation_identity": pp.evaluation.observation_identity,
                     "shots": pilot_shots, "rank": pp.point.effective_rank if pp.point else 0,
                     "energy": pp.point.ground_energy if pp.point else None},
           "family_identity": run.family.identity, "candidates": candidates,
           "unavailable": [list(x) for x in run.family.unavailable],
           "selected": run.selected.label if run.selected else None, "arms": {}}
    end = asdict(run.endpoint) if run.endpoint else None
    row["arms"]["covariance_endpoint"] = {
        "plan": plan_record(run.endpoint_plan), "evaluation": eval_record(run.evaluation), "endpoint": end,
        "total_shots": run.total_shots}
    if run.selected is None:
        row["arms"]["naive_qwc_uniform"] = {"plan": None, "evaluation": None, "endpoint": None,
                                            "total_shots": pilot_shots}
    else:
        if run.endpoint.shift != run.selected.shift:
            raise AssertionError("direct endpoint must keep the pilot shift")
        out = naive_endpoint(d, naive, run.selected, budget-pilot_shots, streams["naive_endpoint"])
        row["arms"]["naive_qwc_uniform"] = {**out, "total_shots": pilot_shots+out["shots"]}
    row["actual_shots"] = pilot_shots+sum(
        (a["evaluation"] or {}).get("shots", 0) for a in row["arms"].values())
    return row


def median(values):
    return float(np.median(values)) if len(values) else None


def quantile(values, q):
    return float(np.quantile(values, q)) if len(values) else None


def sign_test(wins, losses):
    """Exact two-sided binomial sign test, ties dropped."""
    n = wins+losses
    if not n:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k+1))/2**n
    return min(1., 2*tail)


def arm_values(row, arm, root):
    chosen = next((c for c in row["candidates"] if c["label"] == row["selected"]), None)
    a = row["arms"][arm]
    e = a["endpoint"]
    target = None if chosen is None else chosen["exact_fixed_quotient"]
    estimate = None if not e or e.get("estimate") is None else e["estimate"]
    out = {"target": target, "estimate": estimate, "status": None if not e else e["status"],
           "interval": None if not e else e.get("interval"),
           "se": None if not e or e.get("shot_variance") is None else math.sqrt(e["shot_variance"])}
    out["endpoint_error"] = None if estimate is None else 1000*(estimate-target)
    out["bank_error"] = None if estimate is None else 1000*(estimate-root)
    out["width"] = None if out["interval"] is None else 1000*(out["interval"][1]-out["interval"][0])
    out["covered"] = None if out["interval"] is None else out["interval"][0] <= target <= out["interval"][1]
    return out


def summarize(rows, system, d):
    root, ground = system["exact_bank_root"], system["exact_ground"]
    tol = d["tolerance_mHa"]
    n = len(rows)
    selection = []
    for r in rows:
        chosen = next((c for c in r["candidates"] if c["label"] == r["selected"]), None)
        selection.append(None if chosen is None else 1000*(chosen["exact_fixed_quotient"]-root))
    joint = [1000*(c["exact_fixed_quotient"]-root) for r in rows for c in r["candidates"] if c["label"] == "joint"]
    best = [min(1000*(c["exact_fixed_quotient"]-root) for c in r["candidates"]) for r in rows if r["candidates"]]
    pilot = [1000*(r["pilot"]["energy"]-root) for r in rows if r["pilot"]["energy"] is not None]
    out = {"families": n, "exact_bank_root": root, "exact_ground": ground,
           "selection": {"available": sum(s is not None for s in selection),
                         "median_mHa": median([s for s in selection if s is not None]),
                         "p90_mHa": quantile([s for s in selection if s is not None], .9),
                         "within_tolerance": sum(s is not None and s <= tol for s in selection),
                         "max_mHa": max((s for s in selection if s is not None), default=None)},
           "pilot_point": {"median_abs_mHa": median([abs(x) for x in pilot]),
                           "below_exact_ground": sum(r["pilot"]["energy"] < ground-1e-9 for r in rows
                                                     if r["pilot"]["energy"] is not None)},
           "rescue_headroom": {"joint_available": len(joint), "joint_median_mHa": median(joint),
                               "joint_within_tolerance": sum(x <= tol for x in joint),
                               "best_candidate_median_mHa": median(best),
                               "best_candidate_within_tolerance": sum(x <= tol for x in best)},
           "arms": {}}
    values = {arm: [arm_values(r, arm, root) for r in rows] for arm in d["arms"]}
    for arm, v in values.items():
        pts = [x for x in v if x["estimate"] is not None]
        bounded = [x for x in pts if x["interval"] is not None]
        out["arms"][arm] = {
            "statuses": {**{s: sum(x["status"] == s for x in v) for s in
                            ("resolved", "point_only", "denominator_unresolved")},
                         "no_direction": sum(x["status"] is None for x in v)},
            "points": len(pts),
            "endpoint_median_abs_mHa": median([abs(x["endpoint_error"]) for x in pts]),
            "endpoint_p90_abs_mHa": quantile([abs(x["endpoint_error"]) for x in pts], .9),
            "endpoint_within_tolerance": sum(abs(x["endpoint_error"]) <= tol for x in pts),
            "endpoint_median_signed_mHa": median([x["endpoint_error"] for x in pts]),
            "bank_median_abs_mHa": median([abs(x["bank_error"]) for x in pts]),
            "bank_within_tolerance": sum(abs(x["bank_error"]) <= tol for x in pts),
            "below_exact_ground": sum(x["estimate"] < ground-1e-9 for x in pts),
            "bounded": len(bounded), "covered": sum(x["covered"] for x in bounded),
            "median_width_mHa": median([x["width"] for x in bounded]),
            "median_se_mHa": median([1000*x["se"] for x in pts if x["se"] is not None]),
            "total_shots": sorted({r["arms"][arm]["total_shots"] for r in rows})}
    a, b = values["covariance_endpoint"], values["naive_qwc_uniform"]
    pairs = [(x, y) for x, y in zip(a, b) if x["estimate"] is not None and y["estimate"] is not None]
    wins = sum(abs(x["endpoint_error"]) < abs(y["endpoint_error"]) for x, y in pairs)
    losses = sum(abs(x["endpoint_error"]) > abs(y["endpoint_error"]) for x, y in pairs)
    se = [y["se"]/x["se"] for x, y in pairs if x["se"] and y["se"]]
    widths = [y["width"]/x["width"] for x, y in pairs if x["width"] and y["width"]]
    out["paired"] = {"pairs": len(pairs), "covariance_better": wins, "naive_better": losses,
                     "sign_test_p": sign_test(wins, losses),
                     "median_se_ratio_naive_over_covariance": median(se),
                     "median_width_ratio_naive_over_covariance": median(widths)}
    out["decision"] = decide(out, d)
    return out


def decide(summary, d):
    """The declared rule; it only names the next screen."""
    need = d["decision"]["families_required"]
    tol = d["tolerance_mHa"]
    selection_ok = summary["selection"]["within_tolerance"] >= need
    endpoint_ok = max(a["endpoint_within_tolerance"] for a in summary["arms"].values()) >= need
    best = min(summary["arms"].items(), key=lambda kv: (-kv[1]["endpoint_within_tolerance"],
               kv[1]["endpoint_median_abs_mHa"] if kv[1]["endpoint_median_abs_mHa"] is not None else math.inf))
    width = best[1]["median_width_mHa"]
    if not selection_ok:
        outcome = "direction"
    elif not endpoint_ok:
        outcome = "measurement"
    elif width is None or width > 2*tol:
        outcome = "interval_width"
    else:
        outcome = "noise"
    return {"selection_adequate": selection_ok, "endpoint_adequate": endpoint_ok,
            "better_endpoint_arm": best[0], "better_arm_median_width_mHa": width,
            "outcome": outcome, "next": d["decision"]["next"][outcome]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)
    d = declaration()
    tasks = [(d, r) for r in range(d["replicas"])]
    print(json.dumps({"families": len(tasks), "arms": list(d["arms"]), "budget_per_arm": d["budget_per_arm"],
                      "execute": args.execute}), flush=True)
    if not args.execute:
        return 0
    source = source_identity(d)
    SYSTEM.update(build(d))
    print(json.dumps({"system": {k: v for k, v in SYSTEM["record"].items()
                                 if k not in ("exact_overlap", "exact_hamiltonian")}}), flush=True)
    rows = []
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate, tasks, chunksize=1):
            rows.append(row)
            print(f"{len(rows)}/{len(tasks)}", flush=True)
    rows.sort(key=lambda r: r["replica"])
    record = {"schema": SCHEMA, "source": source, "declaration": d, "system": SYSTEM["record"],
              "rows": rows, "summary": summarize(rows, SYSTEM["record"], d),
              "actual_shots": sum(r["actual_shots"] for r in rows)}
    framework.write_record(args.output, record)
    print(json.dumps(record["summary"], indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
