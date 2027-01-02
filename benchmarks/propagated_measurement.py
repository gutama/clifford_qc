"""Held-out, equal-budget Hubbard dimer replay. Run with python -m benchmarks.propagated_measurement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from clifford_qc.measurement import (
    AssignmentBlock,
    PropagatedCovariance,
    calibrated_scores,
    compile_block_measurement_plan,
    plan_propagated_measurement,
    proportional_integer_counts,
    varsi_partition,
)
from clifford_qc.models.lattice import hubbard
from clifford_qc.propagation import TruncationPolicy
from clifford_qc.states import computational_probabilities, ket_density

BUDGET = 40000
OUTCOMES = tuple(f"{i:04b}" for i in range(16))
SEED = 42710


def channel(scale=1.0):
    """Guadalupe sites 0--3 with synthetic correlated pair flips."""
    data = json.loads((Path(__file__).parent / "configs/guadalupe_marginals.json").read_text())
    mats = []
    for q in range(4):
        a = scale * data["prob_meas1_prep0"][q]
        b = scale * data["prob_meas0_prep1"][q]
        mats.append(np.array([[1 - a, b], [a, 1 - b]]))
    blocks = []
    for q in (0, 2):
        product = np.kron(mats[q], mats[q + 1])
        blocks.append(AssignmentBlock((q, q + 1), 0.997 * product + 0.003 * product[::-1]))
    return blocks


def problem():
    model = hubbard(2)
    target = {c: v.real for c, v in model.hamiltonian.to_mv().terms.items() if c}
    # Spin-preserving orbital rotations separated by an interaction phase.
    u = model.reference
    for a, b in [(0.37, -0.24), (0.19, -0.31)]:
        u.rotor("XZYI", a).rotor("YZXI", -a).rotor("IXZY", b).rotor("IYZX", -b)
        u.rotor("ZZII", 0.28).rotor("IIZZ", 0.28)
    return u, target


def portfolio(prior, target, drift):
    candidates = []
    for k in (1, 4):
        groups = varsi_partition(4, sorted(target), k, target, prior).groups
        settings = compile_block_measurement_plan(
            4, sorted(target), k, groups=groups, method="graph_state"
        ).settings
        keep = [
            np.prod([0.9995 if len(q) == 1 else 0.985 for _, q in s.clifford.gates])
            for s in settings
        ]
        plan = plan_propagated_measurement(
            prior,
            settings,
            target,
            channel(),
            BUDGET,
            survival=keep,
            min_calibration=2000,
            drift_modes=drift,
        )
        candidates.append((plan, settings, keep))
    return candidates


def designs(program, target):
    samples = np.random.default_rng(SEED).binomial(1, 0.025, 4096).tolist()
    prior = PropagatedCovariance(program, samples, policy=TruncationPolicy(max_terms=8))
    drift = [tuple((hi.matrix - lo.matrix) / 2 for hi, lo in zip(channel(1.15), channel(0.85)))]
    candidates = portfolio(prior, target, drift)
    refined = PropagatedCovariance(
        program, samples, policy=TruncationPolicy(max_terms=8), refinement_limit=32, tolerance=0.05
    )
    expanded = portfolio(refined, target, drift)
    best_index = min(range(len(expanded)), key=lambda i: expanded[i][0].objective)
    best, refined_settings, refined_keep = expanded[best_index]
    winner = min(range(len(candidates)), key=lambda i: candidates[i][0].objective)
    plan, settings, keep = candidates[winner]
    other, other_settings, other_keep = candidates[1 - winner]
    schedules = {}
    for name, weights in [
        ("uniform", np.ones(len(settings))),
        ("L1", [sum(abs(target[c]) for c in s.assigned_word_codes) for s in settings]),
    ]:
        counts = proportional_integer_counts(weights, BUDGET - plan.calibration_shots)
        schedules[name] = (plan.calibration_shots, tuple(map(int, counts)))
    for name, trial in [
        ("exact propagation", PropagatedCovariance(program, samples)),
        ("unprotected", prior),
        ("truncated", prior),
    ]:
        chosen = plan_propagated_measurement(
            trial,
            settings,
            target,
            channel(),
            BUDGET,
            protect=name != "unprotected",
            survival=keep,
            min_calibration=2000,
            drift_modes=drift,
        )
        schedules[name] = chosen.calibration_shots, chosen.counts
    schedules["rejected grouping"] = other.calibration_shots, other.counts
    schedules["refined"] = best.calibration_shots, best.counts
    uniform = proportional_integer_counts(
        np.ones(len(refined_settings)), BUDGET - best.calibration_shots
    )
    schedules["uniform refined grouping"] = best.calibration_shots, tuple(map(int, uniform))
    diagnostic = dict(
        refined_state=best.state_variance,
        refined_device=best.measurement_variance,
        refined_calibration=best.calibration_variance,
        refined_drift=best.drift_variance,
        refined_block_size=(1, 4)[best_index],
        refined_objectives=[x[0].objective for x in expanded],
        refined_retries=refined.retries,
        refined_above_tolerance=refined.above_tolerance,
        refined_peak_terms=refined.peak_terms,
        refined_max_mean_drop=max(f.mean.propagation for f in best.forecasts),
        selected_block_size=(1, 4)[winner],
        candidate_objectives=[x[0].objective for x in candidates],
        propagated_words=prior.propagated_words,
        peak_terms=prior.peak_terms,
        propagation_radii=[f.mean.propagation for f in plan.forecasts],
        sampling_radii=[f.mean.sampling for f in plan.forecasts],
        state=plan.state_variance,
        device=plan.measurement_variance,
        calibration=plan.calibration_variance,
        drift=plan.drift_variance,
    )
    alternatives = {
        "rejected grouping": (other_settings, other_keep),
        "refined": (refined_settings, refined_keep),
        "uniform refined grouping": (refined_settings, refined_keep),
    }
    return settings, keep, schedules, diagnostic, alternatives


def truth(program, target, settings, keep, scale):
    # Independent forward density calculation after every decision has frozen.
    rho = 0.975 * program.state() + 0.025 * program.state(rho0=ket_density(4, "0001"))
    value = sum(w * 16 * rho.terms.get(c, 0.0).real for c, w in target.items())
    matrix = np.kron(*(b.matrix for b in channel(scale)))
    probabilities = []
    for setting, p in zip(settings, keep):
        rotated = setting.clifford.program().state(rho0=rho)
        probs = computational_probabilities(rotated)
        ideal = np.array([probs.get(bits, 0.0) for bits in OUTCOMES])
        probabilities.append(matrix @ (p * ideal + (1 - p) / 16))
    return value, probabilities


def replay(trials=500):
    program, target = problem()
    selected, selected_keep, schedules, diagnostic, alternatives = designs(program, target)
    results = dict(diagnostics=diagnostic, schedules=schedules, trials=trials)
    for scale in (1.0, 1.15):
        rows = {}
        for name, (cal, counts) in schedules.items():
            settings, keep = alternatives.get(name, (selected, selected_keep))
            value, probs = truth(program, target, settings, keep, scale)
            assert sum(counts) + cal == BUDGET and cal % 4 == 0 and len(counts) == len(settings)
            # Identical calibration records for identical calibration budgets.
            cal_rng = np.random.default_rng(SEED + 1)
            end_rng = np.random.default_rng(SEED + 2)
            error, conditional, shifts, shot = [], [], [], []
            nominal = channel()
            for _ in range(trials):
                fitted = [
                    AssignmentBlock(
                        b.sites,
                        np.array(
                            [cal_rng.multinomial(cal // 4, col) / (cal // 4) for col in b.matrix.T]
                        ).T,
                    )
                    for b in nominal
                ]
                estimate = mean = -value
                variance = 0.0
                for s, p, ng, prob in zip(settings, keep, counts, probs):
                    score = calibrated_scores(s, target, fitted, OUTCOMES, survival=p)
                    estimate += end_rng.multinomial(ng, prob) @ score / ng
                    mu = prob @ score
                    mean += mu
                    variance += prob @ ((score - mu) ** 2) / ng
                error.append(estimate)
                conditional.append(mean**2 + variance)
                shifts.append(mean)
                shot.append(variance)
            rows[name] = dict(
                sampled_rmse=float(np.sqrt(np.mean(np.square(error)))),
                integrated_rmse=float(np.sqrt(np.mean(conditional))),
                sampled_bias=float(np.mean(error)),
                conditional_bias=float(np.mean(shifts)),
                calibration_variance=float(np.var(shifts)),
                shot_variance=float(np.mean(shot)),
            )
        results[f"readout_x{scale}"] = rows
    return results


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
