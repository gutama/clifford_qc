"""Checks independent of the planner's sparse pullback and allocation."""

from dataclasses import replace

import numpy as np
import pytest

from clifford_qc.ir import PauliWord, Program
from clifford_qc.measurement import (
    AssignmentBlock,
    ExactMVCovariance,
    PropagatedCovariance,
    calibrated_scores,
    compile_block_measurement_plan,
    plan_propagated_measurement,
)
from clifford_qc.propagation import TruncationPolicy
from clifford_qc.states import computational_probabilities


def compile_words(labels, method="graph_state"):
    n = len(labels[0])
    codes = sorted(PauliWord.from_label(label).code for label in labels)
    return compile_block_measurement_plan(n, codes, n, method=method).settings


def test_lazy_covariance_signs_sampling_and_snapshot():
    u = Program(2).rotor("YI", 0.8).clifford("CX", 0, 1)
    exact = ExactMVCovariance(u.state())
    prior = PropagatedCovariance(u)
    u.rotor("IY", 0.2)
    for code in range(16):
        assert prior.mean(code) == pytest.approx(exact.mean(code))
    assert prior.covariance(5, 10) == pytest.approx(exact.covariance(5, 10))
    assert prior.propagated_words == 15
    with pytest.raises(ValueError):
        prior.covariance(1, 3)
    assert prior.moment(3).sampling == prior.moment(3).propagation == 0
    sample = PropagatedCovariance(Program(2), [0, 0, 0, 2] * 100)
    more = PropagatedCovariance(Program(2), [0, 0, 0, 2] * 400)
    assert sample.mean(3) == 0.5 and sample.mean(12) == 1
    assert sample.sample_size == 400
    assert sample.moment(3).sampling == pytest.approx(2 * more.moment(3).sampling)
    assert sample.moment(0).sampling == sample.moment(3).propagation == 0


def test_shared_calibration_cancels_before_squaring():
    # Both X and Z have mean zero for |+i>. They have the same response
    # to an asymmetric assignment fit and independent shot fluctuations.
    u = Program(1).clifford("H", 0).clifford("S", 0)
    settings = compile_words(["X", "Z"])
    blocks = [AssignmentBlock((0,), np.array([[0.97, 0.09], [0.03, 0.91]]))]

    def plan(sign):
        return plan_propagated_measurement(
            PropagatedCovariance(u), settings, {1: 1.0, 3: sign}, blocks, 10001, min_calibration=101
        )

    minus, plus = plan(-1), plan(1)
    assert minus.calibration_variance == pytest.approx(0.0, abs=1e-15)
    assert minus.calibration_shots == 102
    assert plus.calibration_shots > minus.calibration_shots
    assert plus.state_variance == pytest.approx(sum(1 / n for n in plus.counts))
    assert plus.measurement_variance > 0
    assert plus.calibration_variance * plus.calibration_shots == pytest.approx(
        8 * (0.03 * 0.97 + 0.09 * 0.91) / 0.88**2
    )
    assert plus.objective == pytest.approx(
        plus.state_variance + plus.measurement_variance + plus.calibration_variance
    )


def test_exact_signed_group_correlated_channel_and_calibration_derivative():
    u = Program(3).rotor("YII", 0.71).rotor("XYX", 0.83).rotor("IIY", 0.64)
    settings = compile_words(["XXI", "YYI", "ZZI", "XXZ", "IIZ"])
    assert len(settings) == 1
    s = settings[0]
    target = dict(zip(s.assigned_word_codes, [0.21, -0.33, 0.17, 0.28, -0.51]))
    pair = np.array(
        [
            [0.92, 0.03, 0.06, 0.03],
            [0.02, 0.89, 0.01, 0.07],
            [0.04, 0.03, 0.91, 0.02],
            [0.02, 0.05, 0.02, 0.88],
        ]
    )
    single = np.array([[0.97, 0.09], [0.03, 0.91]])
    blocks = [AssignmentBlock((2, 0), pair), AssignmentBlock((1,), single)]
    keep = 0.92
    plan = plan_propagated_measurement(
        PropagatedCovariance(u),
        settings,
        target,
        blocks,
        50007,
        survival=[keep],
        min_calibration=1201,
    )
    assert plan.calibration_shots % 4 == 0
    assert plan.calibration_shots + sum(plan.counts) == 50007
    bits = [f"{i:03b}" for i in range(8)]
    raw = computational_probabilities(s.clifford.program().state(rho0=u.state()))
    prob = np.array([raw.get(x, 0.0) for x in bits])
    idx = [int(x[2] + x[0] + x[1], 2) for x in bits]
    matrix = np.kron(pair, single)[np.ix_(idx, idx)]
    observed = matrix @ (prob * keep + (1 - keep) / 8)
    ideal = np.array(
        [
            sum(
                target[c] * sign * (-1) ** sum(int(x[q]) for q in pos)
                for c, (sign, pos) in s.readouts.items()
            )
            for x in bits
        ]
    )
    scores = calibrated_scores(s, target, blocks, bits, survival=keep)
    assert np.allclose(scores, np.linalg.solve(matrix.T, ideal) / keep)
    f = plan.forecasts[0]
    assert f.mean.value == pytest.approx(prob @ ideal)
    assert f.mean.value == pytest.approx(observed @ scores)
    assert f.second.value == pytest.approx(observed @ (scores**2))
    assert f.state_variance == pytest.approx(prob @ (ideal**2) - (prob @ ideal) ** 2)
    assert f.measurement_variance == pytest.approx(observed @ (scores**2) - prob @ (ideal**2))
    # Perturb the estimated channel within each simplex, holding truth fixed.
    coeff = 0.0
    eps = 1e-6
    for i, b in enumerate(blocks):
        size = len(b.matrix)
        for j in range(size):
            grad = np.zeros(size)
            for r in range(size - 1):
                direction = np.zeros_like(b.matrix)
                direction[r, j], direction[-1, j] = eps, -eps

                def fit(sign):
                    updated = blocks.copy()
                    updated[i] = replace(b, matrix=b.matrix + sign * direction)
                    return observed @ calibrated_scores(s, target, updated, bits, survival=keep)

                grad[r] = (fit(1) - fit(-1)) / (2 * eps)
            p = b.matrix[:, j]
            coeff += size * (p @ (grad**2) - (p @ grad) ** 2)
    assert plan.calibration_variance * plan.calibration_shots == pytest.approx(coeff, rel=1e-7)


def test_truncated_protection_bounds_full_joint_score_and_changes_decision():
    from benchmarks.propagated_measurement import channel, problem, designs

    program, target = problem()
    settings, keep, _, _, _ = designs(program, target)

    def run(cap, protect=True):
        prior = PropagatedCovariance(program, policy=TruncationPolicy(max_terms=cap))
        return plan_propagated_measurement(
            prior, settings, target, channel(), 40000, survival=keep, protect=protect
        )

    exact, approx = run(None), run(8)
    assert approx.counts != run(8, False).counts
    assert any(f.mean.propagation > 0 for f in approx.forecasts)
    for true, pred in zip(exact.forecasts, approx.forecasts):
        for a, b in [(true.mean, pred.mean), (true.second, pred.second)]:
            assert abs(a.value - b.value) <= b.propagation + 1e-12
            assert a.propagation == b.sampling == 0.0
        assert pred.protected_variance + 1e-12 >= true.state_variance + true.measurement_variance


def test_ideal_and_validation():
    prior = PropagatedCovariance(Program(1))
    (s,) = compile_words(["Z"])
    blocks = [AssignmentBlock((0,), np.eye(2))]
    plan = plan_propagated_measurement(prior, [s], {3: 1.0}, blocks, 7)
    assert plan.counts == (7,) and plan.objective == plan.calibration_shots == 0
    for budget, settings, weights, model in [
        (1, [s], {3: 1.0}, blocks),
        (10, [s], {1: 1.0}, blocks),
        (10, [s], {3: 1.0}, blocks * 2),
        (10, [s, s], {3: 1.0}, blocks),
        (10, [replace(s, readouts={3: (-1, (0,))})], {3: 1.0}, blocks),
    ]:
        with pytest.raises(ValueError):
            plan_propagated_measurement(prior, settings, weights, model, budget)
    for m in [np.ones((2, 2)) * 0.5, np.ones((2, 2)), np.array([[1.1, 0], [-0.1, 1]])]:
        with pytest.raises(ValueError):
            AssignmentBlock((0,), m)


def test_stim_signed_reader():
    pytest.importorskip("stim")
    u = Program(2).clifford("H", 0).clifford("CX", 0, 1)
    settings = compile_words(["XX", "YY", "ZZ"], "elimination")
    plan = plan_propagated_measurement(
        PropagatedCovariance(u),
        settings,
        {5: 1.0, 10: -1.0, 15: 1.0},
        [AssignmentBlock((0, 1), np.eye(4))],
        200,
    )
    assert plan.forecasts[0].mean.value == pytest.approx(3.0)
    assert plan.objective == pytest.approx(0.0, abs=1e-12)


def test_drift_is_shared_and_does_not_average_down_with_measurements():
    settings = compile_words(["Z"])
    prior = PropagatedCovariance(Program(1))
    blocks = [AssignmentBlock((0,), np.array([[0.98, 0.04], [0.02, 0.96]]))]
    mode = np.array([[-0.003, 0.006], [0.003, -0.006]])

    def run(n, change):
        return plan_propagated_measurement(
            prior, settings, {3: 1.0}, blocks, n, drift_modes=[(change,)]
        )

    small, big = run(10000, mode), run(100000, mode)
    assert small.forecasts[0].drift_slope[0] == pytest.approx(-0.006 / 0.94)
    assert small.drift_variance == pytest.approx(big.drift_variance)
    assert small.calibration_variance > big.calibration_variance
    assert small.measurement_variance > big.measurement_variance
    assert big.state_variance == 0
    with pytest.raises(ValueError):
        run(10000, np.eye(2))


def test_per_word_retry_is_bounded_and_cached():
    u = Program(2).rotor("IX", 0.19).rotor("XY", 0.29).rotor("YI", 0.2)
    policy = TruncationPolicy(max_terms=1)
    p = PropagatedCovariance(u, policy=policy, refinement_limit=8, tolerance=1e-10)
    assert p.mean(3) == pytest.approx(ExactMVCovariance(u.state()).mean(3))
    attempts = p.retries
    assert 0 < attempts <= 3 and p.above_tolerance == 0
    p.moment(3)
    assert p.retries == attempts
    limited = PropagatedCovariance(u, policy=policy, refinement_limit=1)
    limited.moment(3)
    assert limited.above_tolerance == 1
    with pytest.raises(ValueError):
        PropagatedCovariance(u, refinement_limit=10)


def test_replay_keeps_calibration_and_endpoint_costs_and_variances_separate():
    from benchmarks.propagated_measurement import replay, BUDGET

    report = replay(trials=3)
    for name, (cal, counts) in report["schedules"].items():
        assert cal + sum(counts) == BUDGET
        assert cal >= 2000 and cal % 4 == 0 and min(counts) >= 2
        for scenario in ("readout_x1.0", "readout_x1.15"):
            row = report[scenario][name]
            assert row["integrated_rmse"] ** 2 == pytest.approx(
                row["conditional_bias"] ** 2 + row["calibration_variance"] + row["shot_variance"]
            )
    diagnostics = report["diagnostics"]
    assert diagnostics["refined_retries"] > 0
    assert diagnostics["refined_peak_terms"] <= 32


def readout(n, zero, one):
    return [AssignmentBlock((q,), np.array([[1 - zero, one], [zero, 1 - one]])) for q in range(n)]


def test_protection_respects_the_range_of_each_parity():
    from benchmarks.propagated_measurement import channel, portfolio, problem

    program, target = problem()
    prior = PropagatedCovariance(program, [0, 1] * 5, policy=TruncationPolicy(max_terms=3))
    for plan, settings, keep in portfolio(prior, target, ()):
        for f, s, p in zip(plan.forecasts, settings, keep):
            # Intervals clipped to [-1, 1] leave at most the coefficient 1-norm.
            total = sum(abs(target[c]) for c in s.assigned_word_codes)
            worst = np.prod([np.abs(np.linalg.inv(b.matrix)).sum(axis=0).max() for b in channel()])
            assert f.mean.propagation <= 2 * total + 1e-12
            assert f.protected_variance <= (total * worst / p) ** 2 * 1.5
    word = prior.moment(sorted(target)[-1])
    assert word.propagation <= 1 + abs(word.value)


def test_wide_word_expansion_is_capped_and_bounded():
    n = 9
    u = Program(n)
    for q in range(n):
        u.rotor("I" * q + "Y" + "I" * (n - q - 1), 0.3)
    settings = compile_words(["Z" * n])
    target = {settings[0].assigned_word_codes[0]: 1.0}

    def run(blocks, cap):
        prior = PropagatedCovariance(u)
        plan = plan_propagated_measurement(prior, settings, target, blocks, 10000, max_products=cap)
        return plan.forecasts[0], prior.propagated_words

    full, words = run(readout(n, 0.01, 0.03), 2**n)
    short, fewer = run(readout(n, 0.01, 0.03), 40)
    assert words == 2**n - 1 and fewer < 60
    assert full.second.propagation == 0.0 < short.second.propagation
    assert abs(full.second.value - short.second.value) <= short.second.propagation
    assert short.protected_variance >= full.state_variance + full.measurement_variance
    # Equal flip rates cancel every nonidentity term, up to rounding noise.
    for rate in (0.013, 0.02, 0.07):
        assert run(readout(n, rate, rate), 2**n)[1] <= n + 1
    with pytest.raises(ValueError):
        run(readout(n, 0.01, 0.03), 0)


def test_default_calibration_floor_supports_inversion():
    u = Program(1).clifford("H", 0).clifford("S", 0)
    settings, blocks = compile_words(["X", "Z"]), readout(1, 0.03, 0.09)

    def run(**kwargs):
        return plan_propagated_measurement(
            PropagatedCovariance(u), settings, {1: 1.0, 3: -1.0}, blocks, 40000, **kwargs
        )

    # The shared sensitivity cancels, so only the floor asks for calibration.
    assert run(min_calibration=0).calibration_shots == 2
    shots = run().calibration_shots // 2
    rng = np.random.default_rng(5)
    failed = 0
    for _ in range(2000):
        fit = np.array([rng.multinomial(shots, col) / shots for col in blocks[0].matrix.T]).T
        failed += abs(np.linalg.det(fit)) < 1e-8
    assert failed <= 20


def test_setting_minima_constrain_the_square_root_allocation():
    prior = PropagatedCovariance(Program(1).clifford("H", 0).clifford("S", 0))
    settings = compile_words(["X", "Z"])
    plan = plan_propagated_measurement(
        prior, settings, {1: 1., 3: 3.}, [AssignmentBlock((0,), np.eye(2))], 4000, minimum=1000
    )
    assert dict(zip((s.assigned_word_codes[0] for s in settings), plan.counts)) == {1: 1000, 3: 3000}
    assert plan.objective == pytest.approx(.004)


def test_binding_setting_changes_calibration_and_free_setting_shares():
    from clifford_qc.measurement.propagated import _allocate

    # The first setting binds. The remaining 3000 shots split 2:1.
    cal, counts = _allocate(np.array([.01, 4.]), 1., 4000, 1000, 20, 4)
    assert (cal, *counts) == (1000, 1000, 2000)
    # Both calibration and the first setting bind, leaving exactly one free.
    cal, counts = _allocate(np.array([0., 4.]), 1., 4001, 1000, 1200, 4)
    assert (cal, *counts) == (1200, 1000, 1801)
    for coeff in (0., 1.):
        cal, counts = _allocate(np.zeros(2), coeff, 2007, 1000, 0 if not coeff else 4, 4)
        assert cal == (4 if coeff else 0)
        assert min(counts) >= 1000 and cal + sum(counts) == 2007
