"""Unit tests for PauliSoA adaptive Clifford operator propagation and compression."""

from __future__ import annotations

import math
import unittest
from importlib.util import find_spec

import numpy as np

from clifford_qc.algorithms.compression import (
    CompressionConfig,
    compress_program,
    compression_loss_and_grad,
    local_pauli_probes,
    majorana_probes,
)
from clifford_qc.dense_reference import to_matrix
from clifford_qc.ir import (
    CLIFFORD_GATES, NamedClifford, Parameter, PauliSum, PauliWord, Program, Rotor,
)
from clifford_qc.multivector import MV, blade_mask
from clifford_qc.pauli_kernel import label_to_code
from clifford_qc.propagation import (
    TruncationPolicy,
    absorb_cliffords,
    clifford_grades_soa,
    conjugate_named_clifford_soa,
    conjugate_rotor_soa,
    pauli_weights_soa,
    propagate_operator,
    truncate_soa,
)
from clifford_qc.soa_kernel import PauliSoA, int_codes_to_array


class TestPropagationPrimitives(unittest.TestCase):
    def test_weights_and_grades_single_and_multiword(self) -> None:
        # Single-word (n=8)
        n = 8
        labels = ["IIIIIIII", "XIIIIIII", "XZZZZZXI", "XYZZIYXI", "ZZZZZZZZ", "YYYYYYYY"]
        codes = [label_to_code(lbl, n) for lbl in labels]
        soa = PauliSoA(n, int_codes_to_array(n, codes), np.ones(len(codes), dtype=np.complex128))
        weights = pauli_weights_soa(soa)
        grades = clifford_grades_soa(soa)
        for idx, code in enumerate(soa.codes.tolist()):
            self.assertEqual(int(weights[idx]), PauliWord(n, code).weight)
            self.assertEqual(int(grades[idx]), blade_mask(n, code).bit_count())

        # Multiword (n=36 > 32)
        n_big = 36
        big_labels = [
            "I" * 36,
            "X" + "Z" * 33 + "XI",
            "Y" + "I" * 34 + "Z",
            "Z" * 36,
        ]
        big_codes = [label_to_code(lbl, n_big) for lbl in big_labels]
        soa_big = PauliSoA(
            n_big, int_codes_to_array(n_big, big_codes), np.ones(len(big_codes), dtype=np.complex128)
        )
        w_big = pauli_weights_soa(soa_big)
        g_big = clifford_grades_soa(soa_big)
        for idx, row in enumerate(soa_big.codes):
            c_int = int(row[0]) | (int(row[1]) << 64)
            self.assertEqual(int(w_big[idx]), PauliWord(n_big, c_int).weight)
            self.assertEqual(int(g_big[idx]), blade_mask(n_big, c_int).bit_count())

    def test_all_named_cliffords_match_exact_mv(self) -> None:
        n = 4
        op_mv = (
            0.7 * MV.word(n, "XYZI")
            - 0.4 * MV.word(n, "IZXY")
            + 0.25 * MV.word(n, "XXZZ")
            + 0.9 * MV.word(n, "IIYY")
        )
        soa = PauliSoA.from_mv(op_mv)
        for name, (arity, _) in CLIFFORD_GATES.items():
            qubits = (1,) if arity == 1 else (1, 3)
            gate = NamedClifford(name, qubits)
            U = gate.to_mv(n)
            for adjoint in (True, False):
                got = conjugate_named_clifford_soa(soa, gate, adjoint=adjoint).to_mv()
                expected = (U.dagger() * op_mv * U) if adjoint else (U * op_mv * U.dagger())
                self.assertTrue(
                    got.is_close(expected, 1e-12),
                    f"{name} (adjoint={adjoint}) mismatch",
                )

    def test_rotor_conjugation_clifford_and_general(self) -> None:
        n = 4
        op_mv = 0.6 * MV.word(n, "XZII") - 0.5 * MV.word(n, "IYYZ") + 0.3 * MV.word(n, "ZZXX")
        soa = PauliSoA.from_mv(op_mv)
        q_word = PauliWord.from_label("XYIZ", n)
        for theta in (0.0, math.pi / 2, math.pi, -math.pi / 2, 0.37, -1.23):
            got = conjugate_rotor_soa(soa, q_word.code, theta).to_mv()
            U = Rotor(q_word, theta).to_mv()
            expected = U.dagger() * op_mv * U
            self.assertTrue(got.is_close(expected, 1e-12), f"theta={theta} mismatch")

    def test_propagate_accepts_every_observable_type(self) -> None:
        n = 4
        prog = Program(n)
        prog.clifford("H", 0)
        prog.rotor("XXII", 0.35)
        prog.rotor("IYZI", -0.6)
        terms = {"ZIII": 0.8, "IXXI": -0.3}
        op_mv = 0.8 * MV.word(n, "ZIII") - 0.3 * MV.word(n, "IXXI")
        U = prog.unitary()
        expected = U.dagger() * op_mv * U
        for obs in (
            op_mv,
            PauliSum.from_labels(terms),
            PauliSoA.from_labels(n, terms),
        ):
            got, _ = propagate_operator(prog, obs)
            self.assertTrue(got.to_mv().is_close(expected, 1e-12), type(obs).__name__)
        word_got, _ = propagate_operator(prog, PauliWord.from_label("ZIII", n))
        word_mv = MV.word(n, "ZIII")
        self.assertTrue(word_got.to_mv().is_close(U.dagger() * word_mv * U, 1e-12))

    def test_absorb_cliffords_preserves_unitary(self) -> None:
        n = 4
        prog = Program(n)
        prog.clifford("H", 0)
        prog.rotor("XXII", 0.35)
        prog.clifford("CX", 0, 2)
        prog.rotor("IZZZ", math.pi / 2)
        prog.rotor("IIXY", -0.42)
        prog.clifford("S", 3)
        prog.clifford("SWAP", 1, 3)
        prog.rotor("ZIIY", 0.28)
        prog.rotor("YYII", -math.pi / 2)

        clif_prefix, rotor_suffix = absorb_cliffords(prog)
        self.assertTrue(clif_prefix.is_clifford_only())
        self.assertEqual(len(rotor_suffix.ops), 3)
        combined = Program(n, list(clif_prefix.ops) + list(rotor_suffix.ops))

        U_orig = to_matrix(prog.unitary())
        U_comb = to_matrix(combined.unitary())
        self.assertLess(float(np.linalg.norm(U_orig - U_comb)), 1e-12)

    def test_truncation_policies_and_bounds(self) -> None:
        n = 6
        # Two brickwork layers of XX/YY/ZZ plus X fields: the probe spreads to
        # about 2,000 Pauli words, so every policy below has to drop terms.
        prog = Program(n)
        rng = np.random.default_rng(7)
        for _ in range(2):
            for i in range(n - 1):
                for letter in "XYZ":
                    lbl = ["I"] * n
                    lbl[i] = lbl[i + 1] = letter
                    prog.rotor("".join(lbl), float(rng.uniform(-0.6, 0.6)))
            for i in range(n):
                prog.rotor("I" * i + "X" + "I" * (n - i - 1), float(rng.uniform(-0.6, 0.6)))
        probe = PauliWord.from_label("XZZZZX", n)  # weight 6, grade 2
        exact_soa, exact_rep = propagate_operator(prog, probe)
        self.assertEqual(exact_rep.cum_hs_drop, 0.0)
        self.assertGreater(exact_rep.final_terms, 1000)

        for pol in (
            TruncationPolicy(threshold=1e-2),
            TruncationPolicy(max_grade=4),
            TruncationPolicy(max_terms=8),
            TruncationPolicy(l2_drop_budget=1e-2),
        ):
            approx_soa, rep = propagate_operator(prog, probe, policy=pol)
            self.assertGreater(rep.cum_hs_drop, 0.0, pol)
            self.assertLess(rep.final_terms, exact_rep.final_terms, pol)
            actual_hs_err = (exact_soa - approx_soa).norm_hs() / math.sqrt(2 ** n)
            self.assertLessEqual(actual_hs_err, rep.cum_hs_drop + 1e-12)
            # Conjugation preserves the operator norm, so the summed Pauli-L1
            # drops bound the operator-norm (expectation-value) error.
            diff = to_matrix((exact_soa - approx_soa).to_mv())
            self.assertLessEqual(float(np.linalg.norm(diff, 2)), rep.cum_l1_drop + 1e-12)

    def test_tolerance_pruning_is_charged_after_reduction(self) -> None:
        for n in (1, 33):
            prefix = "I" * (n - 1)
            prog = Program(n).rotor(prefix + "Z", 0.4)
            probe = PauliWord.from_label(prefix + "X", n)
            policy = TruncationPolicy(tol=0.5)
            self.assertFalse(policy.is_exact)
            result, report = propagate_operator(prog, probe, policy=policy)
            self.assertEqual(result.to_labels(), {prefix + "X": math.cos(0.4)})
            # X -> cos(theta) X - sin(theta) Y.  Both norms of discarded Y
            # equal |sin(theta)|, independently of the number of qubits.
            self.assertAlmostEqual(report.cum_hs_drop, math.sin(0.4))
            self.assertAlmostEqual(report.cum_l1_drop, math.sin(0.4))

        # Two distinct contributions to X each fall below tol individually.
        # They add to one, so cutting before merging would erase the signal.
        pair = PauliSum.from_labels({"X": math.cos(0.7), "Y": math.sin(0.7)})
        merged, _ = propagate_operator(Program(1).rotor("Z", 0.7), pair,
                                       policy=TruncationPolicy(tol=0.6))
        self.assertAlmostEqual(merged.to_labels()["X"].real, 1.0)

    def test_exact_default_retains_small_coefficients(self) -> None:
        tiny = 2e-13
        pair = PauliSum.from_labels({"Z": tiny, "X": 1.0})
        exact, report = propagate_operator(Program(1).rotor("Z", tiny), pair)
        self.assertEqual(report.final_terms, 3)
        self.assertEqual(report.cum_hs_drop, 0.)
        np.testing.assert_allclose(exact.coeffs, [1., -tiny, tiny], rtol=1e-14, atol=0.)

    def test_large_quarter_turns_and_global_phase(self) -> None:
        probe = PauliWord.from_label("X", 1)
        for k in (60, 61, 62, 63, -61, -62):
            angle = k * (math.pi / 2)
            rotor = Program(1).rotor("Z", angle)
            got, report = propagate_operator(rotor, probe)
            self.assertEqual(report.clifford_steps, 1)
            self.assertEqual(got.to_labels(), ({"X": 1}, {"Y": -1}, {"X": -1}, {"Y": 1})[k % 4])
            prog = Program(1).rotor("X", 0.3).rotor("Z", angle)
            prefix, suffix = absorb_cliffords(prog)
            combined = Program(1, prefix.ops + suffix.ops)
            np.testing.assert_allclose(to_matrix(combined.unitary()), to_matrix(prog.unitary()),
                                       rtol=0, atol=1e-13)

    def test_near_clifford_angles_obey_policy_and_require_opt_in_snapping(self) -> None:
        for theta in (1e-10, 1e-15, 1e-200, math.pi / 2 + 1e-10):
            prog = Program(1).rotor("Z", theta)
            probe = PauliWord.from_label("X", 1)
            _, exact = propagate_operator(prog, probe)
            self.assertEqual(exact.final_terms, 2)
            _, limited = propagate_operator(prog, probe, policy=TruncationPolicy(max_terms=1))
            self.assertEqual(limited.non_clifford_steps, 1)
            self.assertEqual(limited.final_terms, 1)
            self.assertEqual(limited.cum_hs_drop, min(abs(math.sin(theta)), abs(math.cos(theta))))
            self.assertEqual(len(absorb_cliffords(prog)[1].ops), 1)
            self.assertEqual(len(absorb_cliffords(prog, snap_tol=1e-9)[1].ops), 0)


class TestVariationalCompression(unittest.TestCase):
    def test_zero_and_quarter_turn_tangents(self) -> None:
        ansatz = Program(1).rotor("Z", Parameter("a"))
        target = Program(1).rotor("Z", 0.4)
        probes = local_pauli_probes(1)
        targets = [propagate_operator(target, p)[0] for p in probes]
        for theta in (0., math.pi / 2, -math.pi, 60 * (math.pi / 2)):
            _, grad, _ = compression_loss_and_grad(ansatz, [theta], probes, targets)
            self.assertAlmostEqual(grad[0], 2 * math.sin(theta - 0.4) / 3, places=12)
            h = 1e-6
            high, low = (compression_loss_and_grad(ansatz, [t], probes, targets)[0]
                         for t in (theta + h, theta - h))
            self.assertAlmostEqual(grad[0], (high - low) / (2 * h), places=7)

    def test_tolerance_does_not_cut_reverse_pass_coefficients(self) -> None:
        # Both forward branches exceed tol. Each cotangent carries a 1/3
        # probe weight, so applying tol a second time would erase the gradient.
        ansatz = Program(1).rotor("Z", 0.35).rotor("Z", Parameter("a"))
        probes = local_pauli_probes(1)
        _, grad, _ = compression_loss_and_grad(
            ansatz, [0.4], probes, probes, policy=TruncationPolicy(tol=0.36))
        self.assertAlmostEqual(grad[0], 2 * math.sin(0.75) / 3, places=12)

    def test_cancellation_preserves_derivative_through_non_clifford_steps(self) -> None:
        # Coefficients cancel exactly at theta=0.3. The Y tangent survives.
        ansatz = Program(1).rotor("Z", -0.3).rotor("Z", Parameter("a"))
        probes = [PauliWord.from_label("X", 1)]
        targets = [PauliWord.from_label("Y", 1)]
        for policy in (TruncationPolicy(), TruncationPolicy(max_weight=1),
                       TruncationPolicy(max_terms=2)):
            _, grad, _ = compression_loss_and_grad(ansatz, [0.3], probes, targets, policy=policy)
            self.assertAlmostEqual(grad[0], 1., places=12)

    @unittest.skipUnless(find_spec("scipy") is not None, "needs the research extra (scipy)")
    def test_default_zero_initialization_learns_single_rotation(self) -> None:
        target = Program(1).rotor("Z", 0.4)
        ansatz = Program(1).rotor("Z", Parameter("a"))
        result = compress_program(target, ansatz)
        self.assertLess(result.loss, 1e-10)
        self.assertAlmostEqual(result.parameters[0], 0.4, places=6)

    def test_clifford_rotor_uses_same_policy_for_target_and_ansatz(self) -> None:
        policy = TruncationPolicy(max_weight=1)
        target = Program(2).rotor("ZZ", math.pi / 2)
        ansatz = Program(2).rotor("ZZ", Parameter("a"))
        probe = PauliWord.from_label("XI", 2)
        transformed, report = propagate_operator(target, probe, policy=policy)
        self.assertEqual(transformed.to_labels(), {"YZ": -1})
        loss, grad, peak = compression_loss_and_grad(
            ansatz, [math.pi / 2], [probe], [transformed], policy=policy)
        self.assertEqual(loss, 0.)
        self.assertEqual(grad[0], 0.)
        self.assertEqual(peak, report.peak_terms)

    def test_backprop_gradient_matches_finite_differences(self) -> None:
        n = 4
        ansatz = Program(n)
        ansatz.clifford("H", 0)
        ansatz.rotor("XXII", Parameter("a"))
        ansatz.clifford("CX", 1, 2)
        ansatz.rotor("IYYI", Parameter("b"))
        ansatz.rotor("IIZZ", Parameter("a"))  # shared parameter
        ansatz.rotor("ZIXI", Parameter("c"))

        theta = np.array([0.31, -0.47, 0.22])
        probes = local_pauli_probes(n, letters=("X", "Z"))[:4]
        target_vals = theta * 1.25
        targets = [propagate_operator(ansatz, p, target_vals)[0] for p in probes]

        for pol in (TruncationPolicy(), TruncationPolicy(max_terms=6)):
            loss, grad, _ = compression_loss_and_grad(ansatz, theta, probes, targets, policy=pol)
            fd = np.zeros_like(theta)
            eps = 1e-6
            for i in range(len(theta)):
                tp = theta.copy(); tp[i] += eps
                tm = theta.copy(); tm[i] -= eps
                lp, _, _ = compression_loss_and_grad(ansatz, tp, probes, targets, policy=pol)
                lm, _, _ = compression_loss_and_grad(ansatz, tm, probes, targets, policy=pol)
                fd[i] = (lp - lm) / (2 * eps)
            self.assertLess(float(np.max(np.abs(grad - fd))), 1e-7)

    def test_majorana_probes_count_and_grade(self) -> None:
        n = 5
        probes = majorana_probes(n)
        self.assertEqual(len(probes), 2 * n)
        for p in probes:
            self.assertEqual(int(clifford_grades_soa(p)[0]), 1)

    @unittest.skipUnless(find_spec("scipy") is not None, "needs the research extra (scipy)")
    def test_end_to_end_tfim_compression_beats_trotter(self) -> None:
        n = 4
        J, h, T = 1.0, 1.5, 0.4
        zz = ["ZZII", "IZZI", "IIZZ"]
        xs = ["XIII", "IXII", "IIXI", "IIIX"]
        ys = ["YIII", "IYII", "IIYI", "IIIY"]

        L_U, L_V = 8, 2
        target = Program(n)
        for _ in range(L_U):
            for w in zz:
                target.rotor(w, -2.0 * J * (T / L_U))
            for w in xs:
                target.rotor(w, -2.0 * h * (T / L_U))

        trotter2 = Program(n)
        dt = T / L_V
        for _ in range(L_V):
            for w in xs:
                trotter2.rotor(w, -h * dt)
            for w in zz:
                trotter2.rotor(w, -2.0 * J * dt)
            for w in xs:
                trotter2.rotor(w, -h * dt)

        ansatz = Program(n)
        x0 = []
        p_id = 0
        for _ in range(L_V):
            for w in xs:
                ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(-h * dt); p_id += 1
            for w in ys:
                ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(0.0); p_id += 1
            for w in zz:
                ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(-2.0 * J * dt); p_id += 1
            for w in xs:
                ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(-h * dt); p_id += 1
            for w in ys:
                ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(0.0); p_id += 1

        cfg = CompressionConfig(
            schedule=(TruncationPolicy(threshold=5e-3), TruncationPolicy(threshold=1e-3)),
            maxiter=60,
        )
        res = compress_program(target, ansatz, local_pauli_probes(n), x0=x0, config=cfg)

        U_tgt = to_matrix(target.unitary())
        U_t2 = to_matrix(trotter2.unitary())
        U_cmp = to_matrix(res.program.unitary())
        inf_t2 = float(1.0 - abs(np.trace(U_tgt.conj().T @ U_t2) / (2 ** n)) ** 2)
        inf_cmp = float(1.0 - abs(np.trace(U_tgt.conj().T @ U_cmp) / (2 ** n)) ** 2)
        self.assertLess(inf_cmp, inf_t2 * 0.25)

    def test_propagate_backend_validation_and_gpu_parity(self) -> None:
        from clifford_qc.soa_kernel import available_gpu_backends

        prog = Program(4).clifford("H", 0).rotor("XXII", 0.35).rotor("IZZI", -0.4)
        probe = PauliWord.from_label("ZIII", 4)
        ref_soa, ref_rep = propagate_operator(prog, probe, backend="numpy")

        with self.assertRaises(ValueError):
            propagate_operator(prog, probe, backend="invalid")

        auto_soa, auto_rep = propagate_operator(prog, probe, backend="auto")
        self.assertTrue(auto_soa.to_mv().is_close(ref_soa.to_mv(), 1e-12))
        self.assertEqual(auto_rep.final_terms, ref_rep.final_terms)

        gpus = available_gpu_backends()
        if "cupy" not in gpus:
            with self.assertRaises(RuntimeError):
                propagate_operator(prog, probe, backend="cupy")
            return

        # Live CuPy GPU parity: single-word (n=8) and multiword (n=40) across policies
        for n in (8, 40):
            p_test = Program(n)
            p_test.clifford("H", 0)
            p_test.clifford("CX", 0, 1)
            p_test.clifford("S", n - 1)
            rng = np.random.default_rng(100 + n)
            for q in range(min(n - 1, 6)):
                lbl = ["I"] * n
                lbl[q] = "X"
                lbl[q + 1] = "X"
                p_test.rotor("".join(lbl), float(rng.uniform(-0.5, 0.5)))
                lbl_z = ["I"] * n
                lbl_z[q] = "Z"
                lbl_z[q + 1] = "Z"
                p_test.rotor("".join(lbl_z), float(rng.uniform(-0.5, 0.5)))
            p_test.rotor("Z" + "I" * (n - 1), math.pi / 2)
            p_test.rotor("I" * (n - 1) + "X", math.pi)
            p_test.clifford("SWAP", 0, n - 1)

            obs = PauliSum.from_labels({
                "Z" + "I" * (n - 1): 0.7,
                "X" + "Z" * (n - 2) + "X": -0.4,
            })
            for pol in (
                TruncationPolicy(),
                TruncationPolicy(threshold=1e-2),
                TruncationPolicy(max_weight=4),
                TruncationPolicy(max_grade=4),
                TruncationPolicy(max_terms=16),
                TruncationPolicy(l2_drop_budget=1e-2),
                TruncationPolicy(tol=1e-3, max_grade=6, max_terms=32),
            ):
                cpu_soa, cpu_rep = propagate_operator(p_test, obs, policy=pol, backend="numpy")
                gpu_soa, gpu_rep = propagate_operator(p_test, obs, policy=pol, backend="cupy")
                self.assertEqual(gpu_soa.nnz(), cpu_soa.nnz(), f"n={n} pol={pol}")
                np.testing.assert_array_equal(gpu_soa.codes, cpu_soa.codes)
                np.testing.assert_allclose(gpu_soa.coeffs, cpu_soa.coeffs, rtol=0, atol=1e-11)
                self.assertEqual(gpu_rep.final_terms, cpu_rep.final_terms)
                self.assertEqual(gpu_rep.peak_terms, cpu_rep.peak_terms)
                self.assertEqual(gpu_rep.clifford_steps, cpu_rep.clifford_steps)
                self.assertEqual(gpu_rep.non_clifford_steps, cpu_rep.non_clifford_steps)
                self.assertAlmostEqual(gpu_rep.cum_hs_drop, cpu_rep.cum_hs_drop, places=11)
                self.assertAlmostEqual(gpu_rep.cum_l1_drop, cpu_rep.cum_l1_drop, places=11)

    def test_auto_gpu_propagation_thresholds(self) -> None:
        import clifford_qc.propagation as prop

        self.assertEqual(prop.auto_gpu_min_terms(24), 20_000)
        self.assertEqual(prop.auto_gpu_min_terms(32), 20_000)
        self.assertEqual(prop.auto_gpu_min_terms(33), 10_000)
        self.assertEqual(prop.auto_gpu_min_terms(64), 10_000)

        orig_probe = prop.available_gpu_backends
        probe_calls = 0

        def fake_cupy() -> dict[str, dict[str, object]]:
            nonlocal probe_calls
            probe_calls += 1
            return {"cupy": {"version": "14.0", "devices": 1, "device_name": "Fake"}}

        try:
            prop.available_gpu_backends = fake_cupy  # type: ignore[assignment]
            self.assertEqual(
                prop._resolve_propagation_backend("auto", 24, TruncationPolicy(max_terms=19_999)),
                "numpy",
            )
            self.assertEqual(
                prop._resolve_propagation_backend("auto", 64, TruncationPolicy(max_terms=9_999)),
                "numpy",
            )
            self.assertEqual(probe_calls, 0)

            self.assertEqual(
                prop._resolve_propagation_backend("auto", 24, TruncationPolicy(max_terms=20_000)),
                "cupy",
            )
            self.assertEqual(
                prop._resolve_propagation_backend("auto", 64, TruncationPolicy(max_terms=10_000)),
                "cupy",
            )
            self.assertEqual(
                prop._resolve_propagation_backend("auto", 64, TruncationPolicy()),
                "cupy",
            )
            self.assertEqual(probe_calls, 3)
        finally:
            prop.available_gpu_backends = orig_probe

    def test_auto_moves_to_gpu_only_when_large_and_survives_oom(self) -> None:
        from unittest import mock

        import clifford_qc.propagation as prop

        prog = Program(4).rotor("XXII", 0.35).rotor("IZZI", -0.4).rotor("IXXI", 0.3)
        prog.clifford("H", 0).rotor("ZIII", 0.2)
        probe = PauliWord.from_label("YIII", 4)
        ref, ref_rep = propagate_operator(prog, probe)
        self.assertGreaterEqual(ref_rep.peak_terms, 2)

        def cpu_tail(rev_ops, soa, bindings, policy):  # type: ignore[no-untyped-def]
            sub = Program(soa.n, reversed(rev_ops))
            return propagate_operator(sub, soa, policy=policy)

        fake = {"cupy": {"version": "14.0"}}
        with mock.patch.object(prop, "available_gpu_backends", return_value=fake) as probe_gpu:
            with mock.patch.object(prop, "_propagate_operator_cupy") as gpu:
                propagate_operator(prog, probe, backend="auto")
                gpu.assert_not_called()
                probe_gpu.assert_not_called()
            for effect in (cpu_tail, MemoryError("out of device memory")):
                with mock.patch.object(prop, "auto_gpu_min_terms", return_value=2), \
                        mock.patch.object(prop, "_propagate_operator_cupy", side_effect=effect) as gpu:
                    got, rep = propagate_operator(prog, probe, backend="auto")
                gpu.assert_called_once()
                np.testing.assert_array_equal(got.codes, ref.codes)
                np.testing.assert_array_equal(got.coeffs, ref.coeffs)
                self.assertEqual(rep, ref_rep)

    def test_ranked_truncation_breaks_ties_by_code(self) -> None:
        # Noise-level differences must not decide which tied terms survive.
        coeffs = np.array([0.5, 0.5 * (1 + 4e-16), 0.5, 0.5 * (1 + 2e-16), 0.7])
        soa = PauliSoA(3, np.array([3, 8, 11, 20, 40]), coeffs.astype(complex))
        kept, _, _ = truncate_soa(soa, TruncationPolicy(max_terms=3))
        self.assertEqual(kept.codes.tolist(), [3, 8, 40])
        kept, _, _ = truncate_soa(soa, TruncationPolicy(l2_drop_budget=0.75))
        self.assertEqual(kept.codes.tolist(), [3, 8, 40])


if __name__ == "__main__":
    unittest.main()
