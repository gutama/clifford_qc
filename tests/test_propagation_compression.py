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


class TestVariationalCompression(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
