"""Benchmark PauliSoA adaptive Clifford operator propagation (ACOP) for
variational circuit compression on 12- and 16-qubit 2D TFIM and 12-qubit Hubbard.

At n = 12 (4^12 = 16.7M Paulis) and n = 16 (4^16 = 4.29B Paulis), exact MV
density-matrix simulation is intractable. Compressed circuits are validated
independently by exact statevector rotor evolution (2^n amplitudes).
"""

from __future__ import annotations

import math
import time

import numpy as np

from clifford_qc.algorithms.compression import (
    CompressionConfig,
    compress_program,
    local_pauli_probes,
)
from clifford_qc.ir import Parameter, PauliWord, Program, Rotor
from clifford_qc.models.lattice import hubbard
from clifford_qc.pauli_action import apply_pauli_sum
from clifford_qc.pauli_kernel import label_to_code
from clifford_qc.propagation import (
    TruncationPolicy,
    clifford_grades_soa,
    pauli_weights_soa,
    propagate_operator,
)
from clifford_qc.soa_kernel import PauliSoA, int_codes_to_array, soa_add


def exact_statevector_evolve(program: Program, psi0: np.ndarray) -> np.ndarray:
    """Apply a bound rotor-only Program to a 2^n statevector exactly."""
    psi = psi0.astype(np.complex128, copy=True)
    for op in program.ops:
        if not isinstance(op, Rotor):
            raise TypeError("exact_statevector_evolve expects bound Rotor ops")
        theta = float(op.angle)
        p_psi = apply_pauli_sum(op.word.to_mv(), psi)
        psi = math.cos(theta / 2.0) * psi - 1j * math.sin(theta / 2.0) * p_psi
    return psi


def build_2d_tfim_programs(rows: int, cols: int, J: float, h: float, T: float, L_U: int, L_V: int):
    n = rows * cols
    zz_labels: list[str] = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                j = r * cols + (c + 1)
                lbl = ["I"] * n; lbl[i] = "Z"; lbl[j] = "Z"
                zz_labels.append("".join(lbl))
            if r + 1 < rows:
                j = (r + 1) * cols + c
                lbl = ["I"] * n; lbl[i] = "Z"; lbl[j] = "Z"
                zz_labels.append("".join(lbl))
    x_labels = ["I" * i + "X" + "I" * (n - i - 1) for i in range(n)]
    y_labels = ["I" * i + "Y" + "I" * (n - i - 1) for i in range(n)]

    dt_u = T / L_U
    target = Program(n)
    for _ in range(L_U):
        for w in zz_labels:
            target.rotor(w, -2.0 * J * dt_u)
        for w in x_labels:
            target.rotor(w, -2.0 * h * dt_u)

    dt_v = T / L_V
    trotter1 = Program(n)
    for _ in range(L_V):
        for w in zz_labels:
            trotter1.rotor(w, -2.0 * J * dt_v)
        for w in x_labels:
            trotter1.rotor(w, -2.0 * h * dt_v)

    trotter2 = Program(n)
    for _ in range(L_V):
        for w in x_labels:
            trotter2.rotor(w, -h * dt_v)
        for w in zz_labels:
            trotter2.rotor(w, -2.0 * J * dt_v)
        for w in x_labels:
            trotter2.rotor(w, -h * dt_v)

    # Hardware-friendly ansatz: identical 2Q ZZ count to L_V Trotter,
    # with trainable 1Q X and Y rotations (zero extra 2Q gates).
    # Tie bulk/boundary symmetry? Keep per-gate parameters for general geometry.
    ansatz = Program(n)
    x0: list[float] = []
    p_id = 0
    for _ in range(L_V):
        for w in x_labels:
            ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(-h * dt_v); p_id += 1
        for w in y_labels:
            ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(0.0); p_id += 1
        for w in zz_labels:
            ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(-2.0 * J * dt_v); p_id += 1
        for w in x_labels:
            ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(-h * dt_v); p_id += 1
        for w in y_labels:
            ansatz.rotor(w, Parameter(f"p{p_id}")); x0.append(0.0); p_id += 1

    return n, len(zz_labels), target, trotter1, trotter2, ansatz, x0


def bench_tfim(rows: int, cols: int, T: float, L_U: int, L_V: int, schedule: tuple[TruncationPolicy, ...]):
    J, h = 1.0, 1.5
    n, n_zz, target, t1, t2, ansatz, x0 = build_2d_tfim_programs(rows, cols, J, h, T, L_U, L_V)
    probes = local_pauli_probes(n, letters=("X", "Z"))  # 2n probes generate the full algebra

    cfg = CompressionConfig(schedule=schedule, maxiter=40, ftol=1e-11)
    res = compress_program(target, ansatz, probes, x0=x0, config=cfg)

    # Independent exact statevector validation on |0...0> and |+...+>
    psi_zero = np.zeros(1 << n, dtype=np.complex128); psi_zero[0] = 1.0
    psi_plus = np.full(1 << n, 1.0 / math.sqrt(1 << n), dtype=np.complex128)

    def state_infidelity(prog_a: Program, prog_b: Program, psi0: np.ndarray) -> float:
        va = exact_statevector_evolve(prog_a, psi0)
        vb = exact_statevector_evolve(prog_b, psi0)
        return float(1.0 - abs(np.vdot(va, vb)) ** 2)

    inf_t1_0 = state_infidelity(target, t1, psi_zero)
    inf_t2_0 = state_infidelity(target, t2, psi_zero)
    inf_ac_0 = state_infidelity(target, res.program, psi_zero)

    inf_t1_p = state_infidelity(target, t1, psi_plus)
    inf_t2_p = state_infidelity(target, t2, psi_plus)
    inf_ac_p = state_infidelity(target, res.program, psi_plus)

    print(
        f"\n=== {rows}x{cols} 2D TFIM (n={n}, 4^n={4**n:,}) | T={T} | "
        f"L_U={L_U} ({L_U*n_zz} ZZ) -> L_V={L_V} ({L_V*n_zz} ZZ, {L_U/L_V:.1f}x 2Q compression) ==="
    )
    print(f"  ACOP training: peak_terms={res.peak_terms}, evals={res.evaluations}, wall={res.wall_seconds:.2f}s")
    for st in res.stage_history:
        print(
            f"    stage {st['stage']}: tau={st['threshold']}, max_w={st['max_weight']}, "
            f"loss {st['initial_loss']:.5f} -> {st['final_loss']:.5f}, peak={st['peak_terms']}, "
            f"time={st['wall_seconds']:.2f}s"
        )
    print(
        f"  |0...0> state infidelity: T1={inf_t1_0:.6f}, T2={inf_t2_0:.6f}, "
        f"ACOP={inf_ac_0:.6f} ({inf_t1_0/max(inf_ac_0,1e-15):.1f}x vs T1, {inf_t2_0/max(inf_ac_0,1e-15):.1f}x vs T2)"
    )
    print(
        f"  |+...+> state infidelity: T1={inf_t1_p:.6f}, T2={inf_t2_p:.6f}, "
        f"ACOP={inf_ac_p:.6f} ({inf_t1_p/max(inf_ac_p,1e-15):.1f}x vs T1, {inf_t2_p/max(inf_ac_p,1e-15):.1f}x vs T2)"
    )


def bench_hubbard_12q(*, reference_threshold: float = 1e-4):
    """Compare truncations against a reference with a reported HS error bound."""
    hub = hubbard(6, t=1.0, U=4.0)  # 6-site chain -> 12 qubits
    n = hub.n
    T, steps = 0.25, 3
    dt = T / steps
    prog = Program(n)
    h_terms = [(c.real, code) for code, c in hub.hamiltonian.terms.items() if code != 0 and abs(c.real) > 1e-12]
    for _ in range(steps):
        for c, code in h_terms:
            prog.append(Rotor(PauliWord(n, code), 2.0 * c * dt))

    # Long-range JW hopping probe: X_0 Z_1..Z_8 X_9 (weight 10, Clifford grade 2)
    probe = PauliWord.from_label("X" + "Z" * 8 + "XII", n)
    probe_soa = PauliSoA(n, int_codes_to_array(n, [probe.code]), np.array([1.0 + 0j]))
    print(
        f"\n=== 6-site Hubbard (n={n}, JW) | {steps} Trotter steps ({len(prog.ops)} rotors), T={T} ==="
    )
    print(
        f"  Probe XZZZZZZZZXII: Pauli weight={int(pauli_weights_soa(probe_soa)[0])}, "
        f"Clifford grade={int(clifford_grades_soa(probe_soa)[0])}"
    )

    ref_pol = TruncationPolicy(threshold=reference_threshold)
    t0 = time.perf_counter()
    ref_soa, ref_rep = propagate_operator(prog, probe_soa, policy=ref_pol)
    t_ref = time.perf_counter() - t0
    print(
        f"  Reference (tau={reference_threshold:g}): final={ref_rep.final_terms}, peak={ref_rep.peak_terms}, "
        f"cum_hs_drop={ref_rep.cum_hs_drop:.4e}, time={t_ref:.2f}s"
    )

    for name, pol in [
        ("Pauli weight <= 8", TruncationPolicy(max_weight=8)),
        ("Clifford grade <= 4", TruncationPolicy(max_grade=4)),
        ("Clifford grade <= 6", TruncationPolicy(max_grade=6)),
        ("Adaptive l2=5e-3/step", TruncationPolicy(l2_drop_budget=5e-3)),
        ("Adaptive tau=1e-2", TruncationPolicy(threshold=1e-2)),
    ]:
        t0 = time.perf_counter()
        got, rep = propagate_operator(prog, probe_soa, policy=pol)
        dt_s = time.perf_counter() - t0
        err = soa_add(ref_soa, -got, tol=0.0).norm_hs() / math.sqrt(2 ** n)
        print(
            f"  {name:24s} | peak={rep.peak_terms:5d} | final={rep.final_terms:5d} | "
            f"HS err vs ref={err:.4e} | cum_drop={rep.cum_hs_drop:.4e} | time={dt_s:.2f}s"
        )


if __name__ == "__main__":
    bench_tfim(
        rows=3, cols=4, T=0.35, L_U=10, L_V=2,
        schedule=(
            TruncationPolicy(threshold=2e-2, max_weight=4),
            TruncationPolicy(threshold=4e-3, max_weight=5),
        ),
    )
    bench_tfim(
        rows=4, cols=4, T=0.30, L_U=10, L_V=2,
        schedule=(
            TruncationPolicy(threshold=2e-2, max_weight=4),
            TruncationPolicy(threshold=5e-3, max_weight=5),
        ),
    )
    bench_hubbard_12q()
