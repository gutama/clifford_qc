"""Qiskit V2 PUBs and joint QWC data. No service, credentials or job submission."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from ..backends.protocol import GroupSample, MeasurementBatch
from ..capabilities import require
from ..ir import PauliSum, PauliWord, Program, Rotor
from ..measurement.grouping import shared_basis

require("qiskit_bridge", feature=__name__)

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.primitives.containers import BitArray, EstimatorPub, SamplerPub
from qiskit.quantum_info import SparsePauliOp


def to_sparse_pauli_op(operator: PauliSum) -> SparsePauliOp:
    """Keep wire numbers fixed. Qiskit prints wire zero last."""
    terms = [(w.label[::-1], c) for w, c in operator.items()]
    return SparsePauliOp.from_list(terms or [("I" * operator.n, 0.0)])


def from_sparse_pauli_op(operator: SparsePauliOp) -> PauliSum:
    terms: dict[int, complex] = {}
    for label, c in operator.to_list():
        code = PauliWord.from_label(label[::-1]).code
        terms[code] = terms.get(code, 0j) + complex(c)
    return PauliSum(operator.num_qubits, terms)


def to_circuit(program: Program, values=None) -> QuantumCircuit:
    """Lower the bound state preparation only. PUBs supply the measurement."""
    bindings = program.parameters.bind(values)
    circuit = QuantumCircuit(program.n)
    for op in program.ops:
        if isinstance(op, Rotor):
            angle = op.resolved_angle(bindings)
            support = op.word.support()
            if not support:
                circuit.global_phase -= angle / 2
                continue
            label = "".join(op.word.letter(i) for i in reversed(support))
            circuit.append(PauliEvolutionGate(SparsePauliOp(label), time=angle / 2), list(support))
        else:
            getattr(circuit, op.name.lower())(*op.qubits)
    return circuit


def estimator_pub(
    program: Program,
    observables: Sequence[PauliSum],
    values=None,
    *,
    precision: float | None = None,
    pass_manager=None,
) -> EstimatorPub:
    """One bound PUB with a vector of expectation values, optionally in ISA layout."""
    if not observables or any(o.n != program.n or not o.is_hermitian() for o in observables):
        raise ValueError("supply nonempty Hermitian observables of the program width")
    if precision is not None and (not np.isfinite(precision) or precision < 0):
        raise ValueError("precision must be finite and nonnegative")
    circuit = to_circuit(program, values)
    ops = [to_sparse_pauli_op(o) for o in observables]
    if pass_manager is not None:
        circuit = pass_manager.run(circuit)
        if circuit.layout is not None:
            ops = [o.apply_layout(circuit.layout) for o in ops]
    return EstimatorPub.coerce((circuit, ops), precision=precision)


def _basis(n: int, words: Sequence[PauliWord]) -> dict[int, str]:
    if not words or any(w.n != n or not w.code for w in words):
        raise ValueError("use nonidentity words of the circuit width")
    if len(set(words)) != len(words):
        raise ValueError("duplicate word")
    return dict(sorted(shared_basis(words).items()))


def sampler_pub(
    program: Program,
    words: Sequence[PauliWord],
    values=None,
    *,
    shots: int,
    pass_manager=None,
    register: str = "meas",
) -> SamplerPub:
    """Measure a QWC group into a compact register in increasing logical wire order."""
    basis = _basis(program.n, words)
    circuit = to_circuit(program, values)
    bits = ClassicalRegister(len(basis), register)
    circuit.add_register(bits)
    for j, (q, axis) in enumerate(basis.items()):
        if axis == "Y":
            circuit.sdg(q)
        if axis != "Z":
            circuit.h(q)
        circuit.measure(q, bits[j])
    if pass_manager is not None:
        circuit = pass_manager.run(circuit)
    return SamplerPub.coerce(circuit, shots=shots)


def bitarray_histogram(
    bits: BitArray, *, loc: tuple[int, ...] | None = None, positions: Sequence[int] | None = None
) -> dict[str, int]:
    """Return joint counts, first requested classical bit on the left.

    Require an explicit binding for parameter sweeps. get_counts(None) would
    pool different states. Positions address this register, not physical wires.
    """
    if loc is None:
        loc = ()
    if len(loc) != len(bits.shape) or any(i < 0 or i >= s for i, s in zip(loc, bits.shape)):
        raise ValueError("select exactly one valid PUB location")
    order = tuple(range(bits.num_bits) if positions is None else positions)
    if (
        not order
        or len(set(order)) != len(order)
        or any(i < 0 or i >= bits.num_bits for i in order)
    ):
        raise ValueError("positions must be distinct valid register indices")
    hist: Counter[str] = Counter()
    for key, count in bits.get_counts(loc).items():
        hist["".join(key[-1 - i] for i in order)] += count
    return dict(hist)


def bitarray_batch(
    bits: BitArray,
    words: Sequence[PauliWord],
    *,
    state_key: object,
    loc: tuple[int, ...] | None = None,
    positions: Sequence[int] | None = None,
) -> MeasurementBatch:
    """Decode a single sampler setting for GroupedWordCache and bootstrap_ritz.

    For other circuits, give the classical positions of the sorted logical
    support explicitly. The state key must identify the actual preparation.
    """
    if not words or state_key is None:
        raise ValueError("words and a state key are required")
    n = words[0].n
    basis = _basis(n, words)
    if len(basis) != (bits.num_bits if positions is None else len(positions)):
        raise ValueError("register mapping must match logical support")
    hist = bitarray_histogram(bits, loc=loc, positions=positions)
    group = GroupSample(
        tuple(basis), tuple(basis.items()), hist, bits.num_shots, tuple(w.code for w in words)
    )
    signs = _signs(group)
    counts = np.array(list(hist.values()), dtype=np.int64)
    plus = counts @ (signs > 0)
    return MeasurementBatch(
        n,
        dict.fromkeys(group.word_codes, group.shots),
        dict(zip(group.word_codes, plus)),
        1,
        (group,),
        state_key,
    )


def _signs(group: GroupSample) -> np.ndarray:
    if group.setting_key is not None or not group.word_codes:
        raise ValueError("expected a QWC group with assigned words")
    mask = np.array(
        [[bool((code >> (2 * q)) & 3) for code in group.word_codes] for q in group.support],
        dtype=int,
    )
    return 1 - 2 * (np.array([list(k) for k in group.hist], dtype=int) @ mask % 2)


def covariance_of_means(group: GroupSample) -> np.ndarray:
    """Sample covariance divided by shots, in group.word_codes order."""
    if group.shots < 2:
        raise ValueError("covariance requires at least two shots")
    counts = np.array(list(group.hist.values()))
    signs = _signs(group)
    centered = signs - counts @ signs / group.shots
    return (centered.T * counts) @ centered / (group.shots * (group.shots - 1))


def bootstrap_means(group: GroupSample, *, replicates: int, seed: int) -> np.ndarray:
    """Resample joint outcomes, preserving all correlations within a shot."""
    if replicates < 2 or not group.shots:
        raise ValueError("require shots and at least two replicates")
    probabilities = np.array(list(group.hist.values())) / group.shots
    draws = np.random.default_rng(seed).multinomial(group.shots, probabilities, size=replicates)
    return draws @ _signs(group) / group.shots
