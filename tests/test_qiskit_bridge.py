"""Cross-check V2 PUBs, bit order, joint uncertainty and offline IBM Runtime."""

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.primitives.containers import BitArray
from qiskit.quantum_info import SparsePauliOp, Statevector

from clifford_qc.bridges.qiskit_bridge import (
    bitarray_batch,
    bitarray_histogram,
    bootstrap_means,
    covariance_of_means,
    estimator_pub,
    from_sparse_pauli_op,
    sampler_pub,
    to_circuit,
    to_sparse_pauli_op,
)
from clifford_qc.ir import PauliSum, PauliWord, Parameter, Program, expectation_value
from clifford_qc.measurement.cache import GroupedWordCache


def words(*labels):
    return [PauliWord.from_label(s) for s in labels]


def test_observable_roundtrip_and_wire_order():
    op = PauliSum.from_labels({"XYI": 2j, "ZII": 1.2, "III": -1})
    other = to_sparse_pauli_op(op)
    assert dict(other.to_list()) == {"IYX": 2j, "IIZ": 1.2, "III": -1}
    assert from_sparse_pauli_op(other).terms == op.terms
    assert not from_sparse_pauli_op(SparsePauliOp.from_list([("X", 1), ("X", -1)])).terms
    assert not from_sparse_pauli_op(to_sparse_pauli_op(PauliSum(3))).terms
    with pytest.raises(ValueError):
        estimator_pub(Program(3), [op])


def test_estimator_rotors_phase_and_binding():
    prep = Program(3).clifford("X", 0).rotor("YIX", Parameter("a")).rotor("III", 0.7)
    obs = [PauliSum.from_labels({s: 1}) for s in ("ZII", "IIZ", "XIX")]
    result = StatevectorEstimator().run([estimator_pub(prep, obs, {"a": 0.3})]).result()[0]
    assert result.data.evs == pytest.approx([expectation_value(prep, o, [0.3]) for o in obs])
    assert Statevector.from_instruction(to_circuit(prep, [0.3])).data[1] == pytest.approx(
        np.cos(0.15) * np.exp(-0.35j)
    )
    with pytest.raises(ValueError):
        estimator_pub(prep, obs)


def test_sparse_support_y_rotation_and_compact_register():
    prep = Program(4).clifford("X", 0).clifford("H", 3).clifford("S", 3)
    group = words("ZIII", "IIIY", "ZIIY")
    pub = sampler_pub(prep, group, shots=31, register="read")
    result = StatevectorSampler(seed=11).run([pub]).result()[0]
    batch = bitarray_batch(result.data.read, group, state_key="example")
    assert batch.groups[0].hist == {"10": 31}
    assert batch.groups[0].support == (0, 3)
    assert [batch.mean(w.code) for w in group] == [-1, 1, -1]
    assert batch.hardware_shots == 31
    with pytest.raises(ValueError):
        sampler_pub(prep, words("XIII", "ZIII"), shots=10)


def test_sweeps_register_mapping_and_covariance():
    bits = BitArray.from_samples(["100", "011", "100", "011", "010", "010", "010", "010"]).reshape(
        2, 4
    )
    with pytest.raises(ValueError):
        bitarray_histogram(bits)
    assert bitarray_histogram(bits, loc=(1,), positions=[1, 2]) == {"10": 4}
    group = words("ZI", "IZ", "ZZ")
    batch = bitarray_batch(bits, group, loc=(0,), positions=[0, 2], state_key="psi")
    (sample,) = batch.groups
    assert np.allclose(
        covariance_of_means(sample), np.array([[1, -1, 0], [-1, 1, 0], [0, 0, 0]]) / 3
    )
    draws = bootstrap_means(sample, replicates=500, seed=7)
    assert np.all(draws[:, 0] == -draws[:, 1]) and np.all(draws[:, 2] == -1)
    cache = GroupedWordCache(2)
    cache.add_batch(batch)
    assert cache.total_shots == 4
    with pytest.raises(ValueError, match="states"):
        cache.add_batch(bitarray_batch(bits, group, loc=(1,), positions=[0, 2], state_key="other"))
    with pytest.raises(ValueError):
        bitarray_batch(bits, group, loc=(1,), positions=[1, 1], state_key="psi")


def test_local_runtime():
    pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from examples.qiskit_local import rehearse

    result = rehearse(2048)
    assert result["sampler_shots"] == 2048
    assert result["sampler_zz"] < -0.45 and result["estimator_zz"] < -0.45
    assert result["covariance"][0][1] < 0


def test_sampler_to_shared_ritz_bootstrap():
    from clifford_qc import X, Z, ket_density
    from clifford_qc.measurement.session import SharedMeasurement
    from clifford_qc.subspace import MatrixElementBank, identity_generator
    from clifford_qc.subspace.uncertainty import bootstrap_ritz_samples

    bank = MatrixElementBank(ket_density(1, "0"), -Z(1, 0) + 0.2 * X(1, 0), [identity_generator(1)])
    shared = SharedMeasurement(bank)
    prep = Program(1)
    pubs = [sampler_pub(prep, g, shots=2000) for g in shared.groups]
    result = StatevectorSampler(seed=48).run(pubs).result()
    cache = GroupedWordCache(1)
    for pub, g in zip(result, shared.groups):
        cache.add_batch(bitarray_batch(pub.data.meas, g, state_key=prep.to_json()))
    point = shared.solve(cache)
    assert point.ground_energy == pytest.approx(-1, abs=0.02)
    draws = bootstrap_ritz_samples(shared, cache, replicates=40, seed=9, result=point)
    assert 0 < draws.std() < 0.01 and cache.total_shots == 4000
