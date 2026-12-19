"""Run both V2 primitives on a local noisy backend without an IBM account."""

from ..capabilities import require

require("qiskit_runtime", feature=__name__)

import qiskit_aer
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from clifford_qc.bridges.qiskit_bridge import (
    bitarray_batch,
    bootstrap_means,
    covariance_of_means,
    estimator_pub,
    sampler_pub,
)
from clifford_qc.ir import PauliSum, PauliWord, Program
from clifford_qc.measurement.cache import GroupedWordCache


def rehearse(shots=4096):
    backend = FakeManilaV2()
    pm = generate_preset_pass_manager(
        backend=backend, optimization_level=1, initial_layout=[2, 1], seed_transpiler=42
    )
    prep = Program(2).clifford("H", 0).clifford("CX", 0, 1).clifford("X", 1)
    obs = PauliSum.from_labels({"ZZ": 1})
    pub = estimator_pub(prep, [obs], pass_manager=pm, precision=shots**-0.5)
    ev = EstimatorV2(mode=backend).run([pub]).result()[0].data.evs[0]
    words = [PauliWord.from_label(w) for w in ("ZI", "IZ", "ZZ")]
    sample = sampler_pub(prep, words, shots=shots, pass_manager=pm)
    bits = SamplerV2(mode=backend).run([sample]).result()[0].data.meas
    batch = bitarray_batch(bits, words, state_key=prep.to_json())
    cache = GroupedWordCache(2)
    cache.add_batch(batch)
    (group,) = batch.groups
    draws = bootstrap_means(group, replicates=500, seed=42)
    return dict(
        aer_version=qiskit_aer.__version__,
        backend=backend.name,
        sampler_shots=cache.total_shots,
        estimator_zz=float(ev),
        sampler_zz=batch.mean(words[-1].code),
        covariance=covariance_of_means(group).tolist(),
        bootstrap_zz_sd=float(draws[:, 2].std(ddof=1)),
    )
