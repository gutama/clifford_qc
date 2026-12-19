# Qiskit execution and community Hamiltonians

[Results by instance](../benchmarks/community/results.md) · [Raw seed data](../benchmarks/community/screen.json.gz) · [Reproduction](#reproduction)

## What the screen found

Classical selected CI reproduced the noiseless A-CASE energies within 1e−8 mHa on
all 34 primary cases at the same nominal basis size. It used zero quantum shots.
That agreement matters because both methods have access to a large fraction of
the spin sector. This experiment provides no evidence of quantum advantage.

Each count below gives the number of instances reaching the target at a tested
budget. We used the empirical 90th percentile of absolute error across 32 seeds
for each sampled arm. The classical column uses the exact selected-space error.
The three Newton controls are excluded from the counts.

| System | Cases | A-CASE 1.6 / 0.16 mHa | ADAPT-GCIM 1.6 / 0.16 mHa | Selected CI 1.6 / 0.16 mHa |
|---|---:|---:|---:|---:|
| N₂ | 11 | 11 / 11 | 0 / 0 | 11 / 11 |
| FeS quintet | 14 | 14 / 14 | 13 / 9 | 14 / 14 |
| [2Fe–2S] reduced | 3 | 3 / 3 | 3 / 1 | 3 / 3 |
| U₂ | 6 | 6 / 3 | 0 / 0 | 6 / 4 |
| All primary cases | 34 | 34 / 31 | 16 / 10 | 34 / 32 |

U₂ illustrates the difference between finite-shot error and basis truncation.
At 2.48 Å the noiseless A-CASE error is 0.1030 mHa. The first tested budget
to reach 0.16 mHa at the 90th percentile is 1e15 shots. At 2.0 and 2.8 Å
the noiseless errors already exceed 0.16 mHa. Classical SCI reaches that
target at 309 and 301 determinants respectively, compared with 301 and 295
in the fixed-M solutions. At 2.6 Å the noiseless error
is 0.1243 mHa and the 90th percentile still misses through 1e15 shots.

## Source and spin audit

The benchmark follows [Sundar et al., arXiv:2601.10813v1](https://arxiv.org/abs/2601.10813v1).
For the diatomics we use the released interleaved Jordan–Wigner operators
from [Benchmark-QC](https://github.com/srivathsanps-quantum/Benchmark-QC/tree/2ff880b07b241e95bb9db5681f054dd68252e45e).
The archives contain 11 N₂, 22 FeS and six U₂ entries. We use the first
index for each distinct bond length and retain the other FeS indices in the
record. These repeats have matching reference energies and can differ in
Pauli coefficients. Each comparison fixes the source orbitals and their order
for all arms. Each source reference must agree with the corresponding
diagonalization to 1e−8 Ha.

* **FeS.** The archived CASCI energies agree with the lowest state at
  (Nα,Nβ) = (5,1). At 10 of 14 distances, from 2.6 Å onward, that state's
  ⟨S²⟩ is 12 (septet). We target S = 2, with ⟨S²⟩ = 6. Using the archived
  values directly would introduce gaps of 0.164–8.587 mHa.
* **U₂.** At 2.0 Å the lowest Mₛ = 0 state is a triplet 12.652 mHa below
  the archived singlet. We target the singlet across the entire curve.
* **[2Fe–2S].** The cited Benchmark-QC revision lacks the three cluster
  operators. We reconstructed contiguous CAS windows from the
  [Li–Chan 30e,20o FCIDUMP](https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters/tree/9a08b9de0af9a28b70fffaf9c88318a28ef256b8).
  The cycle-50 RHF orbitals recover Table 1 within 0.001 mHa. RHF had
  **not converged** at this point. The table agreement guided the choice
  of this snapshot and cannot establish identical orbitals. Each reduced
  CASCI solve converged. We used its own singlet reference for scoring.
  The Newton-converged RHF orbitals give a separate sensitivity check.

| Cluster | Table 1 (Ha) | Cycle 50 (Ha) | Converged RHF orbitals (Ha) | Change from cycle 50 (mHa) |
|---|---:|---:|---:|---:|
| 4e,4o | −116.154749 | −116.154749988 | −116.154605056 | +0.14493 |
| 6e,6o | −116.156259 | −116.156259828 | −116.156150541 | +0.10929 |
| 8e,6o | −116.158572 | −116.158572280 | −116.158484563 | +0.08772 |

## Comparison protocol

The [simulation](../benchmarks/community/compare.py) uses ideal, independent
signed Hadamard-test outcomes. It uses exact sector contractions to generate
binomial sufficient statistics. Only the sampled entries go to the selectors
and final solves. The hardware rehearsal below is a separate integration test.
The cost model excludes state synthesis, circuit depth, calibration and device
noise. It does not estimate the cost of the calibrated QWC manuscript pipeline.

We project lexicographically ordered determinants into the desired S² eigenspace
and reorthogonalize twice, starting with the prefix-filled highest-weight
reference. The resulting configuration state functions (CSFs) are common to
all arms. Nominal basis sizes are 16 of 20, 32 of 35, 80 of 105 and 120 of 175
for the four possible spin-sector dimensions. Effective GCIM rank can be lower.
Each method works in its own declared candidate family.

* **A-CASE.** Use the orthogonal specialization of the two-by-two energy
  lowering score. The candidates are the remaining CSFs. Pay for all D
  diagonal entries and a new column against every remaining candidate at
  each addition. This costs D + (M−1)(2D−M)/2 distinct selection entries.
  The final solve uses M(M+1)/2 fresh Hamiltonian estimates and exact
  orthogonality. This is a matrix-element cache, distinct from a QWC word bank.
* **ADAPT-GCIM.** Use the project's fixed π/4 rule with spin-projected,
  spin-projection-preserving singles and doubles. At each step score all
  unused gradients on the cumulative state and add the single-generator
  and cumulative states, counting their first coincidence once. With P
  generators and k = M/2 steps, selection costs kP−k(k−1)/2 estimates.
  Selection depends only on the surrogate, so we solve the projected problem
  once at the end. Measure all upper Hamiltonian entries and off-diagonal
  overlaps (M² estimates). Normalize on overlap eigenvalues above
  max(1e−9, 3√(M/r)), where r is the minimum final shots per entry.
  This is a matched-size SD baseline. The paper used system-specific
  pools, including generalized or repeated operators on U₂. Its published
  errors are separate from the simulations here.
* **Classical selected CI.** Grow from the same reference by exact
  Epstein–Nesbet scoring, coupling squared divided by the absolute diagonal
  gap floored at 1e−10 Ha. No sampling or orbital optimization enters this
  arm. The archive also records the largest EN prefix at each attainable
  determinant count as [CSF count, error in mHa]. For a sampled determinant
  cap, use the largest recorded count at or below it. A CSF can cover
  several determinants, so a cap can fall between attainable counts.

Remove the known identity term before sampling H. Draw a nonidentity Pauli
with probability proportional to its coefficient magnitude, absorb its sign
and scale the outcome by the coefficient one-norm L. For a real transition
with mean μ this gives a positive-outcome probability (1+μ/L)/2. Use scale
1 for overlaps and 2L for gradients, since each bare excitation generator
has Pauli one-norm one. Both states have the target spin and H preserves
spin, so the projected gradient equals the bare-generator contraction.
Restore the identity as a scalar energy shift after solving.

Each total budget from 1e7 through 1e15 in decades is split equally between
selection and independent final measurements. Within a stage, divide
uniformly across entries and distribute integer remainders in traversal
order. Seeds 0–31 are reused across budgets. The results give the first
tested budget meeting the threshold at the 16th or 29th ordered absolute
error. A missing crossing is censored. These are empirical grid crossings,
without interpolation, guarantees of monotonicity or confidence bounds.

## Qiskit V2

Install with `python -m pip install -e '.[qiskit]'`. The example
`python -m examples.qiskit_local` runs both primitives on FakeManilaV2
with a nontrivial layout, 4,096 sampler shots and 500 bootstrap replicates.
It uses no cloud credentials. Tested with Qiskit 2.6.3, Runtime 0.53.0 and Aer
0.18.4. See [IBM local testing mode](https://quantum.cloud.ibm.com/docs/en/guides/local-testing-mode).

```python
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from clifford_qc.bridges.qiskit_bridge import (
    estimator_pub, sampler_pub, bitarray_batch, covariance_of_means, bootstrap_means,
)
from clifford_qc.ir import Program, PauliSum, PauliWord
from clifford_qc.measurement.cache import GroupedWordCache

prep = Program(2).clifford("H", 0).clifford("CX", 0, 1)
pub = estimator_pub(prep, [PauliSum.from_labels({"ZZ": 1})])
ev = StatevectorEstimator().run([pub]).result()[0].data.evs[0]
words = [PauliWord.from_label(label) for label in ("ZI", "IZ", "ZZ")]
setting = sampler_pub(prep, words, shots=2048)
bits = StatevectorSampler(seed=3).run([setting]).result()[0].data.meas
batch = bitarray_batch(bits, words, state_key=prep.to_json())
cache = GroupedWordCache(2)
cache.add_batch(batch)
cov = covariance_of_means(batch.groups[0])
draws = bootstrap_means(batch.groups[0], replicates=500, seed=4)
```

Pass bindings via `values` and include them in the state key. For ISA circuits
supply `pass_manager` to both builders. The Estimator applies the transpiler
layout and returns marginal estimates. The Sampler measures a commuting
product basis in sorted logical support order. Use `positions` for custom
classical wiring and `loc` for one binding in a shaped BitArray. Covariance
uses the unbiased sample covariance divided by the shot count. Bootstrap
draws resample whole outcomes. For a Ritz bootstrap feed one batch per
`SharedMeasurement.groups` setting to the same cache and call
`bootstrap_ritz_samples`, as in [the integration test](../tests/test_qiskit_bridge.py).

## HamLib

Install `.[hamlib]` and select a scalar OpenFermion QubitOperator dataset.
The reader checks v1.1 width, term count and one-norm when available.
Version and encoding are caller declarations. Supply `n_qubits` when a
v1.0 operator has unused trailing wires.

```python
from clifford_qc.bridges.hamlib import load_hamlib
entry = load_hamlib("H2.hdf5", "/ham_JW-4", version="v1.1", encoding="JW")
print(entry.operator.to_labels(), entry.dataset_sha256)
```

The [HamLib](https://quantum-journal.org/papers/q-2024-12-11-1559/) v1.1
screen checks equality of complete spectra at 4, 6 and 8 qubits across
Jordan–Wigner, Bravyi–Kitaev and parity encodings. For example, at 8 qubits
the three greedy QWC counts are 68, 54 and 58 with identical spectra.

## Reproduction

Run from the repository root. The pinned Benchmark-QC NPZs contain Python
objects. The loader checks their SHA-256 digests before deserialization.
Only use the trusted archives. The raw record contains source indices,
digests, runtime versions, spin diagnostics, costs and signed seed errors.

```bash
python -m pip install -e '.[molecular,pennylane,hamlib]' numpy==2.3.5 scipy==1.17.0 pyscf==2.15.1 pennylane==0.45.1 h5py==3.16.0
git clone https://github.com/srivathsanps-quantum/Benchmark-QC.git /tmp/Benchmark-QC
git -C /tmp/Benchmark-QC checkout 2ff880b07b241e95bb9db5681f054dd68252e45e
curl -fL https://raw.githubusercontent.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters/9a08b9de0af9a28b70fffaf9c88318a28ef256b8/Fe2S2_and_Fe4S4/Fe2S2/fe2s2 -o /tmp/fe2s2
curl -fL https://portal.nersc.gov/cfs/m888/dcamps/hamlib/chemistry/electronic/standard/H2.zip -o /tmp/H2.zip
unzip /tmp/H2.zip H2.hdf5 -d /tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.community.run /tmp/Benchmark-QC /tmp/fe2s2 /tmp/H2.hdf5 --jobs 4 --out /tmp/replay.json.gz
python -m benchmarks.community.report /tmp/replay.json.gz > /tmp/replay.md
diff -u benchmarks/community/results.md /tmp/replay.md
```

Without an argument the report command renders the checked-in archive. Small numerical changes
in the orbital preparation or nearly tied gradient scores can change paths
across BLAS and library versions. Inspect the spin and orbital checks before
comparing results from a different stack.
