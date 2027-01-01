# clifford_qc

Build spin and molecular Hamiltonians, compare eigensolvers, and estimate
how many measurements an energy calculation needs. The **Adaptive Clifford-Algebra Subspace Eigensolver (A-CASE)**
expands a reference state with operators and solves a small generalized
eigenvalue problem. Multiple matrix elements can reuse the same measured
Pauli words.

**Python 3.10+** · NumPy core · [Apache-2.0](LICENSE) · Research software

[Install](#install-from-source) · [Quick start](#quick-start) ·
[Solver guide](#choosing-a-solver) · [Examples](#examples) ·
[Validation](#validation) · [Papers](#documentation-and-papers)

## Latest developments

[Calibrated finite-shot energy estimation in molecular subspaces](paper_calibrated_subspace/manuscript.pdf)
asks how much accuracy we can recover by rescoring the same simulated
measurements. A *reader* is a signed parity of a setting's output bits
that measures one target Pauli word.

| Bank | Words | Settings | Readers |
|---|---:|---:|---:|
| H₂O | 16,811 | 1,344 | 108,019 |
| H₄ | 2,719 | 433 | 10,222 |
| LiH | 1,411 | 213 | 5,054 |
| BeH₂ | 295 | 32 | 669 |

The [reader audit](paper_calibrated_subspace/readers.csv) verified all
123,964 available target parities, including signs and masks.
[Reweighting the records](paper_calibrated_subspace/README.md#reader-and-calibration-audit)
reduced sensitivity to shared calibration errors. We combined it with
constraints on single-electron loss and rescored the same histograms in
40 fresh simulations per eight-qubit bank at 16M shots.

| Bank | Original RMSE (mHa) | Combined RMSE (mHa) | Original 95% interval hits | Combined 95% interval hits |
|---|---:|---:|---:|---:|
| H₄ | 0.736 | 0.694 | 39/40 | 39/40 |
| LiH | 0.729 | 0.254 | 37/40 | 38/40 |
| BeH₂ | 0.301 | 0.192 | 35/40 | 38/40 |

RMSE uses the sampled estimates. On BeH₂, reweighting alone narrowed intervals
while leaving the preparation-loss shift intact (coverage fell from 36/40 to
22/40); combining it with single-electron loss constraints gave a sampled MSE
interaction of −0.069 mHa² (95% CI [−0.107, −0.033]) and 38/40 hits. Paired
sampled-MSE intervals confirm gains on fresh LiH and BeH₂, whereas fresh H₄
([−0.176, +0.054] mHa²) and initial H₂O ([−0.312, +0.284] mHa²) remain
statistically unresolved. In a separate water study, averaging over endpoint
noise removed the apparent benefit of reallocating shots.
The [follow-up checks](paper_calibrated_subspace/README.md#endpoint-noise-and-interval-coverage)
report both results and test calibration reuse. The molecular measurements
all start from a Hartree–Fock determinant.

In the [original study](docs/restart/MIXED_CHANNEL.md), the first tested
budgets to reach 1.6 mHa RMSE against the noiseless bank root were 12M
shots for stretched H₂O, 8M for stretched H₄ and 6M for LiH and BeH₂.
That four-bank coverage study used archived IBM Guadalupe readout rates
and simulated correlations, drift and loss.

We also ran the 32-setting BeH₂ bank [twice on IBM Kingston](paper_calibrated_subspace/README.md#ibm-kingston-hardware-test).
The table gives signed errors relative to the bank root, with one conditional
standard error in mHa.

| Kingston run | Gate fit | Product inversion | TREX |
| --- | --- | ---: | ---: |
| 1 · Adjacent pairs | Single depth | +5.969 ± 0.224 | +3.325 ± 0.283 |
| 2 · Separated pairs | Single depth | +0.962 ± 0.280 | +1.208 ± 0.303 |
| 2 · Separated pairs | Depth one | −0.405 ± 0.296 | −0.165 ± 0.318 |

Layout, timing, probe design and shot counts changed together. Two runs
cannot establish which change mattered or how often intervals cover the
root. The error bars condition on the realized randomizations because
the archive pools counts across masks.
Epoch 1 measured a single probe depth. Epoch 2 measured two. Its
archived configuration uses the depth-one extrapolation. The readout
learner found no pair above its threshold, which sat about 30 standard
errors above zero, so learned blocks equal product inversion here.

A [rerun with 2026 ibm_boston readout rates](paper_calibrated_subspace/README.md#recent-device-readout-rates)
caps the planted correlations, which the original additive form cannot
carry at those lower error rates. Learned-block RMSE changed within paired
uncertainty on all four banks, while BeH₂ covariance coverage fell to
15/40 with all 25 misses above the bank root (22 on exact graphs; 15/40
for the selected energy as well). Repeating the BeH₂ four-fit comparison
under Boston rates confirmed that penalty alone collapsed coverage to 2/40
(3/40 on 40 fresh families 1200–1239), whereas adding loss constraints
eliminated the +0.366 mHa loss shift, reduced sampled RMSE to 0.140 mHa
(0.135 mHa fresh), and raised hits to 36/40 (35/40 fresh).
Loss constraints alone had more hits (38/40 and 37/40) with wider intervals.

The installed package supports [product readout calibration](clifford_qc/measurement/calibrated_readout.py).
The [study code](benchmarks/run_mixed_channel.py) also learns correlated blocks
and enforces equality within a fixed spin sector, and
[`examples/beh2_ibm_hardware.py`](examples/beh2_ibm_hardware.py) provides the
self-contained IBM Quantum runner and offline AerSimulator validator. See the
[reproduction guide](paper_calibrated_subspace/README.md) to run the study.

## Install from source

Clone the repository and install into your Python environment:

```bash
git clone https://github.com/gutama/clifford_qc.git
cd clifford_qc
python -m pip install -e .
python -m clifford_qc.verify
```

NumPy (`>=1.23`) is the only core runtime dependency. `clifford_qc.verify`
runs a smoke check and prints installed capabilities; it does not replay the
benchmark suite. For reproducible experiments, record `git rev-parse HEAD` and
the dependency environment.

### Optional dependencies

Install only the extras needed for your workflow (see [`pyproject.toml`](pyproject.toml)):

| Extra | Purpose |
|---|---|
| `research` | SciPy reference solvers, sparse/CSR splitting acceleration, and research workflows |
| `molecular` | SciPy + PySCF for the `molecular/` comparative benchmark suite |
| `chemistry` | PySCF + OpenFermion molecular input generation (reading supported FCIDUMP files needs only core) |
| `stim` | Stabilizer execution and legacy Stim tableau elimination measurement/restriction paths |
| `openfermion`, `pytket`, `pennylane`, `pyzx` | Individual ecosystem bridges |
| `qiskit` | [V2 PUBs, joint Sampler outcomes and local IBM Runtime rehearsal](docs/community.md#qiskit-v2) |
| `hamlib` | [HDF5 qubit Hamiltonians with release, key and encoding](docs/community.md#hamlib) |
| `bridges` | All bridge dependencies including Qiskit and HamLib |
| `cupy`, `torch` | Optional CUDA GPU backends for large `PauliSoA` operator products |
| `test` | Pytest, Hypothesis, coverage, Ruff, and Mypy |
| `release` | Distribution build and Twine metadata checks |

For example:

```bash
python -m pip install -e '.[research,stim]'
```

Bridge modules are imported explicitly from `clifford_qc.bridges` and support
documented operation subsets rather than arbitrary cross-framework portability.

The [chemistry benchmark](docs/community.md) compares A-CASE, ADAPT-GCIM and
fixed-orbital selected CI on N₂, quintet FeS, reduced [2Fe–2S] and U₂.
The [per-instance results](benchmarks/community/results.md) include selection costs,
spin checks and misses at both accuracy targets.

Inspect available capabilities without importing optional packages:

```bash
python -m clifford_qc.capabilities
```

```
  [yes] sparse_linalg                  extra=research
  [no ] pyzx_bridge                    extra=pyzx  (pip install -e '.[pyzx]')
```

`--require NAME` exits non-zero when a named capability is absent.
`capabilities.capabilities()` returns the same report as a dict, and every
missing-extra `ImportError` names the extra that provides it.

---

## Quick start

### Operator calculations

Prepare a Bell state and evaluate its correlations in the two-qubit Clifford algebra:

```python
from clifford_qc import CNOT, H, X, Z, evolve, expectation, ket_density

rho = evolve(ket_density(2, "00"), CNOT(2, 0, 1) * H(2, 0))
print(expectation(rho, X(2, 0) * X(2, 1)).real)  # 1.0
print(expectation(rho, Z(2, 0) * Z(2, 1)).real)  # 1.0
```

Qubit `0` is the leftmost character in a Pauli label, and multiplication
follows matrix order (rightmost gate acts first). For vectorized large-support
products, `n > 32` multiword codes, or zero-memo bank collation, see
`clifford_qc.soa_kernel` (`PauliSoA`, `build_soa_bank`) and
[CONVENTIONS.md](CONVENTIONS.md).

### Circuit programs

Build a parameterized program, absorb its Clifford frame, evaluate exact
gradients, and export OpenQASM 3:

```python
from clifford_qc import (
    Parameter, PauliSum, Program, absorb_cliffords, adjoint_gradient, to_qasm3,
)

theta = Parameter("theta")
program = (
    Program(2, parameters=[theta])
    .clifford("H", 0)
    .clifford("CX", 0, 1)
    .rotor("ZI", theta)
    .measure_expectation({"XX": 1.0})
    .measure_z(0, 1)
)
clifford_prefix, pure_rotors = absorb_cliffords(program, [0.4])
observable = PauliSum.from_labels({"XX": 1.0})
print(program.run([0.4]))
print(adjoint_gradient(program, observable, [0.4]))
print(to_qasm3(program, [0.4]))
```

For backward Heisenberg evolution of observables with certified Hilbert–Schmidt
and Pauli 1-norm truncation bounds, use `propagate_operator` with
`TruncationPolicy` from `clifford_qc.propagation`.

### Measurement planning from propagated operators

[Plan grouped measurements under noise](docs/propagated_measurement.md) with
`PropagatedCovariance` and `plan_propagated_measurement`. A truncated
Heisenberg calculation guides grouping, calibration effort and setting counts.
Fresh joint outcomes supply the energy. Run
`python -m benchmarks.propagated_measurement` for a four-qubit simulation
that checks the grouping decision against an independent forward calculation.

### Adaptive subspaces

Grow a small operator-response basis for a transverse-field Ising model:

```python
from clifford_qc import PauliWord
from clifford_qc.backends import ExactMVBackend
from clifford_qc.models import tfim
from clifford_qc.subspace import pauli_orbit, run_acase

model = tfim(4, J=1.0, h=1.0)
rho = ExactMVBackend().state(model.reference, ())
words = [PauliWord.from_label(label) for label in ("ZZII", "IZZI", "IIZZ")]
result = run_acase(
    rho, model.hamiltonian, pauli_orbit(words), max_size=3, kernel="auto"
)
print(result.energy, result.stopped_reason)
print(result.resources)
```

The example uses a deliberately small candidate pool and no ground-state
oracle. `kernel="auto"` (also the default in prepared-solve and molecular CLIs)
uses the vectorized `PauliSoA` path while historical replay can pin
`kernel="mv"`. An exact projected solve does not certify full-space
ground-state convergence. Convergence reporting is off by default; pass
`convergence=ConvergenceConfig(residual_tolerance=...)` (or see
[`examples/acase_convergence.py`](examples/acase_convergence.py)) to preflight
and evaluate the retained `H²` block under an explicit
`SecondMomentStoragePolicy` (default cap: `96,107,619` sparse coefficient
occurrences; see [storage-gate contract](REPRODUCING.md#phase-15-runtime-storage-gate)).
This bounds coefficients rather than peak memory; packed or streaming `(S, H)`
storage does not pack or evict the `H²` rows.

For repeated molecular workflows, [molecular/PIPELINE.md](molecular/PIPELINE.md)
separates cached FCIDUMP preparation, density-free determinant A-CASE solves
(`ExactProjectedProvider`), and optional sector validation. The complete
comparative suite lives in [`molecular/`](molecular/README.md):

```bash
python -m pip install -e '.[molecular]'
python -m molecular.run --molecules lih --max-additions 2 --complete-sd off
```

### Measurement planning and calibrated precision

**1. Weighted, noise-gated planning (NumPy-only graph-state default):**

```python
from clifford_qc.models import tfim
from clifford_qc.measurement import NoiseGatePolicy, evaluate_plan_variance, plan_measurement

model = tfim(4, J=1.0, h=1.0)
ham = model.hamiltonian.to_mv()
codes = sorted(c for c in ham.terms if c != 0)
gate = NoiseGatePolicy(two_qubit_error=0.005, max_relative_bias=0.05)
plan = plan_measurement(model.n, codes, block_size=2, weights=ham, noise_gate=gate)
metrics = evaluate_plan_variance(plan, ham, noise_gate=gate)
print(metrics.n_settings, metrics.r_hat, metrics.two_qubit_gates_max)
```

`SampledProjectedProvider` accepts opt-in `grouping="sorted_insertion"`,
`noise_gate`, `plan_metrics()`, and `with_ritz_plan(...)` without altering
frozen default circuit identities or elimination replay helpers
([WEIGHTED_MEASUREMENT.md](docs/restart/WEIGHTED_MEASUREMENT.md)).

**2. Rank-aware adaptive precision on a fixed bank:**

```python
from clifford_qc import I, X, Z, ket_density
from clifford_qc.backends.finite_shot import FiniteShotBackend
from clifford_qc.subspace import MatrixElementBank, SharedMeasurement, acquire_ritz_precision

bank = MatrixElementBank(
    ket_density(2, "00"), 0.5 * Z(2, 0) + 0.3 * X(2, 0) + 0.1 * Z(2, 1),
    [("I", I(2)), ("mixed", I(2) + 0.3 * X(2, 0) + 0.2 * Z(2, 1))],
)
shared = SharedMeasurement(bank)
backend = FiniteShotBackend(19)
groups = len(shared.groups)
result = acquire_ritz_precision(
    shared, backend, pilot_shots_per_group=250,
    round_budgets=[250 * groups, 1500 * groups, 6000 * groups, 24000 * groups],
    target_std_error=0.0016,  # Ha for molecular energies
)
print(result.stopped, result.energy, result.shots)
```

`acquire_ritz_precision` requires full rank to stay separated from the overlap
cutoff across two consecutive looks before stopping. An exhausted schedule is
not a successful precision stop, and these are heuristic guards for projected
energy, not chemical-accuracy or finite-sample guarantees. Predeclare
`max_bootstrap_half_width` and `bootstrap_replicates` to add an opt-in
bootstrap-width guard ([RANK_AWARE_STOP.md](docs/restart/RANK_AWARE_STOP.md)).
In the unified workflow, use `run_workflow(..., path="sampled_precision",
precision_config=PrecisionAcquisitionConfig(...))` (and optionally
`FiniteShotPolicy` for repair, rotation, constrained-ratio, sector control
variates, or anytime full-span intervals; see
[UNIFIED_WORKFLOW.md](docs/restart/UNIFIED_WORKFLOW.md),
[FINITE_SHOT_FRAMEWORK.md](docs/restart/FINITE_SHOT_FRAMEWORK.md)).

**3. Calibrated readout, scalable/bias-aware splitting, and guarded auto policy:**

- **Guarded fixed-budget workflow:** `run_workflow(provider, problem=...,
  unit=..., total_budget=..., seed=..., sampled_policy="auto",
  auto_options=SampledAutoOptions(calibration=..., gate_bias=...,
  bias_weight=1.0))` enforces pre-shot checks, independent pilot/endpoint
  separation, and frozen-quotient reporting
  ([AUTO_SAMPLED.md](docs/restart/AUTO_SAMPLED.md),
  [BIAS_AWARE_SPLITTING.md](docs/restart/BIAS_AWARE_SPLITTING.md)).
- **Lower-level calibrated pipeline:** `plan_readout_measurement`,
  `optimize_coefficient_split`, and `acquire_readout_ritz` support asymmetric
  finite calibration, shared calibration covariance, degree-1-reduced scalable
  covariance splitting (`ridge`), bias-aware splitting (`bias_weight`,
  `validation_bias_weight`), paired-contrast direction rescue
  ([DIRECTION_CONTRASTS.md](docs/restart/DIRECTION_CONTRASTS.md)), and
  independent frozen-direction ratios
  ([FROZEN_DIRECTIONS.md](docs/restart/FROZEN_DIRECTIONS.md),
  [CALIBRATED_READOUT.md](docs/restart/CALIBRATED_READOUT.md)).

### Residuals and folded roots

Compute Ritz residuals, folded-spectrum inclusion intervals and Kahan clusters from `SecondMomentBank`.

```python
from clifford_qc import PauliWord
from clifford_qc.backends import ExactMVBackend
from clifford_qc.models import tfim
from clifford_qc.subspace import (
    pauli_orbit, FoldedSpectrum, MatrixElementBank, SecondMomentBank,
    identity_generator, ritz_clusters,
)

model = tfim(4, J=1.0, h=1.0)
rho = ExactMVBackend().state(model.reference, ())
words = [PauliWord.from_label(label) for label in ("ZZII", "IZZI", "IIZZ")]
bank = MatrixElementBank(
    rho, model.hamiltonian, [identity_generator(model.n), *pauli_orbit(words)]
)
moments = SecondMomentBank(bank)
ritz = bank.solve()
print(moments.residual(ritz).residual_norm)           # true residual norm
root = FoldedSpectrum(moments).refined_ritz(ritz.energies[0])
print(root.residual_norm, root.weinstein_interval())  # contains an eigenvalue
for cluster in ritz_clusters(ritz, moments=moments).clusters:
    print(cluster.roots, cluster.interval())          # >= len(roots) eigenvalues
```

Exact pairings do not establish affordable finite-shot residual estimation on
the historical molecular banks (Q18-S1 and Q18-S4 read `NONE` under uniform
allocation). The separately declared
[Phase 15/16 completion](docs/restart/PHASE15_16_COMPLETION.md) provides
bounded sampled S/H/K and truncated Taylor real-time response families on
explicitly scoped small banks.

---

## Mathematical integration

The [mathematical guide](docs/measurement-math.md) follows the calculation
from Jordan–Wigner operators through subspace projection, Clifford readout
and uncertainty in the final energy ratio. For implementation details see
[operator conventions](CONVENTIONS.md), [vectorized kernels](docs/restart/SOA_KERNEL.md)
and [architecture](ARCHITECTURE.md).

## General resource allocation principle

Compare solvers at matched accuracy. Count all preparation, calibration,
pilot and endpoint measurements and report the classical memory budget.
Fewer settings can still cost more shots when their scores have higher
variance. The [allocation equations](docs/measurement-math.md#general-resource-allocation-principle)
connect these costs to the [weighted planner](docs/restart/WEIGHTED_MEASUREMENT.md)
and [precision controller](docs/restart/WEIGHTED_PRECISION.md).

## Choosing a solver

| Workflow | What changes during the calculation | Main tradeoff |
|---|---|---|
| VQE | Parameters of a fixed circuit | Repeated objective and gradient evaluations |
| ADAPT-VQE | Circuit generators and optimized parameters | Pool screening, optimization, and growing circuit depth |
| A-CASE | Virtual operator-response basis around a reference state | Projected matrix construction, overlap conditioning, subspace bias |
| QSCI / SQD | Determinants retained from computational-basis samples | Sampling coverage and classical projected diagonalization |
| Selected CI | Determinants selected classically | Classical control separating selection from quantum sampling |

Use A-CASE when expanding around an existing reference without preparing a
separate circuit for each basis direction (`workflows.adapt_warm_start` can
supply an ADAPT-VQE warm start). Compare total selection, measurement,
calibration, optimization, and classical costs at a matched accuracy target;
no method is uniformly preferable.

Two dedicated exact comparators also ship in `clifford_qc.algorithms`.

- **Exchange / CEO pools** (`exchange_pools`, `run_exchange_adapt`): exact
  sector comparison of generalized QE, OVP-only, and mixed-CEO pools with
  unmeasured quantum-shot costs and separate generic Pauli-ladder upper bounds
  ([Phase 17 CEO declaration](benchmarks/PHASE17_CEO_DECLARATION.md)).
- **Multi-root MORE-ADAPT** (`run_more_adapt`, requires `.[research]`):
  applies one QE unitary to multiple orthogonal occupation references and
  minimizes their mean energy
  ([Phase 17 MORE declaration](benchmarks/PHASE17_MORE_DECLARATION.md)).

```python
from clifford_qc.algorithms import run_more_adapt
from clifford_qc.models import hubbard

result = run_more_adapt(hubbard(2), [3, 6], max_iterations=4, max_parameters=4)
print(result["root_energies"])
```

The prepared-input CLI exposes exact A-CASE with determinant-excitation
candidates; other methods use Python APIs. For benchmark outcomes and negative
results (including the closed residual-packet line), follow the
[research evidence index](docs/README.md#research-evidence-and-reproduction).
No general speedup or ground-root guarantee follows from those studies.

---

## Examples

After installation, run these scripts from the repository root:

| Example | Demonstrates |
|---|---|
| [bell_chsh.py](examples/bell_chsh.py) | Bell-state correlations and diagnostics |
| [grover_2q.py](examples/grover_2q.py) | Small circuit expressed as operators |
| [fermion_car.py](examples/fermion_car.py) | Fermionic anticommutation relations |
| [noisy_channel.py](examples/noisy_channel.py) | Density operators and Kraus channels |
| [tfim_exact.py](examples/tfim_exact.py) | Small exact spin-model reference |
| [acase_adaptive.py](examples/acase_adaptive.py) | Adaptive growth and fixed-basis comparisons |
| [acase_convergence.py](examples/acase_convergence.py) | Exact `SecondMomentBank` convergence and residual reporting |
| [acase_effective_model.py](examples/acase_effective_model.py) | Effective-Hamiltonian import, correlations, and response |
| [acase_finite_shot.py](examples/acase_finite_shot.py) | Shared measurements and finite-shot subspaces |
| [acase_precision_acquisition.py](examples/acase_precision_acquisition.py) | Rank-aware precision acquisition and opt-in bootstrap width guard |
| [sampled_precision_molecules.py](examples/sampled_precision_molecules.py) | Density-free unified precision workflow on molecular banks |
| [measurement_planning_upgrade.py](examples/measurement_planning_upgrade.py) | NumPy-only graph-state default, weighted k-commuting rungs, GALIC noise gate, Ritz replanning |
| [acase_finite_shot_response.py](examples/acase_finite_shot_response.py) | Response bootstrap and heuristic intervals |
| [acase_materials.py](examples/acase_materials.py) | Lattice models, projected observables, and excited states |
| [acase_sector_backend.py](examples/acase_sector_backend.py) | Sector statevectors and matrix-free reference calculations |
| [acase_premise_check.py](examples/acase_premise_check.py) | Subspace identities and resource accounting |

The bundled Wannier–Hubbard dimer input is synthetic and demonstrates the
effective-model interface rather than a completed DFT/Wannier calculation.
Some examples require optional extras; frozen benchmark environments are
documented in [REPRODUCING.md](REPRODUCING.md).

---

## Interpreting results

- **Evidence tiers:** Exact, asymptotic, finite-sample, and heuristic claims
  carry distinct meanings. Every new benchmark record declares a tier and
  scope per quantity under `clifford_qc.evidence.v1`; historical records are
  frozen by digest rather than relabeled. A frozen-direction quotient interval
  targets the selected energy. Bank-root and ground-state guarantees need
  additional error controls.
- **Residuals:** A small true residual places *some* eigenvalue nearby without
  identifying which one; variances at the rounding floor stay marked
  unresolved. Exact and sampled residual reports carry different assumptions
  ([PHASE15_16_COMPLETION.md](docs/restart/PHASE15_16_COMPLETION.md)).
- **Memory & memos:** Streaming bounds persistent `(S, H)` coefficient rows,
  not total process RSS. Legacy `MV` word-product and blade-mask memos live
  outside bank ledgers (`kernel_cache_info()`, `clear_kernel_caches()`; see
  [CONVENTIONS.md](CONVENTIONS.md#coefficient-storage-and-equality)); `PauliSoA`
  never populates them.
- **Cost & device cards:** Fewer words or settings do not guarantee fewer
  shots or lower device time. Device cards are illustrative accounting models,
  not calibrated hardware telemetry.
- **Scale & scope:** Committed studies cover small-system simulated banks
  (up to 10–12 qubits in calibrated finite-shot / molecular screens) and
  archived readout marginals; they establish neither general scaling nor live
  hardware performance.
- **Opt-in phase pivots:** For explicit complex state vectors,
  `deterministic_phase_pivot` and `canonical_phase_tolerant` (also exposed via
  `phase_tie_tolerance` on `ActionSpace` and `orthogonal_direction`) select
  the lowest index within a relative band of the maximum amplitude; see
  [CONVENTIONS.md](CONVENTIONS.md#state-vector-phase-pivots).

---

## Validation

For development tests:

```bash
python -m pip install -e '.[test,research,stim]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest
ruff check clifford_qc molecular tests benchmarks
python -m mypy
```

Tests whose optional dependency is absent skip and name the missing extra, so
`pip install -e '.[test]'` runs the core suite. Two environment-precondition
skips (full Git history for record chronology, and pinned stack matching for a
frozen record) become hard failures when
`CLIFFORD_QC_STRICT_TEST_ENVIRONMENT=1` is set in CI. Replaying frozen
scientific records requires the exact dependency stacks listed in
[REPRODUCING.md](REPRODUCING.md).

### CI and execution receipts

The [CI gate registry](benchmarks/ci_gates.json) is the single inventory of
commands, environments, input dependencies, and timeouts executed by
[`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Trigger | Validation |
|---|---|
| Every pull request and `main` push | Full tests, lint, and Mypy in the record environment; all deterministic gates; global environment consistency |
| Every pull request and `main` push | Full test suite across advertised Python versions, NumPy-only install, and full bridge/chemistry extras |
| Affected restart inputs or shared runner/CI changes | Applicable restart full-seed recorded numerical replays |
| Sunday 09:17 Asia/Jakarta | All deterministic gates and both restart numerical replays |
| Manual workflow dispatch | All registered gates, including the 11 legacy sampled instruments |

Inspect the gate plan or execute one gate locally into a fresh directory:

```bash
python -m benchmarks.ci_gates --plan --event workflow_dispatch
python -m benchmarks.ci_gates --gate check_sampled_ratio --output .ci-receipts/sampled-check
```

Receipts retain every scheduled task (including failures and interruptions)
with content-addressed artifacts ([RUNNER_ARTIFACTS.md](docs/restart/RUNNER_ARTIFACTS.md)).
**A recorded numerical replay pass is distinct from a strict replay pass:**
original tolerances and observation checks stay enforced while execution-plan
fingerprint drift is reported explicitly
([REPLAY_VERIFICATION.md](docs/restart/REPLAY_VERIFICATION.md)).

---

## Documentation and papers

Start with the [documentation guide](docs/README.md) for architecture,
conventions, workflow contracts, and benchmark records. Repository manuscripts:

- **A-CASE:** [arXiv:2608.00560](https://arxiv.org/abs/2608.00560) ([`paper_acase/`](paper_acase/README.md))
- **DA-CASE:** [arXiv:2608.08739](https://arxiv.org/abs/2608.08739) ([`paper_dacase/`](paper_dacase/README.md))
- **Software architecture & evidence:** [arXiv:2609.23059](https://arxiv.org/abs/2609.23059) ([`paper_architecture/`](paper_architecture/README.md))
- **Weighted measurement & rank-aware precision:** [arXiv:2611.39733](https://arxiv.org/abs/2611.39733) ([`paper_weighted_precision/`](paper_weighted_precision/README.md))
- **Calibrated finite-shot subspace estimation** · [PDF](paper_calibrated_subspace/manuscript.pdf) · [Source and experiments](paper_calibrated_subspace/README.md)
- **Additional drafts:** [Measurement/ADAPT (`paper/`)](paper/README.md), [Residual-packet compactness (`paper_compactness/`)](paper_compactness/README.md)

Cite the specific method and include the software revision (`git rev-parse HEAD`);
use [CITATION.cff](CITATION.cff) for software citation metadata. Package
changes are recorded in [CHANGELOG.md](CHANGELOG.md).

Licensed under [Apache-2.0](LICENSE).
