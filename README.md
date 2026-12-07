# clifford_qc

**Quantum simulation with sparse Pauli operators and adaptive eigensolvers.**
`clifford_qc` is a Python research toolkit for building spin, lattice, and
molecular models; comparing VQE, ADAPT-VQE, and subspace methods; and accounting
for their measurement and classical storage costs.

Its main subspace method, **A-CASE** (Adaptive Clifford-Algebra Subspace
Eigensolver), grows virtual directions around a reference state and solves a
small generalized eigenproblem. Shared operator calculations and measurement
caches let researchers compare methods using the same Hamiltonian and data.

**Python 3.10+ · NumPy core · Apache-2.0 · Alpha research software.**
Install from source; interfaces may change. The committed studies support
small-system comparisons. The source is publicly available on [GitHub](https://github.com/gutama/clifford_qc).

[Install](#install-from-source) · [Quick start](#quick-start) ·
[Choose a solver](#choosing-a-solver) · [Molecular pipeline](molecular/PIPELINE.md) ·
[Architecture](ARCHITECTURE.md) · [Reproduce results](REPRODUCING.md) ·
[Validation and CI](#validation) · [Documentation guide](docs/README.md)

The [documentation guide](docs/README.md) is the central map for the
architecture, workflows, benchmark evidence, and historical research. The
[restart roadmap](docs/restart/README.md) describes the current implementation
and the scope of its validation. Published negative results and limitations
remain part of the evidence.

## What you can do

| Task | Implemented features | Start here |
|---|---|---|
| Work with operators | Sparse Pauli and fermionic operators, gates, density operators, channels, traces, and entanglement diagnostics | [Operator example](#operator-calculations), [conventions](CONVENTIONS.md) |
| Build models | Spin chains, Hubbard and other lattice models, restricted real FCIDUMP import, effective-Hamiltonian JSON, orbital rotations — every model declares its encoding and sector under a validated metadata contract | [Model examples](#examples), [conventions](CONVENTIONS.md#model-metadata), `clifford_qc.models` |
| Run circuits | Parameterized Pauli rotors and Clifford gates, JSON serialization, gradients, OpenQASM 3 export | [Circuit example](#circuit-programs), `clifford_qc.ir` |
| Compare eigensolvers | VQE, ADAPT-VQE, fixed and adaptive operator-response subspaces, QSCI/SQD (with reference, ADAPT-VQE, and exact or Trotter time-evolved sampling inputs), selected-CI controls, hybrid bases | [Solver guide](#choosing-a-solver), [subspace example](#adaptive-subspaces) |
| Check a Ritz state against an eigenstate | True Ritz residual norms and energy variances from the second-moment block `⟨A_i†H²A_j⟩`, with automatic coefficient-storage admission for each requested block; exact pairings over a matrix-element bank, validated on the five banks the Phase 15 preflight licensed. The historical banks read `NONE` under both grouping endpoints; a separately declared bounded sampled S/H/K consumer now supplies finite-shot intervals | `clifford_qc.subspace.SecondMomentBank`, [example](#residuals-and-folded-roots), [conventions](CONVENTIONS.md#second-moments-residuals-and-folded-roots), [reproducing](REPRODUCING.md#phase-15-secondmomentbank-and-its-validation) |
| Find and bound interior roots | Exact folded-spectrum roots of `K − 2ωH + ω²S`, refined Ritz vectors, target and Weinstein intervals that each contain an eigenvalue, and monotone variance minimization; validated on the same five banks | `clifford_qc.subspace.FoldedSpectrum`, [example](#residuals-and-folded-roots), [reproducing](REPRODUCING.md#phase-15-folded-spectrum-roots-and-their-validation) |
| Count eigenvalues near Ritz roots | Disjoint cluster hulls from the exact block residual `Q'KQ − Θ²`, each holding at least as many eigenvalues as roots, so a degenerate level is counted with its multiplicity; held to dense spectra in the test suite | `clifford_qc.subspace.ritz_clusters`, [example](#residuals-and-folded-roots), [conventions](CONVENTIONS.md#second-moments-residuals-and-folded-roots) |
| Assess why adaptive growth stopped | Opt-in exact convergence reports over the final retained block, with numerical-resolution and ground-state evidence reported separately; Q17 extrapolation is a diagnostic only | `ConvergenceConfig`, `convergence_report`, [example](examples/acase_convergence.py), [contract](REPRODUCING.md#phase-15-exact-convergence-reporting) |
| Solve embedding fragments | One callback returning energy plus one- and two-particle density matrices, implemented by sector FCI, QSCI, selected CI, and the QSCI × A-CASE hybrid; the embedding loop itself stays outside the package | `clifford_qc.subspace.fragment`, [conventions](CONVENTIONS.md#density-matrices) |
| Reuse measurements | QWC and block-commuting grouping, compiled Clifford readouts (default Stim elimination or opt-in NumPy graph-state synthesis), shared caches, covariance, allocation, uncertainty estimates | [Finite-shot examples](#examples), [graph-state readouts](docs/restart/GRAPH_READOUTS.md), [architecture](ARCHITECTURE.md#measurement-and-evidence) |
| Control classical costs | Cached preparation, optional reference validation, object or packed coefficients, streaming with recomputation | [Pipeline guide](molecular/PIPELINE.md) |
| Retain execution evidence | Ordered task plans, resumable checkpoints, explicit failures, source-bound receipts and content-addressed artifacts | [Runner contract](docs/restart/RUNNER_ARTIFACTS.md), [validation and CI](#validation) |
| Use other quantum software | Optional Stim, OpenFermion, pytket, PennyLane, and PyZX bridges | [Optional dependencies](#optional-dependencies) |

The core representation is a sparse operator `MV` in the Pauli-word basis of

\[
\mathrm{Cl}(2n,\mathbb C) \cong M(2^n,\mathbb C).
\]

Models and circuit programs expose `PauliSum`; conversion to `MV` preserves
word codes and operator semantics. Sparse support can grow rapidly, so this
representation is not a general speedup over matrix methods.

## Install from source

Clone the repository, then install the package into your Python environment:

```bash
git clone https://github.com/gutama/clifford_qc.git
cd clifford_qc
python -m pip install -e .
python -m clifford_qc.verify
```

NumPy is the only core runtime dependency. The smoke check validates the
installation; it does not reproduce the full benchmark suite. If you already
have a checkout, run the last two commands from its root. For reproducible
experiments, record `git rev-parse HEAD` and the dependency environment.

### Optional dependencies

Install only the extras needed for your workflow:

| Extra | Purpose |
|---|---|
| `research` | SciPy reference solvers and research workflows |
| `chemistry` | PySCF/OpenFermion molecular input generation; reading supported FCIDUMP files needs only the core |
| `stim` | Stabilizer execution and compiled Clifford measurement/restriction paths |
| `openfermion`, `pytket`, `pennylane`, `pyzx` | Individual ecosystem bridges |
| `bridges` | All bridge dependencies, including Stim |
| `test` | Pytest, property-based checks, coverage tools, and lint |
| `release` | Distribution build and metadata-check tools |

For example:

```bash
python -m pip install -e '.[research,stim]'
```

Bridge modules are imported explicitly from `clifford_qc.bridges`. Each has a
supported operation subset; installing a bridge does not make arbitrary
circuits portable between frameworks.

To see which capabilities an installation has — without importing any of them,
so the check is fast and side-effect free:

```bash
python -m clifford_qc.capabilities
```

```
  [yes] sparse_linalg                  extra=research
  [no ] pyzx_bridge                    extra=pyzx  (pip install -e '.[pyzx]')
```

`--require NAME` exits non-zero when a named capability is absent, so a CI job
or a script can state the environment it expects instead of discovering the
answer through a failure further in. `from clifford_qc import capabilities;
capabilities.capabilities()` returns the same report as a dict, and `python -m clifford_qc.verify` prints it
alongside the smoke check. Every entry names the extra that supplies it, and so
does the `ImportError` raised by a feature whose extra is missing.

## Quick start

### Operator calculations

Prepare a Bell state and evaluate its correlations:

```python
from clifford_qc import CNOT, H, X, Z, evolve, expectation, ket_density

rho = evolve(ket_density(2, "00"), CNOT(2, 0, 1) * H(2, 0))
print(expectation(rho, X(2, 0) * X(2, 1)).real)  # 1.0
print(expectation(rho, Z(2, 0) * Z(2, 1)).real)  # 1.0
```

Qubit zero is the leftmost character in a Pauli label. Multiplication follows
matrix order: the rightmost gate acts first. See [CONVENTIONS.md](CONVENTIONS.md)
for word codes, scalar pairings, trace normalization, and rotor signs.

### Circuit programs

Build a parameterized program, evaluate an observable, and export its gates:

```python
from clifford_qc import Parameter, PauliSum, Program, adjoint_gradient, to_qasm3

theta = Parameter("theta")
program = (
    Program(2, parameters=[theta])
    .clifford("H", 0)
    .clifford("CX", 0, 1)
    .rotor("ZI", theta)
    .measure_expectation({"XX": 1.0})
    .measure_z(0, 1)
)
observable = PauliSum.from_labels({"XX": 1.0})
print(program.run([0.4]))
print(adjoint_gradient(program, observable, [0.4]))
print(to_qasm3(program, [0.4]))
```

OpenQASM 3 is an export format. Expectation tasks are evaluated by the package;
computational-basis sampling tasks become QASM measurement statements.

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
result = run_acase(rho, model.hamiltonian, pauli_orbit(words), max_size=3)
print(result.energy)
print(result.stopped_reason)
print(result.resources)
```

A-CASE forms virtual directions `A_i |psi>` and solves `Hc = ESc`.
Every projected matrix element is an expectation on the reference; the basis
states need not be prepared separately.
The example uses a deliberately small candidate pool and no ground-state oracle.
`max_size=3` allows up to three additions beyond the initial identity direction.
This example uses exact classical expectations; finite-shot workflows have
separate examples below. For new exact calculations, pass `kernel="auto"` or
`kernel="soa"` to `run_acase`; the prepared-solve and molecular CLI default to
`--kernel auto`. Historical Python calls retain the dictionary path and replay
can be pinned with `kernel="mv"` or `--kernel mv`. An exact projected solve does not certify convergence
to the full ground state.

For a bounded example of full residual reporting, run
`python examples/acase_convergence.py`. Pass
`convergence=ConvergenceConfig(residual_tolerance=...)` to `run_acase`, or
call `convergence_report` on an existing bank solve. The returned
`convergence_reports` keep the growth stopping reason beside each tracked
root's true residual, numerical-resolution status and optional ground-state
assessment. Reporting is off by default and automatically preflights only the
retained `H²` block before construction, with a default budget of 96,107,619
sparse coefficient occurrences. `ConvergenceConfig(storage_policy=...)` accepts
an explicit finite budget. This bounds coefficients rather than peak memory;
packed or streaming `(S, H)` storage does not pack or evict the `H²` rows.
See the [storage-gate contract](REPRODUCING.md#phase-15-runtime-storage-gate).
A supplied `GroundStateReference`
must describe an independently established spectrum in the state's space.
Neither a small residual nor a Q17 extrapolated energy alone establishes
ground-state convergence. See the [reporting contract](REPRODUCING.md#phase-15-exact-convergence-reporting).

For repeated molecular experiments, [molecular/PIPELINE.md](molecular/PIPELINE.md) separates
FCIDUMP preparation, independent A-CASE solves, and optional sector validation.
Object storage with `retain_all` is the default. Packed storage and
`stream_recompute` are explicit alternatives with different memory/time costs.

The complete [molecular simulation suite](molecular/README.md) lives in
`molecular/`, with its catalog, cached PySCF preparation, isolated per-molecule
workers, resumable runs, historical results, and reports. Install
`python -m pip install -e '.[molecular]'` and start with
`python -m molecular.run --molecules lih --max-additions 2 --complete-sd off`.
New runs write to `molecular/runs/`; committed evidence remains in `molecular/results/`.

### Fixed-bank precision acquisition

Use `acquire_ritz_precision` as the primary measured Ritz controller for an
independent, fixed subspace bank. It checks the estimated standard error and
requires the full rank to be statistically separated from the overlap
cutoff at two consecutive looks; a low-SE but truncated solve cannot qualify.
For a measured `SharedMeasurement` and sampling backend:

```python
from clifford_qc.subspace import acquire_ritz_precision

groups = len(shared.groups)
result = acquire_ritz_precision(
    shared, backend, pilot_shots_per_group=250,
    round_budgets=[250*groups, 1500*groups, 6000*groups, 24000*groups],
    target_std_error=0.0016,  # Ha for molecular energies
)
if result.stopped == "target_met":
    print(result.energy, result.interval)
```

For precision work that additionally needs a narrow reported bootstrap
interval, predeclare `max_bootstrap_half_width=0.0016` and a resampling
budget such as `bootstrap_replicates=64` in the call. The width guard runs
only at SE/rank-eligible looks and incurs extra classical solves and possibly
extra acquisition rounds. By default the primary controller runs no bootstrap.
An exhausted schedule is not a successful precision stop. These are heuristic
guards for projected energy, not chemical-accuracy or finite-sample guarantees.
The lower-level `acquire_ritz` retains its historical semantics for explicit
SE-only and fixed-budget comparisons. See the [rank-aware study and usage](docs/restart/RANK_AWARE_STOP.md).

Density-free sampled execution keeps its single-batch full-pencil contract
by default. The guarded [automatic fixed-budget policy](docs/restart/AUTO_SAMPLED.md)
is opt-in: `run_workflow(provider, problem=..., unit=..., total_budget=...,
seed=..., sampled_policy="auto")`, or pass `auto_options`. It reports a
separately scoped independent frozen quotient rather than a spectrum.
Calibration and ideal/noise envelopes are explicit declarations.

For the separate adaptive precision contract, pass a `PrecisionAcquisitionConfig` to
`run_workflow(..., path="sampled_precision", precision_config=config, seed=...)`
on a `SampledProjectedProvider`. The same primary controller targets compiled
joint-shot settings, retains the observations and actual resource ledger, and
can opt into the bootstrap-width guard. See the [unified workflow guide](docs/restart/UNIFIED_WORKFLOW.md).

For nonlinear pencil repair, fixed rotation, constrained-ratio estimation,
conditional sector control variates (raw estimator) and a conservative anytime full-span
interval, opt in with `FiniteShotPolicy` on the same config. See the
[finite-shot estimator framework](docs/restart/FINITE_SHOT_FRAMEWORK.md).

For a fixed-direction quotient without pilot reuse, see the opt-in
[frozen Ritz direction workflow](docs/restart/FROZEN_DIRECTIONS.md).
It separates pilot direction selection from independent centered ratio
estimation; its intervals target the frozen quotient, not the bank root.
For discarded overlap modes, the opt-in
[paired energy contrasts](docs/restart/DIRECTION_CONTRASTS.md) compare frozen
equal-reference quotients on independent shared histograms, with a separate
untouched endpoint and no reference anchor.
The [calibrated readout workflow](docs/restart/CALIBRATED_READOUT.md) also
supports asymmetric finite calibration, shared calibration covariance,
overlapping coefficient splitting, protected allocation, and shorter
validation. Its product-channel and gate-bias assumptions are explicit.
An opt-in [bias-aware coefficient split](docs/restart/BIAS_AWARE_SPLITTING.md)
jointly accounts for pilot covariance and a declared gate-error envelope;
the guarded auto workflow can request it with positive `bias_weight`.

For new measurement plans, `clifford_qc.measurement.plan_measurement` defaults
to the NumPy-only `method="graph_state"` readout compiler (no Stim required),
supports coefficient- and Ritz-sensitivity-weighted $k$-commuting sorted
insertion (`sorted_insertion_partition`, `ritz_sensitivity_weights`) and
GALIC-style per-setting two-qubit gate budgets (`NoiseGatePolicy`), and reports
variance-first shot ratios (`evaluate_plan_variance`, `compare_block_rungs`).
`SampledProjectedProvider` exposes opt-in `grouping="sorted_insertion"`,
`noise_gate`, `plan_metrics()`, and `with_ritz_plan(...)` without changing
frozen default circuit identities or elimination replay helpers. See the
[weighted measurement guide](docs/restart/WEIGHTED_MEASUREMENT.md).

### Residuals and folded roots

A projected solve has zero projected residual by construction. The true
residual of a Ritz state needs the second-moment block `K = ⟨A_i†H²A_j⟩`,
which `SecondMomentBank` pairs exactly beside `S` and `H`. Continuing the
transverse-field Ising example:

```python
from clifford_qc.subspace import (
    FoldedSpectrum, MatrixElementBank, SecondMomentBank, identity_generator,
    ritz_clusters)

bank = MatrixElementBank(rho, model.hamiltonian,
                         [identity_generator(model.n), *pauli_orbit(words)])
moments = SecondMomentBank(bank)
ritz = bank.solve()
print(moments.residual(ritz).residual_norm)          # true residual of the Ritz root
root = FoldedSpectrum(moments).refined_ritz(ritz.energies[0])
print(root.residual_norm, root.weinstein_interval())  # an eigenvalue lies inside
for cluster in ritz_clusters(ritz, moments=moments).clusters:
    print(cluster.roots, cluster.interval())         # >= len(roots) eigenvalues inside
```

`FoldedSpectrum.roots(w)` returns the states of the span closest, by residual,
to an eigenvalue near a target `w`.
`refined_ritz` sets `w` to a Ritz value, and its residual never exceeds the
Ritz vector's. `minimize_variance` iterates `w ← E` to a variance-stationary
state. Each root carries a target interval and a Weinstein interval, and an
eigenvalue of `H` lies in each. Neither says which eigenvalue, and overlapping
intervals may share one. `ritz_clusters(ritz)` counts instead: it merges roots
until their hulls are disjoint, and each hull holds at least as many
eigenvalues as roots, so a degenerate level is counted with its multiplicity.
Variances are
reported signed and count as resolved only above a rounding floor, as
[CONVENTIONS.md](CONVENTIONS.md#second-moments-residuals-and-folded-roots)
defines. These are exact pairings. Q18-S1 and Q18-S4 found that, under uniform
allocation, measuring the residual to the energy's standard error costs more
than ten times the energy's shots on every historical bank tested. The
separately declared [bounded Phase 15/16 completion](docs/restart/PHASE15_16_COMPLETION.md)
now supplies sampled S/H/K, convergence intervals and folded-direction inclusion
on TFIM2/TFIM3/Hubbard dimer, plus explicitly budgeted real-time responses.
Those capabilities make no cost-saving claim for the historical banks.

## Choosing a solver

For a small exact comparison of generalized qubit-excitation and CEO pools,
`clifford_qc.algorithms.exchange` provides `exchange_pools` and
`run_exchange_adapt` with QE, OVP-only and mixed-CEO arms. It stores dense
matrices in a declared particle-number/spin sector and records every optimizer
call. This is an exact comparison path with unmeasured quantum-shot costs;
the [Phase 17 declaration](benchmarks/PHASE17_CEO_DECLARATION.md) states its
scope and the separate generic Pauli-ladder resource upper bounds.

For an exact multi-root calculation, `clifford_qc.algorithms.run_more_adapt`
applies one QE unitary to several orthogonal occupation references. It minimizes
their mean energy and returns sorted Rayleigh--Ritz roots, with optimizer traces
and separate resource ledgers. Install `.[research]`. For example:

```python
from clifford_qc.algorithms import run_more_adapt
from clifford_qc.models import hubbard

result = run_more_adapt(hubbard(2), [3, 6], max_iterations=4, max_parameters=4)
print(result["root_energies"])
```

Occupation integers encode computational-basis states in the declared N/Sz
sector. The [MORE breadth declaration](benchmarks/PHASE17_MORE_DECLARATION.md)
defines the separate comparison with native mean-root A-CASE; reproduction and
execution provenance are documented in [REPRODUCING.md](REPRODUCING.md).

| Workflow | What changes during the calculation | Main tradeoff |
|---|---|---|
| VQE | Parameters of a fixed circuit | Repeated objective and gradient evaluations |
| ADAPT-VQE | Circuit generators and their optimized parameters | Pool screening, optimization, and growing circuit depth |
| A-CASE | A basis of virtual operator-response directions | Projected matrix construction, overlap conditioning, and subspace bias |
| QSCI/SQD | Determinants retained from computational-basis samples | Sampling coverage and classical projected diagonalization |
| Selected CI | Determinants selected classically | A classical control for separating selection effects from quantum sampling |

Use A-CASE when you want to expand around an existing reference without
preparing a separate circuit for every basis direction. An ADAPT-VQE warm
start can supply that reference through `workflows.adapt_warm_start`.
Compare total selection, measurement, optimization, and classical costs at a
matched accuracy target; no method is uniformly preferable.

The prepared-input CLI exposes exact A-CASE with determinant-excitation
candidates; other methods use Python APIs and examples. For benchmark outcomes,
tradeoffs and reproduction commands, follow the [research evidence index](docs/README.md#research-evidence-and-reproduction).
In particular, residual-packet results show tradeoffs between columns, Hamiltonian
actions, time and memory; the declared packet line is closed. No general speedup
or ground-root guarantee follows from those studies.

## Examples

After installation, run these scripts from the repository root:

| Example | Demonstrates |
|---|---|
| [bell_chsh.py](examples/bell_chsh.py) | Bell-state correlations and diagnostics |
| [grover_2q.py](examples/grover_2q.py) | A small circuit expressed as operators |
| [fermion_car.py](examples/fermion_car.py) | Fermionic anticommutation relations |
| [noisy_channel.py](examples/noisy_channel.py) | Density operators and Kraus channels |
| [tfim_exact.py](examples/tfim_exact.py) | A small exact spin-model reference |
| [acase_adaptive.py](examples/acase_adaptive.py) | Adaptive growth and fixed-basis comparisons |
| [acase_effective_model.py](examples/acase_effective_model.py) | Effective-Hamiltonian import, correlations, and response |
| [acase_finite_shot.py](examples/acase_finite_shot.py) | Shared measurements and finite-shot subspaces |
| [acase_precision_acquisition.py](examples/acase_precision_acquisition.py) | Primary rank-aware acquisition and opt-in bootstrap half-width guard |
| [sampled_precision_molecules.py](examples/sampled_precision_molecules.py) | Density-free unified precision workflow, opt-in molecular integration smoke |
| [measurement_planning_upgrade.py](examples/measurement_planning_upgrade.py) | NumPy-only graph-state default, weighted $k$-commuting rungs, GALIC noise gate, and Ritz replanning |
| [acase_finite_shot_response.py](examples/acase_finite_shot_response.py) | Response bootstrap and its heuristic intervals |
| [acase_materials.py](examples/acase_materials.py) | Lattice models, projected observables, and excited states |
| [acase_sector_backend.py](examples/acase_sector_backend.py) | Sector statevectors and matrix-free reference calculations |
| [acase_premise_check.py](examples/acase_premise_check.py) | Subspace identities and resource accounting |

```bash
python examples/acase_effective_model.py
```

The bundled Wannier-Hubbard dimer input is synthetic. It demonstrates an
upstream effective-model interface, not a completed DFT/Wannier calculation.
The loader labels energy units but does not convert them. Some examples need
optional extras; benchmark-specific environments are in [REPRODUCING.md](REPRODUCING.md).

## Interpreting results

- **Evidence:** exact, asymptotic, finite-sample, and heuristic results have
  different meanings. A fixed-functional certificate does not automatically
  certify a nonlinear Ritz eigenvalue or total ground-state error. A new
  benchmark record must declare a tier and a scope for each quantity under the
  versioned `clifford_qc.evidence.v1` contract. Older records predate it and
  are frozen by digest rather than relabelled, so labels are not yet uniform
  across all records.
- **Residuals:** a small true residual places some eigenvalue nearby; it does
  not say which one. Ground-state claims need a separately established
  spectrum. A variance at the rounding floor is reported as unresolved, not as
  converged. Exact and sampled residual reports use different assumptions and uncertainty
  boundaries; see the [Phase 15/16 completion](docs/restart/PHASE15_16_COMPLETION.md).
- **Memory:** streaming bounds persistent overlap/Hamiltonian coefficient rows,
  not total process memory. Histories, references, generators, and observables
  have separate lifetimes; recomputation can increase runtime. The process-wide
  Pauli-product and blade-mask memos are outside every bank's ledger; see
  [CONVENTIONS.md](CONVENTIONS.md#coefficient-storage-and-equality) for how to
  read, clear, and resize them.
- **Cost:** fewer Pauli words or settings need not mean fewer shots or less
  device time. Device cards are illustrative accounting models, not hardware
  measurements. QSCI's classically built projected matrix still incurs sampling
  and classical computation costs.
- **Scale:** the committed studies support small-system method comparisons.
  They establish neither general scaling nor an advantage over other packages.

For explicit complex state vectors, an opt-in phase convention keeps the first
component within a relative tolerance of the largest magnitude as the pivot:

```python
from clifford_qc.subspace import canonical_phase_tolerant, deterministic_phase_pivot

v = [1, 1j * (1 + 1e-14)]
assert deterministic_phase_pivot(v, tie_tolerance=1e-12) == 0
representative = canonical_phase_tolerant(v, tie_tolerance=1e-12)
```

`ActionSpace` and `orthogonal_direction` accept `phase_tie_tolerance=1e-12`
to enable it. Their default zero retains the historical strict phase rule.
See [CONVENTIONS.md](CONVENTIONS.md#state-vector-phase-pivots) for boundary and
input rules. This changes only the ray's representative, with no normalization
or convergence claim.

## Validation

For development tests:

```bash
python -m pip install -e '.[test,research,stim]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest
ruff check clifford_qc molecular tests benchmarks
python -m mypy
```

CI runs the pinned suite, the minimum-Python NumPy-only suite and the full
bridge/chemistry suite on every PR. The complete supported-Python matrix runs
weekly and on explicit dispatch. A test whose optional dependency is absent skips and names it, and
`python -m pip install -e '.[test]'` alone is enough to run the rest. Two kinds
of test have a precondition in the environment rather than in the code, and
skip with the reason when it does not hold:

- record-chronology tests need a full Git clone, not a `--depth` clone or a
  source archive;
- one test asserts the exact stack a frozen record named.

The record-environment CI job sets `CLIFFORD_QC_STRICT_TEST_ENVIRONMENT=1`,
which turns those skips into failures, so they cannot go unnoticed where the
precondition is supposed to hold. Replaying frozen scientific records
additionally requires the dependency versions documented in
[REPRODUCING.md](REPRODUCING.md); an arbitrary current installation is not that
environment.

Tests cover algebra, dense-reference equivalence, circuit serialization and
lowering, gradients, solvers, storage policies, and installed bridges. Benchmark
checks have different roles: some rebuild numerical records, while others check
configuration, provenance, or documentation. Not every record has a numerical
rebuild gate. Legacy sampled instruments require manual CI dispatch; the
restart numerical replays follow the policy below.

### CI and execution receipts

The [CI gate registry](benchmarks/ci_gates.json) is the single inventory of
commands, environment records, input dependencies, timeouts and log allowances.
The [workflow](.github/workflows/ci.yml) executes gates through the shared runner:

| Trigger | Validation |
|---|---|
| Every pull request and main push | Full tests, lint and type check in the record environment; all deterministic gates; global environment consistency |
| Every pull request and main push | The full suite on each other advertised Python version, on a NumPy-only install, and with every bridge and chemistry extra, all against current dependencies |
| Affected restart inputs or shared runner/CI changes | Applicable restart full-seed recorded numerical replays |
| Sunday 09:17 Asia/Jakarta | All deterministic gates and both restart numerical replays |
| Manual workflow dispatch | All registered gates, including the 11 legacy sampled instruments |

Inspect the complete gate plan without executing benchmarks:

```bash
python -m benchmarks.ci_gates --plan --event workflow_dispatch
```

To run a gate locally, first install its declared environment from
[REPRODUCING.md](REPRODUCING.md), then choose a fresh output directory:

```bash
python -m benchmarks.ci_gates --gate check_sampled_ratio --output .ci-receipts/sampled-check
```

Receipts retain every scheduled task, including failures, interruptions and
blocked work. Artifacts are addressed by their exact payload hashes; final
receipts are immutable. CI uploads receipts and logs for 14 days, including
failed gates. See the [runner contract](docs/restart/RUNNER_ARTIFACTS.md) for
resume rules, input closure and the POSIX execution boundary.

Both restart verification paths replay their complete 2,304-outcome records.
**A recorded numerical replay pass is distinct from a strict replay pass.**
Original numerical tolerances and count/status/observation checks remain in
force. Plan-fingerprint and validated worker-source-manifest differences are
reported explicitly; `original_strict_replay_passed` remains false when those
fingerprints differ. This mode does not establish byte-identical unrecorded
plans or new scientific evidence. The original strict commands remain
available under the [replay verification contract](docs/restart/REPLAY_VERIFICATION.md).

## Documentation and papers

The [documentation guide](docs/README.md) maps the user guides, API boundaries,
research records, reproducibility instructions and papers. Cite the method
used and identify the software revision; a paper citation does not identify a
particular code snapshot. Use [CITATION.cff](CITATION.cff) for the software
citation and include the commit used for your experiment. Package changes are
listed in [CHANGELOG.md](CHANGELOG.md).

Licensed under [Apache-2.0](LICENSE).
