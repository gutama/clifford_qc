# Architecture

`clifford_qc` connects model construction, execution, eigensolvers, and
measurement analysis through a sparse Pauli algebra. Start with the
[README](README.md) for runnable examples and the
[architecture paper](paper_architecture/README.md) for the benchmark evidence.
This guide describes the implementation boundaries used by those workflows.

## Calculation paths

```mermaid
flowchart TD
    INPUT["Spin, lattice, or molecular model builder"] --> MODEL["Model and reference program"]
    FCIDUMP["Restricted real FCIDUMP"] --> PREP["Cached model preparation"]
    PREP --> ARTIFACT["PreparedProblem JSON"]
    ARTIFACT --> SOLVE["A-CASE with determinant reference"]
    ARTIFACT --> VALIDATE["Optional sector reference solve"]
    MODEL --> PYTHON["Python solver workflows"]
    PYTHON --> VAR["VQE and ADAPT-VQE"]
    PYTHON --> SUB["Operator-response subspaces"]
    PYTHON --> DET["QSCI and selected CI"]
    VAR --> MEAS["Exact or sampled expectations"]
    SUB --> MEAS
    DET --> CLASSICAL["Classical projected matrix"]
    SOLVE --> RECORD["Results and resource reports"]
    MEAS --> RECORD
    CLASSICAL --> RECORD
    VALIDATE --> REFERENCE["Reference energies and residuals"]
```

This is a data-flow diagram, not an import graph. The command-line pipeline
currently exposes prepared FCIDUMP inputs and exact A-CASE solves with a
determinant-excitation pool. `solve_prepared` reconstructs the model and by default evaluates a determinant
reference through `ExactProjectedProvider`, without constructing its density
multivector. The `legacy_mv` mode explicitly retains the `ExactMVBackend`
density path; reference-conditioned certification and H² reporting require
that mode. `validate_prepared` uses `SectorStatevectorBackend` separately. A
sector-restricted validation does not make the A-CASE solve use a sector statevector. Other algorithms and sampled
workflows use Python interfaces. Validation remains a separate optional
calculation; its cost is not charged to the solver record. See
[molecular/PIPELINE.md](molecular/PIPELINE.md) for commands, defaults, and artifact contents.

The repository's comparative experiment is organized separately in `molecular/`:
`catalog.py` declares geometries, `chemistry.py` caches PySCF baselines and
FCIDUMP bytes, `simulation.py` consumes the reusable preparation/solve APIs,
and `run.py` isolates each molecule in a subprocess. The driver verifies resume
provenance and writes per-molecule records and recovered summaries atomically.
Historical evidence lives in `molecular/results/`; new runs default to
`molecular/runs/`. The suite computes classical references for comparisons;
the installed solve API continues to make those references optional.

The separate `algorithms/exchange.py` path compares generalized QE, OVP-only
CEO and mixed-CEO pools. It validates the occupation-sector contract, stores
bounded dense sector matrices, and uses exact exchange exponentials and adjoint
gradients. It does not route through the existing single-Pauli `Program` ADAPT
workflow or change that workflow's defaults. Its observed optimizer-call trace,
logical screening ledger and generic Pauli-ladder upper bounds are checked by
an independent occupation/spectral replay. See the
[Phase 17 declaration](benchmarks/PHASE17_CEO_DECLARATION.md) for the scope.

## Layers and responsibilities

Package paths below are relative to `clifford_qc/`; `benchmarks/` is at the
repository root. Examples and manuscripts consume the package rather than
providing another runtime implementation.

| Layer | Main locations | Responsibility |
|---|---|---|
| Algebra | `multivector.py`, `pauli_kernel.py`, `soa_kernel.py`, `pauli.py`, `clifford.py`, `fermion.py`, `gates.py`, `states.py`, `channels.py` | Sparse operators (`MV`), vectorized `PauliSoA` / `GlobalSoABank` (width-selected and multiword $n > 32$, optional CUDA), products, states, evolution, and fermionic conventions |
| Program representation | `ir.py`, `qasm3.py`, `fermion_mapping.py`, `pool_operator.py` | Pauli sums, shared named candidates, rotor programs, parameters, serialization, export, and encodings |
| Models | `models/` | Hamiltonians, reference programs, sector metadata, orbital bases, and observables |
| Execution | `backends/`, `dense_reference.py`, `sparse.py`, `pauli_action.py`, `propagation.py` | Exact, sampled, stabilizer, dense, sparse, and sector calculations; exact Clifford absorption and truncated Heisenberg operator propagation |
| Measurement | `measurement/` | QWC/$k$-commuting/weighted grouping, graph-state and elimination readout compilation, calibrated readout, scalable/bias-aware coefficient splitting, caches, functionals, covariance, allocation, confidence, and device cost |
| Algorithms | `algorithms/` | VQE, ADAPT-VQE, CEO/MORE-ADAPT exact comparators, optimizers, candidate pools, initialization, and variational circuit compression |
| Subspaces | `subspace/` | Projection, adaptive growth, sampled determinants, classical controls, hybrids, response, restrictions, rank-aware precision acquisition, calibrated/frozen-direction workflows, second moments for true Ritz residuals and folded-spectrum roots, and the fragment-solver callback an external embedding loop calls |
| Orchestration | `workflows.py`, `prepared.py`, `pipeline.py` | Opt-in provider workflow (including guarded `auto` and `sampled_precision`), scoped costs and evidence export; reusable preparation/solve/validation |
| Interoperability | `bridges/` | Explicit optional adapters for external quantum software |
| Evidence | `benchmarks/`, `verify.py`, `reproducibility.py`, `record_environment.py`, `capabilities.py` | Smoke checks, records, validation gates, and environment provenance |

This task-oriented map groups reference calculations with execution. The
paper's formal module partition assigns the root reference helpers to the
algebra kernel. For current counts and exact assignments, use the generated
[source census](paper_architecture/data/source_census.json). Counts are not
copied into this guide, so adding a module does not leave stale size claims.

## Operator and program boundary

`MV` stores a sparse map from packed Pauli-word codes to complex coefficients.
Each qubit uses two bits: `0=I`, `1=X`, `2=Y`, `3=Z`. `PauliSum` is the public
Hamiltonian/observable container; `to_mv()` and `from_mv()` change containers
without changing the Pauli basis or operator semantics.

`soa_kernel.py` adds a vectorized Structure-of-Arrays representation (`PauliSoA`,
`SoAWordTable`, `GlobalSoABank`) over the same two-bit Pauli code layout using
width-selected `uint16`/`uint32`/`uint64` arrays and little-endian multiword
`uint64` limbs for $n > 32$ (lifting `GlobalWordTable`'s 31-qubit signed
`int64` ceiling) with zero process-wide `lru_cache` occupancy, symplectic
commutator pre-filtering, and optional lazy CuPy/PyTorch CUDA backends.
`propagation.py` builds on `PauliSoA` to factor `Program` instances into an
exact zero-branching Clifford prefix and non-Clifford Pauli rotors
(`absorb_cliffords`) and to propagate observables backward under an explicit
`TruncationPolicy` that accumulates Hilbert–Schmidt and Pauli-$\ell_1$ drop
bounds.

The fixed JW frame supplies sparse exterior products and the named bilinear
named reversion-based `lcontract` / `rcontract` contractions, including scalar operands.
`mask_to_code` inverts the generator-subset map without reconstructing an
ordered blade's phase. `is_blade` tests the full Plücker condition using at most
`k*t` active contraction masks at grade `k` with `t` stored terms. Subsequent
contractions and wedges can grow support; this bound is neither a total-runtime
bound nor a quantum resource saving. See [CONVENTIONS.md](CONVENTIONS.md).

`pool_operator.py` holds `PoolOperator` and `is_odd_y` for model builders and
algorithms. It belongs to Program IR because it imports `PauliWord`; it is not
a representation-only kernel module. `algorithms.pools` re-exports the same
objects, preserving existing types, pool ordering and old pickle lookup paths.
Chemistry model imports now point downward to that shared IR module. Deferred
chemistry calls from subspace generators remain runtime dependencies.

`Program` holds named Clifford gates, Pauli rotors, parameters, and measurement
tasks. Its operations have exact `MV` semantics. OpenQASM is an export pass;
optional bridges accept their documented subsets. The three scalar pairings
on `MV` are distinct: see [CONVENTIONS.md](CONVENTIONS.md) before substituting
`scalar_product`, `hs_product`, or `trace_pairing` for one another.

A `Model` carries a Hamiltonian, reference program, named variational layers,
and metadata. Its dataclass is frozen, but contained objects are not generally
immutable. `PreparedProblem` instead preserves a serialized snapshot with a
content digest and gives each consumer fresh model and metadata objects.

`prepared.py` owns cache identity and artifact validation. `pipeline.py` owns
the molecular command-line stages. `workflows.py` composes Python-level
algorithms, including warm starts. Solver configuration and state transitions
remain in their algorithm modules; orchestration does not merge A-CASE's
generalized eigenproblem with ADAPT-VQE's parameter optimization.

## Execution interfaces

`Backend` supplies program state and expectation evaluation. `SamplingBackend`
extends the execution vocabulary with sampled words and groups. A `GroupSample`
contains a joint histogram for either a qubit-wise setting or an explicitly
keyed Clifford-diagonalized setting with signed readouts. A `MeasurementBatch`
keeps the resulting samples and shot accounting together.

The sector backend has a specialized statevector/operator interface. It stores
amplitudes in a declared particle/spin sector and checks operator invariance;
it is not interchangeable with every density-operator path. Stabilizer
execution accepts the Clifford subset and requires Stim. Neither backend is a
general acceleration for arbitrary programs.

## Solvers and virtual bases

A-CASE builds directions `A_i |psi>` and reconstructs

\[
S_{ij}=\langle\psi|A_i^\dagger A_j|\psi\rangle,\qquad
H_{ij}=\langle\psi|A_i^\dagger H A_j|\psi\rangle.
\]

The generalized solve `Hc = ESc` includes overlap thresholding and conditioning
checks. `Generator` names a direction; `MatrixElementBank` caches projected
operator rows, exact values, and support information. Adaptive selection can
account for new measured words. Projected observables reuse the basis for
expectations and transitions without materializing a full Ritz state.

Energy-based candidate scoring uses a generalized two-dimensional problem
containing a current Ritz state and the candidate. It also reports the
magnitude of `<chi|(H - E)|Psi>` normalized by the candidate norm. The overlap
matrix is retained, and candidates nearly dependent on the whole retained
subspace are rejected. This residual coupling samples
one direction of the residual. It is not the full residual norm, and a
candidate-pool stopping rule does not certify the full ground-state error.

QSCI/SQD constructs a determinant subspace from computational-basis samples and
builds its projected Hamiltonian classically. Selected-CI controls expose what
classical selection alone achieves. Hybrid bases add operator-response
directions to sampled configurations. ADAPT-VQE can supply a warm reference
through `workflows.adapt_warm_start`.

`subspace/orthogonal.py` supplies an experimental exact action path for an
explicitly stored classical span plus known orthogonal corrections. It checks
orthogonality to the whole classical span, forms `V†HV` from one Hamiltonian
action per column, and reads the true residual from those actions. The bounded
orthogonal-active-space pilot compares disjoint occupation packets with
same-span mixed coordinates and classical determinant controls. Its Gaussian
matrix-noise diagnostic is illustrative. `subspace/spin_packets.py` adds a
separately declared revision with a residual-relative cutoff, external spatial
occupation classes and exact small-sector singlet projection. Its producer
records measured overlaps and spin; the original pilot remains historical.
No state preparation, quantum
measurement protocol, large-sector storage or hardware advantage is supplied.

`subspace/action_space.py` supplies incremental explicit-vector Ritz solves.
Candidate H actions can be reused when columns enter the retained span;
true residuals use cached `HV` without constructing `H²`. The separate H2O
comparison tests refreshed singlet packets, spin-adapted selected CI and
residual-selected active-space enlargement. Dense symmetry setup, candidate
caches and process RSS are priced separately. This does not change the
molecular CLI or establish large-sector scaling.

`subspace/packet_selection.py` supplies `FrameActionCache`, paired
vector/action orthogonalization and deterministic residual-mass shortlisting.
The cache owns an immutable frame snapshot, lazily retains its Hamiltonian
actions and accepts already priced initial actions. Refreshed corrections
combine fixed actions and cached HV rather than reapplying H. The separate
packet-work benchmark tests reuse and shortlisting in a factorial comparison,
including full-screen audits and low-gain fallback. These are explicit-vector
classical APIs; caching can approach a full sector-by-frame action table.
Shortlisting is a heuristic and never supplies the full-residual stopping test.

The larger packet-work stress test retains these policies on the 4,900-state
2x4 Hubbard sector. Each worker compiles full sector H into CSR during setup,
then shares that compiled kernel across candidate actions. Dense spin/frame
setup, the temporary full H and owned cache arrays are explicit costs. The
independent checker builds occupation-sign sparse H, uses two shifted sparse
reference solves, and reuses one independently built singlet frame for replay.
No matrix-free preparation or general scaling claim follows from this test.

`subspace/sparse_packets.py` adds a separate experimental classical path.
`SectorOperator.to_csr()` assembles restrictions from compiled gather/scatter
passes without a dense sector matrix. `SparseSingletFrame` admits bounded
spatial spin blocks, retains their canonical CSFs as sparse CSC, and provides
frame-coordinate residual marking. `run_sparse_packets` supports exhaustive
growth and early marking before direction construction, with full-screen
audits and empty/low-gain fallback. Local spin eigensolves and accepted D-by-M
basis/action arrays remain dense. The separate sparse-packet comparison
preserves all historical producers and does not change solver defaults.

The default bank retains constructed object rows. Packed coefficients and
streaming are separate choices: representation controls how a row is stored;
lifetime policy controls whether it remains resident. Streaming retains the
selected block and a bounded frontier, evicts other rows, and recomputes them
when needed. Functional snapshots can outlive bank eviction. The coefficient
row bound excludes histories, word tables, reference states, generator
products, and projected observables; it is not a process-memory bound.

## Reduction semantics

| Mechanism | What becomes smaller | Conditions and limits |
|---|---|---|
| Sector representation | Stored amplitudes and reference linear algebra | Exact within a preserved particle/spin sector; does not remove model qubits |
| Symmetry tapering | Active register after Clifford rotation and fixing symmetry qubits | Exact in the chosen symmetry sector |
| Contextual restriction | Active register and retained Hamiltonian | Approximate; removed Hamiltonian norm and resulting bias must be reported |
| Operator-response projection | Generalized eigenproblem over virtual directions | Finite basis can retain subspace bias; logical qubit register is unchanged |
| Determinant projection | Matrix over sampled or selected configurations | Truncated variational subspace, normally within a declared sector |
| Generator filtering | Candidate pool and selection work | Does not itself reduce the Hilbert space |

`fermion_mapping.py`, `subspace/restriction.py`, and `subspace/contextual.py`
implement different uses of the rotate-and-fix boundary. A restriction must
transport the Hamiltonian, reference, generators, and observables consistently.
These operations can be composed, but their accuracy implications differ.

### Projectors and idempotents

`states.ket_density` builds a computational-state projector as a product of
commuting factors `(I +/- Z_j)/2`. `states.measure` uses projectors for outcome
probabilities and conditional density operators. A primitive rank-one
idempotent can also generate a minimal left ideal representing all kets;
choosing that ideal alone does not restrict the physical state space.

A physical-sector projector instead selects allowed particle/spin or symmetry
sectors. The sector backend stores only their occupation-basis amplitudes and
checks the combined operator action for invariance. Its explicit
`sector_projector` helper is for small-system validation, not the execution
representation. `Restriction.operator` implements `P O P` on a smaller
register after rotation and fixing; this compression preserves products only
for sector-preserving operands. `subspace.ga_restriction` also uses supplied
restrictions to discard candidate operators whose compressed image vanishes.

## Measurement and evidence

Grouping and a compiled measurement plan determine settings and signed parity
readouts. `weighted_planning.py` (`plan_measurement`, defaulting to pure-NumPy
`graph_state` compilation without Stim) adds coefficient- and
Ritz-sensitivity-weighted $k$-commuting sorted insertion, GALIC-style
two-qubit gate caps (`NoiseGatePolicy`), and variance-first shot-ratio
diagnostics (`evaluate_plan_variance`), while legacy `compile_block_measurement_plan`
retains `elimination` defaults for frozen replay. The sampler returns joint
histograms. A cumulative cache shares measured words among observables; a
`WordFunctional` reads their linear combinations. Allocation can use
within-setting covariance. Cross-setting shot pooling is optional and changes
how compatible measurements are combined.

The calibrated finite-shot measurement and resource-allocation stack
(`calibrated_readout.py`, `_scalable_split.py`, `_bias_split.py`,
`subspace/auto_sampled.py`, and the research sector-split solver
`benchmarks/h2o_sector_split.py`) unifies planning, splitting, mitigation, and
uncertainty under one constrained risk model:

- **Dual readout inversion and gate attenuation:** Mitigation acts directly on
  observed bitstrings via $B^\top t = f$. The package ships independent product
  channels (`ReadoutCalibration`, which rejects detected pair correlations).
  Learned multi-qubit correlated clusters, randomized-mask Walsh–Hadamard
  parity division (TREX-style comparator) and division by refreshed
  active-gate and X-spectator attenuations exist only in the research study
  code (`benchmarks/mixed_channel.py`, `benchmarks/water_joint.py`).
- **Constrained coefficient splitting and shot allocation:** Minimizes
  regularized within-setting shot variance plus shared calibration coupling
  $\|U^\top w\|_F^2$ and an optional convex gate-bias envelope
  $\gamma(b^\top |w|)^2$ subject to word conservation ($Pw = c$) or fixed-spin
  sector conservation ($APw = Ac$, research code only). Degree-1 elimination plus block Cholesky
  and sparse/matrix-free Jacobi-PCG (`solve_scalable_covariance_split`) lifts
  the 2,048-word dense cap with a primal–dual gap receipt; `robust_split`
  handles positive `bias_weight` via relaxed ADMM, active-set polish, and
  Fenchel dual bounds.
- **Independent stage separation and uncertainty:** Two-stage shot-weighted
  direction-targeted pilots and frozen-direction ratios $\widehat{E} = s + \widehat{R}/\widehat{D}$
  separate pilot selection bias from conditional estimation error, while
  `acquire_ritz_precision` adds rank-margin confirmation for adaptive stopping.
  Propagating the shared calibration covariance through the frozen ratio
  yields zero-extra-shot intervals (product calibration in the package;
  learned blocks and gate probes in the post hoc study code
  `paper_calibrated_subspace/covariance.py`) beside opt-in finite-sample
  bounds and offline split-conformal calibration.

Two evidence vocabularies coexist. Inside the package, `EvidenceLevel` in the
selection layer enumerates `exact`, `asymptotic`, `finite_sample`,
`heuristic`, and `none`; other result types carry strings without a shared
schema. For committed records, `evidence.py` defines the versioned
`clifford_qc.evidence.v1` contract: every quantity declares one tier, such as
`exact_small_sector_simulation`, `finite_sample_empirical`, or
`asymptotic_bound`, and a nonempty scope. The evidence gate requires that
contract on every new record. Historical records are grandfathered by a frozen
digest manifest, so they must keep their bytes; digest-bound sidecar
annotations can label them without rewriting them. The paper's census
measures the remaining coverage gap.

Exact projected arithmetic does not establish full-space convergence. A
finite-sample interval applies to its specified functional and assumptions;
bootstrap response intervals remain heuristic. Subspace bias and sampling
uncertainty may enter one accuracy budget, provided their sources and
guarantees remain explicit.

`subspace/convergence.py` attaches an exact `SecondMomentBank` residual to
each tracked root, independently of the adaptive stopping reason. Optional
`ACASEConfig.convergence` reporting builds only the final retained block;
its time and resident observable rows enter the bank's resource ledger.
Unresolved variances remain unresolved, including a rounded zero. A separate
caller-supplied ground/first-excited spectrum can bound ground-state weight
using the Rayleigh energy; the caller establishes spectral scope and sector
membership. Q17's fixed three-prefix fit is a standalone diagnostic with its
limited improvement evidence named in the output. These interfaces neither
change adaptive stopping nor supply finite-shot certificates.

`subspace/folded.py` reuses the same three blocks. The folded operator
`K − 2ωH + ω²S` gives, for a target `ω`, the states of the span closest by
residual to an eigenvalue near `ω`, refined Ritz vectors, and a monotone
variance-minimizing iteration. Each root carries target and Weinstein
inclusion intervals widened by their resolution floors. A folded solve decides
its retained span on `S` alone, as a Ritz solve with the same thresholds does,
and refuses an overlap ridge, which would change the metric. No new rows or
measurements are needed.

The historical measured block was priced at both grouping endpoints: uniform
QWC (Q18-S1, five banks) and fully commuting settings (Q18-S4, four 8-qubit
banks). Both still read `NONE`. A separate engineering declaration now admits
`SampledSecondMomentProvider` on bounded word/setting/storage scope. It compiles
S/H/K with sampled-only reference metadata, reconstructs shared histograms and
uses simultaneous bounded-shot intervals for physical-direction residuals and
folded inclusion. Unresolved normalization or cancellation cannot certify
convergence. See [Phase 15/16 completion](docs/restart/PHASE15_16_COMPLETION.md).

The explicit real-time alternative in `subspace/time_evolution.py` constructs
only budgeted Taylor response generators. It binds degree, time grid,
coefficient/product work, truncation, pruning, norm, infidelity, energy error
and retained conditioning. It requests no density or exact reference during
construction, and plugs into the same projected providers. Matrix-free exact
propagation is a separate validation oracle, not a production prerequisite.
No unitary circuit preparation or controlled-evolution advantage is implied.

Device cards evaluate compiled settings under connectivity, duration, and
fidelity assumptions. Inadmissible protocols have no reported runtime. The
cards are illustrative logical accounting, not calibrated hardware predictions.
A setting count alone cannot establish a time saving.

## Provider workflow, cost and evidence export

The opt-in `workflows.run_workflow` wraps the existing exact projection, sampled
projection and sector-action providers in a versioned result; their native
algorithms and richer results remain available. Provider construction precedes
the call. Exact projection provides no ground-state or true-residual certificate;
sampled projection returns simultaneous entrywise bounds under its stated
assumptions, not an energy interval. Sector-action residuals establish numerical
convergence within their scope, not ground-root identity. A failure after valid
sampling retains the spent shots and observations; invalid requests and failures
before a valid sample raise without an automatic receipt.

The cost ledger times the wrapper's sampling and solve calls. Preparation and
validation are caller-reported, export is separate, and no end-to-end total,
process peak memory, hardware time, or unmeasured gate cost is inferred.
`export_workflow_evidence` writes a no-overwrite archive containing the result,
manifest and explicitly supplied attachments. Verification checks member hashes
and sizes; the caller must preserve an external digest and supply needed inputs,
source, environment and independent-check outputs. Hashes are integrity checks,
not authorship, preregistration or independent scientific validation. See the
[workflow contract](docs/restart/UNIFIED_WORKFLOW.md).

The separate [shared runner](docs/restart/RUNNER_ARTIFACTS.md) executes declared
tasks with bounded logs, resumable checkpoints, immutable content-addressed
artifacts and explicit failures. Its receipts cover execution transport rather
than complete scientific costs or claims. CI dispatch uses a gate registry;
recorded numerical replay checks scientific fields against their original
tolerances and reports execution-fingerprint drift separately from strict replay.

A [preregistered equal-shot noise-aware selection study](docs/restart/NOISE_AWARE_SELECTION.md)
found identical selections for the penalty and baseline on the declared grid;
its benefit criterion failed. The independent checker reconstructs the experiment
but shares some input definitions and numerical dependencies. Calibration,
gate-level noise and hardware time lie outside its cost boundary. The separate
[H4 audit](docs/restart/INDEPENDENT_CHECK_PRIORITIES.md) verifies selected-prefix
energies and support counts without replaying adaptive selection or certifying
Python heap measurements.

## Dependency boundaries

Most imports follow the layers, with recorded exceptions:

- Chemistry model construction imports the shared candidate type from
  `pool_operator.py` in Program IR, not from the solver package; deferred
  chemistry calls from subspace generators remain runtime dependencies.
- Measurement methods import subspace linear algebra or restriction helpers
  at call time. Type-checking-only imports do not execute.
- Some kernel sector helpers call execution code through deferred imports.
- Optional bridges and chemistry generators are imported by name rather than
  eagerly loaded by the package initializer. Compiling block measurement plans
  or restrictions can load Stim at call time.

Deferred imports control initialization order; they do not make the runtime
dependency graph acyclic. The core installation needs NumPy. SciPy reference
paths, chemistry generation, and ecosystem adapters require their extras.

## Records and checks

Benchmark producers write records; gates check specific properties of them.
Some gates rebuild values, while others validate preregistered configurations,
lineage, dependency environments, documentation, or cross-artifact consistency.
Not every producer has a numerical rebuild gate. The generated census records
the current classifications and CI coverage.

Automatic CI retains tests, lint, manuscripts and all deterministic scientific
gates. Legacy sampled instruments require manual dispatch under their frozen
contracts. The spin full-seed verification runs on affected source/CI edits;
the molecular cross-domain full-seed verification runs on weekly schedule or
explicit dispatch. Both retain independent deterministic gates on every PR
and neither reopens a scientific campaign. Single-thread numerical
settings control one source of floating-point variation but do not guarantee
bitwise portability across machines. [REPRODUCING.md](REPRODUCING.md) specifies
the frozen environments, commands, and scope of each check.

The architecture manuscript regenerates quantitative tables and source counts,
checks figure provenance, and validates citations and references. These checks
keep documentation tied to its sources; they do not establish performance or
scientific advantage.
