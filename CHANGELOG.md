# Changelog

Notable changes to the `clifford_qc` package, newest first.

**Identifying a version.** The package is alpha research software installed
from source; it is not published on a package index. `__version__` names the
interface generation and is stamped into benchmark records, so it does not
change between commits. The revision that reproduces a result is the Git
commit: record `git rev-parse HEAD` with any experiment, as the README asks.
Benchmark campaigns, their declarations and their outcomes are recorded in
[PLAN.md](PLAN.md) and [REPRODUCING.md](REPRODUCING.md), not here.

## Unreleased

### Added

- **Adaptive orbital selection, operator-space tail bound, and joint accuracy/measurement benchmark.**
  - `clifford_qc.models.orbital_selection` introduces an oracle-free orbital preprocessing stage
    before A-CASE operator selection: `canonical_orbital_basis`, deterministic 2×2 Jacobi
    `foster_boys_basis` (split occupied/virtual default and optional full-space, plus geometry-free
    `edmiston_ruedenberg_basis`), correlated natural orbitals (`pilot_ci_natural_orbital_basis`,
    `mp2_natural_orbital_basis`, `natural_orbital_basis_from_rdm1`), exact pair-factorized
    `fast_model_from_fcidump`, `molecular_orbital_candidates` (lazy PySCF), `select_orbital_basis`,
    and `run_adaptive_orbital_acase`.
  - `clifford_qc.subspace.tail_bound` generalizes the determinant tail bound to non-orthogonal and
    rank-deficient operator-generated subspaces $B = [O_1|\phi\rangle, \ldots, O_M|\phi\rangle]$ via
    $r_M = 1 - g^\dagger S^+ g$ and the two-sided Ritz energy bracket
    $\Delta r_M \le E_{\mathrm{Ritz}} - E_0 \le \Lambda r_M$, exposing `SpectralReference`,
    `OperatorTailBound`, `operator_tail_bound`, `operator_tail_bound_from_gram`, `bank_tail_bound`,
    `tail_bound_trajectory`, and `adaptive_tail_bound_trajectory` (including
    `truncation_weight_loss` from overlap-conditioning cuts).
  - `benchmarks/joint_accuracy/` adds a self-contained 8-instance equilibrium/stretched molecular
    benchmark (`results.json.gz`, `results.md`, documented in `docs/extensions.md`) reporting
    1.6 and 0.16 mHa accuracy, ground-state fidelity, retained rank and overlap conditioning,
    unique Pauli words and QWC / 2-qubit block settings, total shots decomposed into selection +
    two-circuit readout calibration + final estimation, and end-to-end classical computational cost
    under `clifford_qc.evidence.v1`.

- **Truncated Heisenberg operator propagation and variational circuit
  compression.** `propagate_operator(program, observable, policy=)` carries a
  `PauliSoA`, `PauliSum`, `MV` or `PauliWord` backward through a `Program`;
  named Cliffords and exact quarter turns map Pauli words one to one.
  By default propagation retains every nonzero coefficient. An explicit
  `tol` applies after merging terms and contributes to both error bounds.
  `TruncationPolicy` composes a coefficient threshold, Pauli weight,
  Jordan-Wigner Clifford grade, a per-step L2 drop budget and a top-K cap;
  `PropagationReport.cum_hs_drop` bounds the normalized Hilbert-Schmidt error
  of the truncated operator and `cum_l1_drop` its operator-norm error.
  `absorb_cliffords` splits a program into a Clifford prefix and a
  non-Clifford rotor suffix with the same unitary by default. A positive
  `snap_tol` opts into approximate angle rounding. `compress_program` fits a
  parameterized ansatz to a deeper target by matching propagated probes
  (`local_pauli_probes`, `majorana_probes`) with reverse-mode gradients and a
  coarse-to-fine truncation schedule. Gradients hold projection decisions
  fixed and retain the full tangent at Clifford angles, including zero.
  `benchmarks/bench_acop_compression.py`
  runs 12- and 16-qubit 2D TFIM and a 12-qubit Hubbard probe.

- **Certified robust coefficient splits and a hybrid validation weight.**
  The bias-aware split solver now solves each target separately (relaxed
  ADMM, feature-sign active-set polish) and certifies each split with a
  Fenchel bound with a quadratic residual correction, stopping at a relative gap of
  `1e-4` (`robust_split(..., tolerance=, max_iterations=)`, default cap
  4,000). `acquire_readout_ritz(..., validation_bias_weight=)` sets the
  validation split's weight separately; `0` with a positive `bias_weight`
  is the hybrid policy (variance-optimal validation, bias-aware endpoint).
  See [bias-aware splitting](docs/restart/BIAS_AWARE_SPLITTING.md).

- **Opt-in calibrated readout and guarded automatic sampled workflow.**
  `ReadoutCalibration`, `plan_readout_measurement` and `acquire_readout_ritz`
  add product-assignment calibration with shared calibration covariance,
  signed overlapping coefficient splits, protected allocation and an
  independent fixed-direction endpoint; see
  [calibrated readout](docs/restart/CALIBRATED_READOUT.md). `run_workflow`
  accepts `sampled_policy="auto"` (or `auto_options`) for the guarded
  fixed-budget policy, which reports a frozen-direction quotient in
  `outcome.fixed_direction_estimate` with an empty `outcome.energies`; see
  [automatic sampled execution](docs/restart/AUTO_SAMPLED.md). Omitting
  `sampled_policy` keeps the legacy full-pencil contract, and `path` may now
  be omitted for a `SampledProjectedProvider`.

- **Opt-in corrected finite-shot acquisition.** A `FiniteShotPolicy` on
  `PrecisionAcquisitionConfig` runs repair, rotation or constrained-ratio
  estimators through the compiled sample-only workflow. It reruns the full
  policy and, for the raw estimator, optional sector-assumed control variates in grouped bootstrap
  replicas, keeps rank and width guards, and provides an optional conservative
  time-uniform full-span bound under explicit IID readout assumptions. The
  legacy raw estimator and historical records retain their behavior. See
  [the framework guide](docs/restart/FINITE_SHOT_FRAMEWORK.md).

- **Structure-of-arrays bank products and packed-row optimization (Rank 5b).**
  `MatrixElementBank`, `StreamingMatrixElementBank`, `projected_matrices`,
  `solve_subspace` and `run_acase` accept an explicit `kernel="soa"`.
  Both projection routes use array products, including the support-free
  weighted-reference contractions, without the word memo. The SoA conversion
  validates code ranges/order, preserves constructor cutoff decisions near
  `TOL`, and applies that cutoff at intermediate product boundaries.
  Floating-point reduction order can still differ from the dictionary route.
  Non-default bank results report the effective kernel; `kernel="auto"`
  additionally records its requested policy. Auto is a provisional,
  deterministic bank-wide heuristic, not a universal performance guarantee.
  The prepared-solve and molecular CLI default to auto for new runs, with
  `--kernel mv` for replay. Historical Python callers retain `mv`; see [the throughput guide](REPRODUCING.md#soa-exact-bank-throughput-timing-evidence-only).
  Packed row insertion uses a vectorized permutation and coefficient gather
  without changing the assigned IDs, generation order or byte layout.
  The append-only word table resolves short probe chains in batches while
  assigning new IDs in the original order. These changes do not replace the
  separately declared timing/validation campaign.
  The original timing JSON is an unverified archive; the producer now binds
  fresh timings to a clean committed source tree and exact frozen inputs.

- **Bootstrap interval at the acquisition stop**
  ([docs/restart/BOOTSTRAP_STOP.md](docs/restart/BOOTSTRAP_STOP.md)).
  `acquire_ritz(bootstrap_replicates=..., bootstrap_seed=...)` resamples the
  data at the stopping look by setting, re-solves, and reports
  `bootstrap_interval`: the estimate plus or minus the delta interval's `z`
  times the bootstrap spread `(q84 - q16) / 2`. The stop, the shots and every
  other reported value are unchanged; a failed replica is recorded, and the
  option now also supports certified control variates: each replica refits the
  correction at its own Ritz vector and the interval is centred on the
  corrected estimate. The combined policy has not been tested for empirical
  coverage. `bootstrap_spread` and
  `bootstrap_spread_interval` build it from existing draws. On fresh seeds and
  under criteria fixed before the run it covered in 99% to 100% of runs on the
  held-out six-qubit bank, where the delta interval covered 84.5% to 93.5%.
  `benchmarks/run_bootstrap_stop.py` and `check_bootstrap_stop.py` reproduce
  and verify the records.

- **Symmetry-shift control variates**
  ([docs/restart/SYMMETRY_SHIFTS.md](docs/restart/SYMMETRY_SHIFTS.md)).
  `clifford_qc.subspace.symmetry_shifts` builds BLISS-style families
  `K = (Q - q)O` that annihilate every state of a bank whose generators
  conserve particle number and `S_z`, and certifies them before use. A shift
  is fitted to the grouped Neyman shot variance of the Ritz functional or to a
  state-free coefficient proxy, or applied after the fact as a control variate
  read from an existing cache (`ritz_control_variate`), with no new shot.
  `acquire_ritz(control_variates=...)` reports, stops on and allocates to the
  corrected Ritz value at every look. A family that fails certification is
  refused before any shot. Defaults and frozen records are unchanged; the
  recorded bytes of `acquisition.py` are packaged so the target-acquisition
  replay stays on. `benchmarks/explore_control_variates.py` reproduces the
  exploratory runs.

- **Symmetry-adapted excitation pools**
  ([docs/restart/SYMMETRY_POOLS.md](docs/restart/SYMMETRY_POOLS.md)).
  `clifford_qc.subspace.symmetry_pools` adds native spin-free closed-shell
  singles/doubles and whole-operator filtering by explicit real-Abelian
  point-group characters, with an optional Hamiltonian-invariance check and
  an explicit `hamiltonian_atol` for integral noise. Both APIs take an
  explicit interleaved or blocked `spin_ordering`, and
  `closed_shell_occupied_spatial` reads the doubly occupied orbitals from a
  determinant rather than assuming an aufbau prefix.
  A bounded exact molecular-bank audit counts initial screening and complete
  candidate-bank resources separately, with per-stage timings. Fewer
  generators do not by themselves imply fewer measurement words or shots.

- **Hierarchical commutator subspaces and resource-aware information acquisition**
  ([benchmarks/GEOMETRIC_INFORMATION_STUDY.md](benchmarks/GEOMETRIC_INFORMATION_STUDY.md)).
  `clifford_qc.subspace` adds two pure-NumPy research modules (re-exported in
  `clifford_qc.subspace.__all__`):
  - `clifford_qc.subspace.commutators`: relative-tolerance commutator builders
    (`commutator_mv`, `commutator_apply`), hierarchical Lie-algebraic closure
    and span diagnostics (`nested_commutator_hierarchy`,
    `hierarchy_span_diagnostics`), and demand-driven expansion
    (`CommutatorFrontier`, `run_dynamic_commutator_acase`);
  - `clifford_qc.subspace.information`: incremental QWC, `DeviceCard`, and
    classical cost accounting (`IncrementalCostModel`,
    `estimate_incremental_cost`), 7D finite-shot delta-method lowering
    propagation and cost-ratio selection (`expected_lowering_estimate`,
    `score_information_candidate`, `select_information_candidate`,
    `run_resource_aware_acase`), and oracle-free closed-loop acquisition to a
    target precision (`acquire_to_accuracy`).
  Defaults for existing solvers and all frozen baselines remain unchanged.

- **Opt-in estimators for measured projected pencils**
  ([docs/restart/PENCIL_ESTIMATORS.md](docs/restart/PENCIL_ESTIMATORS.md)).
  `SharedMeasurement.solve` gains three opt-in alternatives to plain
  thresholding:
  - nearest-correlation overlap repair (`overlap_repair`);
  - fixed-angle pencil rotation (`pencil_angle`);
  - a covariance-aware constrained ratio (`ratio_error_budget`).

  The constrained ratio minimizes `c* H c / c* S c` under a propagated
  standard-error budget and needs SciPy. It is built on two new pieces:
  `SharedMeasurement.entry_covariance`, the joint covariance of every measured
  `S` and `H` coordinate, and `measurement.functionals.covariance_matrix`,
  which computes a covariance matrix in one histogram pass.

  `subspace.coverage` measures empirical interval coverage over repeated
  measurements (`interval_replica`, `summarize_coverage`, `wilson_interval`),
  and `subspace.uncertainty.bootstrap_ritz_samples` exposes the bootstrap
  draws behind `bootstrap_ritz`, whose results are unchanged.

  `subspace.acquisition.acquire_ritz` measures a uniform pilot and then spends
  predeclared rounds uniformly or by Neyman allocation on the current Ritz
  functional (`neyman_group_plan`). A stopping target is evaluated only at the
  predeclared looks, and the interval reported there splits its error budget
  over every look; the single-look interval is returned beside it. A look that
  cannot be solved raises `AcquisitionError`, which keeps the shots spent.

  Each estimator records its policy, so `bootstrap_ritz(..., result=point)`
  reruns it on resampled histograms. Defaults are unchanged, and no estimator
  claims interval coverage or improved accuracy.

### Fixed

- Information acquisition now includes the measured Ritz-vector response in
  candidate uncertainties, refreshes the solve after screening measurements,
  preserves unresolved remaining bias at basis limits, and checks shot and
  execution-time budgets before every batch. Commutator hierarchies no longer
  report Lie closure when caps or filters leave branches uncomputed.
  Review follow-ups: a commutator erased only by `MV`'s absolute cutoff is
  reported as `"underflow"` and never counts toward closure; truncation caps
  seed support too; seeds already in the basis stay expandable; refinement
  allocates to every word a setting reads; the lowering threshold applies
  before the cost-ratio argmax; both resource-aware runners end with the
  retained-subspace sector certificate (`retained_sector_certificate`); a
  run stopped by hardware time says so; and a word an existing setting
  already reads adds no setting cost.
- The constrained-ratio single-live-generator shortcut now rejects an
  unattainable error budget or denominator-CV gate. Deterministic phase-mixed
  starts also prevent the reviewed stationary two-direction maximum from
  being returned as convergence; the bounded multistart policy is recorded
  in the result and rerun by the grouped bootstrap.
- **Python 3.14 stored different coefficient bytes.** Python 3.14 changed mixed
  real/complex arithmetic so that a `-0.0` component survives `0.0 + z`. The
  kernel accumulated from a real zero, so `(1j*Y)*X` stored `1-0j` on 3.14 and
  `1+0j` on every earlier interpreter: equal as numbers, different as bytes,
  and enough to fail ten record-replay tests that compare `float.hex`. `MV`
  now accumulates from a complex zero and never stores a negative zero, on any
  interpreter; results on Python 3.13 and earlier are bit-for-bit unchanged.
  The independent MORE oracle in `benchmarks/` has the same fix.
- `run_acase(rho, hamiltonian, ..., bank=bank)` ignored `rho` and `hamiltonian`
  when a bank was supplied, so a bank built for one Hamiltonian returned that
  Hamiltonian's energy whichever one was passed with it. A bank that does not
  match the reference and Hamiltonian passed beside it is now a `ValueError`.
- Install hints named a distribution that does not exist. A missing extra used
  to suggest `pip install 'clifford-qc[extra]'`; the hint is now
  `pip install -e '.[extra]'` in a source checkout and an install from the
  repository URL elsewhere.
- `Model` defined `__post_init__` twice. The copies were identical, so
  behaviour is unchanged.
- The documentation gate crashed without SciPy: probing for a guarded
  submodule such as `scipy.sparse` raised instead of reporting it absent.

### Changed

- `PLAN.md` is now a short index: the research question, the state on
  8 December 2026, the manuscripts (now including P3, arXiv:2609.23059) and the
  planned Paper B, the generated status block and detailed status table, and a
  section map. Sections §1–§14 and the October campaign notes moved verbatim to
  `docs/plan/`, keeping their global numbers; only §1.2, the Paper B naming note
  in §9 and §12 were edited. `check_phase_status.py` now also checks those files
  for stale status phrases and requires the section map, their links and every
  `PLAN.md §N` citation in the repository to resolve.
- `clifford_qc.workflows.__all__` now lists the unified workflow interface
  (`WorkflowResult`, `run_workflow`, `export_workflow_evidence`,
  `verify_workflow_evidence`) beside `adapt_warm_start`, so
  `from clifford_qc.workflows import *` binds those names too.
- Only `clifford_qc` is installed. The repository's `molecular/` comparison
  suite was also packaged, as a top-level package named `molecular`; it is run
  from a checkout (`python -m molecular.run`) and is no longer installed.
- The source distribution no longer ships the test suite, which cannot run
  without the repository's benchmark records and Git history.
- The test suite no longer depends on the machine it runs on:
  - it collects and passes with NumPy alone, with SciPy but not Stim, and with
    every extra; a test whose optional dependency is absent skips and names it;
  - tests that walk commit history skip, with the reason, in a shallow clone or
    a source archive instead of failing inside `git`;
  - the one test that asserts the exact stack a frozen record named skips
    elsewhere, and the comparison it guards is now tested on every interpreter;
  - a process-table race in one test is gone.

  The record-environment CI job sets `CLIFFORD_QC_STRICT_TEST_ENVIRONMENT=1`,
  under which those environment skips are failures.
- CI tests what the package advertises: every Python version in the
  classifiers (3.10–3.14), a NumPy-only install, and an install with every
  bridge and chemistry extra, in addition to the pinned record environment.
- Lint runs all of Pyflakes instead of four rule groups, and the package is
  type-checked with mypy on every pull request. Two modules are exempt, by
  name and with the reason, in `pyproject.toml`: frozen records hash them
  byte-for-byte, and their findings are cosmetic.
- Two checks that hash source files against a frozen record
  (`check_noise_aware_selection.py` and `run_observable_noise.py --check`)
  accept a file that has changed since the experiment only if its
  execution-time bytes are packaged under
  `benchmarks/provenance/execution_sources/`, and report it as `EVOLVED`.

### Added

- `clifford_qc.kernel_cache_info()` and `clear_kernel_caches()` report and
  empty the process-wide Pauli-product and blade-mask memos, which no bank's
  resource ledger includes. `CLIFFORD_QC_KERNEL_CACHE_SIZE` resizes or disables
  them before import. The default is unchanged.
- [CONVENTIONS.md](CONVENTIONS.md#coefficient-storage-and-equality) documents
  the coefficient store: absolute pruning at `1e-12`, no negative zeros, and
  `==` as identity.
