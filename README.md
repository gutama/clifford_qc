# clifford_qc

**Operator-centric quantum simulation in $\mathrm{Cl}(2n,\mathbb{C})$, adaptive subspace eigensolvers, and resource-accounted finite-shot estimation.**
`clifford_qc` is a Python research toolkit for building spin, lattice, and
molecular models; comparing VQE, ADAPT-VQE, operator-response subspaces, QSCI,
and selected-CI controls; and pricing their complete measurement, calibration,
and classical storage costs under explicit evidence tiers.

Its core subspace method, **A-CASE** (Adaptive Clifford-Algebra Subspace
Eigensolver), builds virtual directions $A_i|\psi\rangle$ around a reference
state and solves a small generalized eigenproblem $Hc = ESc$. Shared operator
kernels, compiled Clifford readouts, and calibrated finite-shot pipelines let
researchers compare algorithms on identical Hamiltonians, shot budgets, and
noise models.

**Python 3.10+ · NumPy core · Apache-2.0 · Alpha research software.**
Install from source; interfaces may change. Committed studies support
small-system simulated comparisons and establish neither hardware execution
results nor quantum advantage. Source: [github.com/gutama/clifford_qc](https://github.com/gutama/clifford_qc).

[Latest developments](#latest-developments) ·
[Mathematical integration](#mathematical-integration) ·
[Resource allocation](#general-resource-allocation-principle) ·
[Install](#install-from-source) ·
[Quick start](#quick-start) ·
[Choose a solver](#choosing-a-solver) ·
[Architecture](ARCHITECTURE.md) ·
[Reproduce](REPRODUCING.md) ·
[Validation and CI](#validation) ·
[Docs](docs/README.md)

The [documentation guide](docs/README.md) indexes the architecture,
conventions, workflow contracts, research evidence, and manuscripts. The
[restart roadmap](docs/restart/README.md) tracks the active measurement and
inference line. Negative results and explicit scope limits remain part of the
committed evidence.

---

## Latest developments

Recent work (through PR #225) integrates three layers that previously evolved
separately: vectorized Pauli algebra and Clifford-absorbed operator propagation,
variance-first weighted measurement planning with rank-aware adaptive stopping,
and a calibrated finite-shot subspace estimation pipeline validated across four
molecular banks.

- **Vectorized SoA algebra & Clifford-absorbed propagation**
  ([`clifford_qc/soa_kernel.py`](clifford_qc/soa_kernel.py),
  [`clifford_qc/propagation.py`](clifford_qc/propagation.py),
  [SOA_KERNEL.md](docs/restart/SOA_KERNEL.md)):
  - `PauliSoA` stores canonically sorted, deduplicated codes in width-selected
    `uint16`/`uint32`/`uint64` arrays plus little-endian multiword `uint64`
    limbs for $n > 32$ (lifting `GlobalWordTable`'s 31-qubit signed `int64`
    ceiling) with zero process-wide `lru_cache` occupancy, symplectic
    commutator pre-filtering, `GlobalSoABank` collation, and optional lazy
    CuPy/PyTorch CUDA backends (exploratory speedups of 6.3–101× on CPU over
    legacy `MV`; on a Tesla T4, up to 581.5× over legacy `MV` on a 9M-pair
    dense product and 23.1× over NumPy at 100M pairs, while the CPU wins below
    $\sim 2.5 \times 10^5$ pairs/call). Sparse support can grow rapidly, so
    neither `MV` nor `PauliSoA` is a general speedup over matrix methods.
  - `absorb_cliffords` and `propagate_operator` push named Clifford gates and
    Clifford-angle rotors ($\theta = k\pi/2$) through non-Clifford rotors by
    exact zero-branching Heisenberg conjugation, while `TruncationPolicy`
    tracks cumulative Hilbert–Schmidt and Pauli-$\ell_1$ drop bounds across
    weight, Clifford grade, top-$K$, and per-step $L_2$-mass pruning.
- **Variance-first weighted $k$-commuting planning & rank-aware precision**
  ([`clifford_qc/measurement/weighted_planning.py`](clifford_qc/measurement/weighted_planning.py),
  [WEIGHTED_MEASUREMENT.md](docs/restart/WEIGHTED_MEASUREMENT.md),
  [WEIGHTED_PRECISION.md](docs/restart/WEIGHTED_PRECISION.md),
  [arXiv:2611.39733](https://arxiv.org/abs/2611.39733)):
  - `plan_measurement` defaults to the pure-NumPy `method="graph_state"`
    readout compiler (no Stim required), combines coefficient- and
    Ritz-sensitivity-weighted $k$-commuting sorted insertion
    (`sorted_insertion_partition`, `ritz_sensitivity_weights`) with
    GALIC-style per-setting two-qubit gate caps (`NoiseGatePolicy`), and
    reports Crawford shot ratios $\widehat{R}$ alongside covariance-aware
    variances.
  - Paired with the density-free rank-aware controller `acquire_ritz_precision`
    (`sampled_precision`), a preregistered 1,408-acquisition study (3.14B
    simulated shots, zero failures) showed 2.5–13.6× fewer mean shots vs.
    unweighted LDF in 8/9 cells, `16/16` true precision stops on stretched 10q
    LiH (heuristic stopping guards, not finite-sample guarantees), and 5.3–13.4× lower pure-2Q gate bias under tight GALIC budgets—while
    exposing that unmitigated readout flips (`+62` to `+135 mHa`) dominate
    every grouping arm.
- **Calibrated finite-shot subspace studies across four molecular banks**
  ([MIXED_CHANNEL.md](docs/restart/MIXED_CHANNEL.md),
  [methods draft](paper_calibrated_subspace/README.md)):
  - **Where the code lives.** The study pipeline is research code:
    [`benchmarks/mixed_channel.py`](benchmarks/mixed_channel.py),
    [`benchmarks/run_mixed_channel.py`](benchmarks/run_mixed_channel.py),
    [`benchmarks/water_joint.py`](benchmarks/water_joint.py),
    [`benchmarks/h2o_sector_split.py`](benchmarks/h2o_sector_split.py) and
    [`paper_calibrated_subspace/covariance.py`](paper_calibrated_subspace/covariance.py).
    Of the package, it calls the scalable split solver
    ([`_scalable_split.py`](clifford_qc/measurement/_scalable_split.py)). The
    package's [`calibrated_readout.py`](clifford_qc/measurement/calibrated_readout.py)
    ships product assignment only (`ReadoutCalibration`, which rejects detected
    pair correlations), word-wise splitting, the opt-in bias-aware solver
    ([`_bias_split.py`](clifford_qc/measurement/_bias_split.py)) and
    frozen-ratio bounds; learned correlated blocks, mixed-input graph
    discovery, the TREX-style comparator, gate and spectator corrections and
    fixed-spin sector constraints are not package APIs.
  - Combines a two-stage shot-weighted direction-targeted pilot
    ([H2O_POOLED_PILOT.md](docs/restart/H2O_POOLED_PILOT.md)),
    degree-1-reduced sparse/matrix-free regularized coefficient splitting
    removing the 2,048-word dense cap
    ([H2O_SPLIT_ENDPOINT.md](docs/restart/H2O_SPLIT_ENDPOINT.md): `ridge = 0.10`
    cuts stretched-H₂O held-out endpoint error by 57.5%), fixed-spin sector
    conservation $APw = Ac$
    ([H2O_BASIS_CONSTRAINTS.md](docs/restart/H2O_BASIS_CONSTRAINTS.md): ~81%
    graph shot-variance cut on stretched H₂O using 4,832 sector equations vs.
    16,811 words), forward planning (~12% further variance cut,
    [WATER_PLANNER.md](docs/restart/WATER_PLANNER.md)), pair-correlated
    readout + concurrent spectator probes
    ([WATER_JOINT.md](docs/restart/WATER_JOINT.md): `5.867 → 1.084 mHa` RMS
    on stretched H₂O at 16M), and mixed-input hidden-graph readout discovery
    with twirled coherent $ZZ$ and a TREX-style randomized-mask comparator
    ([MIXED_CHANNEL.md](docs/restart/MIXED_CHANNEL.md)).
  - Using archived IBM Guadalupe readout marginals (no live hardware execution),
    joint readout + active gate correction reached $\le 1.6\,\mathrm{mHa}$
    held-out bank-root RMS across all four tested banks: stretched H₂O (10q,
    12M), stretched H₄ (8q, 8M), LiH (8q, 6M), and BeH₂ (8q, 6M).
  - In a post hoc comparison, propagating shared calibration covariance
    through the frozen-direction ratio (zero extra shots, no labeled training
    families) raised 16M coverage of the bank root from `19/40` to `39/40` on
    LiH and from `10/40` to `32/40` on BeH₂, still below nominal there. The
    exchangeable split-conformal intervals covered `38/40` and `39/40`, using
    39 offline labeled families per bank and method.

---

## Mathematical integration

Every layer of `clifford_qc` sits on one mathematical pipeline, with explicit
boundaries between algebraic specification, exact operator representation,
compiled measurement channels, and statistical inference:

```mermaid
flowchart LR
    A["Cl(2n, C) & Witt ideal — MV / PauliSoA / Sector"] --> B["Operator-response bank — S, H, K & folded F(w)"]
    B --> C["Symplectic Clifford compilation & Heisenberg transport"]
    C --> D["Dual readout inversion B^T t = f & sector splitting"]
    D --> E["Frozen-direction ratio & shared-covariance / conformal bounds"]
```

### 1. Clifford algebra $\mathrm{Cl}(2n,\mathbb{C})$, Witt ideal, and the GA / Pauli boundary

The package works in the complexified Clifford algebra
$\mathrm{Cl}(2n,\mathbb{C}) \cong M(2^n,\mathbb{C})$ generated by the
Jordan–Wigner Majorana operators

$$
\gamma_{2j} = Z_0\cdots Z_{j-1} X_j, \qquad
\gamma_{2j+1} = Z_0\cdots Z_{j-1} Y_j, \qquad
\{\gamma_a, \gamma_b\} = 2\delta_{ab},
$$

with fermionic Witt ladders
$c_j = \tfrac{1}{2}(\gamma_{2j} + i\gamma_{2j+1})$,
$c_j^\dagger = \tfrac{1}{2}(\gamma_{2j} - i\gamma_{2j+1})$, and
$c_j^\dagger c_j = \tfrac{1}{2}(I - Z_j)$.

- **Operator vs. state representations:** Sparse operators (`MV`, `PauliSum`,
  `PauliSoA`) store linear combinations of Pauli words $W_w$ with
  $\operatorname{Tr}(A) = 2^n\langle A\rangle_0$. Pure states also live in a
  minimal left ideal $\mathrm{Cl}(2n,\mathbb{C}) P_0$ generated by a primitive
  idempotent $P_0$; restricting to an invariant $(N, S_z)$ particle–spin
  sector gives `SectorStatevectorBackend`, while computational determinants
  (`DeterminantReference`) and stabilizer states avoid materializing a density
  multivector at all.
- **Three distinct pairings:** `MV` distinguishes the bilinear reversion
  pairing `scalar_product` ($\langle A\tilde{B}\rangle_0$), the sesquilinear
  Hilbert–Schmidt product `hs_product` ($\operatorname{Tr}(A^\dagger B)/2^n$),
  and the bilinear `trace_pairing` ($\operatorname{Tr}(AB)/2^n$). Projected
  matrix elements require `trace_pairing` because $A_i^\dagger H A_j$ is not
  generally Hermitian; see [CONVENTIONS.md](CONVENTIONS.md#the-three-pairings).
- **GA specifies admissibility; Pauli checks implement it:** Exterior products
  (`wedge`), reversion contractions (`lcontract`/`rcontract`), Plücker blade
  checks (`is_blade`), and Clifford grades always refer to the fixed JW
  Majorana frame. Clifford grade is *not* fermionic excitation rank, and
  benchmark G1 established that GA structural filters reproduce existing
  symmetry/sector restrictions via Pauli checks without shrinking the Hilbert
  space or guaranteeing shot savings ([§3](docs/plan/03-algebra.md),
  [§12](docs/plan/12-manuscripts.md)).

### 2. Operator-response subspaces, second moments, and folded roots

Given a reference $|\psi\rangle$ and generators $\{A_i\}_{i=0}^{m-1}$, any
trial state $|\Psi(c)\rangle = \sum_j c_j A_j |\psi\rangle$ reduces to three
reference-expectation blocks:

$$
S_{ij} = \langle\psi|A_i^\dagger A_j|\psi\rangle, \qquad
H_{ij} = \langle\psi|A_i^\dagger H A_j|\psi\rangle, \qquad
K_{ij} = \langle\psi|A_i^\dagger H^2 A_j|\psi\rangle.
$$

- **Ritz problem:** Solving $Hc = ESc$ with explicit overlap-cutoff and
  conditioning checks gives projected roots without preparing separate basis
  circuits.
- **Residuals and folded spectrum:** Because projected residuals vanish
  identically inside the span, `SecondMomentBank` and `FoldedSpectrum` form
  $F(\omega) = K - 2\omega H + \omega^2 S$ so that
  $\mu(\omega) = c^\dagger F(\omega) c / (c^\dagger S c) = \|(H-\omega)\Psi\|^2 / \|\Psi\|^2$,
  yielding signed energy variances $\sigma^2$, Weinstein and target inclusion
  intervals widened by explicit cancellation floors, and disjoint Kahan
  multiplicity hulls `ritz_clusters` from $R^\dagger R = Q^\dagger K Q - \Theta^2$
  ([CONVENTIONS.md](CONVENTIONS.md#second-moments-residuals-and-folded-roots)).
- **Subspace-level mapping invariance:** Exact projected matrices $(S, H, K)$
  are invariant across linear fermion-to-qubit encodings (JW, parity,
  Bravyi–Kitaev); only measurement compilation and Pauli-level noise transport
  depend on the encoding ([§6](docs/plan/06-resource-accounting.md)).

### 3. Symplectic Clifford compilation, Heisenberg transport, and dual readout inversion

Each measurement setting $g$ diagonalizes a commuting Pauli block (QWC,
$k$-commuting, or fully commuting) with a compiled Clifford circuit $V_g$
(`graph_state` by default or Stim tableau `elimination`), mapping each
readable word $W_w$ to a signed computational-basis parity
$V_g W_w V_g^\dagger = s_{gw} Z^{m_{gw}}$ ($s_{gw} \in \{\pm 1\}$).

- **Exact Clifford absorption & Heisenberg propagation:** Any IR `Program`
  factors cleanly into a Clifford frame and non-Clifford Pauli rotors
  (`absorb_cliffords`). In Heisenberg evolution, Pauli faults conjugate
  deterministically through the remaining Clifford gates of $V_g$, producing
  per-parity attenuation factors $\alpha_{gw}$ (XOR convolutions on readout
  bitstrings). The four-bank study propagates a twirled coherent spectator
  fault $\mathcal{E}(\rho) = \cos^2(\theta)\,\rho + \sin^2(\theta)\,ZZ\rho ZZ$
  this way only to *simulate* it; no $ZZ$ correction is fitted, and its
  uncorrected cost is reported as a diagnostic.
- **Dual channel inversion on observed strings:** Rather than fitting synthetic
  non-negative histograms, readout mitigation acts directly on observed
  bitstrings via the dual of the column-stochastic assignment matrix $B$:
  for any true-string score vector $f$, the mitigated reported-string score
  vector $t$ solves

$$
B^\top t = f.
$$

  This linear dual covers independent product channels (`ReadoutCalibration`,
  the shipped package path) and, in the research study code, learned
  multi-qubit correlated clusters discovered from mixed-input flip covariances
  and—under uniform random $X$ masks—diagonal Walsh–Hadamard parity division
  (TREX-style comparator; `benchmarks/mixed_channel.py`). The study code
  divides each mitigated parity score by fitted active-gate attenuations
  $\widehat{\alpha}_{gw}$, and by an X-spectator attenuation in
  [WATER_JOINT.md](docs/restart/WATER_JOINT.md).

### 4. Frozen-direction ratios, shared calibration covariance, and inference

For finite-shot subspace energies, pilot selection and endpoint estimation are
separated into independent stages. Given a pilot-selected direction $v$ and
centering shift $s$, define the centered residual and overlap observables
$R = v^\dagger (H - s S) v$ and $D = v^\dagger S v$, estimated on fresh
endpoint histograms as $\widehat{E} = s + \widehat{R}/\widehat{D}$. The total
error against the ideal bank root $E_*$ decomposes cleanly into selection
bias and conditional estimation error:

$$
\widehat{E} - E_* = \underbrace{\big(E(v) - E_*\big)}_{\text{pilot selection gap}} + \underbrace{\big(\widehat{E} - E(v)\big)}_{\text{frozen-direction estimation error}}.
$$

- **Shared calibration covariance:** Because all settings share the same
  assignment and gate-probe calibration registers $\widehat{\eta}$, calibration
  errors correlate across every setting and both numerator and denominator.
  Differentiating every block inverse and attenuation through the shared
  register yields the $2 \times p$ joint Jacobian
  $J = \partial(\widehat{R},\widehat{D})/\partial\eta$ and delta-method
  ratio variance

$$
\widehat{V} = g^\top \big(V_{\text{shot}} + J \widehat{\Sigma}_\eta J^\top\big) g,
\qquad g = \begin{pmatrix} 1/\widehat{D} \\ -\widehat{R}/\widehat{D}^2 \end{pmatrix}.
$$

  The package propagates product-calibration covariance; the learned-block and
  gate-probe version is the post hoc study code
  `paper_calibrated_subspace/covariance.py`.

- **Finite-sample and conformal intervals:** `calibrated_readout.py` provides
  fixed-sample and anytime-valid bounds for the frozen quotient under explicit
  calibration and gate-bias envelopes; `paper_calibrated_subspace/` additionally
  evaluates split-conformal intervals calibrated on exchangeable offline
  labeled families. Only split conformal requires known-root training trials;
  all other estimators and uncertainty propagators operate strictly without a
  reference energy oracle.

---

## General resource allocation principle

A recurring result across `clifford_qc`'s benchmark campaigns is that **fewer
Pauli words or fewer measurement settings do not automatically imply fewer
shots, lower error, or shorter runtime**. Resource decisions are therefore
governed by one accuracy-matched accounting principle:

1. **Price the full physical budget on one evidence tier:** Every finite-shot
   comparison tracks total spent shots across all stages—never endpoint shots
   alone—under the versioned `clifford_qc.evidence.v1` contract:

$$
N_{\text{total}} = N_{\text{cal}} + N_{\text{pilot}} + N_{\text{refresh}} + N_{\text{endpoint}}
$$

   (plus validation/contrast shots whenever direction rescue is enabled).
2. **Jointly optimize reader weights and shot counts under operator
   conservation:** For a frozen linear functional with target Pauli-word
   coefficients $c$, let $w = (w_g)$ assign signed word weights to readable
   settings $g$ and let $n = (n_g)$ allocate endpoint shots. Measurement
   planning, overlapping coefficient splitting, sector constraints, shared
   calibration coupling, and bias-aware regularization are special cases of
   one constrained risk program:

$$
\min_{w,\, n}\;
\sum_g \frac{w_g^\top (C_g + \lambda_g L_g)\, w_g}{n_g}
\;+\; \|U^\top w\|_F^2
\;+\; \gamma\,(b^\top |w|)^2
\qquad \text{s.t.} \quad
A P w = A c,\quad
\sum_g n_g = N_{\text{endpoint}},\quad
n_g \ge n_{\min},
$$

   where $P$ sums setting weights back to Pauli words ($(Pw)_u = \sum_{g \ni u} w_{gu}$),
   $C_g$ is the within-setting mitigated score covariance, $\lambda_g L_g$ is
   a positive score-unit ridge, $U U^\top$ is the shared calibration covariance
   projected onto reader weights, $b$ is a declared per-setting gate-bias
   envelope with trade-off weight $\gamma \ge 0$, and $A$ encodes the
   operator-conservation constraint.

| Allocation mechanism | Term / constraint | Shipped implementation | Empirical scope & tradeoff |
|---|---|---|---|
| **Weighted $k$-commuting & GALIC grouping** | Admissible setting set $\{g\}$ with $N_{2\mathrm{q}}(g) \le \lfloor \ln(1-\varepsilon)/\ln(1-p)\rfloor$ | `plan_measurement`, `sorted_insertion_partition`, `NoiseGatePolicy` ([`weighted_planning.py`](clifford_qc/measurement/weighted_planning.py)) | 2.5–13.6× fewer mean shots vs. LDF (8/9 cells); cuts pure-2Q gate bias 5.3–13.4× ([WEIGHTED_PRECISION.md](docs/restart/WEIGHTED_PRECISION.md)). |
| **Word vs. sector conservation** | $A = I$ (word-wise $Pw=c$) vs. $A = P_{\text{sec}}(\cdot)P_{\text{sec}}$ (fixed-spin sector) | Word-wise in `calibrated_readout.py` and `_scalable_split.py`; fixed-spin sector only in research code [`benchmarks/h2o_sector_split.py`](benchmarks/h2o_sector_split.py) | Fixed-$(N_\alpha, N_\beta)$ equality cuts stretched-H₂O graph shot variance ~81% (4,832 vs. 16,811 constraints); invalid if sector membership fails ([H2O_BASIS_CONSTRAINTS.md](docs/restart/H2O_BASIS_CONSTRAINTS.md)). |
| **Scalable regularized covariance split** | $\sum_g w_g^\top(C_g + \lambda_g L_g) w_g / n_g$ | `solve_scalable_covariance_split` ([`_scalable_split.py`](clifford_qc/measurement/_scalable_split.py)) | Degree-1 elimination + block Cholesky + Jacobi-PCG with primal–dual gap receipt; `ridge = 0.10` cuts H₂O held-out error 57.5% vs. assigned while `0.001` overfits small pilots ([H2O_SPLIT_ENDPOINT.md](docs/restart/H2O_SPLIT_ENDPOINT.md)). |
| **Shared calibration coupling** | $\|U^\top w\|_F^2 = (\sum_g J_g^\top w_g)^\top \Sigma_\eta (\sum_g J_g^\top w_g)$ | Low-rank Woodbury update in `_scalable_split.py`, `calibrated_readout.py` | Prevents overweighting noisy readout qubits or shared gate probes across settings ([CALIBRATED_READOUT.md](docs/restart/CALIBRATED_READOUT.md), [MIXED_CHANNEL.md](docs/restart/MIXED_CHANNEL.md)). |
| **Convex gate-bias envelope** | $\gamma\,(b^\top \lvert w\rvert)^2$ with $b_{gw} = \varepsilon_g$ | `robust_split` ([`_bias_split.py`](clifford_qc/measurement/_bias_split.py)): relaxed ADMM + feature-sign polish + Fenchel dual gap | Opt-in (`bias_weight > 0`); trades shot variance for bounded worst-case gate bias when gate error is declared ([BIAS_AWARE_SPLITTING.md](docs/restart/BIAS_AWARE_SPLITTING.md)). |
| **Protected Neyman & forward shot allocation** | $n_g \propto \sqrt{w_g^\top(C_g+\lambda_g L_g)w_g}$ with floor/range guard; pilot/endpoint split | `plan_readout_measurement`, `acquire_ritz_precision`; research forward planner [`benchmarks/run_water_planner.py`](benchmarks/run_water_planner.py) ([WATER_PLANNER.md](docs/restart/WATER_PLANNER.md)) | Two-stage shot-weighted direction-targeted pilot cuts H₂O selection error `92.65 → 13.43 mHa`; forward planning cuts paired endpoint variance ~12%; rank-aware stopping blocks false reduced-rank precision stops ([RANK_AWARE_STOP.md](docs/restart/RANK_AWARE_STOP.md)). |
| **Classical memory & compute admission** | Sparse support, bank row lifetime, and $H^2$ coefficient cap | `PauliSoA` / `GlobalSoABank`, `retain_all` / `stream_recompute`, `SecondMomentStoragePolicy` | Explicit storage preflight (`96,107,619` default $H^2$ coefficient budget) and zero-memo SoA packing (~20–22 B/coeff); bounds tracked coefficients, not process peak RSS ([REPRODUCING.md](REPRODUCING.md#phase-15-runtime-storage-gate)). |

---

## What you can do

| Task | Implemented features | Start here |
|---|---|---|
| Work with operators | Sparse `MV` and vectorized `PauliSoA` (`uint16`/`uint32`/`uint64` + multiword $n > 32$, optional CuPy/PyTorch CUDA), fermionic operators, gates, density operators, Kraus channels, traces, entanglement diagnostics | [Operator example](#operator-calculations), [SOA_KERNEL.md](docs/restart/SOA_KERNEL.md), [conventions](CONVENTIONS.md) |
| Build models | Spin chains, Hubbard and lattice models, restricted real FCIDUMP import, effective-Hamiltonian JSON, orbital rotations — every model validates its encoding and sector metadata | [Examples](#examples), [conventions](CONVENTIONS.md#model-metadata), `clifford_qc.models` |
| Run & propagate circuits | Parameterized Pauli rotors and Clifford gates, exact `absorb_cliffords` / truncated Heisenberg `propagate_operator` with HS/$\ell_1$ bounds, JSON serialization, gradients, OpenQASM 3 export | [Circuit example](#circuit-programs), `clifford_qc.ir`, `clifford_qc.propagation` |
| Compare eigensolvers | VQE, ADAPT-VQE, CEO/MORE-ADAPT exact comparators, fixed and adaptive operator-response subspaces (A-CASE), QSCI/SQD (reference, ADAPT-VQE, exact/Trotter time-evolved inputs), selected-CI controls, hybrid bases | [Solver guide](#choosing-a-solver), [subspace example](#adaptive-subspaces) |
| Check a Ritz state & bound interior roots | True Ritz residuals and energy variances from `SecondMomentBank` ($K_{ij} = \langle A_i^\dagger H^2 A_j\rangle$) with product-free storage preflight, `FoldedSpectrum` roots ($K - 2\omega H + \omega^2 S$) with target/Weinstein intervals, and Kahan `ritz_clusters` multiplicity hulls; bounded sampled S/H/K on declared small banks | [Residuals example](#residuals-and-folded-roots), [conventions](CONVENTIONS.md#second-moments-residuals-and-folded-roots), [Phase 15/16 completion](docs/restart/PHASE15_16_COMPLETION.md) |
| Assess adaptive stopping | Opt-in exact `ConvergenceConfig` / `convergence_report` separating numerical resolution from optional ground-state reference bounds (Q17 extrapolation diagnostic only) | [acase_convergence.py](examples/acase_convergence.py), [contract](REPRODUCING.md#phase-15-exact-convergence-reporting) |
| Solve embedding fragments | Unified callback returning energy plus spin-orbital and chemist-order spatial 1- and 2-RDMs (`sector_fci`, QSCI, selected CI, QSCI × A-CASE hybrid); embedding loop stays external | `clifford_qc.subspace.fragment`, [conventions](CONVENTIONS.md#density-matrices) |
| Plan, calibrate & allocate measurements | QWC, $k$-commuting, and fully commuting grouping; NumPy-only `graph_state` default compiler; weighted sorted insertion & GALIC noise gate; rank-aware `acquire_ritz_precision`; calibrated readout, scalable/bias-aware splitting, frozen-direction ratios, paired contrasts, and shared calibration covariance | [Measurement quick start](#measurement-planning-and-calibrated-precision), [WEIGHTED_MEASUREMENT.md](docs/restart/WEIGHTED_MEASUREMENT.md), [CALIBRATED_READOUT.md](docs/restart/CALIBRATED_READOUT.md), [architecture](ARCHITECTURE.md#measurement-and-evidence) |
| Control classical costs & retain evidence | Cached FCIDUMP preparation, `ExactProjectedProvider` (density-free determinant), object/packed/streaming rows, `GlobalSoABank`, `clifford_qc.evidence.v1` receipts, resumable shared runner, content-addressed artifacts | [Molecular pipeline](molecular/PIPELINE.md), [Runner contract](docs/restart/RUNNER_ARTIFACTS.md), [Validation](#validation) |
| Use external quantum frameworks | Explicit optional Stim, OpenFermion, pytket, PennyLane, and PyZX bridges | [Optional dependencies](#optional-dependencies) |

---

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
| `bridges` | All bridge dependencies (`stim`, `openfermion`, `pytket`, `pennylane`, `pyzx`) |
| `cupy`, `torch` | Optional CUDA GPU backends for large `PauliSoA` operator products |
| `test` | Pytest, Hypothesis, coverage, Ruff, and Mypy |
| `release` | Distribution build and Twine metadata checks |

For example:

```bash
python -m pip install -e '.[research,stim]'
```

Bridge modules are imported explicitly from `clifford_qc.bridges` and support
documented operation subsets rather than arbitrary cross-framework portability.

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

Prepare a Bell state and evaluate its correlations in $\mathrm{Cl}(2n,\mathbb{C})$:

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
and Pauli-$\ell_1$ truncation bounds, use `propagate_operator` with
`TruncationPolicy` from `clifford_qc.propagation`.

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
from clifford_qc.measurement import NoiseGatePolicy, evaluate_plan_variance, plan_measurement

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
from clifford_qc.subspace import acquire_ritz_precision

groups = len(shared.groups)
result = acquire_ritz_precision(
    shared, backend, pilot_shots_per_group=250,
    round_budgets=[250 * groups, 1500 * groups, 6000 * groups, 24000 * groups],
    target_std_error=0.0016,  # Ha for molecular energies
)
if result.stopped == "target_met":
    print(result.energy, result.interval)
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

Compute true Ritz residuals, folded-spectrum inclusion intervals, and
eigenvalue-counting Kahan clusters from `SecondMomentBank`:

```python
from clifford_qc.subspace import (
    FoldedSpectrum, MatrixElementBank, SecondMomentBank,
    identity_generator, ritz_clusters,
)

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

## Choosing a solver

| Workflow | What changes during the calculation | Main tradeoff |
|---|---|---|
| VQE | Parameters of a fixed circuit | Repeated objective and gradient evaluations |
| ADAPT-VQE | Circuit generators and optimized parameters | Pool screening, optimization, and growing circuit depth |
| A-CASE | Virtual operator-response basis $A_i\lvert\psi\rangle$ | Projected matrix construction, overlap conditioning, subspace bias |
| QSCI / SQD | Determinants retained from computational-basis samples | Sampling coverage and classical projected diagonalization |
| Selected CI | Determinants selected classically | Classical control separating selection from quantum sampling |

Use A-CASE when expanding around an existing reference without preparing a
separate circuit for each basis direction (`workflows.adapt_warm_start` can
supply an ADAPT-VQE warm start). Compare total selection, measurement,
calibration, optimization, and classical costs at a matched accuracy target;
no method is uniformly preferable.

Two dedicated exact comparators also ship in `clifford_qc.algorithms`:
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
| [measurement_planning_upgrade.py](examples/measurement_planning_upgrade.py) | NumPy-only graph-state default, weighted $k$-commuting rungs, GALIC noise gate, Ritz replanning |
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
  bounds $E(v)$, not automatically the bank root $E_*$ or full-space ground
  energy.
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
- **Calibrated finite-shot subspace estimation (methods draft):** [`paper_calibrated_subspace/`](paper_calibrated_subspace/README.md)
- **Additional drafts:** [Measurement/ADAPT (`paper/`)](paper/README.md), [Residual-packet compactness (`paper_compactness/`)](paper_compactness/README.md)

Cite the specific method and include the software revision (`git rev-parse HEAD`);
use [CITATION.cff](CITATION.cff) for software citation metadata. Package
changes are recorded in [CHANGELOG.md](CHANGELOG.md).

Licensed under [Apache-2.0](LICENSE).
