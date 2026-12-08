> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 9. Paper A — confidence-certified, measurement-efficient ADAPT-VQE

The predecessor programme, and the machinery A-CASE builds on. Its software and
data are complete, and its manuscript is written and drift-checked (§9.6.1) but
**not submitted** — it is the one manuscript in the repository still unpublished
(§1.2). It answers a different question from §1's:

> **Can algebraic symmetry, shared Pauli-word structure, and stabilizer
> information make ADAPT-VQE operator selection statistically reliable with
> materially fewer measurements and fewer non-Clifford operations?**

**Naming collisions this consolidation resolves.** (1) The contingent "Paper
B — stabilizer-seeded residual ADAPT" of the old Paper A plan is **retired**: its
go/no-go returned NO-GO (§9.7) and it became a negative-result section of Paper A.
(2) Paper A's phases are relabelled **A0–A5** here, so they cannot be confused with
the Phases 0–19 of §5. (3) "Paper B" is now a **manuscript line, not a manuscript**:
it named the A-CASE/QSCI work of §1–§8, and that line has already produced two
public preprints, P1 and P2 (§1.2). Where the text below says "Paper B", read *the
unwritten successor in that line* — the QSCI and classical-selected-CI confrontation
at accuracy-matched cost, run through the certified finite-shot pipeline (§12,
item 1). The label is left in place because Phase 12, §7, and
the committed records use it, and renaming it in prose while the records keep it
would be worse than the ambiguity.

### 9.1 Positioning, novelty, and what not to claim

No published work duplicates the full combination (density-multivector formulation
+ exact adjoint gradients + odd-Y pool restriction + finite-shot rank resolution),
but five developments constrain the novelty claims:

| Work | Constraint |
|---|---|
| Magoulas & Evangelista, PRA 113 (2026); Evangelista & Magoulas, PRA 111, 042825 (2025) | Fermionic Clifford transformations exist; do **not** claim the first Clifford treatment of Pauli–Majorana–Dirac structure. Cite in the Clifford/JW sections. |
| Majland et al. (FAST-VQE), PRA 108, 052422 (2023); Long et al., PRA 109, 042413 (2024) | Measurement-efficient ADAPT selection is an active area; do **not** claim generic "measurement-efficient ADAPT-VQE". Cite in the finite-shot sections and use as baselines. |
| Cheng et al., PRA 111, 062413 (2025); Robin, PRA 112, 052408 (2025) | Clifford-point initialization and stabilizer/residual splitting exist; frame the stabilizer work as combining them with the operator-centric representation. |
| Scriva et al., PRA 109, 032408 (2024) | Shot noise can dominate outer-loop cost; resource accounting must cover the full outer loop. Cite in limitations. |
| Yoo, Bae & Kim, PRA 111, 032615 (2025) | Symmetry-preserving ansätze are known; position odd-Y restriction as an *algebraic pool* symmetry with an exactness theorem, not as the first symmetry-aware pool. |

**Defensible novelty statement.** *We introduce an operator-centric ADAPT-VQE
framework in which commutator-gradient observables are represented collectively in
a sparse Clifford-algebra basis. This enables exact algebraic pool reduction,
global reuse of shared Pauli measurements, sequential confidence-certified
operator selection, and stabilizer-aware initialization, all within one versioned
Pauli-rotor intermediate representation.*

Avoid claiming: first Clifford formulation of QC; first Clifford fermions; first
measurement-efficient ADAPT; first symmetry-restricted pool; or a "fundamentally
faster" representation than matrices.

**Differentiator vs FAST-VQE.** FAST-VQE ranks by sampled determinant populations
(a proxy). This work estimates the *exact* commutator selection observable
`G_j = Tr[ρ·(−i/2)[H,P_j]]` with (a) cumulative shot reuse, (b) global shared-word
measurement reuse, (c) simultaneous confidence bounds with an explicit
wrong-selection probability `δ`, (d) an explicit ambiguity outcome instead of
silently picking the empirical max, and (e) algebraic (odd-Y / real-sector) pool
reduction.

### 9.2 Hypotheses H1–H5

Each has a falsifiable test; all comparisons are at matched empirical
wrong-selection rate.

- **H1 — Symmetry restriction.** For Hamiltonians and states real in the
  computational basis (antiunitary-real sector), restricting the pool to odd-Y
  Pauli words yields the *same exact* ADAPT trajectory as the unrestricted pool
  while shrinking candidate and word counts. *Test:* exact trajectories agree
  operator-for-operator on TFIM/XXZ; extend the TFIM observation to a proof for
  the antiunitary-real sector.
- **H2 — Shared-word measurement reuse.** The candidate observables `G_j` overlap
  heavily in Pauli words; measuring the union `𝒲 = ⋃_j supp(G_j)` once per round
  and reconstructing every `ĝ_j` from the shared cache costs strictly fewer
  distinct measurements than per-candidate estimation. *Test:* unique-word counts
  and shot totals against the per-candidate baseline at equal selection accuracy.
  (The most immediate practical win, and the ancestor of the A-CASE bank.)
- **H3 — Sequential selection guarantee.** A best-arm identification rule — select
  `ĵ` only when its simultaneous lower bound exceeds every other upper bound —
  controls `Pr(wrong operator) ≤ δ`. *Test:* empirical wrong-selection rate ≤ δ
  within sampling error over ≥100 seeds (calibration is the headline validation).
- **H4 — Adaptive allocation beats uniform doubling.** Spending new shots on words
  that dominate the variance of *unresolved pairwise gaps* resolves selection with
  fewer total shots than doubling everything. *Test:* median shots-to-resolution,
  uniform vs variance-weighted vs successive elimination.
- **H5 — Layering preserves selection quality at lower depth.** Adding a commuting
  layer of sufficiently strong candidates after the top selection reduces depth
  without degrading the energy trajectory. *Test:* energy vs two-qubit depth
  against single-operator ADAPT.

### 9.3 Statistical method

- **Global commutator bank.** All selection observables in one sparse
  candidate-by-word coefficient matrix `C = (c_jw)`, with `ĝ_j = Σ_w c_jw μ̂_w` and
  `μ̂_w = (N_w⁺ − N_w⁻)/N_w`. No per-candidate accumulators owning duplicate
  measurements.
- **Confidence bounds, two tiers.** *Tier 1 (robust default):* Jeffreys pseudocount
  `p̃_w = (N_w⁺ + ½)/(N_w + 1)`, variance propagated through the linear estimator
  `Var(ĝ_j) = Σ_w |c_jw|² Var(μ̂_w)`, Šidák/Bonferroni correction across
  candidates. *Tier 2 (publication-grade):* empirical-Bernstein / confidence-
  sequence bounds valid under adaptive stopping.
- **Selection outcomes.** The selector returns one of `resolved_best`,
  `resolved_near_optimal`, `below_threshold`, `budget_exhausted_ambiguous`. Never
  silently pick the empirical max while ambiguity remains.
- **Allocation policies (interchangeable):** `uniform_fixed` (baseline),
  `uniform_doubling`, `variance_proportional`, `successive_elimination` (drop
  candidates whose upper bound falls below the best lower bound), `pairwise_gap`.
  Expected winner: successive elimination plus the shared-word cache.

### 9.4 Benchmarks and baselines

*Stage 1 — spin systems:* open/periodic TFIM (`n = 4…12`, `h/J` sweep through
criticality), random-field Ising (30 disorder seeds), XXZ chain, LMG (stabilizer
path). The `n = 4` result is a golden regression test, not the evidence.

*Stage 2 — chemistry* (OpenFermion bridge): H₂, linear H₄, LiH and BeH₂ active
spaces. FAST-VQE determinant-population selection is only meaningful here, so the
FAST-inspired baseline lives in stage 2.

*Baselines for every headline result:* exact-gradient ADAPT; fixed-shot ADAPT;
cumulative-doubling ADAPT; shared-word cumulative ADAPT; confidence-certified
(successive-elimination) ADAPT; random selection; subpool exploration; layered
ADAPT; FAST-inspired selection (chemistry); fixed-depth HVA/VQE.

### 9.5 Resource accounting and statistical protocol

**Report separately, never just total shots:** `N_shots` (individual
measurements), `N_circuits` (distinct measurement circuits), `N_words` (unique
Pauli expectations), `D_2q` (compiled two-qubit depth), `N_non-Clifford`
(non-Clifford rotation count), `S_max` (peak active Pauli support), plus optimizer
evaluations and classical preprocessing time. (This is the accounting
`benchmarks/summarize.py` implements; §6 is its A-CASE-side successor, and the
hardware-aware extension of §6.4 applies to both.)

**Statistical protocol:** ≥30 seeds exploratory, ≥100 seeds for headline
finite-shot comparisons; predeclare seeds, initialization, budgets, tolerances,
`δ`, and near-optimality `ε`. Report wrong-selection probability, top-k
probability, selection regret `R_t = |g*_t| − |g_selected,t|`, median/IQR shots,
95% CIs, ambiguity and failure rates. Headline check: empirical
`Pr(wrong selection) ≤ δ` within sampling uncertainty.

### 9.6 Phase status A0–A5, and what each measured

All 18 backlog items are implemented; the remaining work is the manuscript.

- **A0 — consolidation (done).** IR schema versioning with a backward reader;
  gate-by-gate execution (`Program.state()` evolves `ρ` op-by-op instead of forming
  the whole unitary, so Pauli support stays as sparse as the circuit allows);
  Clifford-angle rotor recognition (`θ ∈ πℤ/2`) and stim lowering, validated
  against MV conjugation. *Exit:* all tests pass; old JSON still loads.
- **A1 — exact research layer (done).** Backend protocol and `ExactMVBackend`
  (gate-by-gate density-multivector evolution, exact expectations, exact adjoint
  gradients, per-gate support tracking), `FiniteShotBackend` (seeded binomial
  sampling, cumulative counts), `DenseStatevectorBackend` (independent reference,
  never presented as the native representation), `StimBackend` (stabilizer
  expectations, discrete Clifford-point search at large `n`); model builders;
  optimizer adapters; fixed-depth HVA VQE; exact ADAPT; odd-Y/real-sector pools.
- **A2 — measurement and confidence layer (done).** Shot data structures, global
  commutator bank, shared word cache, uniform/variance allocation, simultaneous
  confidence intervals, successive elimination, explicit ambiguity outcomes, cost
  accounting. *Exit:* confidence calibration validated on synthetic Pauli means and
  small TFIM instances.
- **A3 — scaling and layering (done).** Commutation graph and layer construction
  (`algorithms/layering.py`), subpool exploration with dead-subpool redraw, QWC
  grouping with joint-distribution sampling, a random-selection baseline, and the
  config-driven benchmark matrix. *Findings*, from the 100-seed `n=4` matrix (TFIM
  `h ∈ {0.5, 1, 1.5}`, periodic TFIM, random-field Ising) and the 20-seed `n=6`
  exploratory matrix: confidence-gated selection beats random selection by 2–4
  orders of magnitude in median energy error at equal operator budget across every
  family; QWC grouping cuts circuits 3.3–4.0×; at `n=6` noisy selection matches
  exact-selection final error (random Ising: 4.1e-3 vs 4.5e-3, near-optimality
  0.96); XXZ with the two-local odd-Y pool hits an ADAPT gradient plateau at ~1e-1
  error — **the pool, not the selector, is the bottleneck**, and it needs
  higher-weight or repeat-enabled pools. A known finding pinned by a regression
  test: alpha-layering without operator repeats can stall at symmetric stationary
  points. Cost: noisy runs are ~3.5 s at `n=4`, ~5 min at `n=6`, and infeasible at
  `n≥8` on a laptop-class core — the `n = 8–12` headline sweeps need dedicated
  hardware (configs are committed and shardable via `--shard i/k`).
- **A4 — stabilizer initialization (done; go/no-go decided).** See §9.7.
- **A5 — chemistry (done; the manuscript is written, see §9.6.1).**
  `models/chemistry.py` with PySCF-computed H₂, LiH(2e,2o), BeH₂(4e,3o) and
  H₄-chain models (HF/FCI cross-checked to machine precision), the JW
  singles/doubles odd-Y `excitation_pool`, the FAST-inspired determinant-population
  selector, the four-arm chemistry benchmark, and `REPRODUCING.md`.

  *Findings, quoted from the manuscript rather than from the superseded plan
  drafts* (`paper/manuscript.tex` §"Molecular systems and the proxy–gradient
  boundary"; the figures and tables regenerate from the committed records):

  - **The proxy failure is intrinsic, not statistical.** Evaluated at `N → ∞` on
    *exact* computational-basis populations, the proxy's top pick carries
    `8.15e-7` of the maximum gradient on H₄ at 0.9 Å (rank 81 of 160) and
    `9.43e-7` on LiH (rank 9 of 12), while picking the true argmax on H₂ and
    BeH₂. No number of shots removes that bias.
  - **And it is regime-confined.** Sweeping H₄ over 0.7–2.0 Å, the proxy's
    gradient fraction stays below `1.5e-5` from 0.7 to 1.5 Å but recovers the
    true argmax at the dissociated 2.0 Å geometry, where a single excitation
    dominates. The misalignment lives wherever several excitations compete.
  - **H₄ is the discriminating case.** Hartree–Fock is `56.0569 mHa` above FCI;
    the proxy recovers less than half of that correlation energy and plateaus at
    **33.89 mHa**, identically on all three seeds, worse than the random arm
    (3.55, 14.26, 18.30 mHa; median 14.26). Exact commutator-gradient selection
    reaches chemical accuracy after nine operators and, at its twelve-operator
    budget, gives `−2.179923798653 Ha` — **0.392816 mHa** above
    `E_FCI = −2.180316614324 Ha`, recovering 99.2993 % of the HF-to-FCI
    correlation energy in 141 optimizer evaluations.
  - **Cost, where the comparison is fair.** At equilibrium the proxy is ~34×
    cheaper than confidence-guided gradient selection on BeH₂ (one operator,
    4 096 shots against `1.39e5` to chemical accuracy) and ~11–13× cheaper on H₂
    and LiH. On correlated H₄ it is far cheaper still and selects a
    numerically negligible-gradient direction.

  *Two scoping caveats the manuscript states and this plan must not drop.* All
  arms share the word-level qubit-ADAPT pool, so the result bounds the
  *mechanism* — a population proxy against the commutator gradient — and is not
  an indictment of any specific FAST implementation or of its natural
  excitation-operator pool. And the exact-gradient H₄ trajectory is the
  exact-gradient quality ceiling obtained with **zero measurement shots**: it is
  *not* a certified finite-shot H₄ trajectory, and no full strict finite-shot
  trajectory on the eight-qubit chain has been run, because grouped selection
  over 160 candidates is beyond the present reference implementation's
  classical-simulation budget. The selector calibration is a separate per-selection
  experiment on well-posed spin instances.

  So the trade-off Paper A reports is: the proxy is an order of magnitude cheaper
  where determinant structure carries the signal, and intrinsically misaligned
  where correlation is essential, whereas gradient selection pays more per step
  and does not silently fail.

#### 9.6.1 Manuscript status

Both manuscripts exist in-tree, complete, with figures and tables regenerated from
the committed records and a checker that verifies they have not drifted:

| manuscript | source | scope | checker |
|---|---|---|---|
| Paper A | `paper/manuscript.tex`, `paper/README.md` | the measurement layer: commutator bank, shared-word caching and QWC grouping, confidence-certified selection, allocation policies, the 100-seed spin study, the proxy-versus-gradient boundary, and the stabilizer-seeding negative | `paper/check_manuscript.py` |
| DA-CASE | `paper_dacase/manuscript.tex` (dated 9 August 2026; revised 14 November 2026) | "DA-CASE: reusable measurements for adaptive quantum subspaces" — the **Dyadic** Adaptive Clifford-Algebra Subspace Eigensolver: one reference, reused measurements, and the dyadic block-commuting hierarchy of §6.6 | `paper_dacase/check_manuscript.py` |

**A naming distinction this plan owes the reader.** The method described in §1–§8
is **A-CASE**; **DA-CASE** is the manuscript's name for the dyadic-measurement
variant, and the dyadic hierarchy is its contribution, not a separate track. Where
this plan says "the A-CASE manuscript" it means the DA-CASE paper. §6.6's frozen
hierarchy tables are that manuscript's data.

This plan does not record submission or archival state for either manuscript — that
is not derivable from the tree, and asserting it here is how a status line goes
stale. What is derivable, and is the claim made above, is that the sources are
complete and regenerate from committed data.

### 9.7 Stabilizer-seeded residual ADAPT — the NO-GO

The design: decompose `H = H_stab + λV` with `H_stab` admitting an efficiently
preparable stabilizer ground state; prepare it as a Clifford `Program`; run odd-Y
ADAPT restricted to non-Clifford residual rotations; count the non-Clifford
operations needed to reach target accuracy. Two initialization variants —
**(A)** discrete Clifford-point search over HVA angles `θ ∈ {0, π/2, π, 3π/2}` with
a stabilizer backend, and **(B)** Hamiltonian stabilizer approximation, a mutually
commuting subset maximizing `Σ_{w∈S} |h_w|` with a consistent eigenspace.

**Verdict: NO-GO for a standalone paper — stabilizer initialization becomes a
negative-result section of Paper A.** Evidence from the three-arm experiment on 9
model instances plus an `n=24` stabilizer-only demo
(`reference_results/stabilizer_seeding.jsonl`): (a) Variant A is *vacuous for this
ansatz class* — the TFIM HVA's optimal Clifford point **is** the `|+…+⟩` reference
on every family tested, exhaustively verified at depth ≤ 3; (b) Variant B's
scaffold, despite starting up to 2 J per bond lower in energy (−23 vs −12 at
`n=24, h=0.5`), leads residual ADAPT into gradient plateaus — final error
1.8e-2–3.3e-2 against ≤ 1e-4 for the baseline on `h=1.0` TFIM (open and periodic)
and 4 of 5 disorder realizations, with early stopping on vanishing gradients. The
one partial positive: at `h=0.5` the scaffold reaches 1e-2 relative error in 6
operators against the baseline's 8.

Interpretation for the manuscript: **symmetry alignment of the reference with the
ground sector, not raw scaffold energy, governs the non-Clifford correction cost.**
The section should present the alignment criterion and the `h=0.5`
early-convergence trade-off.

### 9.8 Go/no-go criteria

**Paper A proceeds** when, at the same empirical wrong-selection rate and across ≥3
benchmark families, the method achieves at least one of: fewer shots; fewer
distinct measurement circuits; materially fewer ambiguous selections; or better
final energy at a fixed measurement budget.

**The stabilizer-seeding paper proceeded separately** only on ≥2× fewer
non-Clifford rotations, or ≥2× fewer optimizer evaluations, or materially higher
success probability at fixed shot/depth budget, on more than one model class. It
did not meet them (§9.7), so it folds into Paper A. (These are the criteria
`benchmarks/run_stabilizer_seeding.py` reports against.)

### 9.9 Non-goals

No generic quantum SDK: no device plugins, transpilers, or vendor runtimes beyond
the existing validated bridges. No new dependencies in the core import path (numpy
only). No claims outside the novelty statement of §9.1.
