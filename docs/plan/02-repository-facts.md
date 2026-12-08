> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 2. Repository facts that determine the plan

### 2.1 Why A-CASE comes before matrix-free Lanczos (architecture audit)

An earlier ordering put matrix-free Pauli Lanczos first. The audit of what the
merged codebase already provides reversed it:

- **The basis states stay virtual.** `|φ_i⟩ = A_i|ψ⟩` is never prepared; every
  projected element is an expectation **on the single reference state**:
  `S_ij = ⟨ψ|A_i†A_j|ψ⟩`, `H_ij = ⟨ψ|A_i†HA_j|ψ⟩`. One reference, one global
  Pauli-word universe, one measurement cache, every measured word reused across
  many entries and candidates. This — not the mere use of Clifford algebra — is
  the project's strongest computational proposition, and it is exactly the
  `CommutatorBank` architecture generalized from candidate-by-word to
  matrix-entry-by-word.
- `states.expectation(rho, O) = Tr(O·rho)` is complex-valued and does not require
  `O` Hermitian (`states.py`). With `MV.dagger()` and the word product, every
  matrix element is computable today, with zero new backends.
  (`ExactMVBackend.expectation` forces `.real`; A-CASE calls the core function,
  not the backend wrapper.)
- In Pauli-word coordinates, `Tr(O·ρ) = 2^n Σ_w o_w·r_w` — a bilinear,
  conjugation-free coefficient pairing.

A large-`n` spinor/Lanczos substrate is a genuinely new backend (Phase 6), not a
matvec swap, and finite-shot certification of a nonlinear projected eigenproblem
is a new statistical problem (Phase 4), not a reuse of the gradient confidence
code.

### 2.2 Matrix-free action changes the feasible boundary

`PauliLinearOperator` and `SectorOperator` provide matrix-free action and Krylov
solves without materializing dense operators: exact QSCI sampling-state oracles
on small and medium systems, restriction to sampled index sets, propagation
diagnostics, residual and variance checks. They do **not** make real-time
operators sparse in the multivector generator bank; circuit-native real-time
A-CASE remains a separate architectural problem (Phase 16B), and 16B's
decision programme did not authorize building it (§5, Phase 16).

### 2.3 Adaptive workflows have clean extension seams

`AdaptConfig`/`AdaptState`/`adapt_step` and `ACASEConfig`/`ACASEState`/
`acase_step` allow hierarchical or racing policies without unifying the distinct
mathematics of ADAPT-VQE and A-CASE. Multiresolution selection targets these
boundaries; it does not introduce a generic adaptive runner.

### 2.4 QSCI is the external-validity comparison, and it now exists

This subsection was written when `clifford_qc` had no first-class QSCI/SQD
implementation and no QSCI row on the ladder — the principal external-validity
gap for Paper B. Phase 8 closed it (`subspace/qsci.py`, ladder arm `qsci`); what
survives is the contract that made it a gap, because it governs how the
comparison must be reported. QSCI and A-CASE spend different resources:

| | A-CASE | QSCI/SQD |
|---|---|---|
| basis | virtual operator states `A_i|psi>` | sampled basis configurations |
| overlap | measured nonorthogonal `S` | identity |
| projected Hamiltonian | reconstructed from measured Pauli words | built classically |
| main quantum cost | state preparation plus grouped word measurement | state preparation plus computational-basis sampling |
| principal risk | `W`, shot cost, and conditioning | duplicate sampling and determinant compactness |

`W=0` for QSCI projected-matrix measurement is correct, but it is not a complete
resource verdict. The comparison must also report sampling yield, preparation
cost, classical matrix construction, diagonalization cost, and memory. (Code
citing "§0.1 of the literature roadmap" refers to this subsection.)

### 2.5 Configuration-space Haar is implemented; orbital wavelets are not the target

`subspace.configuration.configuration_haar_packets` builds an orthogonal finite
tree-Haar transform over a caller-ordered configuration list — a classical change
of basis among virtual generators, not a quantum wavelet circuit. Support pruning
makes it an opt-in coarse tier rather than a convergence-complete basis. The
committed 2×2 Hubbard benchmark gives one positive finite instance: staging Haar
packets before the ordinary level-4 pool reaches the exact sector energy with
33.1% fewer projected Pauli words and one fewer basis direction, while increasing
maximum element support and `kappa(S)`. That justifies packets as a hybrid
ablation, not as a default.

The orbital-basis benchmark found that no basis wins uniformly and that the
tested Daubechies orbital bases lose to site or momentum bases on the relevant
trade-offs. Orbital basis stays a recorded model parameter; orbital-wavelet
optimization is not reopened without a new, system-specific, falsifiable reason.

---

### 2.6 Reviewed improvement backlog — 2026-10-14

This integrates `clifford_qc_review_and_improvement_plan.md`, reviewed against
`main` at `e950cd78c16c9f7f6f3efacc8c26597b8304b4e0`. The attachment audited
`72bdbed`; PR #131 has since merged. The review's source counts, line numbers,
census totals and timing estimates are snapshot observations, not acceptance
criteria. The following items amend existing scopes; they create no new numbered
phase and change no implementation fraction or measured verdict.

| Review item | Current assessment | Disposition |
|---|---|---|
| B1: narrative status drift | Phase 19's row was already repaired on main; Phase 17's row retained 75% despite a ledger fraction of 0.875 | Phase 17's row is corrected; the gate now validates detailed rows, rounding and Phase 19's completed lever-1 scope |
| B2: summary requirements | The old checker treated every JSON config as a JSONL sweep | Schema-based summary ownership now passes and runs in CI, including orphan-companion/deletion checks |
| B3: evidence declarations | Historical energy/CEO records lacked a common top-level contract | Validated, digest-bound annotations now feed the gate and census; new/changed JSON records require the v1 contract |
| B4: direct checker invocation | The old package probe failed with `PYTHONPATH` unset | The gate resolves its root; script-help subprocesses use the user's environment from the repository root and report internal import failures |
| B5: archive provenance | Git chronology cannot be established from an exported tree | Both CLIs now offer explicit content-only archive verification with packaged historical sources; strict Git checks remain the default |
| B6: architecture/API | Chemistry imports pool definitions from algorithms; mutable `PauliSum.terms` is an API design question, not by itself a correctness defect | Remove the import-time edge with compatibility; assess immutability separately |
| GA-1 / GA-2: sparse exterior operations | `codes_of_grade` scans `4**n`; active-support Plücker candidates and contractions avoid that enumeration | Implement with explicit product conventions and independent equivalence checks |
| GA-3: determinant-reference obstruction | Exact no-go holds; a positive expectation gap does not always exceed the numerical tolerance | Record the scoped proof in §3.6(iv); do not build transport before eligibility is established |
| Research follow-ups | The exact CEO and MORE-ADAPT breadth comparisons are complete; the certifying-basis allocation design (Q18-S3) ran once and reads `CLOSED` on its declared Krylov scope; the fully commuting successor (Q18-S4) ran once and reads `NONE` on the four 8-qubit banks | Preserve the completed Phase 17 scope and the scoped Phase 15 boundary below |

**First: restore maintenance gates.** Unchecked items below remain pending code
work, even where this plan already corrects the prose.

- [x] **B1 — detailed ledger consistency.** Extended
  `benchmarks/check_phase_status.py` to compare the current detailed rows for
  Phases 15–19 with `PHASE_STATUS.json`, including Phase 17's documented rounding
  and Phase 19's completed lever-1 scope. Validate by phase/row rather than
  globally banning a percentage that could be valid elsewhere. Include drift
  fixtures where the generated summary is correct but the detailed row is stale.
  `tests/test_phase_status.py` covers stale lifecycles/fractions, missing and
  duplicate rows/tables, valid exact/rounded displays, malformed headings, and
  the completed lever-1 versus pending lever-2 boundary. This checker validates;
  it does not regenerate either table.
- [x] **B4 — standalone documentation gate.** Established `ROOT` on `sys.path`
  before package-submodule discovery in `benchmarks/check_docs.py`. Verify the
  documented direct command with `PYTHONPATH` unset from a clean checkout;
  missing optional extras remain explicitly reported. Help subprocesses prepend
  the checkout root to their own `PYTHONPATH`, preserving the caller's remaining
  paths and environment. Missing repository imports still fail instead of being
  classified as optional extras.
- [x] **B2 — summary schema and CI.** Require JSONL/CSV/Markdown companions from
  the declared per-seed sweep schema and the explicitly owned ladder schema,
  not from the existence of a record on disk. Classify result-free declarations
  and bespoke JSON result schemas separately; malformed sweep declarations must
  fail. Preserve detection of a deleted JSONL or either companion and byte-level
  regeneration checks for existing summaries. After this passes, add
  `check_summaries.py` to `.github/workflows/ci.yml`, update the reproduction
  instructions, and regenerate the architecture census/tables with
  `paper_architecture/make_tables.py`; validate with `check_manuscript.py`.
- [x] **B3 — evidence contract.** Standardize evidence labels in producers and
  independent checkers. For Phase 19 distinguish exact circuit/probability laws,
  finite-sample confidence endpoints, and illustrative device-card accounting;
  for Phase 17 retain exact small-sector simulation and its resource boundary.
  An additive metadata migration or digest-bound sidecar must preserve the
  original record, declaration and execution identities and every reported
  quantity. A sidecar needs explicit census/checker support; adding an unread
  file does not satisfy this task. Never rerun a frozen campaign merely to label
  it or silently revise its config. Refresh affected derived tables and correct
  the manuscript's blanket statement about newer top-level labels.
  `clifford_qc/evidence.py` supplies the opt-in producer contract, validated by
  `stamp_record`; `check_evidence.py` enforces it on new/changed JSON records in
  CI. A frozen digest manifest grandfathers only the unchanged historical set.
  The three energy/CEO sidecars are read and validated by both the gate and
  architecture census; no historical result or declaration was rewritten.
  Review hardening requires the frozen digest even with valid metadata and
  rejects annotations for unsupported non-JSON targets. `REPRODUCING.md` defines
  separate replay outputs, explicit declarations for new published results,
  and the reviewed archival re-freeze procedure for a deliberate migration.
- [x] **B5 — explicit archive verification.** Detect a Git worktree with
  `git rev-parse`, including linked worktrees whose `.git` is a file; do not
  mistake an incomplete/shallow repository for a source archive. CI must require
  full history and strict declaration/execution/result ancestry. An explicitly
  selected archive mode may check packaged SHA-256 and Git-blob bindings while
  reporting chronology as **unverified**, never as preregistration verified.
  Historical execution sources must be packaged or bound by an archive manifest
  when current files have evolved. Check archive, full clone, shallow clone,
  linked worktree and tampered-input cases; update both gate CLIs and docs.
  The default/`--require-git` path verifies full ancestry; `--archive` refuses
  Git worktrees (including shallow or broken ones), verifies config/record and
  packaged execution-source bindings, and labels chronology `UNVERIFIED`.
  Both modes retain nonchronological declaration checks. Declaration-only
  checks need no history; static failures remain visible beside history errors.
  Git subprocess failures have reportable exceptions, and shared strict UTF-8
  metadata loading rejects duplicate keys and nonfinite metadata values.
  Archive checks establish content consistency, not archive authorship.
  Historical execution snapshots remain inert data. The energy result checker
  now checks both source digests at the recorded commit and pins the live
  producer, allowing current verification code to evolve without altering the original execution identity.

**Orthogonal active-space pilot (adjunct, frozen 2026-10-18).**
`benchmarks/ORTHOGONAL_ACTIVE_SPACE_DECLARATION.md` and
`configs/orthogonal_active_space.json` define an exploratory exact comparison
around a fixed CAS(2e,2o) reference on four existing molecular inputs. Disjoint
external-occupation residual packets give a known identity overlap. Same-span
mixed coordinates, dimension-matched determinants, and the full determinant
support of each packet prefix separate coordinate conditioning from space
enlargement. An independent occupation replay checks every pencil, residual,
selection score and illustrative centered matrix-noise replica. No full-sector
eigenvector selects corrections. The implementation uses explicit classical
sector vectors and does not provide a quantum selector, preparation circuit,
shot model, SHCI/DMRG comparison or total-cost advantage. It is an adjunct,
outside the numbered-phase denominator, and does not reopen closed campaigns.
Promoting sparse Davidson and testing physically prepared corrections remain
later experiments rather than claims of this pilot.
The frozen campaign ran from `6b3bee6` and its observations are preserved in
`reference_results/orthogonal_active_space.json`; the independent occupation
replay passes. All four reference energies improve, but the final packet span
clears 1.6 mHa only on BeH2 and LiH (LiH was already below it). H4 and H2O remain
above target. Equal-dimension determinant controls are competitive, and the
centered matrix-noise proxy shows no substantial overlap-related benefit on
this grid. `benchmarks/results/orthogonal_active_space.md` is generated from the
record. The preserved v1 pilot is not spin-adapted and has an unstable absolute
packet cutoff; retrospective spin/Gram diagnostics and noisy variational
violations are now explicit. A separately frozen post-review v2 declaration
adds spatial occupation grouping, singlet projection, a residual-relative
cutoff and measured overlap/spin diagnostics. Its observations and report use
separate files; v1 evidence is never overwritten. The revised singlet run
reaches 0.625173, 0.001153, 0.000477 and 15.055190 mHa on H4, BeH2, LiH and
H2O, respectively: three of four meet the target. The controls remain
different in support and spin constraints; no cost superiority follows.
Both are bounded classical
exploratory work, not evidence of a practical quantum gain.

**H2O residual-growth follow-up (adjunct, declared 2026-10-18).**
`benchmarks/H2O_RESIDUAL_COMPARISON_DECLARATION.md` freezes refreshed residual
packets, spin-adapted selected CI and residual-selected active-space enlargement
on the same H2O CAS(8e,6o) input. Every arm starts from the same singlet
CAS(2e,2o). Incremental cached H actions separate selection/retained costs;
three fresh processes per arm record wall times, support and OS peak RSS.
The reference energy is used after all solves. This adjunct does not alter
numbered-phase status, reopen closed measurement campaigns or change defaults.
Its generated report is `benchmarks/results/h2o_residual_comparison.md`.
The frozen nine-process campaign completed without failures. Refreshed packets
first meet 1.6 mHa at 12 columns/213 H actions; spin-adapted selected CI at
14/105; active-space enlargement at 105/105. All later satisfy the 1e-9
residual stopping tolerance. Packets compress columns but do not win action count or
establish a time/RSS advantage on this single small sector. Independent
occupation replay and merge-safe observation-byte/history bindings pass.

**Second: sparse GA kernel and architecture.** These are maintenance extensions
to Phase 0's API, not a new solver or an established quantum resource advantage.

- [x] **GA-1 — active-support blade simplicity.** Implement the inverse
  `mask_to_code(n, mask)` for the JW generator-subset map with domain validation
  and round trips. For a homogeneous grade-`k` multivector with `t` stored terms,
  enumerate only `(k-1)`-masks obtained by deleting one generator from a support
  mask: at most `k*t` candidates. All omitted contractions are identically zero.
  Preserve the full Plücker condition, zero/mixed-grade handling, complex
  coefficients and existing tolerance semantics. If `blade_from_mask` adopts
  this inverse, retain the canonical ordered Majorana product's phase; the word
  code alone does not recover it. Compare against exhaustive small-algebra
  decisions and independently constructed decomposable/nondecomposable blades,
  including odd grades. An `n=12` sparse regression must demonstrate that neither
  `range(4**n)` nor a whole-grade cache is built. Measure runtime/memory on named
  fixtures; no sub-millisecond CI assertion or unmeasured speedup is promised.
- [x] **GA-2 — named left/right contractions.** Fix the convention in
  `CONVENTIONS.md` before adding `lcontract` / `rcontract` (with `<<` / `>>`
  aliases only if consistent with the public API). The proposed convention is
  `A_r lcontract B_s = <reverse(A_r) B_s>_(s-r)` for `r <= s`, and
  `A_r rcontract B_s = <A_r reverse(B_s)>_(r-s)` for `r >= s`, extended
  bilinearly. Apply subset tests before multiplication, but retain reversion
  signs and Pauli-product phases. Compare with independent grade-projected
  products, including scalar, mixed-grade, complex and non-subset cases. Reuse
  the left contraction in `is_blade` only after showing its Plücker decisions
  agree with the old basis-contraction test; the reversion factor is harmless
  for each fixed-grade basis candidate, not interchangeable in every API use.
- [x] **B6 — downward import-time dependencies.** Choose a low-level home for
  `PoolOperator` / `is_odd_y` after checking the import graph and re-export old
  names from `algorithms/pools.py`. `pauli_structure.py` currently imports
  `ir.PauliSum`; placement there requires a layer decision, not an assumed kernel
  boundary. A deferred chemistry import can remove the import-time edge without
  asserting that the runtime dependency vanished. Verify imports with/without
  chemistry extras and preserve pool content, order and type compatibility.
  Update architecture layer declarations, figures, tables and prose together.
  Any change to `PauliSum.terms` mutability needs a separate compatibility audit;
  it is not bundled into this refactor by default.

Implemented GA-1/GA-2 in `multivector.py` with exhaustive small-algebra, complex
minor-coordinate and `n=12` support regressions. `pool_operator.py` is the shared
Program IR home for B6, with compatibility re-exports and isolated import/pool
checks. The named classical kernel profile and its audit record active-mask
bounds, runtime and Python allocation peaks; no timing threshold is asserted.
Review hardening buckets each support term into its one-bit deletion candidates,
reuses decoded masks during wedges, and retains an uncached explicit grade helper.
The named reversion-based contractions omit shift aliases. Profile v2 observes
actual generated/visited masks, requires a clean execution commit and verifies
historical source bindings; reproduction docs refer directly to the record.
Phase 19 verifies packaged frozen implementation sources after its record exists,
while the live structural rebuild engine and the original producer still require
live frozen bindings. The producer preflight refusal on a maintained tree is
documented and tested with an injected temporary drift. Original records,
configs and execution identities remain unchanged.

**Third: bounded research follow-ups.**

- [x] **GA-3 — eligibility before transport.** Add executable determinant and
  general stabilizer-state fixtures for §3.6(iv), including no diagonal word,
  multiple nonzero coefficients, a singleton and the near-singleton tolerance
  case. Exact reference-preserving projection is closed on the theorem's scope;
  a correlated/non-stabilizer reference or an explicitly priced approximate
  projection needs a separate declaration. A Givens product is a spin-group
  rotor, not necessarily a simple rotor; exact sparse word transport can expand
  support across rotations and carries no automatic efficiency guarantee.
  `tests/test_clique_reference_obstruction.py` ships these fixtures as tests
  only; no library module, transport or projection primitive changed. Exact
  rational determinant checks and dense enumeration of all 6/60/1080 stabilizer
  states at `n = 1, 2, 3` verify the lemma: every Pauli expectation is `0` or
  `±1`, and the nonzero words form one commuting signed group. On all 176
  two-qubit anticommuting cliques, with declared rational unit coefficient
  vectors and their cyclic shifts, the closed forms hold on every determinant
  and stabilizer state, in both the no-member and one-member branches. A
  Clifford-transformed `n = 3` frame of seven members repeats them on entangled
  stabilizer references. The near-singleton fixture runs the real
  `select_contextual_stabilizers` after rotating reference and observable
  together. At gap `5e-13` and `8e-10` the default `1e-9` tolerance admits the
  pivot; at `1.8e-9` it rejects it. Each case has exact positive variance and
  loses `gap/2` of the trace on projection. Singletons and one-nonzero
  multiword cliques retain the ordinary stabilizer case; a negative pivot then
  fails the independent sign condition. `(2|00> + |11>)/sqrt(5)` is an exact
  eigenstate of `3/5 ZI + 4/5 XX` but not a stabilizer state, so it lies outside
  the theorem's scope; using such a reference needs its own declaration and
  transport. In the clique's frame, the `m = 4` Givens products are double
  rotations (`rank(R - I) = 4`). One word grows to 21 Pauli words under the six
  rotations of the `n = 3` frame, matched by a dense oracle.
- [x] **Phase 17 — MORE-ADAPT breadth only.** The dedicated twelve-cell
  comparison now ships in addition to PR #131's QE, OVP and mixed-CEO work.
  Declaration `5977767` precedes clean execution source `4b3ca49`; record-only
  commit `eb183c1` passes independent scientific and history gates. Matched
  fixtures, reference spans, targets and addition/angle caps do not equate the
  variational manifolds. Full screening, optimizer work, matrix solves and
  generic circuit bounds remain separate ledgers. The record includes target
  misses; completion is not an accuracy or resource-advantage claim. The
  reproduction entry, Phase 17 ledger and source census include this evidence.
- [x] **Phase 15 — certifying basis then practical allocation.** Q18-S1's
  uniform-QWC `NONE` and Q18-S2's screened-prefix `UNREACHED` stand. Start with a
  separate, disclosed post-hoc declaration for a basis outside that screen
  (e.g. the ladder's fixed Krylov basis). Independently establish resolved
  `sigma**2` above the recorded variance-resolution floor and `E + sigma < E1`
  before any pilot allocation. Freeze the `(S,H,K)` estimand, grouping,
  derivative/rank stability checks, pilot and shot-floor charges, affordability
  threshold and confidence family. Pilot-based allocation needs independent
  validation or a valid adaptive concentration argument; an exact-variance
  oracle remains diagnostic. Any negative closure applies to the declared scope,
  not all bases or allocation methods. `closed_negative` is an adjunct lifecycle
  value, not valid for a numbered phase: keep Phase 15's implementation fraction
  separate from a scoped scientific outcome and its decision record.
  Q18-S3 (`PHASE15_CERTIFYING_KRYLOV_DECLARATION.md`) declares every prefix
  `M = 1 … 9` of the committed Hubbard 2×2 Krylov sequence. It discloses the
  post-hoc selection, the frozen first moments and both development systems.
  `σ²` is established three ways: `SecondMomentBank`, an eighty-digit pencil and a
  statevector Ritz state. A one-decade rank margin keeps the retained block from
  moving, and both functionals are validated at eighty digits and by Q18-S1's
  fixed ladder. The decision is Q18-S2's Neyman ratio. Only an `OPEN` verdict runs
  the seeded pilot stage, whose pilot, floor, target, effective cost, Wald family
  and validation thresholds are frozen with it and tested on the undeclared dimer.
  Declaration `886afa7` is the record's execution commit; record-only commit
  `7e26f70` passes the independent checker and commit-order gate. The verdict is
  **`CLOSED`**: `M = 7` alone certifies with a rank-stable block, at Neyman ratios
  1,699.7/1,699.5, so no allocator reaches the bar to first order and the pilot
  stage did not run. Phase 15's fraction remained 50% at that stage: measured convergence
  reporting, folded roots over a measured block and other bank scopes remain.
- [x] **Phase 15 — exact folded-spectrum roots.** `subspace/folded.py` forms
  `F(ω) = K − 2ωH + ω²S` from the exact `(S, H, K)` blocks and returns its roots,
  refined Ritz vectors, the target interval `ω ± √μ` and the Weinstein interval
  `E ± σ`, each widened by its resolution floor, and a monotone `ω ← E`
  variance minimization. `tests/test_folded_spectrum.py` checks them against
  dense oracles. `run_folded_spectrum_validation.py` validates all five licensed
  banks against dense statevectors and the exact sector spectrum
  (`reference_results/folded_spectrum_validation.json`). This is the exact
  layer: it adds no finite-shot estimate, and Phase 15's fraction remained 50% at that stage.
- [x] **Phase 15 — the measured block at the fully commuting endpoint (Q18-S4).**
  Q18-S1's `NONE` ruled out building the estimator under uniform QWC, so the
  request to build the measured block went through a new post-hoc declaration
  first (`PHASE15_FC_RESIDUAL_DECLARATION.md`, `c1b0289`). It keeps Q18-S1's
  estimator, validator, statistic and bar, and prices both sides under
  single-assignment fully commuting settings on the four 8-qubit banks. H₂O's
  868,149 words are beyond both partitioners. Record-only commit `ab66c72` reads
  **`NONE`**: every bank is `PROHIBITIVE` under both the greedy and the isotropic
  cover. No estimator is built. Commit `e1653ac` adds the v1 evidence declaration
  the executed producer omitted, as a disclosed metadata-only correction that
  pins the executed record's SHA-256. Phase 15's fraction remained 50% at that stage.

The direct summary and documentation commands above were reproduced as failing
on the reviewed checkout; the original phase-status gate passed despite the
stale detailed Phase 17 row. These are baseline findings from the review.
B1–B5's maintenance checks have shipped; GA-1/GA-2/B6 are implemented. GA-3's
eligibility fixtures have shipped without a transport engine. Phase 17's
breadth follow-up is complete. The Phase 15 allocation follow-up has run once
and reads `CLOSED` on its declared Krylov scope.

**Post-PR audit follow-ups — 2026-10-16.** The review of `644f010` identified
four further maintenance issues. These are addressed without changing any
historical scientific record or numbered-phase fraction:

- **N1 — exported-tree verification.** The sparse GA profile and both MORE
  gates now accept explicit `--archive` verification against packaged
  historical sources. Strict Git ancestry remains the default, including
  rejection of shallow or incomplete worktrees. Archive output identifies
  chronology as unverified. MORE refuses an existing record or a consumed
  execution claim before checking its execution environment.
- **N2 — help subprocess imports.** The documentation gate gives each help
  child the checkout's import root while preserving inherited paths, so a
  package installation is not required for repository-module discovery.
- **N3 — retained P2 table provenance.** `paper_dacase/SOURCE_SNAPSHOT.json`
  binds the original table inputs, inert historical generator and ten table
  bodies. Changed live benchmark records no longer silently replace retained
  manuscript values. This identifies repository sources, with no independent
  claim about the exact uploaded arXiv artifact.
- **N4 — historical evidence coverage.** Five additional digest-bound
  annotations cover the hierarchy-v2, H₄ trajectory, Krylov-width and orbital
  records. Every current JSON record has evidence metadata; historical bytes
  and their legacy digest manifest are unchanged.

The review's Phase 15 storage prerequisite was completed in `a5db7cf`.
Finite-shot second moments and the Phase 16B real-time family retain their
existing declaration and feasibility requirements; these maintenance fixes
do not authorize those scientific extensions.
