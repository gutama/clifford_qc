> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 10. Falsifiable questions

Paper A's hypotheses H1–H5 (§9.2) are the ADAPT-side questions; those below are
A-CASE's.

**Core (Q1–Q4).**

- **Q1 (compactness).** Does adaptive selection reach chemical accuracy with materially
  smaller `M` *and* `W` than fixed QSE/Krylov at equal generator budget? *Falsifier:* no gap
  on the Phase 7 ladder. *Status:* supported against blind selection, not supported against
  fixed Krylov (§7.2).
- **Q2 (certification).** Do finite-shot Ritz intervals achieve nominal coverage while
  abstention prevents uncertified growth? *Falsifier:* coverage collapse or near-total
  abstention at realistic budgets. *Status:* supported as far as the ladder reaches.
- **Q3 (bound survival).** Under what measurable conditions does the variational upper bound
  survive noisy PSD repair? *Deliverable:* a bias bound in terms of `τ_S`, shot covariance,
  and conditioning — or a documented counterexample family. *Status:* counterexample in the
  record.
- **Q4 (materials reach).** Do competing-order stabilizer configurations plus response
  directions compactly represent low-energy states of the Hubbard/Kitaev clusters?
  *Falsifier:* basis growth tracking sector dimension. *Status:* span half answered,
  compactness half answered on the 2×2 and open on the 2×3.

**Track A and beyond (Q5–Q13).**

- **Q5 — QSCI dominance:** at equal `M`, does QSCI match or beat A-CASE on fermionic
  chemistry while spending zero measured words on projected matrices, once preparation,
  sampling, and classical costs are also reported?
- **Q6 — hybrid versus classical closure:** does the dressed hybrid reach a Pareto point
  unavailable to bare QSCI, selected CI, and A-CASE, and is its span different from or more
  compact than determinant excitation closure?
- **Q7 — overlap selection:** does a QSCI/selected-CI target expose useful candidates that
  lowering-only growth misses on `hubbard_2x3`?
- **Q8 — real-time family:** can a real-time or controlled short-time family recover
  fixed-Krylov accuracy at a `kappa(S)` and propagation error budget a finite-shot
  calculation could survive? *Status:* the cost half was asked by 16B's three
  preregistered decision experiments and ends `CONDITIONAL` (§5, Phase 16).
  Exact-propagation `rt_unitary` reaches the target under noise on all three
  admitted `h4_chain` geometries. Its `≥10×` modelled-shot advantage over A-CASE
  survives per-word pricing (v2) but not the incumbent's own grouping (v3), where
  it holds on 0.75 Å only under both schemes. No backend is authorized, and the
  answer is scoped to that instance set and logical shot model.
- **Q9 — Clifford grouping:** does fully commuting grouping reduce certified leading shot
  cost with covariance and circuit overhead accounted for? **Answered yes on the
  preregistered BeH2/JW bank**: the certified endpoints are `2^24` versus `2^29`
  total physical shots, all four covariance gates pass, and card-specific runtime
  reporting preserves one inadmissible fully commuting hardware scenario. The
  covariance-aware variance advantage itself is 2.22-fold; most of the endpoint
  gap is the frozen per-group union-bound penalty. The sampled state is the
  Hartree-Fock determinant `|11110000>`; the result is not instance-independent
  or hardware evidence.
- **Q10 — parity ceiling:** does `r_X <= 2(N - 1)` hold across every declared
  spin-conserving Jordan–Wigner Hamiltonian construction path? *Status:* yes on the
  current native, FCIDUMP, fermionic-lattice, and effective-ingestion matrix; the
  test matrix blocks Phase 14 on a violation; the Phase 14a compiler now calls the
  validator whenever its caller explicitly declares a spin-conserving JW source.
- **Q11 — packet gain:** do Haar-stage policies survive ordering ablations and improve the
  final Pareto frontier rather than one finite instance only?
- **Q12 — spin sampled subspaces:** is computational-basis sampled diagonalization
  noncompact on Kitaev, rather than nonexistent?
- **Q13 — mapping invariance:** do JW, BK, and parity reproduce exact energies and equivalent
  fermionic gradients under consistent transforms?
- **Q14 — anticommuting-clique grouping:** on a **fixed-coefficient
  Hamiltonian-energy estimand**, does a clique cover (§3.6, Phase 19) reduce
  certified leading shot cost against QWC and fully commuting covers of the same
  estimand, *after* each setting's Pauli rotations are synthesised and priced
  through the same three device cards? The estimand is part of the question, not a
  simplification of it: a clique setting returns one weighted mean and cannot
  supply the per-word means Phase 14b's `1,814`-word bank reconstructs, so this is
  not a re-run of Q9 on a third rung. *Falsifier:* the rotation resources cancel or
  reverse the setting-count advantage on every card, in which case the
  anticommuting axis is a curiosity and §3.6 keeps only its variance floor and its
  ceiling — itself a reportable result. *Status:* measured against QWC only, on
  three fixed Hartree–Fock states (Phase 19 record, `VALID`); the fully commuting
  arm was not part of the declared campaign and stays open. On the fixed
  `2^16`–`2^32` grid the clique arm certified H₄ where QWC was right-censored,
  needed twice QWC's effective shots on LiH, and half on BeH₂. The falsifier
  needs every card and is not met on H₄, where the clique arm is priced on two
  cards while QWC has no certified endpoint on any; on BeH₂ its halved shots price
  above QWC on two of the three cards. The ceiling still caps any affirmative answer: no
  clique cover can save more than a factor `2n+1` against term-by-term
  measurement.
- **Q15 — time-evolved QSCI input:** on an active space where the reference
  determinant misses chemical accuracy, does QSCI on configurations pooled from
  Trotter-circuit time-evolved reference states reach `1.6e-3` Ha within a
  frozen shot grid? And at the first budget where it does, is its determinant
  set better than the one sample-independent *iterated* selected CI picks at
  the same size? *Falsifier:* it reaches the target but the iterated selection
  does as well, so time evolution only rediscovers what classical selection
  chooses. *Status:* executed once, **`NO_GO`**
  (`benchmarks/reference_results/phase16a_te_qsci.json`, §5 Phase 16). The
  falsifier holds on both required instances. On H₂O the iterated selection
  is lower at the candidate's first on-target budget in all 100 replicas; on
  BeH₂ the two sets tie. The required
  instances are H₂O CAS(8e,6o) and BeH₂, both admitted by a zero-noise
  criterion. H₄ admits too but is a diagnostic, because development touched
  it. ADAPT-VQE inputs are not the comparator, because the package's exact
  ADAPT is too slow at 12 qubits.
- **Q16 — second-moment support:** on the five frozen mapping-axis banks, do
  the rows `A_i† H² A_j` over the retained block keep the measured word
  universe within ten times the `(S, H)` universe? And do they keep the bank's
  coefficients within the largest count a committed run has held? *Falsifier:*
  a bank fails either clause, and its residual norms then come from dense or
  matrix-free oracles rather than a measured bank. *Status:* executed once,
  **`FULL`** (`benchmarks/reference_results/phase15_h2_preflight.json`, §5
  Phase 15). The spin-parity sector ceiling made H₂O CAS(8e,6o) the only bank
  either clause could bind. There the second moments multiply the measured word
  universe by 6.07, and the bank holds 8.0% of the anchor's coefficients. The
  falsifier does not hold on any bank.
- **Q17 — variance extrapolation:** on each frozen basis with
  `σ_f ≤ gap/2`, does a line through the last three points of the prefix
  trajectory `(σ²_M, E_M)`, read at `σ² = 0`, at least halve the final Ritz
  energy's error against the exact sector ground energy? *Falsifier:* no
  required bank improves by that factor, so extrapolation adds a number
  without adding accuracy. *Status:* executed once (revision 1),
  **`CONDITIONAL`** (`benchmarks/reference_results/phase15_variance_extrapolation.json`,
  §5 Phase 15). The falsifier does not hold: H₄ improves with a gain of 2.01,
  at the bar, and H₂O CAS(8e,6o) with 5.03. Converged H₄ (0.48) and BeH₂
  (0.84) worsen, so the rule may ship as a diagnostic only. The Hubbard 2×2
  diagnostic, outside the domain, worsens.
- **Q18 — measured-residual cost:** on each of the five licensed banks, does
  estimating the ground Ritz root's residual norm `σ` from shared QWC word
  means, to the same standard error as its energy, cost at most ten times the
  energy's shots? *Falsifier:* no bank is AFFORDABLE, so a residual known as
  well as the energy is a measurement of its own rather than a by-product of
  the energy's. *Status:* executed once, **`INVALID`**
  (`benchmarks/reference_results/phase15_measured_residual_preflight.json`,
  §5 Phase 15). Hubbard 2×2's finite-difference check missed its frozen
  tolerance by a factor of 1.7, so the run gives no verdict and the falsifier
  is not evaluated. A post-hoc step sweep, not preregistered, traces the miss
  to `O(h²)` truncation at the frozen step. The other four banks pass every
  check, and their recorded ratios run from 563 to 184,358.
  **Separate successor Q18-S1:** post-hoc uniform `NONE`; all five banks pass
  the fixed Richardson checks and remain PROHIBITIVE. This closes only the
  uniform-QWC implementation on these banks; the original record stays INVALID.
  The oracle integer-allocation diagnostic licenses no practical estimator.
  **Separate screen Q18-S2:** `UNREACHED`
  (`benchmarks/reference_results/phase15_certifying_screen.json`). No prefix
  with a resolved variance on the two screened Hubbard 2×2 trajectories
  certifies the ground state. The exact final `acase_level4` prefix (`M = 26`)
  has `E + σ < E₁` but is unresolved and unpriced, so the record does not flag
  it `certifying`. Other committed bases, such as the ladder's Krylov basis, lie
  outside the screen. Every priced ground-dominated prefix has Neyman ratios above 13, and
  every prefix with both ratios at or under ten has `σ ≥ 1.11 t`.
  **Separate post-hoc Q18-S3:** `CLOSED`
  (`benchmarks/reference_results/phase15_certifying_krylov.json`). On the
  ladder's Krylov prefixes, `M = 7` alone certifies with a rank-stable block
  (`σ = 0.114 t`, `E + σ − E₁ = −0.175 t`), and its Neyman ratios are
  1,699.7/1,699.5. The falsifier holds there for every allocator to first order,
  so the declared pilot stage did not run. The closure is scoped to this system,
  this span and single-assignment QWC at matched precision.
  **Separate post-hoc Q18-S4:** `NONE`
  (`benchmarks/reference_results/phase15_fc_residual.json`). Under
  single-assignment fully commuting settings on the four 8-qubit banks, the
  greedy reads `R` = 15.31, 24.30, 26.68 and 12.30, and the isotropic cover
  722.3, 1,561, 117,681 and 14.56; every bank is PROHIBITIVE.

**Resource accounting (QR1–QR6).**

- **QR1 (accounting).** Does the accuracy-matched cost `C(ε)` ever reorder the protocol rungs
  relative to the settings-count ordering? *Falsifier:* identical ordering on every rung and
  card, in which case settings count was an adequate proxy and this machinery is overhead —
  record it and say so. **Answered yes on the R3 grid** (`protocol_cost.json`): the two
  orderings differ in 28 of 30 arm × card × estimator combinations, and the two that agree
  are the `superconducting-like` single-assignment `parity` and `bk` arms, where an
  inadmissible `k = 8` leaves only three rungs to order. The mechanism is visible in the
  `jw` column — `k = 1` buys 353 cheap settings against 41 at `k = 2`, and the
  shot-to-target crossing moves the other way. So the falsifier does not fire and the
  count is not an adequate proxy on this instance.
- **QR2 (mapping invariance).** Do the §6.2 invariants hold exactly across mappings on every
  rung? *Falsifier:* any violation, which halts R2 as an implementation defect.
- **QR3 (mapping cost).** Is there a device card and protocol rung at which the mapping
  changes `C(ε)` by more than the instance-to-instance spread already present between H₄ and
  BeH₂? *Falsifier:* the mapping effect is smaller than the instance effect everywhere —
  which would demote fermion mapping from an optimization dimension to a footnote, itself a
  useful result. **The original R3 record abstains at the accuracy-matched tier.** It records the mapping
  spread in `C(ε)` — `3.87×` among the three full-width arms, and `4.00×` between the two
  `+2q` arms at `k = 6` under pooling, the largest at equal measured width — but the question
  weighs that against an *instance* spread, and there is still one priced instance. The reason
  changed, though, and the new one is the more interesting half. A second H₄ bank that clears
  the bias floor now ships (`h4_converged`, `0.766 mHa`), and it makes QR3 eligible at the
  *asymptotic* tier — `mapping_axis.json` records
  `eligible_for_cross_instance_comparison`. At the *exact* tier it is blocked by a
  second condition this question had folded into the first: a crossing is resolvable only
  inside `SEARCH_ENDPOINTS`, and this bank's `W = 7926` against BeH₂'s `1814` puts its
  crossings at `16384–65536` on a grid ending at `65536`. So the accuracy-matched
  abstention now rests on **resolution**, not accuracy, and `protocol_cost.json` says which
  through `cost_layer_scope`. `check_protocol_cost.py` fails any record that upgrades the
  verdict, and equally any record that drops a structural system without deferring it.
  R3S then showed part of the barrier is a property of the frozen stopping rule: LiH
  at the margin-rule prefix sits at `W = 1439`, under the one priced bank. The 13b
  probe tested that and **did not price it** — the target-environment redraw resolves
  29 of 40 cells (30 historically) against a gate needing 40. The half that held is
  the one `W` governs: `not_bracketed_within_search_grid`
  went from 15 cells to none, so the crossings are inside the grid now. The half that
  did not is the probe's own confirmation power.

  **R3c then answered that, and QR3 is no longer abstaining.** The preregistered
  `30+100` run on the same forty cells prices thirty-eight of them with confirmed
  finite intervals, so the exact tier has its second instance and the comparison
  this question needs is now *available*. Re-derived over the 88 mapping and 99
  instance cells both banks have admissible and priced, it returns
  `indeterminate_at_this_shot_grid`. The point estimates order emphatically —
  widest mapping spread `17.52×`, narrowest instance spread `1.02×`, which if
  read as numbers would answer the question affirmatively and retire the
  falsifier — but a cost here is the bracket
  `(C(confirmed_fail), C(confirmed_pass)]` the geometric grid licenses, and those
  brackets overlap: `[1.36, 70.08]` against `[1.00, 4.08]`. §6.7's rule is that
  an overlap is a finding about resolution, not a mapping result, so the record
  reports the overlap rather than the ratio. The reason for not answering has
  therefore moved once more — from accuracy, to grid resolution, to whether a
  `2+2` scope probe can confirm a crossing it has already located, and now to the
  width of the intervals the two effects are compared across. What would separate
  them is finer resolution *between* existing endpoints, not endpoints above
  `65536`; the grid's ceiling was not the binding constraint on either bank here,
  and `r3c_lih_full_cost.json` records `wider_grid_licensed_by_this_record:
  false`. `protocol_cost.json`'s own abstention is untouched and stays true of
  the record that carries it.
- **QR4 (pooling × protocol).** Does the coverage fraction `f_w` change the `k*` chosen under
  the pooled estimator relative to the single-assignment one? *Falsifier:* identical `k*`
  under both, which retires the concern. **The falsifier fires on the R3 grid**
  (`protocol_cost.json`): the two estimators' `k*` regions overlap on all fifteen arm × card
  pairs, so pooling never moves `k*`. It does move the point argmin on five of them, which is
  why the question is answered on regions — a relocated point inside a shared region is not
  evidence that coverage relocated `k*`, and reporting it as one would be the same error
  §6.7 exists to block one level up.
- **QR5 (compression interaction).** Is the CS × A-CASE cost ratio multiplicative,
  sub-multiplicative, or antagonistic? *Falsifier for the preconditioner plan:* anything but
  complementary.
- **QR6 (weight propagation).** Does the Hamiltonian-level weight advantage survive into the
  element-operator universe? *Falsifier:* equal ratios on both multisets.

**Track G — structural restriction before encoding (QG1–QG3, §3.5).**

- **QG1 (independent content).** Does pre-encoding algebraic restriction remove
  candidates that the package's existing post-encoding symmetry and reference-leakage
  filters keep? *Falsifier:* filters A–D agree with the existing filters, as required
  by G1's gate, **and** the action-equivalence quotient E removes nothing — in which
  case §3.5 is a reformulation and Track G stops. This is the question that decides
  whether the track exists. **Answered, and the falsifier does not fire — but the
  content is pool-dependent, which is the more useful half.** A–D reproduce the
  existing accept set exactly on every declared pool and instance (the gate, not a
  finding). E removes `522` of `549` on the Majorana pool §3.5 specifies, over
  entrants that are all distinct Pauli words, and `0` on the excitation pool the
  mapping and cost records are built on. At the matched degree cap the surviving
  Majorana classes reach exactly the determinants the excitation pool reaches, so
  what E removes is redundancy that the excitation builder never creates. The
  answer is therefore that §3.5 has independent *derivational* content — a
  quotient no existing solver path performs — and no independent *selective*
  content on the family the project actually measures. The checker re-derives
  this verdict from the measured fields, so it cannot be written by hand, and it
  fails any record carrying a cost field.
- **QG2 (encoding cleanliness).** Does giving JW and BK the same GA-admissible
  operator domain change the measured mapping comparison relative to running both on
  the raw pool? *Falsifier:* identical mapping conclusions from both pools, meaning
  the confound G2 exists to remove was never material at these sizes.
  **Closed without running G2, on G1's matched-cap correspondence.** The
  GA-admissible domain *is* the raw pool on this instance family, so the two
  pools are the same object and the falsifier holds by construction. That is a
  weaker discharge than a measurement and is labelled as one: it says the
  confound is absent here, not that it would be absent on a candidate family the
  excitation builder does not already exhaust.
- **QG3 (attribution).** In the `raw → GA → GA+PRD → GA+PRD+WISE` decomposition at
  fixed accuracy under a named card, does the GA arrow carry a margin excluding zero?
  *Falsifier:* it does not — GA is then an architectural convenience with no measured
  resource contribution, which is a reportable result and not a reason to suppress
  the decomposition. **Not run, and its answer is forced by QG2's.** Identical
  pools span identical directions, so the `raw → GA` arrow is exactly zero
  before any cost is measured — the falsifier's own outcome, reached
  structurally rather than by spending the decomposition. GA is an
  architectural convenience on this family, which is reportable and is
  reported.
