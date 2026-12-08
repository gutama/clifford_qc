> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 5. Phase ledger (continued) — Phases 15–19, G1–G3 and R1–R4

Phases 0–14, 2M, 4R and PRD, and the ledger's introduction, are in [05a-phases-0-14.md](05a-phases-0-14.md).

### Phase 15 — second-moment bank (Track C, complete on declared scope)

**Current completion (31 October 2026).** The separately declared bounded
capabilities and validation ship in [Phase 15/16 completion](../restart/PHASE15_16_COMPLETION.md).
The historical decisions below retain their original scopes and conclusions.


Add a `SecondMomentBank` for `K_ij = <psi|A_i^dagger H^2 A_j|psi>`. Before building
the full bank, add a support/cost preflight for `H^2`; if the estimated word
universe is prohibitive, keep dense or matrix-free residual oracles for validation
and restrict the measured implementation to declared small systems. Full bank
construction now runs the scoped Phase 2M coefficient-storage gate described
below; the historical support/cost preflight remains independent.
Uses: true Ritz residual norms; energy variance and variance extrapolation;
folded-spectrum roots; an independent convergence criterion.

**The preflight was preregistered count-free, then run once.**
`benchmarks/PHASE15_PREFLIGHT_PREREGISTRATION.md` (Q16, §10) fixes the preflight
before any second-moment row exists. It prices the rows
`K_ij = A_i† (H² A_j)` over each retained block of the five frozen
mapping-axis banks, the same banks both Phase 2M records price. A bank is
eligible for a measured `SecondMomentBank` when two clauses hold:

- the measured word universe stays within ten times the `(S, H)` universe;
- first and second moments together hold no more coefficients than the
  largest committed run, stretched BeH₂ at `M = 31` (96,107,619).

Both clauses are also read after pruning coefficients at `1e-9`, and a status
that moves under that is not eligibility. Every declared operator conserves
`N↑` and `N↓`, so no word can leave a sector of `4ⁿ/4`. That ceiling settles
the 8-qubit banks in advance: none can fail either clause, so H₂O CAS(8e,6o) is
the one decisive bank. The outcome is therefore FULL, where the measured bank
is built on all five, or RESTRICTED, where it is built on the 8-qubit banks by
name and H₂O keeps dense residual oracles. The gate,
`check_phase15_preregistration.py`, recomputes every frozen number from the
committed inputs, requires it to match the Phase 2M-A ledger, and runs in the
structural CI matrix. The producer (`run_phase15_h2_preflight.py`) and result
checker (`check_phase15_h2_preflight.py`) were committed and tested on the
undeclared Hubbard dimer before the one declared run.

**Preflight verdict — `FULL`.** The record
(`benchmarks/reference_results/phase15_h2_preflight.json`) comes from clean tree
`18e99c2`, and the config's last change precedes it. Every bank is ELIGIBLE.

| bank | `\|U_SH\|` | `\|U_SH ∪ U_K\|` | ratio | `T_SH + T_K` | share of anchor |
|---|---|---|---|---|---|
| h4 | 7,371 | 8,192 | 1.11 | 218,921 | 0.2% |
| h4_converged | 7,927 | 8,192 | 1.03 | 612,601 | 0.6% |
| beh2 | 1,815 | 2,048 | 1.13 | 25,765 | 0.03% |
| h2o_cas8e6o | 143,117 | 868,150 | 6.07 | 7,719,726 | 8.0% |
| hubbard_2x2 | 5,537 | 13,940 | 2.52 | 45,561 | 0.05% |

On H₂O, the one decisive bank, `H²` has 24,902 words against `H`'s 551. The
second moments add 725,033 words to the measured universe, 6.07 times the
`(S, H)` one against a limit of 10, and the largest single row has 438,976
terms. Storage is the looser clause: first and second moments together hold
8.0% of the anchor. No coefficient in `H²` or any row lies in `(1e-12, 1e-9]`,
so no status depends on the pruning convention. Every row reproduces the dense
second moments to `1.1e-14`, and every block is positive semidefinite. The
H₄ banks stop at exactly half the spin-parity ceiling (8,192 of 16,384 words)
and BeH₂ at an eighth, so the ceiling, which uses only the two spin parities,
is loose there. That settled nothing the preflight had to decide.

The consequence is the one the verdict declares. Phase 15 builds
`SecondMomentBank` for the retained block and validates it on all five banks
against a dense residual oracle. The runtime storage gate below now supplies
the required coefficient preflight for banks outside the five. The verdict prices words and
stored coefficients only; it says nothing about grouping the new universe or
the shots a measured residual needs, and FULL is not a claim that those are
affordable.

**`SecondMomentBank` ships, exact, and validated on the five banks.**
`clifford_qc/subspace/second_moment.py` registers `H2 = H * H` as one projected
observable of a `MatrixElementBank`, so its rows are the bank's own
`A_i.dagger() * (H2 * A_j)`: the rows the preflight priced. From the block it
gives each Ritz root's true residual `||(H − E)|Ψ⟩||²/⟨Ψ|Ψ⟩` (§4.4) and the
energy variance of any state in the span. The variance is a difference of two
numbers of order `⟨H²⟩`, so it is reported signed. A root is `resolved` only
when that variance stands above `1e-12` of the magnitude it cancels.
`run_second_moment_validation.py` refuses any bank the preflight record does
not license. On all five banks, the block matches a matrix-free dense Gram
matrix of `H A_j|ψ⟩` to `1.1e-14`, and every root's variance matches the
reconstructed state's residual within `7.3e-15` of its scale. The counts and
word-set digest equal the preflight record's
(`reference_results/second_moment_validation.json`).

These are the first true residual norms of the frozen bases. The ground roots
are 7.6e-2 Ha on H₄, 5.0e-2 on converged H₄, 2.3e-3 on BeH₂ and 0.15 Ha on
H₂O CAS(8e,6o), and 1.52 t on Hubbard 2×2. *Not claimed:* a finite-shot
estimate of the block. Grouping a universe of 868,150 words is the cost the
preflight excluded, so the measured implementation remained absent at that stage. Exact convergence reporting, Q17's limited extrapolation
diagnostic and exact folded-spectrum roots now ship as described below.

**Runtime Phase 2M coefficient-storage admission ships for other banks.**
`second_moment_storage_preflight` inspects the requested indices before any
`H²` product or observable registration. Support products and affine GF(2)
XOR ceilings bound retained `(S, H, K)` rows, `H²` and its actions, existing
cached objects and an output-row temporary. The default finite policy is
96,107,619 coefficient occurrences. Every bank uses the same analytic bound;
names, historical results and qubit counts confer no exemption. The five
frozen banks retain their exact-validation evidence within its original
scope. Packing or streaming `(S, H)` does not bound the retained
object rows of a projected observable.

`SecondMomentBank(bank, indices=None, storage_policy=...)` records the
approved `.indices` and `.storage_preflight`, and refuses later scope widening
or changed inputs. Later unrelated caches are reassessed without counting the
approved `K` rows and actions twice. A new instance must
preflight a new block. Rejection raises `SecondMomentStorageError` with its
report; dense or matrix-free residual oracles remain the fallback.
Convergence and refinement automatically use `result.indices`;
`ConvergenceConfig` and `refined_ritz_root` accept an explicit finite
`storage_policy`. This bounds sparse coefficients rather than RSS or
transient bytes, adds no molecular experiment or finite-shot licence and
establishes no overall Phase 2M pass. At that stage, Phase 15 remained partial at 50%.
`tests/test_second_moment_storage.py` and
`tests/test_second_moment_storage_gate.py` validate the runtime contract;
`REPRODUCING.md` gives their command.

**Exact convergence reporting ships, opt-in and independent of growth.**
`subspace/convergence.py` exposes `convergence_report` for a bank solve and
`ConvergenceConfig` for `run_acase` or `ACASEConfig`. At adaptive termination,
one second-moment bank supplies reports for every tracked root over only the
retained block. The report includes the true residual, signed variance,
numerical-resolution floor, rank, conditioning, last root-specific energy
change and the original stopping reason. Reporting is off by default, builds
no candidate-frontier second moments, and records its time separately while
including its resident rows in the resource ledger.

The residual assessment distinguishes resolved values within or above the
requested tolerance, unresolved cancellation and significantly negative
variance. It is independent of candidate-pool exhaustion or a small energy
lowering. Ground-state dominance is assessed separately only with a
caller-supplied `GroundStateReference` for the same Hamiltonian and a space
containing the state: `p₀ ≥ 1 − (E_Rayleigh − E₀)/(E₁ − E₀)`. The caller
establishes spectral scope and sector membership; no spectrum is computed.
Numerical-resolution flags are not finite-shot confidence statements, and
reporting changes no stopping decision. `tests/test_convergence.py` validates
dense residuals, stalled growth, excited eigenstates, cancellation and
retained-block behavior with object, packed and streaming storage. The
bounded example is `examples/acase_convergence.py`.

**Variance extrapolation ran once and reads `CONDITIONAL` (Q17).**
`benchmarks/PHASE15_EXTRAPOLATION_PREREGISTRATION.md` (§10) asked whether
extrapolating each frozen basis's prefix trajectory `(σ²_M, E_M)` to zero
variance earns a place beside the Ritz energy. Revision 1, made before any
prefix variance existed on a declared bank, also refuses a window whose
variances differ only by rounding.

- *The rule.* A straight line through the last three prefixes, read at
  `σ² = 0`.
- *The bar.* The extrapolated energy must at least halve the final Ritz
  error against the exact sector energy.
- *The domain.* The frozen filter `σ_f ≤ gap/2`. That makes H₄,
  converged H₄, BeH₂ and H₂O the required banks, and Hubbard 2×2
  (`σ_f = 1.52 t`, gap `0.30 t`) a diagnostic. The declaration called this
  Temple's regime and read it as ground-state dominance. That does not
  follow: a two-level state with 99% excited weight passes the filter. A
  clarification written after the record
  (`configs/phase15_variance_extrapolation_clarification.json`, from the
  review of PR #117) keeps the filter and changes no rule. It shows
  dominance from energy instead, `p₀ ≥ 1 − (E_f − E₀)/gap`. That bound is at
  least 0.964 on every required bank, and the gate checks it.

The record (`reference_results/phase15_variance_extrapolation.json`) gives
this, with errors against the exact sector ground energy:

| bank | final Ritz error | extrapolated error | gain | status |
|---|---|---|---|---|
| H₄ | 3.0e-3 Ha | −1.5e-3 Ha | 2.01 | IMPROVES |
| converged H₄ | 7.7e-4 Ha | −1.6e-3 Ha | 0.48 | WORSENS |
| BeH₂ | 3.3e-6 Ha | −3.9e-6 Ha | 0.84 | WORSENS |
| H₂O CAS(8e,6o) | 1.4e-2 Ha | 2.8e-3 Ha | 5.03 | IMPROVES |
| Hubbard 2×2 (diagnostic) | 0.86 t | −2.1 t | 0.41 | WORSENS |

Every deterministic check holds on every bank: monotone energies, Weinstein's
interval at every prefix, window variances equal to the dense residuals, and
the final prefix equal to the validation record. So the rule ships as a
diagnostic only, named for H₄ and H₂O, and not as an estimator.
`variance_extrapolation_diagnostic` now exposes that fixed three-point fit
from existing ground-root prefix residuals. It computes no new trajectory,
changes no stopping decision, and names those two frozen bases as the scope
of the improvement evidence. Its tests reproduce all five committed fits.

The reading is bounded, and the record supports three limits on it.

- *H₄ passes at the bar.* Its gain of 2.01 clears the required 2 by 0.3%.
  H₄ is also a prefix of converged H₄, so the two are not independent.
- *The limit is not `E₀`.* Along H₄'s trajectory, the windows ending at
  prefixes 9 and 15 extrapolate to within 1e-4 Ha of each other, both about
  1.5e-3 Ha below `E₀`. Converged H₄'s Ritz error, 7.7e-4 Ha, is already
  smaller than that offset. On three of the four required banks, the
  extrapolated energy lies below `E₀`, so it is not variational.
- *The rationale's picture does not hold.* One dominant contamination
  predicts a slope near `1/gap`. The fitted slopes are 0.19 to 0.39 of
  that, so the contamination is spread over higher states.

The two- and four-prefix windows and the all-prefix fit decide nothing. They
change no required bank's status except H₄'s all-prefix fit, which reads
NO_GAIN. `check_phase15_variance_extrapolation.py` refits every window with
its own regression, re-derives every status and the verdict, rebuilds every
bank, and runs in the structural CI matrix. *Not claimed:* anything about
finite-shot variances, other windows, or bases outside the five.

**The measured residual's cost ran once and reads `INVALID` (Q18).**
`benchmarks/PHASE15_MEASURED_RESIDUAL_PREREGISTRATION.md` (§10) priced what
the H² preflight excluded, grouping and shots, before any finite-shot
second-moment estimator existed. On each of the five licensed banks it asked
what a residual norm costs against its own energy at one matched standard
error:

```text
R = (G_U · V_σ²) / (4 σ² · G_SH · V_E)
```

- *The estimator.* Every `S`, `H` and `K` entry comes from one set of shared
  QWC word means, and `σ² = c†Kc − E²` is read at the measured Ritz vector.
  Its first-order weights carry the Ritz vector's own movement, since `σ²` is
  not stationary in `c`. A constant shift of `H` changes no weight, so
  measuring `(H − c)²` instead is not a choice.
- *The cost.* Single-assignment QWC settings with uniform shots, and
  per-setting variances from the exact reference. The energy side reproduces
  the mapping-axis record's committed setting counts.
- *The bar.* `R ≤ 10` is AFFORDABLE, under the mapping-axis protocol and, on
  the 8-qubit banks, under the scalable cover too.

The declaration, its revision 1, the producer and the result checker each
landed before the run. The record
(`benchmarks/reference_results/phase15_measured_residual_preflight.json`)
comes from clean tree `4916944` under Python 3.12 and NumPy 2.5.2, and the
config's last change precedes it. **The verdict is `INVALID`.** Hubbard 2×2
fails one deterministic check. Along the `functional` direction, the central
difference of the nonlinear pipeline misses the analytic derivative by
`3.53e-5`, against a frozen tolerance of `2.07e-5`. Its other direction agrees
to `7.8e-11`. Under the frozen rule one INVALID bank makes the verdict INVALID,
and no status is read from the run. So Q18 is unanswered, and this run
neither licenses nor closes the finite-shot estimator.

The four other banks pass every check. Their recorded ratios are below, and no
clause reads them now.

| bank | `σ` | `R`, mapping-axis protocol | `R`, alternative |
|---|---|---|---|
| H₄ | 0.0756 Ha | 567 | 563 |
| converged H₄ | 0.0498 Ha | 1,311 | 1,322 |
| BeH₂ | 0.00234 Ha | 184,358 | 184,358 |
| H₂O CAS(8e,6o) | 0.152 Ha | 1,579 | none declared |
| Hubbard 2×2 (INVALID) | 1.52 t | 21.0 | 17.2 |

Three readings are bounded by the record itself.

- *Variance, not settings, drives `R`.* On the three 8-qubit molecular banks
  the residual needs no more settings than the energy (881 against 913 on H₄,
  353 against 353 on BeH₂). H₂O needs 1.7 times as many, and Hubbard 2×2 1.2
  times. So `R` is mostly `V_σ²/(4σ²V_E)`. Its explicit `1/σ²` makes the
  best-converged basis, BeH₂, the most expensive.
- *The failure is the check's step, not the linearization.* A post-hoc sweep,
  not preregistered and not in the record, repeats the Hubbard check at six
  steps. The discrepancy falls by `4.00×` at every halving, from `1.4e-4` at
  `2e-3` to `1.4e-7` at `6.25e-5`: pure `O(h²)` truncation. It passes at
  `5e-4` and below. The step was calibrated on the dimer alone, and Hubbard
  2×2 has the largest residual against its gap of the five.
  `tests/test_phase15_measured_residual_preflight.py` reproduces the sweep.
- *No verdict follows.* Every recorded ratio exceeds ten under every
  protocol. A declaration that repaired only the finite-difference rule would
  therefore almost certainly read NONE. It would be written after every ratio
  was seen, so it would carry the weight of a post-hoc reading, and none is
  made.

`check_phase15_measured_residual_preflight.py` re-derives every ratio, check,
status and the verdict under its own statement of the rule. It rebuilds every
bank and runs in the structural CI matrix. *Not claimed:* a NONE verdict, an
affordability reading for any bank, anything about finite-sample intervals,
device time, other groupings or allocations, and any bank outside the five.

**Q18-S1 ran once and reads `NONE`, post-hoc under uniform QWC only.**
`benchmarks/PHASE15_RESIDUAL_SUCCESSOR_DECLARATION.md` and its gated config
keep Q18's five banks, uniform statistic, protocols and tenfold bar. A fixed
four-step Richardson validator requires both final estimates, their agreement,
and the full-rank nondegenerate ground root at every endpoint. All five banks
pass every deterministic check. The separate record
(`benchmarks/reference_results/phase15_residual_successor.json`) comes from clean
published tree `ebf44ff`; its declaration strictly precedes its record.

| bank | R, mapping-axis protocol | R, alternative | status |
|---|---|---|---|
| H₄ | 567.190 | 562.638 | PROHIBITIVE |
| converged H₄ | 1,310.921 | 1,322.412 | PROHIBITIVE |
| BeH₂ | 184,357.873 | 184,357.873 | PROHIBITIVE |
| H₂O CAS(8e,6o) | 1,579.460 | none declared | PROHIBITIVE |
| Hubbard 2×2 | 20.991 | 17.177 | PROHIBITIVE |

The successor closes the uniform-QWC implementation negative on these five banks.
It does not reinterpret Q18's original INVALID record, which stays byte-for-byte
intact. The design is post-hoc because all predecessor ratios and the Hubbard
sweep were inspected; commit order protects identity, not preregistered inference.
Exact second moments and convergence reports remain available.

A separate oracle allocation diagnostic uses integer counts, a positive shot
floor and 64 charged but unperformed pilot shots per setting on each side, at
matched standard error `sigma/100`. Its Hubbard ratios are 8.425 and 8.121; every
molecular-bank ratio exceeds 700. No decision clause reads those diagnostics and
no allocation estimator is licensed. A practical allocation study must separately
declare how it estimates functional weights and setting variances from pilots,
with seeds, budgets and sampled validation. These first-order oracle costs supply
no nonlinear-estimator coverage or device-time result. At that stage, Phase 15 remained partial at
50% while that allocation question, measured folded roots and other bank scopes
remain open.

**Q18-S2 ran once and reads `UNREACHED`: no resolved prefix of the screened
Hubbard 2×2 trajectories certifies the ground state.** Before a pilot experiment
on Hubbard 2×2, `benchmarks/PHASE15_CERTIFYING_SCREEN_DECLARATION.md` asked
whether any prefix of the two committed Hubbard 2×2 A-CASE trajectories that
extend the frozen bank, with an exact Weinstein interval that certifies the sector
ground state (`E + σ < E₁`), could measure `σ` for at most ten times the energy's
shots under *any* allocation. The frozen bank itself cannot: it lies above `E₁`
and its interval holds the six lowest sector eigenvalues (five distinct levels).
The screen read every prefix from `M = 9` of the two committed ladder trajectories
that extend that bank, 33 in all. It kept Q18-S1's estimator, groupings,
Richardson validator and tenfold bar, and decided on the Neyman ratio, a
first-order lower bound for every practical allocator against the energy's optimal
cost. The system was selected post hoc from Q18-S1's oracle diagnostic; the
declaration (`63efd69`) strictly precedes the record (`45e8ec3`).

No prefix with a resolved variance certifies, so the decision domain is empty. The
final `acase_level4` prefix, `M = 26`, reaches the exact ground energy and its
interval does certify. But its `σ²` is rounding, below `SecondMomentBank`'s
resolution floor, so the declaration left it unpriced and outside the domain: the
matched-precision statistic has no linear regime there and diverges. Every priced
prefix passes every deterministic check, and both `M = 9` prefixes reproduce
Q18-S1's committed entry. The variance falls far more slowly than the energy
error:

| trajectory, `M` | `E − E₀` (t) | `σ` (t) | `E + σ − E₁` (t) | ground-weight bound | Neyman `N`, `qwc_groups` / `qwc_basis_cover` |
|---|---|---|---|---|---|
| frozen bank, 9 | 0.863 | 1.520 | +2.087 | 0 | 9.03 / 8.74 |
| `acase_exact_m25`, 23 (final) | 0.255 | 0.913 | +0.872 | 0.14 | 12.0 / 15.4 |
| `acase_level4`, 23 | 0.122 | 0.896 | +0.722 | 0.59 | 13.3 / 15.2 |
| `acase_level4`, 24 | 0.049 | 0.686 | +0.439 | 0.83 | 23.6 / 26.0 |
| `acase_level4`, 25 | 0.025 | 0.484 | +0.212 | 0.92 | 47.5 / 51.7 |
| `acase_level4`, 26 (final) | 4e-15 | unresolved | — | 1 | unpriced |

The diagnostics, which no clause reads, show the tension directly. Every prefix
with `N ≤ 10` under both protocols has `σ ≥ 1.11 t` and an energy-only
ground-weight bound of at most 0.18. Every priced ground-dominated prefix has
`N > 13`, rising as the energy converges. The informal `1/σ²` extrapolation
disclosed in the declaration overstated that rise about twofold at `M = 25`.

*Consequence, as declared:* "No committed basis certifies the ground state, so the
question is unanswered for certifying bases. A new trajectory needs a new
declaration; the frozen-bank experiment is not authorized for convergence
reporting." The declared domain requires a resolved variance, and "committed
basis" there means the screened prefixes. Read that way, it holds. Read more
widely, it does not. The exact `M = 26` prefix certifies but is unpriced. The
ladder's fixed Krylov basis `{H^k|ψ⟩, k ≤ 8}` lies outside the screen and also
certifies: in a post-record check, `σ = 0.086 t` and `E + σ − E₁ = −0.21 t`
(`tests/test_phase15_certifying_screen.py` reproduces it).
Whether `σ` is affordable on such a basis is unanswered. Answering it needs a new
declaration. *Not claimed:* anything about other bases, groupings, pooled
estimators, shared campaigns, finite-sample behaviour or other systems. At that
stage, Phase 15 remained partial at 50%.

**Q18-S3 ran once and reads `CLOSED`: the one certifying, rank-stable prefix of
the ladder's Krylov sequence costs about 170 times the tenfold bar under any
allocation, so the practical pilot stage did not run.** The declaration is
`benchmarks/PHASE15_CERTIFYING_KRYLOV_DECLARATION.md`. It took the basis that
Q18-S2's post-record check found, the committed Hubbard 2×2 sequence
`{H^k|ψ⟩, k ≤ 8}`, and declared every prefix `M = 1 … 9` before any second moment
on it existed. The selection is post hoc and disclosed, together with the frozen
first moments and the two undeclared development systems. The run proceeds in
order:

1. **Certify.** `σ²` comes from `SecondMomentBank` through Hankel rows that equal
   the bank's products to the bit, and twice more: by an eighty-digit pencil and
   by a statevector Ritz state. A prefix certifies when that variance clears the
   recorded resolution floor and `E + σ < E₁`.
2. **Rank margin.** A prefix is priced only when the retained block cannot move:
   a decade on both of `solve_projected`'s retention rules.
3. **Validate.** Both functionals are checked at eighty digits and by Q18-S1's
   fixed ladder.
4. **Price.** Q18-S2's Neyman ratio decides on the certifying, rank-stable
   prefixes.
5. **Practical stage.** Only an `OPEN` verdict would run the frozen pilot
   allocation: seeded replicates, pilot plug-in weights and variances, Q18-S1's
   floor, effective cost, Wald intervals and validation thresholds.

Declaration `886afa7` is the record's execution commit. The record
(`benchmarks/reference_results/phase15_certifying_krylov.json`) was committed
alone in `7e26f70`, under Python 3.12.3 and NumPy 2.5.2, in 30 s.

| `M` | `E − E₀` (t) | `σ` (t) | `E + σ − E₁` (t) | smallest overlap eigenvalue | status | Neyman `N`, `qwc_groups` / `qwc_basis_cover` |
|---|---|---|---|---|---|---|
| 1–3 | 2.10–1.11 | 2.00–0.76 | +3.81 to +1.58 | 1 to `1.5e-3` | PROHIBITIVE (diagnostic) | 14.6/11.9, 18.8/24.8, 27.2/24.2 |
| 4 | 0.669 | 1.130 | +1.502 | `2.5e-4` | AFFORDABLE (diagnostic) | 6.46/5.94 |
| 5 | 0.281 | 0.910 | +0.894 | `1.1e-5` | AFFORDABLE (diagnostic) | 4.41/4.40 |
| 6 | 0.137 | 0.604 | +0.445 | `5.6e-7` | PROHIBITIVE (diagnostic) | 54.5/47.1 |
| 7 | 0.0068 | 0.114 | −0.175 | `7.1e-8` | **PROHIBITIVE (decision)** | **1,699.7/1,699.5** |
| 8 | 0.0035 | 0.085 | −0.208 | `1.5e-10` | RANK_UNSTABLE | unpriced |
| 9 | 0.0026 | 0.086 | −0.208 | `6.0e-12`, rank 8 of 9 | RANK_UNSTABLE | unpriced |

Every priced prefix passes every deterministic check, and all three lineage ties
hold. Those ties are Q18-S2's spectrum, Q18-S1's frozen bank priced again
through Q18-S2's path, and the ladder row. On `M = 7` the eighty-digit and
statevector routes reproduce `σ²` to `9.6e-8` and `4.9e-9` relative. The analytic
functionals match the eighty-digit derivatives to `1.8e-8` of their norms, and
Q18-S1's fixed ladder passes as well. As the first moments had already decided,
the rank margin excludes `M = 8` and `9`. Both certify, but `M = 8`'s smallest
overlap eigenvalue is 1.47 times the package's floor and `M = 9` drops a direction
below it.

The record supports three readings.

- *The rise is the explicit `1/σ²`.* The per-shot ratio
  `(Σ√v^U / Σ√v^SH)² = 4σ²N` is 79.6 at `M = 6` and 88.5 at `M = 7`. Meanwhile
  `σ²` falls 28 times, so `N` rises 31 times. At `M = 7`'s per-shot ratio, `N ≤ 10`
  would need `σ ≥ 1.49 t`, while certifying needs `σ < E₁ − E = 0.29 t`.
- *Affordability and certification separate again.* As on Q18-S2's trajectories,
  the only prefixes under the bar (`M = 4, 5`) have `σ ≥ 0.91 t` and intervals
  that reach at least `0.89 t` past `E₁`.
- *The verdict belongs to the span, not to the monomial basis.* Without
  truncation, a fixed change of basis transforms the measured `(S, H, K)` by
  congruence. That leaves the measured ground pair, and hence both functionals
  and `N`, unchanged. A Lanczos-orthogonalized basis of the same span therefore
  carries the same ratio while it keeps the whole block.

*Consequence, as declared:* Phase 15's practical-allocation follow-up closes
negative **on this declared scope only**: this system, these prefixes,
single-assignment QWC and a matched standard error. No allocation, pilot-estimated
or oracle, measures `σ` for ten times the energy's optimal cost there, to first
order. The pilot stage it froze was exercised only on the undeclared dimer, so
nothing is claimed about how that allocator behaves on this system.
`check_phase15_certifying_krylov.py` restates every status, check, ratio and
verdict, rebuilds every prefix, and runs in the structural CI matrix.

*Not claimed:* other systems or spans, fully or block-commuting grouping, pooled
or shared-shot estimators, any precision rule other than matched standard error,
device time, or the rank-unstable prefixes. The outcome is a scoped scientific
result recorded beside Phase 15's lifecycle. It is not a numbered-phase status.
At that stage, Phase 15 remained partial at 50%, because measured convergence reporting, folded
roots over a measured block and banks outside the five remain.

**Q18-S4 ran once and reads `NONE`: fully commuting settings lower every ratio,
but none reaches the bar.** Q18 and Q18-S1 excluded fully commuting grouping from
cost. `benchmarks/PHASE15_FC_RESIDUAL_DECLARATION.md` prices it on both sides of
Q18-S1's ratio, with Q18-S1's estimator, Richardson validator, statistic, bar and
combination rule unchanged. The declared partition is the shipped greedy at block
size `n`, and the alternative is the isotropic cover. The banks are the four
8-qubit ones: both partitioners build a `W × W` conflict table, which H₂O's
868,149 measured words put out of reach, so H₂O's QWC reading stands. Every Q18
and Q18-S1 ratio was seen first, so the design is post hoc. Only first moments
were formed on the declared banks before freezing. Declaration `c1b0289` is the
record's execution commit, and the record
(`benchmarks/reference_results/phase15_fc_residual.json`) was committed alone in
`ab66c72`, in 39 s.

| bank | `R`, QWC (Q18-S1) | `R`, fully commuting greedy | `R`, isotropic cover | `G_SH` / `G_U`, greedy | status |
|---|---|---|---|---|---|
| H₄ | 567 | 15.31 | 722.3 | 64 / 66 | PROHIBITIVE |
| converged H₄ | 1,311 | 24.30 | 1,561 | 65 / 66 | PROHIBITIVE |
| BeH₂ | 184,358 | 26.68 | 117,681 | 14 / 15 | PROHIBITIVE |
| Hubbard 2×2 | 21.0 | 12.30 | 14.56 | 146 / 185 | PROHIBITIVE |

Every deterministic check passes on every bank. Both functionals reproduce
Q18-S1's record, the Richardson rule passes on both directions, and every partition
covers its universe once with commuting settings. Every setting variance matches
the reference statevector to `7.5e-15`.

- *On the molecular banks the gain is the residual's variance.* Under the greedy
  it falls 43, 59 and 3,993 times on H₄, converged H₄ and BeH₂. The energy's
  variance moves by at most a factor of 1.9, and the setting ratio `G_U/G_SH` stays
  within 1.02–1.07. So `R` falls 37, 54 and 6,909 times, and still stops at 15–27.
- *Which words share a setting decides it.* The isotropic cover partitions the same
  universes, but its residual variance is 48, 67 and 4,573 times the greedy's,
  so its ratios stay near Q18-S1's. A reading consistent with this, not tested
  by the record: the reference is a determinant, a stabilizer state, on which
  a setting whose weighted words act nearly as a scalar has almost no variance,
  and the greedy's settings happen to gather more such combinations. A
  correlated reference would change both sides.
- *Hubbard 2×2 comes closest for the opposite reason.* Its residual variance rises
  1.25 times under the greedy, but the energy's rises 2.2 times, so `R` falls from
  21.0 to 12.3. Its basis does not certify the ground state (`σ = 1.52 t`), as
  Q18-S2 found.

*Consequence, as declared:* no finite-shot second-moment estimator under uniform
single-assignment fully commuting settings on these four banks. With Q18-S1, the
uniform single-assignment measured block closes negative at both grouping
endpoints the package ships, on these banks. `check_phase15_fc_residual.py`
restates every number, rebuilds every bank, recomputes each setting variance from
its own Pauli action, and runs in the structural CI matrix. The executed producer
omitted the v1 evidence declaration the evidence gate requires. Commit `e1653ac`
adds it as a disclosed metadata-only correction, and the checker undoes it to the
executed record's pinned SHA-256 before restating anything.

*Not claimed:* the diagonalizing circuits or device time, correlated references,
span reading or multiple assignment, pooled or shared-shot estimators, any other
allocation or precision rule, H₂O, or any bank outside the five. At that stage,
Phase 15 remained partial at 50%.


### Phase 16 — time-evolved inputs, complete on declared scope

**Current completion (31 October 2026).** The separately declared bounded
capabilities and validation ship in [Phase 15/16 completion](../restart/PHASE15_16_COMPLETION.md).
The historical decisions below retain their original scopes and conclusions.


**16A — QSCI input.** Use `PauliLinearOperator.as_linear_operator()` with
matrix-free `scipy.sparse.linalg.expm_multiply`, Krylov propagation, or a validated
Trotter circuit to generate time-evolved sampling states. SciPy is a `research`
extra; when `expm_multiply` receives a `LinearOperator`, supply the analytically
known `traceA` rather than asking SciPy to estimate it from a matrix-free object.

*16A shipped.* `subspace/time_evolution.py` supplies
`time_evolved_state(backend, model, t)`, a `StateInput` for
`exp(-iHt)|reference⟩` with `ħ = 1` and `t` in inverse model energy units.
There are two propagation routes and one circuit.

- *Exact, `oracle`.* `expm_multiply` runs through the operator's
  `LinearOperator` view with `traceA` passed exactly from the new
  `SectorOperator.trace()` / `PauliLinearOperator.trace()`. A numpy-only
  adaptive Lanczos propagator with an a-posteriori step error is the second
  route. Exact propagation is labelled `oracle` because no finite circuit
  prepares it.
- *Trotter circuit, `implementable`.* `trotter_program` builds a first- or
  second-order product formula as an IR `Program` whose unitary is exactly
  `gates.trotter_unitary` / `gates.trotter2_unitary`. It runs matrix-free
  through `apply_program`, is labelled `implementable` with one preparation,
  and is *validated*: its fidelity to exact propagation, energy drift and
  sector leakage are recorded on the input, and `min_fidelity` can refuse it.
  Single Pauli rotors break particle number even when their sum does not, so
  the circuit runs in the full space and a leaking state is post-selected.
- *Multi-time pooling.* `sample_state_inputs` implements the multi-time
  protocol: several inputs, one union of accepted draws, one sampling record
  whose diagnostics count across states.

Two plan requirements needed small operator changes. SciPy's `onenormest`
calls `A.H`, which the old `as_linear_operator()` views did not supply, so
both views now carry the adjoint. Exactly Hermitian operators reuse `matvec`;
others compile the dagger.

`tests/test_time_evolution.py` holds both propagators to dense `expm` at
`1e-10`, including negative and long times. It holds the Trotter program to the
`gates` unitaries exactly, and its infidelity to the declared order (`>100×`
per 4× steps at second order). It fails if `traceA` is dropped. *Not claimed:*
that any time grid, or time evolution at all, improves QSCI against another
input. That is an experiment, and it needs its own result-free declaration
before it runs. That declaration is
`benchmarks/PHASE16A_PREREGISTRATION.md` (Q15, §10). It freezes the question,
the instances, the time grid, the Trotter rule, the shot grid, the seeds and
the decision rule. Its gate, `check_phase16a_preregistration.py`, recomputes
every frozen number and runs in the structural CI matrix. The producer
(`run_phase16a_te_qsci.py`) and result checker (`check_phase16a_te_qsci.py`)
were committed, and tested off-instance, before the one declared run.

**16A decision — executed once, `NO_GO`.** The record
(`benchmarks/reference_results/phase16a_te_qsci.json`) comes from clean tree
`db68b68`, and the config's last change precedes it. Both required instances
are FAIL.

- *H₂O CAS(8e,6o).* The pooled Trotter candidate first reaches `1.6e-3` Ha at
  2,048 shots, with a median of 28 configurations. At each replica's count,
  iterated selected CI is lower in all 100 replicas: median error `3.1e-4`
  against the candidate's `1.06e-3`, a paired median of `+7.0e-4` Ha. Even the
  one-round matched control (`7.3e-4`) is lower.
- *BeH₂.* The candidate reaches the target at 512 shots, with a median of four
  configurations. The two determinant sets coincide in 85 replicas, and the
  selection is lower in the other 15. The paired median, `-1.8e-15`, is a tie
  under the frozen `1e-10` tolerance.
- *H₄ (diagnostic).* FAIL as well: the paired median is `+1.2e-3` Ha at 1,024
  shots, and the candidate is lower in no replica.

So the time-evolved sample reaches chemical accuracy at a determinant count
where a sample-blind iterated selection already does, and on H₂O it does
better. Two diagnostics bound the reading. Exact propagation (`te_exact_pooled`)
reaches the target at the same budget as the Trotter circuit on every
instance, so Trotter error is not what fails. Exact ground-state sampling
reaches it later on H₂O (8,192 shots) and H₄ (2,048), and at the same 512 on
BeH₂. Time evolution therefore spreads the sample better than the ground
state does, but not better than classical selection; that diagnostic promotes
nothing. The draws use exact probabilities with no noise, circuit-depth cost
or hardware, and the record claims no quantum advantage. The preregistration
permits no follow-up: another time grid, shot grid, control or instance set
would be a new declaration.

**16B — A-CASE real-time generators.** Do not represent `exp(-iHt)` as an `MV` by
default: Pauli support can become dense. A circuit-native generator requires a
different matrix-element backend and resource model — architecture research. A
short-time polynomial response may be tested only with explicit truncation, norm,
fidelity, energy-error, and conditioning budgets against matrix-free propagation.
This phase owns Q8.

**16B decision programme — executed, `CONDITIONAL`; the backend is not
authorized.** Before building a second matrix-element backend, 16B asked whether
a real-time Krylov family earns one: on the same Hamiltonian, reference, target
(`1.6e-3` in each model's units) and cost model, does an exact-propagation
real-time arm reach the target on at least `10×` fewer modelled shots than
A-CASE? `benchmarks/PHASE16B_FEASIBILITY.md` is the design. Three independent
preregistrations followed, each committed and gated before its producer ran,
and each record is heuristic-tier and carries `quantum_advantage_claim: false`.

| declaration | required instances | shot budget split across | verdict |
|---|---|---|---|
| v1 (`phase16b_feasibility.json`) | `tfim4_crit`, `h2_sto3g` | estimands: Pauli words, real components | `CONDITIONAL` |
| v2 (`phase16b_v2_feasibility.json`) | `h4_chain` at 0.75, 0.9, 1.0 Å | estimands: Pauli words, real components | `GO` |
| v3 (`phase16b_v3_feasibility.json`) | the same three | measurement settings, under QWC and fully commuting grouping | `CONDITIONAL` |

*v1*'s verdict was not about real-time Krylov. `h2_sto3g` passed on a reference with
weight on only two distinct energies, a risk the config declared before it ran,
and on every TFIM instance the incumbent never reached the target even in exact
arithmetic, so its cost was censored and `tfim4_crit` was `UNDETERMINED`. The
cause is structural: on a computational-basis reference a weight-`≤k` Pauli pool
spans exactly the Hamming ball of radius `k`, so the control was full
diagonalization or nothing (`PHASE16B_V2_PREREGISTRATION.md`, §1).

*v2* moved the incumbent into its design regime — RHF references, the
singles-and-doubles excitation pool — and added an admission gate: a required
instance must be reachable in exact arithmetic by the incumbent *and* by one
real-time arm before anything noisy is drawn. All three admitted `h4_chain`
geometries passed, and after the replica-sampling fix the best qualifying
ratios are `10²` at 1.0 Å and `10⁵` at 0.75 and 0.9 Å. That model charged
every Pauli word its own shots, which is its largest exclusion, and it is
asymmetric in effect: the incumbent's `7 927` words collapse into far fewer
settings while every real-time `(lag, part)` needs its own controlled circuit.

*v3* priced that exclusion rather than estimating it. Each arm's budget is split
across its settings under the active scheme (for the incumbent at its
shots-to-target basis, `913` QWC or `69`–`70` fully commuting settings; `2m`
for `rt_unitary`, which cannot group). Within-group covariance is carried by
simulated readouts, exact here because all three references are the basis
state `|11110000⟩`. The verdict is taken under the least favourable primary
scheme:

| instance | QWC | fully commuting |
|---|---|---|
| `h4_chain_075` | `PASS` (`100×`) | `PASS` (`100×`) |
| `h4_chain_090` | `PASS` (`10×`) | `FAIL` (`1×`) |
| `h4_chain_100` | `FAIL` (`1×`) | `FAIL` (`0.1×`) |

Ratios are best `N_acase/N_rt` on the decade budget grid; `rt_unitary` is the only
arm that qualifies anywhere, and `rt_hermitian` never does once its `d(k)` terms
pay `m · G_H` settings. So the `GO` in v2 was a property of per-word pricing:
given its own grouping, the incumbent matches or beats the real-time family on
two of the three instances v2 promoted. The v3 record is also labelled
`protocol_conformance: deviating`. Its frozen continuity rule required the
`ungrouped` scheme to reproduce v2's qualifying ordering, and the same config's
setting model made that unreachable for `rt_hermitian`. The decision rule never
reads `ungrouped`, so the verdict stands with that label on it (the
preregistration lesson is recorded in §13).

*The one permitted refinement is not spent.* On `NO_GO` or `CONDITIONAL` all
three configs permit exactly one estimator-variance refinement, replacing the
flat bounded-ancilla bound `1/N` with `(1−μ²)/N`. It can only lower the
candidate's variance, so it is the one remaining move that could favour it, and
its size decides whether it is worth a run. **Sizing, from an in-session
calculation — not a committed record; no producer, config, record or checker
exists for it.** It evaluated `1−μ²` for the real and imaginary parts of `c(k)`,
`k = 1…m`, at the qualifying basis sizes `m ∈ {10, 12}` on the three required
instances. It used the v2 producer's own `build_instance` and `exact_lags`,
with and without the energy-shift rotation in the circuit. The component mean
is `0.53`–`0.57` everywhere, an average variance cut of under `2×`. Moving the
verdict needs roughly `10×` on `h4_chain_090` (one budget decade) and `100×` on
`h4_chain_100` (two) under fully commuting grouping. The smallest single
component is lower (`0.014`–`0.118` across instances and phase conventions), so
this is an estimate and not a bound: a pencil whose
error is carried by a few near-`±1` components could gain more than the mean
suggests. It gives no reason to expect a flip. The refinement stays available
and unspent, and if it is ever run it is published beside the primary verdict,
never in place of it.

*What this closes and what it does not.* Per the design's precedence
(`PHASE16B_FEASIBILITY.md`, §§8, 10), `CONDITIONAL` authorizes at most that
refinement and no backend, so the circuit-native family stays unbuilt and contributes no implementation
credit. At that programme's close, Phase 16's shipped half was 16A; the later
explicit-truncation completion has its own engineering authorization.
The result is about three
geometries of one molecule, an 8-qubit register, a logical shot model with no
gate depth, controlled-evolution cost or state preparation, and the two
declared grouping schemes. It is not a finding about real-time Krylov in
general, and not a negative result about hardware. 16A is untouched by it:
sampling a time-evolved state needs neither a controlled evolution nor an
ancilla, which is the per-circuit cost v3 found decisive.

### Phase 17 — mapping validation and breadth

Before using BK or parity in scientific records: transform Hamiltonian, reference,
and generators consistently; verify energy and gradient invariance; compare Pauli
weight, distinct words, grouping, and circuits separately. Lower Pauli weight does
not imply lower `W` or fewer groups — and, more strongly, `W` is *exactly*
invariant across the linear encoding family (§6.2), so the invariance is a check
rather than a measurement. The executable form of this phase is R2 (§5, Phases
R1–R4). The CEO pool/comparison implementation and a disclosed outcome-free declaration now ship.
The frozen exact comparison and its publication replay both pass independent trace verification.
The dedicated MORE-ADAPT breadth comparison also ships with independent replay.
These comparisons constrain positioning but do not gate the QSCI hybrid experiment.

**CEO comparison foundation.** `algorithms/exchange.py` implements complete
spin-conserving generalized QE and OVP-CEO pools, with mixed-CEO promotion to
independently parameterized same-support QEs. Independent occupation matrices
validate signs through eight qubits, sector invariance, `T^3 = -T`, exact
exponentials and gradients. The bounded dense-sector driver shares per-case H,
sector and spectrum, builds arm matrices lazily, charges full-pool screens and
retains each computed optimizer call plus callback/cache indices.

The original declaration and `benchmarks/reference_results/phase17_ceo.json`
remain unchanged. Their local history is archived in the publication-replay
bundle; actual published execution `a15611b` follows declaration `6f573cb`, and
its result-only commit is `0a9b706`. Review identified floating-point tie choices,
a parent cutoff of `1e-12`, repeated final callbacks and weaker provenance and
convergence checks. That observed record is archived evidence for its original
policy; its counts include repeated final computations and its resolution flags
use L2, without identifying SciPy termination.

**Post-review comparison.** The separately frozen `phase17_ceo_review.json`
config discloses known original outcomes and corrects the policy before one new
nine-arm campaign. Declaration `58a7911` strictly precedes actual execution
`5752cd1`; result-only commit `b41d008` follows it. Selection takes the first
pool member within `1e-10` of the maximum absolute derivative. Mixed promotion
requires at least two parents above `1e-7` (ten times optimizer `gtol`); otherwise
retain OVP. Identical parameter requests within each round are cached; computed
energy/gradient calls and callback requests are separate. Resolution tests max
absolute gradient against `gtol` and retains L2 separately.

The stronger checker independently reconstructs fermionic occupation H, every
pool coefficient, screening word counts and spectral propagation. FCIDUMP text
parsing remains shared. A claimed gradient stop requires the additional final
screen and a norm below threshold. Historical source bindings are checked at the
recorded execution commit, allowing current core modules to evolve. Unit tests
need no recorded Git history; dedicated gates explicitly mark exported or
shallow provenance as unverified. Preserve execution ancestry when merging.

In the corrected H4 record, QE and OVP reach the target at round 9 with 9
parameters and 91 computed calls; mixed CEO reaches it at round 8 with 10
parameters and 123 calls. BeH2 reaches it at round 2 with all arms, 2 parameters
and 11 calls. LiH's reference already meets the target and is not a positive
solver comparison. This is a post-review diagnostic, not blind preregistration,
an independent statistical replica or a cross-platform robustness survey.
Screening forms, computed calls, parameter derivatives, logical dense bytes and
generic Pauli-ladder bounds remain separate currencies. The target prefixes are
retrospective oracle-indexed diagnostics, not a stopping policy. Optimized CEO
circuits, enhanced CEO-ADAPT-VQE*, finite-shot cost, hardware advantage and global
optimizer guarantees are excluded. Read the separate ledgers in REPRODUCING.md.

**Completed MORE-ADAPT breadth.** The separately frozen comparison uses a
uniform-weight shared-QE-unitary MORE-ADAPT variant and unchanged native
`run_acase(roots=r, aggregation='mean')`. The eight-qubit H4, BeH2 and LiH
fixtures each have a 36-dimensional N/Sz sector. Two/three HF/frontier-single
reference columns, the same QE family, 32 additions and a 32-angle cap define
twelve cells. A-CASE uses zero nonlinear angles, with its basis coefficients and
both eigendecompositions charged separately. The determinant-response A-CASE
family has dimension 32/35 for two/three roots: this is a selected-determinant
special case, not evidence of generic compactness or matched manifolds.

Declaration `5977767`, clean execution source `4b3ca49` and record-only commit
`eb183c1` preserve the outcome-free declaration and single licensed execution.
All twelve cells are VALID under independent optimizer-call, root-pencil,
candidate-score, bank-ledger and historical-source checks. No frozen CEO record,
selector or go/no-go decision changes. The new record is
`benchmarks/reference_results/phase17_more.json`; full accounting and commands
are in REPRODUCING.md.

The first retained prefix with every ordered root within 1.6 mHa is diagnostic;
it never drives selection or stopping:

| fixture | roots | MORE additions / computed calls at target | A-CASE additions / basis size at target |
|---|---:|---:|---:|
| H4 | 2 | 23 / 409 | right-censored |
| H4 | 3 | right-censored | 32 / 35 |
| BeH2 | 2 | 3 / 23 | 4 / 6 |
| BeH2 | 3 | right-censored | 6 / 9 |
| LiH | 2 | 11 / 130 | 1 / 3 |
| LiH | 3 | 2 / 11 | 1 / 4 |

There is no uniform winner. H4's two-root A-CASE family exhausts its 32 directions
at 3.325 mHa maximum root error. H4's three-root MORE trajectory reaches its
budget at 44.046 mHa. BeH2's three-root MORE stops at the averaged-gradient
threshold after six additions with 29.401 mHa maximum root error: averaged
stationarity is not an every-root accuracy certificate. These are limits of the
declared families and policy. Dense-sector propagation, Pauli-bank accounting,
full-trajectory host timings and logical circuit bounds do not establish a
hardware or total-cost advantage. Phase 17's scoped deliverables are complete;
its implementation fraction is 100%.

### Phase 18 — embedding boundary

Keep DMET and projection-based embedding outside the package. Provide a versioned
effective-Hamiltonian schema and a fragment-solver callback returning energy plus
one- and two-particle density matrices. QSCI, selected CI, and the hybrid should
implement the same callback.

**Done.** The schema is `models/effective.py`. The callback is
`subspace/fragment.py`: a `FragmentSolver` takes a fermionic `Model` and
returns a `FragmentSolution` (`clifford_qc.fragment_solution.v1`). That
carries the solver's energy, spin-orbital `rdm1[p,q] = ⟨a†_p a_q⟩` and
`rdm2[p,q,r,s] = ⟨a†_p a†_q a_r a_s⟩`, a spin-summed chemist-ordered spatial
pair for restricted embedding codes, and the input's evidence category.
`QSCIFragmentSolver`, `SelectedCIFragmentSolver` and `HybridFragmentSolver`
implement it over `run_qsci`, `run_control` and `run_hybrid`, and
`ExactFragmentSolver` (sector FCI) is the reference implementation. The
matrices are Gram matrices of one- and two-hole vectors, so one kernel serves
a sector eigenvector, a sampled-subspace Ritz vector and a reconstructed
A-CASE Ritz state.

*What is tested, and how independently.* `tests/test_fragment_solver.py`
checks every RDM entry against `⟨a†a⟩` built from the package's own
`cdag_op`/`c_op`, on a random complex state that conserves nothing, and a
mutation of either Jordan–Wigner sign fails it. Every solver's spatial RDMs,
contracted with the FCIDUMP integrals, must return that solver's own energy
to `1e-10`: on H₄, and on LiH CAS(4e,4o) for the hybrid. The Hubbard and effective-Hamiltonian
models are checked through their hopping and double-occupancy terms. A
full-sector QSCI sample must reproduce the exact RDMs. The hybrid's
reconstructed-state RDMs must agree with the projected route,
`SubspaceResult.transition`, which never forms that state. Each solution also
carries `state_energy`, `⟨Ψ|H|Ψ⟩` on the state its RDMs came from, and its
`diagnostics()` report the trace, partial-trace, `S_z` and hermiticity
residuals.

*What it does not claim.* RDMs are read from a state vector, so this is a
small-fragment interface. The hybrid's Ritz state is materialized here, and the
measured A-CASE route never forms it. A sampled solver's RDMs are those of its
Ritz vector, with no finite-shot uncertainty attached. A degenerate ground
state has no unique RDMs; the exact solver reports its gap. No embedding
driver, DMET self-consistency or fragment-energy partition ships, and none is
claimed.

### Phase 19 — anticommuting-clique (spin-factor) partitioning — complete

The contract is §3.6. Two levers share one algebraic fact and sit in two different
compression classes (§6.8), so they are scoped, measured and reported separately —
and they are at different readiness: lever 1's preregistered comparison has run
once and its record is committed; lever 2 needs a primitive the package does not
have. The ledger's four Phase 19 deliverables are lever 1's; lever 2 is scoped
below but is not one of them.

**First implementation gate shipped.** `measurement/cliques.py` supplies
`anticommuting_clique_cover`, `compile_anticommuting_clique` and
`compile_clique_measurement_plan`. The cover orders words by descending commuting
degree, breaks ties by ascending packed code, and inserts each into the first
compatible clique; ascending code within each clique fixes its pivot and rotation
order. This constructive rule is frozen as
`commuting-degree-desc/code-asc/first-compatible-v1`, with no minimum-cover claim.
Only exact-zero Hamiltonian coefficients are omitted; the identity is an exact
offset with no setting. Compiled plans snapshot the coefficients, so changing the
functional requires recompilation.

Each setting carries signed Givens rotors and the complete lowered circuit,
including local pivot readout basis changes. It measures the product of Z
outcomes on the pivot's support. The singleton sign stays in its measured
coefficient, and the multiword negative-pivot case keeps its required pi rotation.
`SettingResources` counts the actual emitted 1q/2q operations and prices depths
from one feasible type-homogeneous schedule preserving dependencies through both
gate kinds. Device-card preparation, reset, measurement and routing costs remain
in the existing cost model. This is logical circuit accounting, not a device
benchmark or a claim that cliques lower certified cost.

`tests/test_anticommuting_cliques.py` pins §3.6's closure and sign cases against
independent dense matrices, reconstructs the original functional through a
separate gate interpreter, exhausts two-qubit maximality, checks the ball bound
with rational expectations, and scopes the odd-grade gate to parity-conserving
fermionic models.

**Result-free preregistration shipped.**
`benchmarks/PHASE19_ENERGY_PREREGISTRATION.md` explains the binding
`configs/phase19_energy_comparison.json` and its three structural bank manifests.
The fixed functional is each Hamiltonian's energy on its Hartree–Fock determinant,
with the same outcome-independent range allocation for QWC and cliques. It is
not a ground-energy or general VQE benchmark. The declaration freezes the
`2^16`–`2^32` effective-shot grid, a simultaneous empirical-Bernstein family over
three systems, two arms and seventeen looks, a `1e-10` Hartree numerical allowance
inside the `1.6e-3` target, six covariance audits and all three existing device
cards. Counts/depths come from the emitted circuits; fidelity inflation and
routing remain illustrative prices, not noisy-data certificates.

`check_phase19_preregistration.py` pins the design and file hashes, rejects
nested outcome fields and schema/type/value drift, and rebuilds only coefficients,
partitions, rotations, readouts, resources and allocations. Once a record exists
it requires strict declaration-source, merge, execution-source and first-record
ancestry, with full history. The producer and independent sampled-result checker
were validated on undeclared toy fixtures before the one molecular campaign ran;
its record is reported below.

**Lever 1 — a clique cover for a Hamiltonian-energy estimand (Track B).** Phase 14
compares QWC (`k = 1`) against fully commuting (`k ≥ n`), both of which partition
into *commuting* sets. A clique cover partitions into *anticommuting* sets and
reads each one in a single setting through §3.6(i). It is not a strictly better
protocol and it is not on the dyadic block-commuting hierarchy's interior (§6.6):
it buys settings and pays up to `m − 1` Pauli rotations, which is precisely the
trade §6.3 forbids assuming.

**Its estimand is narrower than Phase 14's, and that is a scoping fact, not a
detail.** A rotated clique yields one number — the mean of the single weighted
observable `Σ_i c_i A_i` — and the individual `⟨A_i⟩` are *not* recoverable from
it. Phase 14b is declared on a `1,814`-word universe with a `966`-word Ritz
functional support (`benchmarks/configs/phase14b_qwc_vs_fc.json`), i.e. on
per-word means that many different functionals — every `S_ij` and `H_ij` built
from `supp(A_i† H A_j)` — reconstruct from and re-use. A cover whose coefficients
are frozen into the setting cannot serve that bank: it would need one cover per
functional, which is a different and probably worse protocol.

So lever 1 is scoped to a **fixed linear functional with fixed coefficients**, and
the natural one is the Hamiltonian energy. Calling it a third Phase 14 arm on the
declared bank is not licensed and is not claimed here. Widening it to the
matrix-element bank would first require defining a clique-compatible
matrix-element estimator and a word-coverage contract, and validating both against
the §6.6 pooled/assigned reconstruction; that is a separate deliverable, not an
extension of this one.

**Lever 2 — exact determinant-reference projection closed; other references
conditional.** The obstruction in §3.6(iv) rules out an exact extra stabilizer
from a genuinely multi-word clique on the frozen determinant references. This
requires no non-Clifford restriction engine to establish. `subspace/contextual.py` admits only
mutually commuting stabilizers and projects away everything anticommuting with
them. The method family that R4a's contextual arms belong to (§11, rows 15–16)
also carries one anticommuting clique, reduced by §3.6(i) and then fixed as a
further stabilizer. If that works here the gain is **one more removed qubit per
clique**, not less removed Hamiltonian weight — but "if" is carrying real weight
in that sentence, and the phase may not be written as though the qubit were
already available.

*A generalization first needs an eligible reference; its transport primitive
does not exist.* `Restriction` takes a
`bridges.stim_bridge.CliffordMap`, which sends each Pauli word to a single Pauli
word; §3.6's `V` is a product of Pauli rotations and is generally **not**
Clifford, so it sends a word to a *sum* of words. Neither `Restriction` nor
`compile_contextual_restriction` can carry it. Only after a separately declared
reference/projection rule passes the eligibility screen would lever 2 need a
new non-Clifford transport and projection primitive, with its own correctness
contract and cost. The single-rotation two-word conjugation identity is exact,
but repeated rotations can expand support; sparse transport alone promises no
bounded-support or runtime advantage. GA-3's fixtures pin one witness: a single
word grows to 21 Pauli words across the six Givens rotations of the `n = 3`
seven-member frame.

*The contextual admission conditions are not automatic after the rotation.*
`select_contextual_stabilizers` requires more than commutation: the reference
expectation must be within `tol` of `±1`, and that sign must minimise the
candidate word's Hamiltonian coefficient (§5, R4a; `subspace/contextual.py`).
Closure of a clique into an involution establishes none of that about the rotated
`A_1` in the rotated frame. Any future generalization must verify both conditions *after* the
rotation, on the transported Hamiltonian and the transported reference, before
any removed qubit is counted.

**Frozen lever-1 structural sizing — not a sampled result.** The declaration
checker rebuilds the following counts from the committed FCIDUMPs under the
frozen clique rule and code-sorted QWC input. They supersede the old in-session
probe, whose unspecified ordering gave different counts. The complete partitions,
rotor/readout ledgers and emitted resources are in
`benchmarks/configs/phase19_banks/`. None is an energy, variance, shot certificate
or runtime. Neither greedy arm claims a minimum cover.

| bank | `n` | non-identity terms | clique cover (largest clique / ceiling `2n+1`) | QWC groups |
|---|---|---|---|---|
| H₄ sto-3g | 8 | 184 | 45 (6 / 17) | 68 |
| LiH cas(4e,4o) | 8 | 192 | 54 (7 / 17) | 42 |
| BeH₂ sto-3g | 8 | 60 | 36 (3 / 17) | 9 |

These are each Hamiltonian's own terms, not Phase 14b/R4a's frozen
`1,814`-word element bank. The setting-count ordering still reverses across the
banks, while clique circuits pay substantial Pauli-rotation resources. The
comparison therefore retained all three banks and priced every emitted rotation;
setting counts alone authorize no cost claim.

**The lever-2 sizing is discouraging on the bank that matters, and that is
reported here rather than discovered later.** The quantity to read is *not* the
span of the ladder but its largest single-rung **marginal**, because what lever 2
trades is one commuting stabilizer for one clique — i.e. it reaches `k` removed
qubits from `k − 1` commuting stabilizers instead of `k`, and what it saves is the
weight the `k`-th stabilizer would have dropped. Removed Hilbert–Schmidt fraction
across one to five stabilizers, with the per-rung marginals under it:

```text
BeH₂  0.02339  0.02339  0.02371  0.02371  0.02414    marginals ≤ 0.00043
H₄    0.03345  0.05339  0.06993  0.07651  0.08172    marginals ≤ 0.01994
LiH   0.00181  0.00355  0.00373  0.00386  0.00396    marginals ≤ 0.00175
```

So the trade is worth at most `0.043%` of HS weight on BeH₂, `1.99%` on H₄ and
`0.175%` on LiH — and on BeH₂ two of the four rungs save exactly nothing. R4a
stopped on the **accuracy** gate — contextual bias floors of `5.345` and `5.899`
mHa against a `1.6` mHa target — and a lever worth `0.00043` of HS weight on that
bank establishes no route to lowering that bias. Independently, §3.6(iv) closes
exact reference-preserving multi-word projection on these determinant references.
Any wider lever-2 proposal is a separately declared compression mechanism and
explicitly **not** a route to reopening R4a's frozen comparison.

**Gate, passed before any producer is written.** The §3.6 invariants ship as tests:
`(Σ_i c_i A_i)² = 1`; `V(Σ_i c_i A_i)V† = A_1` for `m ≥ 2` against the dense
reference, with the singleton and `c_1 < 0` sign cases pinned explicitly; the
`2n+1` construction and its `n = 2` maximality; and `Σ_i ⟨A_i⟩² ≤ 1` in exact
arithmetic.

The odd-grade invariant is scoped to the **parity-conserving fermionic** models
and must be written that way. A package-wide version fails on shipped builders,
not hypothetically: `tfim` and `random_ising` carry single-qubit `X_i` field
terms, four of seven at `n = 4` in both, and those are odd. `kitaev_honeycomb`
passes but proves nothing, being a direct spin model with no Jordan–Wigner
transformation. A test that asserts the invariant over every lattice model in the
package would be red on arrival.

A clique arm whose settings look cheaper only because the rotation resources went
unpriced is the same failure mode as Phase 14's multiply-capable-word variance
bug, and it blocks the phase on the same terms — with the §3.6(i) refinement that
those resources are synthesised and measured per setting, not derived from `m`.

**Producer and checker shipped.**
`run_phase19_energy_comparison.py` uses bit-index statevector execution and joint
multinomial histograms, including every fixed endpoint after a crossing.
`check_phase19_energy_comparison.py` imports no producer functions: a dense tensor
gate interpreter reconstructs the complete observable and laws, exact rational
histogram statistics check covariance-aware sample moments, and separate
calculations/replays check schedules, confidence crossings, audits, censoring,
decisions and card prices. Failed pre-sampling gates retain diagnostics and draw
no outcomes for that bank; any blocking failure suppresses campaign decisions.
Default CLI invocations are outcome-free. Explicit execution requires the frozen
environment, clean committed sources and a persistent exclusive claim shared by
local worktrees; an existing record or consumed claim refuses another execution.

**Campaign executed once: `VALID`.**
`benchmarks/reference_results/phase19_energy_comparison.json` is the one
authorized execution. It ran from clean execution commit `acf6bc0`, after the
declaration merge `5f0df47`, and was committed alone in `c204367`. The
independent checker reproduces it in full. No blocking gate failed: operator
reconstruction is within `2e-14` and all six covariance audits fall in
`[0.8, 1.2]` (`0.948`–`1.082`).

| bank | QWC certified endpoint | clique certified endpoint | fixed-grid shot decision |
|---|---|---|---|
| H₄ sto-3g | right-censored above `2^32` | `2^31` | `MATERIAL_REDUCTION_CENSORED_BASELINE` |
| LiH cas(4e,4o) | `2^29` | `2^30` | `NO_MATERIAL_REDUCTION` |
| BeH₂ sto-3g | `2^26` | `2^25` | `MATERIAL_REDUCTION` |

An endpoint is the first frozen grid point whose total radius reaches the
`1.6e-3` Ha target, not a continuous optimum, and each decision belongs to its
own instance; there is no pooled winner. Setting counts do not predict the
order: cliques have fewer settings only on H₄ and more on LiH and BeH₂, yet
they materially reduce effective shots on BeH₂ and not on LiH.

The cards are priced per instance and card, never pooled across cards. The
clique arm is inadmissible on the superconducting-like card for H₄ and LiH,
whose rotation-heavy settings fall below its fidelity floor. On BeH₂ the clique
arm's halved effective shots still price above QWC on the ion-like and
superconducting-like cards, and slightly below it on logical-alltoall.
`REPRODUCING.md` lists every price. The evidence is oracle-sampled measurement
of three fixed Hartree–Fock energies under illustrative logical cards. It is not
ground-state accuracy, matrix-bank reuse, hardware or end-to-end advantage.

The record binds the hashes of the producer, the record checker and the
preregistration checker, so those three files are frozen; editing any of them
fails the record check. Lever 2 remains unbuilt.

### Phases G1–G3 — GA structural preconditioner (G1 done; G2–G3 retired)

The contract is §3.5. These are labelled **G**1–G3, not R1–R3, because Phases
R1–R4 already exist and R1 is shipped; where an external note called these
"R1–R3", read G1–G3.

**G1 is built; G2 and G3 are retired by its result.** G1 ships the project's
standard triple — `clifford_qc/subspace/ga_restriction.py`,
`run_g1_structural_preconditioner.py`,
`reference_results/g1_structural_preconditioner.json`,
`check_g1_structural_preconditioner.py` — plus its `REPRODUCING.md` entry, and it
runs in the deterministic `structural-records` matrix. It samples nothing and
prices nothing; the checker fails a record carrying any cost field.

**G1 — the structural preconditioner.** Build the fermionic/Majorana candidate
pool in `Cl(2n,ℂ)` (§3.5) and implement filters A–E. Output: surviving abstract
candidate identities and per-filter marginals, computed on their JW Pauli images.
The structural conditions are representation-independent, but filter C executes
through the declared `parity+2q` encoding-backed restriction. This is not
encoding-free arithmetic or an additional shipped solver stage.

*Deliverables.* A Majorana-generated candidate pool; the five filters; and a
record that reports, per filter and **in the order applied**, how many candidates
entered and survived. The per-filter marginal is the deliverable — an aggregate
"GA removed 60%" is not interpretable, because A and B are already enforced on the
Pauli side today and would otherwise be double-counted as new.

*Gates.* (1) Filters A–D reproduce, on the same instance, exactly the candidate
set the existing Pauli-side symmetry and reference-leakage machinery accepts;
disagreement is a bug in one of the two and blocks the phase. (2) Filter E's
marginal contribution is reported **separately**, since it is the only filter with
no post-encoding analogue (§3.5E). (3) The `Restriction` object of R2/R4 is reused,
not reimplemented, so the congruence rule holds by construction (§3.5).

*The falsifier for the whole G programme.* If A–D reproduce the existing filters
and **E removes nothing**, then §3.5 is a reformulation in nicer language, not a
method, and G2/G3 do not run. That outcome is publishable as a short negative —
"the pre-encoding algebraic structure of this candidate family is already
exhausted by post-encoding symmetry filtering" — and it is cheaper to discover
here than after building the mapping experiment on top of it.

*Result — both gates pass, and the falsifier does not fire.* On BeH₂, H₄ and
Hubbard 2×2 at 8 qubits, over the Hermitian Majorana monomial pool of degree
`0..4` (`2517` candidates) and the rank-≤2 excitation pool built without its
`conserve_sz` argument (`52`):

- **Gate 1 holds with an empty symmetric difference**, both directions, on every
  pool and instance: filters A–D admit exactly the `549` (Majorana) and `26`
  (excitation) candidates the shipped `reference_sector_leakage` accepts. A
  second, independent form holds on the excitation pool — A–D land on exactly
  the set `determinant_excitations(conserve_sz=True)` keeps, which is the pool
  R2b, R3 and every cost record are built on.
- **Gate 2, E's marginal, reported separately and split by pool.** E removes
  `522` of the `549` reaching it on the Majorana pool and **nothing** on the
  excitation pool. All `549` entrants are distinct Pauli words under the
  package's own `scalar_free_key`, so no removal is deduplication — which is the
  measurement §3.5E's claim actually needs.
- **The two pools coincide at the matched cap.** The `27` surviving Majorana
  classes reach exactly the determinants `{identity}` plus the `26` excitations
  reach: same set, nothing on either side the other misses. The chain
  *reconstructs* the excitation pool rather than producing a different or smaller
  one. A degree sweep (`9 → 27 → 35 → 36` classes at caps `2, 4, 6, 8`, against
  the `36`-dimensional sector) shows the match is at the matched cap and nowhere
  else; a wider pool reaching more determinants is the pool being wider.

*Two things the record measured that the design did not anticipate.* First,
§3.5B's reference-conditioned form is load-bearing by `512` candidates: the
global commutant admits `37` where the reference-conditioned test admits `549`,
so a filter B written as `[A,Q]=0` would fail gate 1 outright. Second, the target
character and the restriction arm are **not independent declarations**. Under a
declared `(N=4, S_z=1)` character filter B admits `240` candidates — the
parameter is live — but filter C, carrying stabilizer signs fixed from the
*reference* sector, then annihilates all `240` and the chain returns an empty
admissible pool rather than an error. §7.4's excited-state track needs both moved
together; a G1 that let them drift would close that track at filter C while
§3.5B's requirement at filter B still looked satisfied.

**G2 — retired, on G1's result rather than on a schedule.** The paragraph below
is the design as written. It does not run, and the reason is G1's matched-cap
correspondence: G2 exists to give JW and BK the same *physical operator domain*,
but on this instance family that domain is the pool R2b already maps. QG2's
falsifier — "identical mapping conclusions from both pools" — therefore holds by
construction, and rerunning the mapping producer would reproduce the frozen
record rather than test anything. G3's `raw → GA` arrow is zero for the same
reason: the two pools span the same directions, so the arrow's interval covers
zero before any cost is measured. Both stay written here because the retirement
is a *result about this pool family at this cap*, not a judgment that the design
was wrong — a candidate family the excitation builder does not already exhaust
would put them back in scope, and would need its own declaration.

**G2 — the design as written, retained for the record.** Encode exactly the G1 pool
through JW and BK independently. Verify energies and subspace actions agree;
record the mapping-*dependent* quantities separately: `W`, the three weight
multisets, QWC structure, `G(k)`, `N_1q`/`N_2q`/`D_2q`.

This is a **re-scope of R2, not a duplicate of it.** R2 as written maps the raw
generator family; G2 gives both mappings the same *physical operator domain*,
which is the cleaner experiment because it separates structural compression from
encoding locality instead of confounding them. R2's pre-registered predictions
P1–P6 and its hidden-cost gate (the JW-specific sector layer) transfer unchanged.
The initial R2b experiment runs on the raw pool, as §13 explicitly orders. If G1
later survives its falsifier, G2 reruns the same mapping producer on the
G1-admissible pool; it does not replace or retroactively redefine the raw result.

**G3 — PRD and WISE on the admissible pool, with a cost decomposition.** PRD ranks
only GA-admissible operators; WISE measures the resulting JW/BK representation.
The deliverable is the attribution:

```text
C_HW^raw  →  C_HW^GA  →  C_HW^GA+PRD  →  C_HW^GA+PRD+WISE
```

each measured at a **fixed accuracy target on a declared evidence tier** (§6.1) and
under a named device card (§6.4) — a chain of counts would be exactly the reading
§6 exists to block, and P2 already reports the count reductions (§1.2(1)).

*Gate.* Each arrow reports its own margin with the shot-search uncertainty
propagated. An arrow whose interval covers zero is reported as "no measured
contribution at this instance and target", not dropped. The decomposition is the
result whichever way it comes out: it says where the saving actually comes from,
and a finding that GA contributes nothing once PRD runs is as informative as the
converse.

### Phases R1–R4 — hardware-aware resource accounting

The cost model these phases install is §6; the phases themselves:

**R1 — cost infrastructure, no solver change — done.** Deliverables:
`clifford_qc/measurement/cost.py` (device card loader, per-setting
gate/depth/fidelity accounting, `C_time`, admissibility, break-even surface);
`benchmarks/configs/device_cards/*.json` with at least `logical-alltoall`, one
superconducting-like and one ion-like card; `run_clifford_hierarchy.py` extended to
schema `clifford_qc.clifford_measurement_hierarchy.v3` carrying the §6.5 columns for
both estimators; an extended `check_clifford_hierarchy.py`; a `REPRODUCING.md`
entry. *Gates:* (1) under `logical-alltoall`, every v2 field regenerates digit for
digit — a changed number is a regression in the extension, not a finding; (2) the
pooled arm is reported beside the single-assignment arm on the same bank, and if
coverage `f_w` moves the accuracy-matched cost ordering between `k` rungs, that is
R1's headline result and it lands before any mapping work; (3) no solver, selector,
or certificate code changes.

The shipped schema-v3 hierarchy closes the structural part of this phase: all three
device cards, `N_1q/N_2q/D_1q/D_2q`, timing, routing sensitivity, fidelity,
admissibility, break-even surfaces, and assigned/pooled coverage are recorded while
the frozen v2 projection regenerates exactly. The 1.6 mHa comparison is explicitly
`asymptotic`, using the exact frozen-bank bias plus the covariance-aware first-order
Ritz functional. H₄ is unattainable because its 3.019 mHa subspace bias already
exceeds the target; on BeH₂, pooling reorders the `k` rungs under all three cards.
The exact-tier nonlinear finite-shot search is a separate producer
(`benchmarks/run_exact_shot_search.py`), record
(`reference_results/exact_shot_search.json`), and regenerating checker.  It samples
the actual joint bitstrings after each synthesized Clifford diagonalizer, reruns the
complete measured `(S,H)` reconstruction and `E + 2 sigma` selected-rank sweep, and
compares every replica with the full exact-sector ground energy.  The primary aggregate
is replica RMSE: a search endpoint passes only with zero solver failures and a one-sided
95% nonparametric-bootstrap upper bound at or below 1.6 mHa.  Thirty paired exploratory
replicas locate a persistent crossing on the predeclared geometric grid
`64, 256, 1024, 4096, 16384, 65536` effective shots per setting; an independent block
of 100 paired replicas confirms every grid point through that crossing.  The estimator
arms share the same sampled caches, endpoints are nested, and phase/rung/replica/
bootstrap streams use disjoint `SeedSequence` namespaces.  The producer prices only
the smallest confirmed passing endpoint, requires a confirmed failing endpoint below
it unless the crossing lies below the grid, and abstains on a nonmonotone confirmation.

**A crossing decided on the target is a region, not an integer.**  Each arm records
the distance from 1.6 mHa for both deciding endpoints and flags the crossing when
either lies within ±10%.  Three of BeH₂'s eight arms are flagged: `k=1` assigned
(passing at −4.6%), `k=4` assigned (passing at −8.4%), and `k=4` pooled (passing at
−4.2%).  The band is calibrated against a measured effect rather than chosen —
rebuilding the record under a different NumPy moved the `k=4` assigned upper bound at
4096 shots across the target by 2.2%, changing that arm's reported count from 4096 to
16384 with identical shot histograms, because a few ill-conditioned rank-5 solves land
elsewhere under a different bundled LAPACK.  The flag names the same three arms in
both environments, so it is stable where the count is not.  This is §6.7's `k*`-as-a-
region rule applied one level down, to the shot count feeding each `C(ε)`: a flagged
arm's price carries the width of its crossing, and R3 must not read it as exact.

*And an independent stream says the same thing.*  R3's cost record reprices this
exact BeH₂ bank through the `jw` mapping arm, reaching it by the mapping-axis
transport instead of the DA-CASE producer and drawing from disjoint seed roots.
Six of the eight crossings agree endpoint for endpoint.  The two that differ —
`k=4` under both estimators, where R3 confirms 16384 against R1's 4096 — are two
of the three arms flagged above.  Nothing was rebuilt and no environment changed;
two independent streams simply landed on opposite sides of a crossing decided on
the target, which is what the flag predicts and what an unflagged crossing must
not do.  `check_protocol_cost.py` states it that way round: a disagreement is
tolerated where either record flags the crossing and is a failure where neither
does.

**Where a backend change may and may not reach.** The standard this search is held
to is that swapping BLAS/LAPACK may move floating-point residuals but must not move
the grouping, the Clifford equivalence, the random samples, or the verdict. The
first three hold by construction: grouping is packed GF(2) parity over integer
codes, the diagonalizers are exact `stim` tableaus whose coset representative is
chosen by *integer* gate count, and every replica draws from
`SeedSequence(root, spawn_key=(k, replica))`, so its stream is a function of its own
coordinates rather than of what ran before it. The estimator arms consume the same
drawn batch through nested endpoints, so `single_assignment` and `pooled` differ by
reconstruction and not by luck.

One float comparison survives all of that and becomes a *discrete* choice: the
retained rank, cut on the eigenvalues of an ill-conditioned overlap matrix. That is
the mechanism behind the recorded LAPACK sensitivity, and
`check_exact_shot_search.py` now gates it directly — a deciding endpoint, passing or
failing, whose 100-replica panel does not agree on one retained rank is reported as
**rank-marginal** and its crossing is not a resolved shot count. The gate is live
rather than vacuous: it passes on the committed record, whose eight deciding
endpoints are unanimous, while six non-deciding endpoints at 64–256 shots do split
their rank and are left alone because they decide nothing. With that invariant
enforced, a residual `4096 ↔ 16384` fluctuation is classifiable as Monte Carlo
threshold uncertainty rather than environment sensitivity.

The comparator tier is `exact` (the unavailable-on-hardware oracle); the bootstrap
uncertainty remains `heuristic`.  It is not a finite-sample Ritz-energy certificate or
deployable stopping rule.  H₄ still exits before sampling because its 3.019 mHa exact
subspace bias exceeds the target.  On BeH₂ the independent 100-replica block confirms
assigned/pooled passing endpoints of `4096/1024` shots per setting at `k=1`,
`16384/4096` at `k=2`, `4096/4096` at `k=4`, and `16384/4096` at `k=8`.  Every arm
reports a confirmed bracket — a confirmed failing endpoint directly below the priced
passing one — rather than a loose pilot upper endpoint.

*The `k=4` endpoints moved when the diagonalizers did.* They were `16384/16384`
before the minimal-synthesis correction below and are `4096/4096` after it. This is
not a shot-search regression and not a re-tuning: the search samples real bitstrings
after each synthesized Clifford, so changing the diagonalizer changes the joint
readout structure and therefore the estimator's variance. `k=4` is exactly the rung
whose crossing this section already flags as environment-marginal — the arm that a
different bundled LAPACK had already moved across the target — so it was sitting on
the crossing and a cheaper diagonalizer pushed it over. The flag, not the count, is
the stable quantity, which is the rule this paragraph exists to state. Both `k=4`
arms remain flagged after the change, and no endpoint at `k∈{1,2,8}` moved at all.
Pooling changes the accuracy-cost order under the ion-like and logical-all-to-all
cards; only `k={1,2}` is admissible on the superconducting-like card, and pooling does
not reorder that common set.  The asymptotic ledger was not promoted: in particular,
its very small `k=4` assigned-shot prediction does not survive the nonlinear search.

**R2 — the mapping axis.** Arms: `JW`, `parity`, `parity+2q`, `BK`, `BK+2q`. Held
identical across arms: Hamiltonian and active space, reference determinant,
generator family and its enumeration order, growth budget, accuracy target,
estimator, rank rule, seed.

*Which pool this runs on.* The first R2b record uses the raw generator family. This
is the explicit ordering decision in §13: R1 has cleared the dependency, while G1
is speculative and may stop at its own falsifier. If G1 later survives, G2 applies
the same producer to the G1-admissible pool as a second, separately labelled
comparison. Everything below holds for both records; neither is silently replaced.

*Implementation state.* `clifford_qc/fermion_mapping.py` constructs the five
declared arms as explicit invertible GF(2) occupation-bit maps. JW is the identity,
parity is the prefix-parity network, and BK uses Fenwick-tree rows; every unreduced
arm is a CNOT-only Clifford change of representation. The `+2q` arms use a linear
base-network-plus-fixup construction, complete their base rows with spin-up and
total-parity rows, derive the fixed signs from declared `(N,S_z)`, and delegate
rotate/fix/delete to the R2a `Restriction`. The shared
`assert_mapping_invariants` gate compares the projected `(S,H)` matrices, retained
rank, condition number, Ritz values, reference energy, and word bijection; at small
`n` it also compares the full mapped/fixed-sector spectrum against an independently
extracted dense block. These are implementation checks only: no R2 cost row or QR3
answer is accepted from an arm that fails them. The completed experiment is
`benchmarks/run_mapping_axis.py`, configured by `configs/mapping_axis.json` and
frozen in `reference_results/mapping_axis.json`; `check_mapping_axis.py` rebuilds
the record and independently enforces the numerical invariants, tier,
QWC-partition, QR3-arithmetic, and bias-floor contracts.

*Step 1 — invariance, as checks.* Construct the encoding change as a CNOT network,
verify it is Clifford through `clifford_tableau`, then assert: spectrum on the
sector, reference energy, `W`, `S_H`, `M`, `κ_S`, Ritz values, and the word-multiset
bijection. Failure stops the phase — this is Phase 13's discipline applied to
mappings.

*Registration/deviation note.* The original Step 2 registered `G(k)` and coverage
across protocol rungs. This closing PR executes only the fixed-QWC (`k=1`) mapping
axis and defers those two quantities to R3, where the complete `mapping × k` grid
belongs. This is an explicit post-registration scope change, not evidence for P5;
the record carries `deferred_to_r3` so the successor experiment cannot silently
drop them.

*Step 2 executed here:* weight distributions on the Hamiltonian, generator,
element-operator, and deduplicated word multisets; one fixed QWC grouping per arm;
`N_1q/N_2q/D_1q/D_2q`; fixed-shot projections; and an explicitly asymptotic
single-assignment `C_time(ε)`. P5 remains untested until R3.

*Pre-registered predictions and falsifiers.*

- **P1.** `W_JW = W_BK`, and `κ_S`, `M`, Ritz values identical to solver tolerance
  for the non-reduced arms. *Falsifier:* any difference — which indicts the
  implementation, not the hypothesis.
- **P2.** `w̄` on the Hamiltonian multiset falls under BK relative to JW, most
  visibly at larger `n`. *Falsifier:* no reduction at `n = 8, 12`, which would mean
  the asymptotic argument has no purchase at the sizes this project runs — itself a
  publishable negative for a chemistry-scale claim.
- **P3.** At QWC (`k = 1`) the mapping's effect appears in **single-qubit gate count
  and group count, not depth**: the rotation is one gate per non-identity axis
  whatever the weight, and the frozen record carries `gate_counts_per_sweep`
  (H₄: 5 184 `H`, 2 592 `S_DAG` at `k = 1`, so `N_1q = 7 776`) as the place it
  shows. *Falsifier:* a material `D_1q` difference at `k = 1` beyond the two
  layers a `Y` rotation needs, meaning the synthesizer is not emitting a minimal
  rotation layer.

  *Restated after a synthesis defect.* This prediction was originally written
  against `14 608 H` and `15 552 S`, and its falsifier said "not emitting a
  single rotation layer". Those figures were an artifact: stim's
  `from_stabilizers(...).inverse()` returns an arbitrary member of the coset of
  Cliffords that diagonalize a block, and `to_circuit("elimination")` then
  expands it unoptimized — nine gates for a one-qubit `Y` rotation that two
  realise. P3 would therefore have been falsified by tooling rather than by the
  encoding. `clifford_qc/measurement/block_synthesis.py` now picks the cheapest
  `Z`-preserving coset representative per output qubit and reduces maximal
  one-qubit runs to shortest words over a declared `{H, S, S_DAG}` set. The
  correction is not confined to the rotation layer — it lowers `CX` at every
  `k > 1` as well (H₄ `k = 4`: 3 688 → 3 277) — so both the v3 records and their
  frozen v2 projections were regenerated, and no cost number published before
  that regeneration is comparable with one published after it. Settings counts
  are unchanged at every rung (H₄ `913/647/238/64`), because the grouping rule
  never moved.
- **P4.** The weight advantage attenuates from the Hamiltonian multiset to the
  element-operator universe, because the latter is built from products `A_i†HA_j`
  and JW's Z-strings cancel structurally in products. *Falsifier:* equal ratios on
  both multisets — in which case Hamiltonian weight is a sufficient proxy and the
  extra bookkeeping can be dropped.
- **P5.** `G(k=n)` agrees between mappings within tie-break noise, and the mapping's
  `C_time` gap closes monotonically as `k → n`. *Falsifier:* a gap at `k = n` beyond
  the §6.2 bound, meaning either the coloring is not comparing isomorphic graphs or
  diagonalizer synthesis is the dominant effect.
- **P6.** The `+2q` arms beat their unreduced parents on every cost column, and by
  more than the `JW → BK` difference at fixed `n`. *Falsifier:* reduction worth less
  than the encoding change, which would invert the plan's advice on where to spend
  effort.

*The claim this phase may make.* Not "BK is shallower". Either "the mapping changes
measurement cost by `X%` at protocol `k` on device card `D`, while leaving the
subspace and `W` provably unchanged", or "it does not, at the sizes measured".

*Completed fixed-QWC result.* QR2 passes for every arm on H₄, BeH₂, equilibrium
H₂O CAS(8e,6o), and the open 2×2 Hubbard model. H₄, BeH₂, and Hubbard use the same
established largest-degree greedy; their `JW/parity/parity+2q/BK/BK+2q` setting
counts are `913/533/351/615/403`, `353/41/27/41/27`, and
`1406/798/457/907/478`. H₂O alone needs the scalable full-basis-seeded first-fit
cover and records `24334/17118/9908/18108/8759`; those counts are descriptive upper
bounds and are excluded from the cross-instance QWC verdict.

The corrected like-for-like QR3 result is negative: on matched-greedy QWC settings,
the maximum mapping spread is `13.074×` versus a minimum instance spread of
`3.983×`; on algorithm-independent mean word weight the corresponding factors are
`1.571×` and `1.489×`. Mapping spread is therefore not smaller on either independent
metric. The three fixed-shot device-card rows are not counted as corroboration:
QWC has `N_2q=D_2q=0`, so those times are derived projections of setting count and
one-qubit rotations. Accuracy-matched QR3 still abstains because only BeH₂ clears
the 1.6 mHa exact bias floor in all five arms. **That is no longer the case.** The
`h4_converged` bank clears the same floor at `0.766 mHa` on all five arms, so this
record's `qr3.accuracy_matched` now reads `eligible_for_cross_instance_comparison`
over `[h4_converged, beh2]`. Its prices remain asymptotic; R1's nonlinear
exact-oracle search was not approximated for this record, and at that tier the
second instance is deferred on resolution rather than accuracy (§5, Phase R3).

**R3 — the protocol axis and `k*`.** The `mapping × k` grid under the R1 cost model,
not a new protocol; `k*` as defined in §6.7. *Gate:* margins reported; regions, not
integers, wherever the margin sits inside the shot-search uncertainty.

*Implementation state.* The protocol axis is a library primitive:
`clifford_qc/measurement/block_commuting.py` owns the dyadic block-commuting
compatibility rule and its largest-conflict-degree greedy, and both R1 producers
(`run_clifford_hierarchy.py`, `run_exact_shot_search.py`) consume it rather than
carrying private copies. `tests/test_block_commuting.py` pins the packed
predicate against a letter oracle and pins the two endpoints the family
interpolates — `k = 1` is qubit-wise commutation, `k >= n` is full commutation —
so the claim that the hierarchy spans both protocols is tested rather than
asserted. The frozen hierarchy and shot-search records regenerate digit for
digit across the extraction, which is what makes it a refactor. The mapping arms
of R2b still group at fixed QWC; joining the two axes is R3's own work.

*The two axes are now joined, in two records.* `protocol_axis.json` carries the
structural half — `G(k)`, coverage, synthesis resources at uniform shots — and
`protocol_cost.json` carries the accuracy-matched half, running R1's exact-tier
search once per `(arm, k)` cell and pricing each confirmed crossing as an
interval rather than a point. Splitting them is deliberate: they sit at
different evidence tiers (`structural` against `exact`), they cover different
system sets (both against BeH₂ only), and they differ by two orders of magnitude
in cost, so folding the cheap structural grid into the expensive search would
make it unrunnable for the question it actually answers. What ties them together
is a gate rather than a convention — every cell of the cost record reproduces
the structural grid's setting count, and the producer refuses to write a record
where it does not.

*The gate, discharged.* Margins are reported on both sides of every crossing and
on every `k*`; and regions rather than integers is not a fallback here but the
uniform outcome — all thirty `k*` determinations are regions. The one thing this
phase does **not** deliver is a cross-instance accuracy-matched mapping verdict:
QR3 needs two priced instances, so the record abstains explicitly rather than
reporting BeH₂'s mapping spread as though it answered the question.

*Why the second instance is still missing, now that a qualifying bank exists.*
The obstacle was read as H₄'s bias floor, and that reading was incomplete. The
budget-8 bank misses the target because A-CASE was stopped at eight additions
while still lowering; carrying the same greedy on the same Hartree–Fock
reference to its own threshold reaches `M=15`, `W=7927` and `0.766 mHa`, which
clears `1.6 mHa` with a factor of two to spare and costs almost exactly the same
to measure — `913/533/351/615/405` settings at `k=1` against the frozen bank's
`913/533/351/615/403`. That bank ships as `h4_converged`, and at the
*asymptotic* tier it does what it was built for: `mapping_axis.json` now records
`eligible_for_cross_instance_comparison` where it recorded
`insufficient_eligible_instances`.

At the **exact** tier it is **right-censored** by a second gate, and one this
plan had not separated from the first. The nonlinear shot search resolves a crossing only
inside `SEARCH_ENDPOINTS`, and this bank's crossings do not land there. Its word
universe is `7926` against BeH₂'s `1814` on the full-width arms and `2047`
against `511` on the `+2q` arms; four times the words reconstructed from the
same shots is four times the pencil variance, which moves the confirmed
crossings from BeH₂'s `4096–16384` up to `16384–65536` — against a grid whose
last point *is* `65536`. A reduced-replica scoping probe left 12 of 20
single-assignment cells unresolved and put three of the eight that did confirm
on the final grid point. Extrapolated to the headline replica counts that
attempt costs about a day of four-core time and still returns mostly unpriced
cells.

So `protocol_cost.json` carries an explicit `cost_layer_scope`: the structural
grid's three banks are partitioned into the ones it prices and the ones it
defers, each deferral with its reason, and `check_protocol_cost.py` fails a
record where a system is merely absent. **The correction this forces is worth
stating plainly: clearing the bias floor is necessary for a price and is not
sufficient.** A bank must also be resolvable at the declared endpoint grid, and
that is a condition on `W`, which §6.2 says the linear encoding family cannot
move. Lifting it means endpoints above `65536`, which `exact_shot_search.json`
shares — a change to R1 and R3 together, not a scope change to R3.

**R3S — the screen that tests whether that change is necessary.** The deferral
above rests on a premise it never examines: that a wider grid is the only route
to a second priced instance. The QR3b record already carries the instrument that
checks it — a word-universe ceiling, and the admission
`screen_would_have_rejected_before_probe: true`, meaning the gate was evaluated
*after* the probe had spent all forty of its cells.
`run_priceability_screen.py` evaluates it first, over every declared candidate,
in deterministic double-precision arithmetic — dense eigensolves, reproducible
run to run on fixed BLAS threading, but floating-point and compared to tolerance
by the checker rather than exact.

The premise does not survive. The frozen selection rule runs the A-CASE greedy
to its own predicted-lowering threshold; that rule is accuracy-maximizing while
the exact-tier price is resolution-limited, and on LiH the two conflict badly.
The greedy spends four orders of magnitude of bias headroom — `0.370` mHa at
`M = 2` down to `0.0002` mHa at `M = 13` — to buy `5.4×` the word universe,
`1439 → 7740`. Stopping instead at the smallest prefix clearing the target with
a declared margin puts LiH at `M = 2`, bias `0.370` mHa, `W = 1439`: *below*
BeH₂'s `1814`, the one bank this repository has ever priced inside the grid. So
QR3b rejected a stopping rule and not an instance, and a second priceable
candidate is reachable with `SEARCH_ENDPOINTS` untouched.

*The margin has a reason, and the reason has a limit.* The shot search's pass
rule bounds replica RMSE, and RMSE combines bank bias with sampling scatter in
quadrature, so a bank sitting at the target has no allowance left for shot noise
at any endpoint. At margin `3` the bias takes `0.533` mHa, which is `(1/3)² =
11.1%` of the *MSE* budget, and the statistical *RMSE* allowance falls from
`1.600` to `sqrt(1.6² − 0.533²) = 1.5085` mHa — a `5.7%` reduction. Those are two
different fractions and the smaller one is not a share of a shot budget consumed.
What the argument does is motivate having a margin; what it does not do is pick
`3` out of `2` or `5`.

*So the margin factor is labelled declared, not preregistered.* This rule and the
first result it produces enter the repository in the same commit, which makes the
LiH admission exploratory evidence for the rule rather than a test of it, and the
record says so in `margin_factor_status`. Two things limit what that costs. Every
candidate carries a `margin_sensitivity` range re-derived from its own walked
rows: LiH is admitted for every margin from `1` to about `4.33`, and the three
rejected candidates stay rejected at every margin at or above `1`, so no verdict
in this record turns on the number. And the rule is frozen from this commit — the
preregistered use is the next candidate screened under it.

*Two things the screen is not.* It is not a price, and the ceiling is not a
necessary condition: it is an operational admission threshold calibrated on a
single priced bank, while coefficient magnitudes, grouping, estimator variance
and pencil conditioning all bear on whether a bank resolves — a rank-2 pencil may
condition differently from BeH₂'s rank-5. Candidates here are admitted or
rejected *under this declared screen*, and deciding the rest is what the 2+2
probe is for; this phase authorizes one rather than replacing it. And the margin
rule is not licence to pick a prefix that is cheap to measure, which is the
cost-direction selection QR3b's own gate forbids: it is a function of the
accuracy target alone, evaluated on the source-side bias the linear encoding
family leaves invariant, and the record carries the per-arm bias agreement at the
chosen prefix so the checker confirms the choice was encoding-blind instead of
taking the declaration on trust.

*Result on the other four candidates.* `h4_converged` is rejected under both
rules and stays deferred: its full-width arms pass the ceiling at `M = 3` and its
bias never reaches the margin anywhere in the frozen ordering — `0.766` mHa at
`M = 15` against an admissible `0.533`. H₂O CAS(8e,6o) and the 2×2 Hubbard model
fail the same ceiling, at `143116` and `5536` intrinsic words. BeH₂ is admitted,
and admitted at `M = 3` rather than `M = 5` — the same bank at `1223` words
instead of `1814`, which is a cheaper repricing of the instance already priced,
not a new one. The binding-arm rule is what carries `h4_converged`: its two `+2q`
arms sit at `2047`, one word under the gate, so a screen reading any single
reduced arm would have admitted a bank the frozen grid has already failed to
resolve.

**R4 — contextual subspace as comparator, then preconditioner.** Arms, at matched
accuracy target and matched candidate family: full QSE, CS-QSE, A-CASE, CS + A-CASE.

**R4a was preregistered without an outcome, then executed once.**
`benchmarks/configs/r4a_contextual_interaction.json` freezes the BeH₂/JW bank,
the four ordered arms, the reference-conditioned stabilizer constructor, its
canonical coefficient/code tie-break, the fixed-qubit ladder, the structural
bias/word-universe gate, and the conditional exact-tier sampling protocol.
`benchmarks/check_r4a_preregistration.py` validates that declaration without
selecting a contextual rung or running the structural or sampled experiment.
That commit authorized one later structural execution only. The separately
committed result in `benchmarks/reference_results/r4a_contextual_screen.json`
now records that execution, and `benchmarks/check_r4a_contextual_screen.py`
regenerates and gates it.

**The structural result is negative, so R4a stops without sampling.** No rung in
the frozen one-through-seven-qubit ladder clears both gates for all four arms.
Full QSE clears the `0.533` mHa bias margin at `0.0033` mHa but exceeds the
`2048`-word ceiling with `14350` words. Standalone ACASE clears both gates at
`0.0695` mHa and `1223` words. The contextual arms clear the word ceiling from
rung two onward but miss even the original `1.6` mHa accuracy target: their
smallest observed bias floors are `5.345` mHa for CS-QSE and `5.899` mHa for
CS+ACASE. Therefore `selected_contextual_rung` is null, sampled execution stays
unauthorized, and QR5 remains undetermined. Full QSE's ceiling failure is an
operational screen rejection, not evidence that its finite-cost estimate is
infinite.

*Report the bias floor, not only the compression.* The contextual restriction is an
approximation whose error is not variationally controlled by the restricted solve; a
rung where the restriction's own floor exceeds the accuracy target cannot be
compared to an unrestricted arm on cost, because it never reaches the target. Every
CS arm reports the restricted-space exact energy against the same exact reference
used elsewhere on that rung, and the qubits removed. An arm that cannot reach `ε`
reports `C(ε) = ∞` and its floor.

*The interaction question, made measurable.* The test compares the joint gain against
the two **standalone** gains, each measured against the same full-QSE baseline `C₀`:

```
r_CS    = C₀ / C_CS            (contextual restriction alone)
r_A     = C₀ / C_ACASE         (adaptive selection alone)
r_joint = C₀ / C_CS+ACASE      (both)

Δ = log r_joint − log r_CS − log r_A
```

with the shot-search uncertainty propagated into `Δ`. The four arms this phase already
runs supply all three ratios, so nothing extra is measured — but the marginals must be
the standalone ones. Chaining the *conditional* gain instead
(`r_joint = r_CS · C_CS/C_CS+ACASE`) is an algebraic identity that telescopes, so its
"deviation from the product" is zero by construction and classifies nothing. The
conditional gain `r_joint/r_CS` is still worth reporting — it is A-CASE's marginal
value *given* CS — and the test is equivalently whether it differs from the standalone
`r_A`.

Four pre-registered outcomes, in decreasing order of interest:

| outcome | signature | what follows |
|---|---|---|
| **complementary** | `Δ > 0` beyond uncertainty (super-multiplicative) | the two compressions attack different structure; CS-preconditioned A-CASE is worth building |
| **multiplicative** | `Δ ≈ 0` | the gains compose but do not reinforce; build it only if the engineering is cheap |
| **redundant** | `r_joint ≈ max(r_CS, r_A)` | CS removes what A-CASE would have pruned; report it and do not build the preconditioner |
| **antagonistic** | `r_joint < max(r_CS, r_A)` | restriction removes directions adaptive selection needed; the interesting negative, and it belongs in the paper |

The redundancy boundary is stated on the ratios rather than on `Δ` because `Δ ≈ 0` and
`r_joint ≈ max` are different statements whenever one marginal is near 1, and it is the
second that means "one mechanism did all the work".

*Gate before any solver change.* Complementarity must appear in `C(ε)`, not only in
`M` or `W`. A drop in `M` that leaves the accuracy-matched cost flat is exactly the
reading §6 exists to block — the ladder has already produced one such case (§7).

*Every arm passes the screen before it is sampled.* R3S made the failure mode
concrete: the exact-tier price is resolution-limited, and the full-QSE baseline
`C₀` is the widest of the four arms, so it is the one most likely to censor at
the frozen grid — while `Δ` needs all three ratios finite. So R4a declares, per
arm and before any shot is spent: the stopping rule (the margin rule R3S froze,
so that "matched candidate family" means matched *rule*, not matched `M`), the
`(bias, binding W)` pair from `run_priceability_screen.py`, and the arm's
admission under the declared ceiling. A censored arm does not report
`C(ε) = ∞` — that label is reserved for a bias floor above the target — it
reports `right_censored` with its last confirmed failing endpoint, and `Δ` is
then recorded as **undetermined**, with `r_CS` and `r_A` given as one-sided
bounds where the censoring direction allows. That fifth outcome is declared here
so it cannot later be reclassified as one of the four in the table.

**One primitive serves R2 and R4.** BK/parity change-of-encoding, `Z₂` tapering, and
contextual-subspace restriction are the same two-step object: a Clifford rotation,
then fixing a set of commuting stabilizer qubits to `±1`.

| operation | Clifford part | fixing part |
|---|---|---|
| JW → BK / parity | CNOT network of the encoding change | none |
| BK/parity two-qubit reduction | same | fix the two symmetry qubits to `±1` |
| `Z₂` symmetry tapering | Clifford mapping each symmetry generator to a single `Z` | fix those qubits to the reference's eigenvalue |
| contextual-subspace restriction | Clifford rotations of the noncontextual stabilizers | fix the stabilizer qubits |

So both phases share `clifford_qc/subspace/restriction.py` — **shipped** — exposing a
`Restriction` carrying `(clifford, fixed_qubits, signs)` that transports Hamiltonian,
reference, generator pool, and observables together through
`Restriction.transport`, returning a `RestrictedProblem` that also reports per-generator
sector leakage. R4a's shipped `subspace/contextual.py` adds the frozen deterministic
selection and compilation boundary, while `project_contextual_problem` records the
non-identity Hamiltonian Hilbert–Schmidt fraction removed by an artificial contextual
stabilizer, invariant to scalar energy shifts;
it does not weaken exact `Restriction.transport`. `CliffordMap.conjugate`
(`bridges/stim_bridge.py`) provides the word
action; the module adds the fixing step and the bookkeeping that keeps the four objects
consistent. The three oracle checks are in `tests/test_restriction.py`:
`⟨HF_B|H_B|HF_B⟩ = ⟨HF_JW|H_JW|HF_JW⟩`, spectrum equality against the dense sector
block, and word-multiset bijection under a pure encoding change.

Two contracts the implementation fixes, both of which are the silent-failure mode this
class of code has:

- **A state is checked into its sector, never rescaled into it.** The input is first
  required to be Hermitian with unit trace. For an in-sector density multivector the
  `W` and `W·Z_q` terms merge under the fix, so the restricted trace returns to 1 on
  its own; `Restriction.state` therefore asserts that rather than normalizing,
  because a shortfall is evidence the declared signs are wrong.
- **Commuting is required only where it is meant.** The Hamiltonian and the symmetry
  generators transport with `require_commuting=True` and raise on any anticommuting
  term; candidate generators transport without it and are projected term-wise, which
  is the §3.5C rule that an operator moving the state to an orthogonal sector vanishes.
  A generator annihilated this way is reported through `annihilated_indices`, not
  dropped silently.

`restricted_sector_operators` transports `(N, S_z)` through the same restriction, which
is the first of the two choices the hidden-cost gate below demands.

**The hidden cost these phases must price.** The package identifies the
computational basis with the occupation-number basis in several places that are
correct **only under Jordan–Wigner**: `fermion.py` `total_number_op`/`total_sz_op`
build `n_j = (I − Z_j)/2` directly and `subspace/symmetry.py` `sector_operators`
consumes them, so `sector_leakage`, `reference_sector_leakage`,
`infer_reference_sector`, and `subspace_sector_certificate` are JW-specific;
`backends/sector_statevector.py` groups by X-mask over occupation strings; and
`subspace/qsci.py` and `subspace/selected_ci.py` read bitstrings as determinants.
Under BK or parity these are wrong by construction, and wrong in the quiet way —
they return numbers. Phase 7's Kitaev incident (§7) records what that failure mode
costs. R2 is therefore gated on one of two choices, declared per arm in the record:
either the sector layer is transported through the `Restriction` (the number
operator's image is still diagonal, so this is mechanical but must be tested), or
the mapping arm runs with the sector filter **off** and says so. No mapping arm runs
with a JW sector filter silently applied to non-JW operators.
