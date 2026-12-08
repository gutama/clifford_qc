> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 13. Execution order

**Reviewed follow-up priority (2026-10-14).** §2.6's maintenance gates B1–B5 are
complete. The active-support blade check, convention-tested contractions and shared-pool
import cleanup (GA-1, GA-2, B6) are implemented. GA-3's executable fixtures now validate
§3.6(iv)'s boundary without a determinant-reference transport engine. Phase 17's
MORE-ADAPT breadth comparison is complete with a VALID twelve-cell record.
The Phase 15 certifying-basis allocation follow-up has run once as Q18-S3 and reads
`CLOSED` on its declared Krylov scope (item 19k). Its fully commuting successor,
Q18-S4, has run once and reads `NONE` on the four 8-qubit banks (item 19m). Preserve the existing
result/declaration history and all go/no-go decisions below. That outcome
authorizes no further run of any frozen campaign and changes no phase fraction.

Track A must not wait for Tracks B or C. Within each track the order is dependency-forced;
between tracks, R1 is cheap and its result can reorder Track B's protocol conclusions, so it
comes early.

**Immediate order, after the R3 environment migration.** Step 13b did not price:
it left the exact tier with one priced instance, and the binding constraint moved
from grid fit to the `2+2` probe's confirmation power. R3c therefore froze the
headline 30+100 protocol — the target instrument, not another resized scope
probe — in a result-free commit, and then ran it: thirty-eight of the same forty
cells price, and the exact tier has its second instance. Restoring the record gates also exposed that
PR #73's two records were stamped on the older 3.11 / NumPy 2.4.6 stack while
the other ten use 3.12 / 2.5.2. That split is now repaired by a genuine rebuild,
with the old and new record identities connected by
`migrations/r3_environment_3_12.json`: R3S keeps the same verdicts, while R3b
moves from 30/40 to 29/40 resolved cells without changing its rejection, zero
grid-fit failures, or one ceiling cell. So (1) R3c has been executed exactly
once under its frozen 3.12 / 2.5.2 environment, and its producer, record and
checker have landed; (2) Phase 13's deterministic X-rank invariant now ships
and Q10 passes on the current construction matrix; (3) Phase 14a's public compiled
measurement-plan boundary now ships without a sampled record, and Phase 14b's frozen
QWC-versus-fully-commuting comparison has since executed once against it, which
closes Track B's step 9 and answers Q9 on that bank. R4a's
exact-tier blocker is lifted on its own terms — R3c supplied the
second priced instance — and its gate is restated below, because "QR5 answered"
was circular: R4a's four arms are what measure QR5. (4) G1 has since been built
and measured against that opening, and its result retires G2 and G3 rather than
scheduling them: filters A–D reproduce the existing post-encoding filters
exactly, filter E has content on the Majorana pool §3.5 specifies and none on the
excitation pool the mapping records use, and at the matched degree cap the two
pools reach the identical determinant set. Track G therefore has no open step
either. **R4a's declared structural execution has now run, and it stops.** No
contextual rung admits all four arms under the frozen bias and word-universe
gates: the full-QSE control misses only the word ceiling, standalone ACASE passes,
and both contextual arms miss the accuracy gate. The derived selection is null,
sampled execution remains unauthorized, R4b is unscheduled, and QR5 is
undetermined. **The remaining declared QR3 resolution experiment, R3d, has now
run and remains indeterminate.** Its seven midpoint cells narrow four of five
parent intervals; the BeH2 midpoint is environment-marginal and therefore
non-informative. The resulting mapping-support minimum (`2.1906x`) does not
strictly exceed the instance-support maximum (`3.9998x`). That failed positive
separation is not a negative result: the targeted design did not refine all 187
cells entering the global extrema and cannot reselect them after the draw.
Paper A's submission stays schedulable and blocks nothing.

**Paper A — the one item outside the tracks.** Its software, data, go/no-go decisions,
and manuscript are complete (§9.6, §9.6.1) but it is not submitted. Nothing below
depends on it, and it depends on nothing below, so submission is schedulable at any
time; it may now cite P1/P2 as companion work.

**Housekeeping — done.** `paper_dacase/` is the P2 source tree. P1's sixteen
published text/data/table sources from `67ea0dd` are restored byte-for-byte under
`paper_acase/`; `SOURCE_SNAPSHOT.json` records every historical blob,
and `check_snapshot.py` plus the restored `check_manuscript.py` gate provenance and
manuscript structure. The four PDF figures are generated outputs and may carry
different PDF metadata under a newer Matplotlib, while their historical blob ids,
scientific inputs, and staleness checks remain recorded.

**Track A — Paper B critical path.** Steps 1–8 are built and have been read
(§5, Phases 8–12). Their result led to the completed PRD programme: at matched
budget, preconditioned residual Davidson is the accuracy engine, while A-CASE and
selected CI are controls rather than the minimum-error method. The order is retained
because it is also the dependency order for re-running or extending any of it.

1. QSCI contracts and exact sampled-subspace restriction (Phase 8A–8D).
2. QSCI on the ladder, including a raw spin-system arm (8E).
3. Excitation-closure and selected-CI controls (Phase 9).
4. QSCI configuration generators and dressed families (10A–10B).
5. Span/principal-angle diagnostics (Phase 9 diagnostic, gating 10D).
6. The Haar packet tier as a staged hybrid arm (10C).
7. Overlap-targeted scoring and ordering ablations (Phase 11).
8. The complete Track A ladder; reposition Paper B (Phase 12).

**PRD/WISE architecture — completed.** The orthogonal-residual regression,
Davidson shift sweep, packet-cost preflight, matched A-CASE study, and frozen exact
and finite-shot suites are complete (Phase PRD). Their positive exact and negative
finite-shot results are the premise for the measurement-first resource work below,
not another open accuracy phase.

**Track B — measurement.**

9. Explicit X-rank invariant (Phase 13), the compiled-plan boundary (Phase 14a),
   and the frozen QWC-versus-fully-commuting comparison (Phase 14b) are all done.
   Step 9 is closed, and every Track B step declared before Phase 19 is closed
   with it; Q9 is answered on the preregistered BeH2/JW bank and nowhere wider.
9b. Phase 19's clique cover was added after step 9 closed and does not reopen it.
   Its deterministic fixed-functional compilation, lowered resources and §3.6
   invariant tests, result-free preregistration, producer and independent checker
   now ship. The one frozen sampled comparison ran (`VALID`) and its record is
   committed separately; its shot decisions are per instance. It remains
   scoped to a fixed-coefficient Hamiltonian-energy estimand, not Phase 14b's matrix-element word bank
   (§5, Phase 19, lever 1).

**Resource accounting** (interleaves with Track B; R1 first).

10. R1 — cost model on the frozen banks. **Done:** structural, asymptotic, and
    exact-oracle nonlinear shot-search layers ship; v2 regenerates exactly under
    `logical-alltoall`, and QR1/QR4 are answered on H₄ and BeH₂.
11. R2a — restriction primitive and invariance checks. **Shipped**
    (`clifford_qc/subspace/restriction.py`, `tests/test_restriction.py`): the
    `Restriction`/`RestrictedProblem` transport, the three oracle checks, and
    `restricted_sector_operators`. The R2b mapping foundation now consumes this
    primitive. The completed R2b record applies it across every declared mapping
    rung. *Gate:* QR2 passes on every rung; no cost numbers are published from a run
    whose invariants failed.
12. R2b — mapping measurements on H₄, BeH₂, H₂O CAS(8e,6o), Hubbard.
    **Done:** the raw-pool producer, pinned configuration and H₂O input, stamped
    record, regenerating checker, and four-system QWC/device ledger ship. QR2 passes;
    corrected like-for-like QR3 is negative on both independent metrics, while the
    accuracy-matched comparison abstains because only BeH₂ clears its bias floor.
13. R3 — the explicitly deferred `mapping × k`, coverage, and `k*` regions under
    three device cards. **Structural layer shipped**
    (`run_protocol_axis.py`, `reference_results/protocol_axis.json`,
    `check_protocol_axis.py`): `G(k)` and coverage are recorded on H₄, the
    converged H₄ bank and BeH₂ across `k ∈ {1,2,4,8}` for all five mapping
    arms, discharging R2b's `deferred_to_r3`. The `k=1` column reproduces every
    frozen R2b setting count, which is the condition that makes the grid an
    extension of that record.
    **Accuracy-matched layer shipped** (`run_protocol_cost.py`,
    `reference_results/protocol_cost.json`, `check_protocol_cost.py`): R1's
    exact-tier nonlinear shot search runs once per `(arm, k)` cell, and each
    confirmed crossing becomes a `C_time(ε)` *interval* — `(C(fail), C(pass)]`,
    widened one grid step on any side R1 flagged environment-marginal — from
    which `k*` is read as the set of rungs reaching the smallest upper bound.
    BeH₂ only, and the cost layer now declares its own scope rather than
    inheriting the structural one: `cost_layer_scope` partitions the structural
    grid's three banks into what it prices and what it defers, with a reason on
    each deferral, and the checker fails a record where a system is merely
    absent. `h4` is unpriced because its 3.019 mHa bank bias exceeds the target
    on every arm; `h4_converged` is right-censored at the frozen `65536` search ceiling, while
    `further_search: deferred` records the separate decision not to extend
    `SEARCH_ENDPOINTS`. Every priced cell reproduces the
    structural grid's setting count, which is what makes this the cost layer of
    that grid.

    *Result.* **All thirty `k*` determinations — three cards × two estimators ×
    five arms — are regions, not integers.** The endpoint grid never separates
    the rungs on this instance, which is §6.7's rule firing rather than an
    evasion of it: `logical-alltoall` admits the whole ladder on full-width
    arms, `ion-like` narrows to `k ∈ {1,2}`, and `superconducting-like` loses
    `k = 8` on the three full-width arms to its fidelity floor (minimum setting
    fidelity `0.299`–`0.357` against `0.5`) while the `+2q` arms clear `k = 6`
    at `0.513`. The point argmins move around inside those regions — `k = 4`
    under `logical-alltoall` single assignment, `k = 1` or `2` elsewhere — which
    is exactly the integer §6.7 forbids publishing.

    *The defect this phase recorded is now fixed.* Both `run_protocol_axis.py`
    and `run_mapping_axis.py` took their exact sector reference from
    `ground_state(..., k=1)`, whose `method='auto'` selects ARPACK and returns a
    different last bit in every process — a `5e-14` Ha spread, measured, which
    lands as `1e-10` mHa on a residue of order `1`. Both now take
    `method='dense'`, as `run_protocol_cost.py` already did. The regeneration
    that the second priced instance required made the change free, which is why
    it happened here rather than in a phase of its own: rebuilding both records
    moved exactly the two energy-difference fields and nothing else, and their
    `exact_sector_energy` values now agree with each other bit for bit instead
    of each carrying its own draw.

    One expectation recorded here did **not** survive the fix. It said the same
    change would let both older records tighten their `error_millihartree`
    tolerance; it does not. ARPACK was one contributor to the drift, and
    `check_mapping_axis.py` documents another the fix does not touch — a
    measured `1.5e-10` mHa spread between `OMP_NUM_THREADS=1` and `=8`, which
    the default `atol=1e-10` sits directly on top of. The `(1e-10, 1e-8)`
    tolerance therefore stays, now with the right reason attached to it.

    *Result on P5.* Its first clause survives on the full-width arms and its
    monotonicity clause does not survive at all. The `JW/parity/BK` spread in
    `G(k)` falls from `1.713×` at `k=1` to `1.048×` at `k=8` on H₄, and from
    `8.610×` to `1.071×` on BeH₂ — `G(k=n)` does agree between mappings within
    tie-break noise. But the closing is not monotone: BeH₂ touches `1.000×` at
    `k=2` and `k=4` before rising to `1.071×`, and on H₄ the two `+2q` arms
    narrow to `1.054×` at `k=4` and then *widen* to `1.181×` at `k=6`, the
    largest spread of any rung except `k=1`. A reduced arm measures a narrower
    register, so its `k=n` is a different problem; the record compares only arms
    of equal measured width, and `tests/test_protocol_axis.py` pins the
    counter-example so it cannot be refactored away.
13a. R3S — the priceability screen, before spending another probe. **Done**
    (`run_priceability_screen.py`, `reference_results/priceability_screen.json`,
    `check_priceability_screen.py`): every declared candidate is walked along its
    frozen greedy ordering and gated on two structural quantities — bias against
    the accuracy target with a declared margin, and the binding word universe
    against the ceiling QR3b calibrated. Nothing is sampled, and the margin
    factor is labelled `declared_here_not_preregistered` because it arrives with
    its first result; each candidate's `margin_sensitivity` records the range of
    margins over which its verdict is unchanged. The walk's early exit rests on
    two monotonicities the checker re-derives per candidate rather than
    assuming: bias non-increasing along the prefix (a Ritz value cannot rise
    as the span grows) and `W` non-decreasing (a longer prefix adds
    matrix-element pairs and removes none). *Result:* LiH is admissible at
    `M = 2`, `W = 1439`, under BeH₂'s `1814`; `h4_converged`, H₂O and Hubbard are
    rejected on the ceiling — all under this declared screen, which ranks
    candidates for probe spending rather than establishing which instances are
    priceable. *Gate:* the screen authorizes or withholds a probe and prices
    nothing — `check_priceability_screen.py` fails a record carrying any cost
    field. *Next:* step 13b.
13b. R3b — the LiH `margin_stop` probe. **Done, mixed.**
    *Preregistration first, in its own commit*
    (`benchmarks/configs/r3b_margin_stop_probe.json`,
    `check_r3b_preregistration.py`): the bank, gates and seed roots landed before
    any sampling, which is what lets this record call its rule preregistered
    where R3S could not — the margin rule itself keeps R3S's
    `declared_here_not_preregistered` label, and this is its first preregistered
    *use*. The checker re-runs that rule over the frozen QR3b ordering and
    requires it to select exactly the declared prefix, so a prefix chosen for
    cheapness fails before a shot is spent.
    *The run* (`run_r3b_margin_stop_probe.py`,
    `reference_results/r3b_margin_stop_probe.json`,
    `check_r3b_margin_stop_probe.py`): the frozen QR3b `2+2` scoping probe on
    LiH CAS(4e,4o) at `M = 2`, labels `I` and `E(6,7<-2,3)`, bias `0.370` mHa,
    binding `W = 1439`, under QR3b's grid, estimators and block sizes unchanged,
    so the two records differ in the bank and nothing else. Three minutes on four
    workers against QR3b's 150 CI-minutes.

    *Result: the bank is rejected and no full run is authorized.* The record
    originally resolved 30 of 40 cells under Python 3.11 / NumPy 2.4.6. Its
    genuine target-environment redraw resolves 29 of 40 under Python 3.12 /
    NumPy 2.5.2; the preregistered gate needs all 40 to resolve strictly before
    `65536`. Both draws therefore leave the exact tier with one priced instance.

    *What changed is the failure mode, and that is the finding.*
    `not_bracketed_within_search_grid`, the failure the word-universe ceiling is
    a proxy for, accounted for 15 of QR3b's 22 unresolved cells and **none** of
    R3b's; the passing endpoints fell about two grid steps, modal `65536 →
    16384`. The historical draw had nine unconfirmed exploratory crossings and
    one nonmonotone confirmation; the target-environment redraw has eleven
    unconfirmed exploratory crossings. Both have one cell bracketing only at
    the last grid point. Those are the probe's replica count and its headroom,
    not `W`. So the ceiling is corroborated on
    what it actually predicts, and the binding constraint has moved from the grid
    to the instrument. The record's verdict is
    `corroborated_on_grid_fit_headroom_marginal`, and the split behind it is
    labelled `post_hoc_diagnostic_not_preregistered`: the preregistration
    declared a corroborate/falsify binary and the drawn cells showed it conflates
    two mechanisms. The preregistered gate, its inputs and its rejection are
    untouched by that relabelling.

    *Not licensed by this result.* A probe re-sized after seeing which cells
    failed — that is the move preregistration exists to prevent, and re-sizing
    needs its own declaration. A wider `SEARCH_ENDPOINTS` — the grid was never
    the binding constraint here. And no `30+100` run on this bank is authorized
    *by R3b*. R3c below is a new, result-free declaration motivated by the
    explicitly post-hoc failure-mode split; it does not turn R3b's rejection into
    a pass or upgrade that probe's evidence.
13c. R3c — the LiH `margin_stop` headline cost run. **Done; second instance priced, QR3 indeterminate.**
    `benchmarks/configs/r3c_lih_full_cost.json` and
    `check_r3c_preregistration.py` freeze the exact R3b bank, all five mapping
    arms, `k ∈ {1,2,4,8}`, both estimators, the unchanged `64…65536` grid,
    30 exploratory plus 100 confirmatory replicas, the zero-failure and one-sided
    95% bootstrap-RMSE rule, fresh disjoint seed roots, and the three existing
    device-card hashes. The execution environment is also frozen at Python 3.12,
    NumPy 2.5.2, SciPy 1.18.0 and Stim 1.16.0, because seed roots do not define
    the same stream across NumPy releases. The claim boundary is tenseless: this
    config carries no sampled result, and a later record is limited to those
    frozen choices.

    This is not a re-sized scope probe. R3b's 2+2 instrument answered its own
    preregistered gate negatively and remains immutable; its labelled post-hoc
    diagnosis motivates testing the target 30+100 instrument directly. That
    config independently authorized the one full run discharged below while
    preserving the earlier `full_run_authorized: false` finding as a fact about R3b.

    *Gate, discharged.* The producer, sampled record and result checker landed
    after the preregistration and the run was executed once under the frozen
    stack. `run_r3c_lih_full_cost.py` refuses before a shot is drawn: it re-runs
    the result-free checker over the config it is about to consume, binds that
    config's bytes to the digest the migration manifest froze, refuses a stack
    other than the frozen one, refuses a pilot record that has stopped rejecting
    the bank, and refuses a first priced instance drawn by another instrument.
    Thirty-eight of forty cells supply a confirmed finite interval and two —
    `parity` k=4 and `bk` k=2, both single-assignment — stay right-censored on
    unconfirmed exploratory crossings; censoring is not infinite cost and the
    record licenses no wider grid. `check_r3c_lih_full_cost.py` imports
    `check_protocol_cost`'s per-cell rules rather than restating them, so the
    crossing, bracket, rank-stability and `k*` contracts that gate BeH2 gate
    these cells too, and it runs in the `sampled-records` matrix. Each cell either supplies a confirmed finite interval or remains
    right-censored at `65536`; censoring is not infinite cost and does not
    license a wider grid. QR3 is re-derived only if the record supplies a second
    priced instance.
13d. R3d — targeted within-grid QR3 resolution. **Done, indeterminate.**
    `benchmarks/configs/r3d_qr3_refinement.json` and
    `check_r3d_preregistration.py` bind the immutable R3c and BeH2 cost records,
    their exact sampler implementations, execution stack, and device cards.
    They freeze the five cells supporting R3c's widest mapping and narrowest
    instance point estimates, and every geometric midpoint strictly inside each
    inherited conservative interval: seven new endpoint cells total, with no
    endpoint above `65536`. Each receives the target 30 exploratory plus 100
    confirmatory replicas under fresh, disjoint streams.

    The support selection is explicitly post-R3c but prospective with respect to
    every R3d draw. Parent endpoint decisions are read-only. A non-marginal R3d
    failure may raise an inherited lower endpoint and a non-marginal pass may
    lower its upper endpoint; an endpoint in the frozen 10% environment-marginal
    band is reported but cannot tighten either side. Missing evidence,
    nonmonotonicity, or an invalid interval forces
    `indeterminate_after_refinement`.

    The decisive readout is asymmetric. R3d reports a positive QR3 direction on
    the preregistered supports only when the refined mapping-spread lower bound is
    strictly greater than the refined instance-spread upper bound. Every other
    outcome remains indeterminate. Because the design targets point-support cells
    rather than all 187 cells entering the global extrema, it cannot establish a
    negative QR3 direction or reselect new extrema after the draw.

    The one authorized 30+100 execution reports every frozen midpoint. LiH/JW
    `k=4` passes at `32768`, narrowing to `(16384,32768]`; LiH parity and BK
    `k=4` fail at `2048` and pass at `8192`, narrowing both to `(2048,8192]`;
    LiH parity `k=2` fails at `2048`, narrowing to `(2048,4096]`. BeH2 parity
    `k=2` returns a `1.702140` mHa UCB at `8192`, inside the frozen 10% marginal
    band, so its `(4096,16384]` interval stays unchanged. The refined mapping
    minimum is `2.1906417x`, below the instance maximum `3.9997993x`; therefore
    the licensed readout is `indeterminate_after_refinement` and no negative
    or mapping-wide QR3 claim follows. The regenerating checker and manual
    sampled CI row cover the sealed record.
14. R4a — contextual-subspace comparator arms with bias floors. **Done at the
    structural gate, negative.** The one authorized structural execution finds no
    rung where all four arms clear both gates. Full QSE has `0.0033` mHa bias but
    `14350` nonidentity words; standalone ACASE passes at `0.0695` mHa and `1223`
    words; CS-QSE and CS+ACASE reach best bias floors of `5.345` and `5.899` mHa.
    `selected_contextual_rung` is therefore null. No sampled execution, finite-cost
    ratios, or interaction `Δ` is authorized, and QR5 remains undetermined. The
    full-QSE word-ceiling failure is an operational screen rejection, not an
    infinite-cost claim.
15. R4b — CS-preconditioned A-CASE, built only on a complementary QR5. This is the
    step QR5 genuinely gates, and it already said so.

**Track G — structural restriction before encoding** (§3.5). Independent of Track A;
it shares the `Restriction` primitive with R2a, so it starts no earlier than step 11.

16. G1 — the preconditioner and its per-filter marginals. **Done.** Both gates
    pass: A–D reproduce the existing Pauli-side filters with an empty symmetric
    difference on every pool and instance, and E's marginal is reported
    separately. The stop condition was written for the case where E removes
    nothing; what happened is narrower and needed the second pool to see. E
    removes `522` of `549` on the Majorana pool §3.5 specifies and `0` on the
    excitation pool the mapping records use, and at the matched cap the two
    pools reach the identical determinant set — so the chain reconstructs R2b's
    pool rather than restricting it.
17. G2 — **retired, not scheduled.** It exists to give JW and BK the same
    physical operator domain, and step 16 measured that domain to be the pool
    R2b already maps. Rerunning the mapping producer on it would reproduce the
    frozen record, so QG2's falsifier holds by construction. Recorded as the
    weaker discharge it is: the confound is absent on this family, which is not
    a claim about a family the excitation builder does not exhaust.
18. G3 — **retired with G2**, and for the same reason: identical pools span
    identical directions, so the `raw → GA` arrow is zero before any cost is
    measured. That is QG3's own falsifier reached structurally instead of by
    spending the decomposition, and it is reported rather than suppressed.

Two orderings were defensible and the choice was deliberate. G1 before R2b gives the
cleaner mapping experiment (§5, Phase G2) at the cost of delaying R2. R2b first
gets the mapping result out on the raw pool and treats the G pool as a later
refinement. **The plan took the second**, because R1's exact-tier gate was already
the binding constraint on R2 and G1's own falsifier might retire the G track
entirely; spending the mapping experiment's schedule on an unbuilt preconditioner
would have been betting the near-term result on the more speculative branch.

*That ordering is now settled by its own outcome, and it was the right one.* G1
did not retire the track on the falsifier as written, but it retired G2 and G3 on
something the first ordering could not have shown: the two pools coincide. Had G1
run first, the "cleaner mapping experiment" it was supposed to buy would have been
the same experiment R2b already ran, and the schedule spent reaching it would have
bought a duplicate record.

**Track C — longer horizon.**

19. Second moments, time-evolved inputs, mapping breadth, and embedding (Phases 15–18) after
    the successor-manuscript result is known.
19a. Phase 16B's decision programme — **done, `CONDITIONAL`; the backend is not
    authorized.** Three result-free preregistrations, each gated before its
    producer ran, give `CONDITIONAL` (v1, incumbent censored on TFIM), `GO` (v2,
    per-word pricing on `h4_chain`) and `CONDITIONAL` (v3, the incumbent priced
    with its own QWC and fully commuting grouping). Under the least favourable
    scheme only `h4_chain_075` keeps a `≥10×` modelled-shot advantage. The one
    permitted estimator-variance refinement is sized and left unspent (§5,
    Phase 16). No 16B step is scheduled. Phase 16's open work was 16A, which
    this result does not touch (step 19c).
19b. Phase 18's fragment-solver callback — **done.** One `FragmentSolver`
    contract returns energy plus spin-orbital one- and two-particle density
    matrices. QSCI, selected CI and the hybrid implement it, beside a sector-FCI
    reference. Each solver's RDMs recover its own energy from the integrals,
    and that closes Phase 18 (§5). The embedding loop stays outside the
    package by design.
19c. Phase 16A's time-evolved QSCI input — **shipped; its comparison ran
    once and reads `NO_GO`.** `time_evolved_state` gives exact-propagation
    (`oracle`) and validated Trotter-circuit (`implementable`) sampling inputs,
    and `sample_state_inputs` pools several times into one QSCI subspace (§5,
    Phase 16). The deciding comparison is Q15: pooled Trotter-circuit
    time-evolved QSCI against sample-independent iterated selected CI of the
    same size. H₂O CAS(8e,6o) and BeH₂ are required, and H₄ is a diagnostic.
    Its result-free declaration, now at revision 1,
    (`PHASE16A_PREREGISTRATION.md`, `configs/phase16a_te_qsci.json`,
    `check_phase16a_preregistration.py`) landed first. The producer
    (`run_phase16a_te_qsci.py`) and result checker (`check_phase16a_te_qsci.py`)
    followed, and the one declared run came last
    (`reference_results/phase16a_te_qsci.json`). Both required instances are
    FAIL: the sample reaches `1.6e-3` Ha only where iterated selected CI of the
    same size already does, and on H₂O the selection does better. The input
    stays as a validated sampling input. The preregistration permits no
    follow-up, so any further time-evolved QSCI comparison is a new
    declaration.
19d. Phase 15's H² support/cost preflight — **done, `FULL`.** The
    count-free declaration (`PHASE15_PREFLIGHT_PREREGISTRATION.md`,
    `configs/phase15_h2_preflight.json`, `check_phase15_preregistration.py`)
    comes first, as PLAN permits the preflight to run ahead of the Phase 2M
    storage gate. The producer (`run_phase15_h2_preflight.py`) and result
    checker (`check_phase15_h2_preflight.py`) follow it, tested only on the
    undeclared Hubbard dimer. The one declared run came last
    (`reference_results/phase15_h2_preflight.json`). All five banks are
    eligible. On H₂O, the decisive bank, the word universe grows 6.07 times
    against a limit of 10, and the bank holds 8.0% of the storage anchor.
    Next is the `SecondMomentBank` itself, built for the retained block and
    validated on the five banks against a dense residual oracle.
19e. Phase 15's `SecondMomentBank` — **done, exact.** It reuses the bank's
    projected-observable rows for `H * H` and gives true Ritz residual norms and
    energy variances. `run_second_moment_validation.py` validates it on the
    five licensed banks against matrix-free dense residuals
    (`reference_results/second_moment_validation.json`). Finite-shot estimation
    of the block remains, together with measured convergence reporting. The
    exact reporting interface ships in 19g and exact folded roots in 19l below.
19f. Phase 15's variance extrapolation — **executed once, `CONDITIONAL`.**
    The declaration (`PHASE15_EXTRAPOLATION_PREREGISTRATION.md`, revision 1)
    fixed the window, the halving bar and the Temple-regime domain before any
    prefix variance existed. The record
    (`reference_results/phase15_variance_extrapolation.json`) improves on H₄
    and H₂O and worsens on converged H₄ and BeH₂, and every deterministic
    check holds. The rule may ship as a diagnostic named for those two banks,
    never as an estimator; `variance_extrapolation_diagnostic` now exposes it
    from existing prefix residuals, without changing the record or the rule.
19g. Phase 15's exact convergence report — **shipped, opt-in.** It attaches
    true residuals and numerical-resolution status to a fixed solve or the
    final retained adaptive block. Ground-state evidence needs a separate
    spectral reference, and the original stopping policy remains. The
    correctness evidence is `tests/test_convergence.py`, not a new benchmark
    verdict. At that milestone, measured implementation was absent and Phase 15 remained partial
    at 50%.
19h. Phase 15's measured-residual cost preflight — **executed once,
    `INVALID`.** The ratio-free declaration
    (`PHASE15_MEASURED_RESIDUAL_PREREGISTRATION.md`,
    `configs/phase15_measured_residual_preflight.json`,
    `check_phase15_measured_residual_preregistration.py`) fixes the
    estimator, its linearization, the grouping protocols and the tenfold bar
    before any residual functional or grouping of a combined universe exists.
    The producer (`run_phase15_measured_residual_preflight.py`) and result
    checker (`check_phase15_measured_residual_preflight.py`) follow it, tested
    only on the undeclared Hubbard dimer. The producer refuses to form a
    second-moment row unless the gate passes, and the checker re-derives every
    ratio, status and the verdict independently and rebuilds every bank. The
    one declared run (`reference_results/phase15_measured_residual_preflight.json`)
    reads INVALID: Hubbard 2×2's finite-difference check failed at its frozen
    step. No status is read, so the finite-shot estimator is neither licensed
    nor closed. The preregistration permits no follow-up, and deciding it
    needs a new declaration.
19i. Phase 15's Q18-S1 successor — **executed once, post-hoc `NONE` under
    uniform QWC only.** Its separate declaration, producer, record and independent
    checker preserve the original five-bank question and tenfold bar, replace the
    single-step derivative check with fixed Richardson validation, and pass every
    deterministic check. All banks are PROHIBITIVE. The predecessor remains INVALID.
    Integer oracle allocation charges an unperformed pilot and shot floors as a
    diagnostic, with no estimator licence. A practical pilot experiment needs its
    own declaration and sampled validation; it is not executed here.
19j. Phase 15's Q18-S2 certifying-basis screen — **executed once, `UNREACHED`.**
    Q18-S1's oracle diagnostic left Hubbard 2×2 as the one bank under the
    tenfold bar, but its frozen basis certifies nothing about the ground
    state. Before any pilot experiment, a declaration
    (`PHASE15_CERTIFYING_SCREEN_DECLARATION.md`, `63efd69`) asked whether
    any prefix of the two committed Hubbard 2×2 trajectories certifies the
    ground state (`E + σ < E₁`) and could then pass under any allocation. The
    record (`45e8ec3`) finds no certifying prefix with a resolved variance.
    Even at `M = 25`, with an energy error of `0.025 t`, `σ = 0.48 t` exceeds
    `E₁ − E = 0.27 t`. The exact `M = 26` prefix certifies but its `σ²` is
    rounding, so it is unpriced by declaration. No pilot allocation experiment
    is authorized on these prefixes. Certifying bases outside the screen exist:
    the ladder's Krylov basis has `σ = 0.086 t`. Pricing one needs a new
    declaration.
19k. Phase 15's Q18-S3 certifying Krylov basis, then allocation — **executed
    once, `CLOSED`.** The post-hoc declaration (`PHASE15_CERTIFYING_KRYLOV_DECLARATION.md`,
    `886afa7`) took every prefix of the ladder's fixed Krylov sequence on Hubbard
    2×2. It established `σ²` by three routes, admitted only rank-stable prefixes,
    validated both functionals at eighty digits, and froze a seeded pilot-allocation
    stage behind an `OPEN` oracle verdict. The record (`7e26f70`) finds one
    certifying, rank-stable prefix, `M = 7`, with Neyman ratios near 1,700, so the
    pilot stage did not run. The practical-allocation follow-up closes negative on
    that scope only; at that stage, Phase 15 remained partial at 50%.
19l. Phase 15's exact folded-spectrum roots — **shipped, exact.**
    `FoldedSpectrum` projects `(H − ω)²` as `K − 2ωH + ω²S` and gives folded
    roots, refined Ritz vectors, two inclusion intervals per root and a
    monotone variance minimization. The record
    (`reference_results/folded_spectrum_validation.json`) validates every
    refined Ritz root of the five licensed banks against dense statevectors,
    and every interval holds an exact sector level. Refinement lowers the
    molecular ground residuals by 0.4–2.1%. Interior levels are isolated only
    on the converged-H₄ and BeH₂ bases. On Hubbard 2×2, the minimization trades
    the Ritz energy `−9.239 t` for `−8.788 t`, beside an excited level, so a
    smaller residual is not ground-state evidence there. No finite-shot or
    device claim; the measured block remains, and at that stage, Phase 15 remained partial at 50%.
19m. Phase 15's Q18-S4, the measured block under fully commuting grouping —
    **executed once, `NONE`.** The post-hoc declaration
    (`PHASE15_FC_RESIDUAL_DECLARATION.md`, `c1b0289`) keeps Q18-S1's estimator,
    validator, statistic and bar, and prices both sides under single-assignment
    fully commuting settings on the four 8-qubit banks. The record (`ab66c72`)
    finds every bank PROHIBITIVE: the greedy reads 12.3–26.7, the isotropic cover
    14.6–117,681. So no finite-shot second-moment estimator is built, and the
    uniform single-assignment block closes negative at both grouping endpoints on
    these banks. A disclosed metadata-only correction (`e1653ac`) adds the
    record's v1 evidence declaration. At that stage, Phase 15 remained partial at 50%.
19n. Phase 15's runtime Phase 2M coefficient-storage gate — **shipped.**
    Every `SecondMomentBank` preflights its fixed block before forming `H²`,
    using analytic support bounds and a finite
    coefficient budget. Convergence and refinement use only `result.indices`.
    Rejected blocks retain dense or matrix-free residual oracles. This adds
    no experiment, peak-memory guarantee, finite-shot licence or overall
    Phase 2M pass; at that stage, Phase 15 remained partial at 50%.
20. The dedicated MORE-ADAPT breadth comparison and exact CEO pool comparison
    are complete and read (§5, Phase 17). Mixed multi-root target outcomes remain
    explicit; no finite-shot or universal resource advantage follows.
21. The excited-state track, after the certificate question of §7.4 has an answer. Note
    that §3.5B's transformation-character parameter is what keeps this track reachable
    from Track G; a G1 that hard-codes `[A,Q]=0` would close it.

Each phase ships the project's standard triple: a `run_*.py` producer, a stamped
`reference_results/*.json` record with an explicit `schema` string, and a `check_*.py` that
regenerates and compares it — plus its `REPRODUCING.md` entry and its evidence labels.

**Preregistration is a property of the commit history, not of the word.** A gate,
threshold, margin, or stopping rule is preregistered with respect to a result only
if the commit that declares it precedes the commit that first reports a result
under it. R3S could not meet that — its config and its first verdicts entered
together — and its record carries `margin_factor_status:
declared_here_not_preregistered`, with the checker refusing an upgrade. That is the
template: a declared-not-preregistered parameter is labelled as such in the record
and the docs, ships with a sensitivity range showing whether any verdict turns on
it, and is frozen from that commit so the *next* use is the preregistered one.
Producers that consume a preregistration read it from the config that owns it
rather than redeclaring it, as `candidate_specs()` does.

**A claim boundary bounds the artifact it sits in, so a record does not inherit a
preregistration's.** Most producers here copy `config["claim_boundary"]` into the
record and should: the config's sentence is a statement about the phase, true of
both files. A preregistration-only config is the exception. Its boundary says no
sampling has been performed — true of the commit that landed it, false of the
record that ran the probe — and R3b's record inherited it, so a file reporting a
rejection over forty sampled cells opened by denying that any cell was sampled.
The fix is not to edit the config, which is the one thing landing it first exists
to prevent: the record states its own boundary and quotes the config's under
`preregistration.config_claim_boundary_at_landing`, where it stays true of what it
describes, and `check_r3b_margin_stop_probe.py` fails a record that inherits a
boundary asserting nothing was sampled while `scoping_probe.executed` is true.
The forward fix is R3c's preregistration, which states its boundary tenselessly
from the start — "this config carries no sampled result" and "a later record may
report" rather than "no sampling has been performed" — so its record can inherit
the boundary without contradicting the sampling it reports.

**A preregistration's clauses must be jointly satisfiable, and its gate checks
that.** Phase 16B's v3 config froze a continuity rule (the `ungrouped` scheme
must reproduce v2's qualifying ordering) beside a per-arm setting model that
prices `rt_hermitian`'s `d(k)` at `m · G_H` settings under every scheme,
`ungrouped` included. Under that model no run could satisfy the rule for
`rt_hermitian`, and the conflict was detectable before anything ran. The record
reports the rule as failed and carries `protocol_conformance: deviating`, and
`check_phase16b_v3_feasibility.py` derives that from the comparisons rather
than from the record's own flag. It is not reread into agreement. The forward
rule is that a result-free gate evaluates its frozen cross-checks against the
same config's cost model and decision rule. A clause the config itself makes
unreachable is a defect of the declaration, and has to be caught before the
result that exposes it.

**The record gates run in three cost-aware tiers.** The `test` job and the
deterministic `structural-records` matrix run on every pull request, push to
`main`, and manual dispatch. The latter covers `check_mapping_axis`,
`check_protocol_axis`, `check_priceability_screen`, the R3 environment-migration
lineage gate, and both result-free preregistration checkers. The replica-drawing
`sampled-records` matrix runs only
on explicit dispatch because it costs roughly ten runner-hours. A PR that changes
a sampled producer, config or record names the dispatch run against its exact
head before merge; a result-free structural preregistration does not spend that
matrix. This restores automatic claim and lineage protection without silently
turning every rebase into a full benchmark campaign.

Each value gate installs from its own named record stamp. That is not a majority
resolution: the manual `environment-consistency` job still requires every record
to agree, and it is green only because both PR #73 records were genuinely rebuilt
under the common stack. `check_r3_environment_migration.py` separately preserves
their historical identities and the R3c evidence boundary.
