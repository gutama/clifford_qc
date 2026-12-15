> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 12. Manuscript positioning

**Publication state (8 December 2026).** The public preprints include P1
(A-CASE, 2608.00560), P2 (DA-CASE, 2608.08739) and P3 (the software paper,
2609.23059, with v2 prepared as a replacement), discussed in §1.2, and the
weighted measurement and rank-aware precision paper
([arXiv:2611.39733](https://arxiv.org/abs/2611.39733), `paper_weighted_precision/`).
Paper A (§9, `paper/`) is written, drift-checked, and unsubmitted. The
residual-packet compactness manuscript (`paper_compactness/`) and the
calibrated finite-shot subspace estimation methods paper
([`paper_calibrated_subspace/`](../../paper_calibrated_subspace/README.md),
backed by the preregistered four-bank mixed-input study in
`docs/restart/MIXED_CHANNEL.md`) are drafts.

**The rule that now governs every positioning statement below.** A new manuscript
must state what it adds *on top of P1, P2 and P3*, and on top of any other
manuscript from this repository that is posted before it, not merely what it adds
on top of the external literature. The three claims most at risk of accidental
self-duplication are word-bank reduction, setting-count reduction, and
covariance-aware allocation — all already reported in P2 (§1.2(1)–(2)).

1. **Paper B is one paper: the certified finite-shot confrontation with QSCI and
   classical selected CI at accuracy-matched cost** (decided 8 December 2026). A
   QSCI comparison alone is insufficient once the hybrid dresses determinants,
   and a comparison at exact or idealized shots no longer answers the forward
   claim of §1.2(3).
   - *Question.* Does the compactness of operator-generated subspaces survive
     finite-shot energy accuracy once every measured arm passes through the same
     certified pipeline and is compared with QSCI and classical selected CI at
     matched accuracy?
   - *Arms.* The Phase 12 ladder (reference and exact-sector results; fixed QSE
     and Krylov; ADAPT-VQE and A-CASE; QSCI; excitation-closure and selected-CI
     controls; QSCI × dressed A-CASE; QSCI × Haar-stage × dressed A-CASE), plus
     preconditioned residual Davidson, which the PRD suite made the accuracy
     engine (§5, Phase PRD).
   - *Measurement.* Every measured arm uses the restart pipeline: calibrated
     product readout with finite calibration uncertainty
     ([calibrated readout](../restart/CALIBRATED_READOUT.md)); independent
     pilot, validation and endpoint stages with frozen directions
     ([frozen directions](../restart/FROZEN_DIRECTIONS.md)); direction rescue by
     paired contrasts ([contrasts](../restart/DIRECTION_CONTRASTS.md)); and
     coefficient splitting under a declared gate-bias envelope
     ([bias-aware splitting](../restart/BIAS_AWARE_SPLITTING.md)). Sampled QSCI
     reports its sampling shots, and classical arms report classical cost; the
     Phase 12 rule computes Pareto frontiers only within one evidence category.
   - *Endpoint.* The cost at which each arm's certified interval meets a
     declared accuracy target, or a bounded statement that it does not within
     the budget grid. Coverage alone is not the endpoint: in the rescue screen
     every endpoint covered its frozen quotient, but median widths were about
     0.71–5.43 Ha, and at 1.0–1.4 million shots no arm reached 1.6 mHa of the
     bank root in more than 4 of 16 families. In the later hybrid screen the
     best arm reached it in 7 of 32 BeH₂ families.
   - *Before a declaration.* (a) Connect the Phase 12 producer to
     `acquire_readout_ritz`; it does not call the restart pipeline today.
     (b) Measure the usual practice on the same seeds — variance-optimal
     splitting, point-estimate readout calibration, Gaussian intervals and a
     direction chosen on the same data — and report how often it misses and how
     much narrower it is. (c) Report shots to the accuracy target, or a bounded
     extrapolation, rather than coverage at one budget. (d) Add one noise model
     beyond the depolarizing gate envelope and product readout, or a small
     hardware run. (e) Include at least one bank on which published
     coefficient-splitting results can be compared directly.
   - *On failure.* Report the frontier that survives. If QSCI or classical
     selected CI dominate chemistry, narrow A-CASE's claim (Phase 12); if no arm
     reaches the target at any feasible budget, that is the answer to the
     forward claim and is reported as such.
   - *Not claimed.* Chemical-accuracy certification from interval coverage,
     hardware performance, or quantum advantage.
2. **Paper A's novelty is certification, not generic measurement efficiency.** CEO-ADAPT
   constrains the pool-design claim; a benchmark can follow Track A.
3. **Ancilla-free A-CASE is a resource-boundary statement, not a zero-T-count statement.**
4. **Configuration Haar packets are an opt-in coarse basis with a measured trade-off**, not a
   universal wavelet advantage.
5. **Orbital basis is a recorded parameter.** The repository contains a negative result
   against standardizing wavelet orbitals.
6. **BK-trap claims are excluded** unless independent mapping and gradient invariants
   reproduce them.
7. **FLDC is positioning only.**
8. **Mapping-invariant claims must be labelled as such.** The subspace-level resource claims
   are invariant by construction across the linear encoding family (§6.2); only the
   measurement-compilation layer is mapping-dependent, and only it may carry an empirical
   mapping claim.
9. **Geometric algebra specifies admissibility; Pauli checks implement it.** §3.5
   describes a conceptual contract and the G1 benchmark, not a structural stage
   invoked by the shipped solvers or pipeline. Filters A–D reproduce existing
   restrictions; E's marginal is pool-dependent and zero on the excitation pool
   used by the mapping and cost records. G2–G3 are retired because the pools
   coincide at the matched cap. Claims are limited to G1's per-filter structural
   results (§1.2(5), §14); they establish neither a resource saving nor a smaller
   Hilbert space.
