# `clifford_qc` research plan — WISE–A-CASE (PRD)

This page is the index of the research plan: the question the project asks,
where it stands, which manuscripts exist and what comes next. The detailed plan
lives in [`docs/plan/`](docs/plan/), one file per section. Section numbers are
global and unchanged from the single-file plan this page replaced on
8 December 2026, so a citation such as `PLAN.md §4.4` or "Phase 17 of `PLAN.md`"
resolves through the [section map](#section-map). For the package itself, start
with the [README](README.md) and the [documentation guide](docs/README.md); for
the current measurement work, the [restart roadmap](docs/restart/README.md).

## The question

The project's scientific identity:

> **Do low-energy states of correlated molecular and materials Hamiltonians have
> a compact adaptive representation in Clifford-algebra operator-response
> subspaces — and can that subspace be diagonalized reliably from globally
> shared, finite-shot Pauli measurements with explicit certificates?**

and the comparison that decides whether it is worth publishing:

> **Can sampled determinant subspaces, operator-response dressing, and
> support-pruned multiresolution packets produce a compact, resource-honest
> eigensolver that adds something classical selected CI does not already give?**

**Naming and current architecture.** The current programme is
**WISE–A-CASE (PRD)**: *Word-Reusing, Inference-Stabilized A-CASE* is the
measurement-and-inference architecture, while preconditioned residual Davidson
(PRD) is the default accuracy and basis-growth engine established by the completed
PRD-CASE suite. A-CASE remains the operator-response span, shared-word bank, and
matched comparator; it is no longer presented as the strongest accuracy engine.
DA-CASE is the published name of the dyadic measurement hierarchy (§1.2), and
historical source identifiers and record labels are not renamed in place.

The method is A-CASE, never "ACSE", which in quantum chemistry is the
anti-Hermitian contracted Schrödinger equation. Terminology, the division of
labour between geometric algebra and Pauli checks, and the scope boundary are in
[§1](docs/plan/01-scope.md).

## Where things stand (8 December 2026)

- **Numbered phases.** All twenty numbered phases (0–19) are complete on their
  declared scopes; adjunct phases are tracked separately
  ([status](#status-at-a-glance)).
- **Accuracy.** At matched budget, preconditioned residual Davidson is the
  accuracy engine and A-CASE and selected CI are controls. Exact compactness is
  positive; complete-bank QWC finite-shot energy accuracy is negative
  ([§5, Phase PRD](docs/plan/05a-phases-0-14.md#phase-prd--preconditioned-residual-davidson-and-wise-split--done)).
- **Measurement and inference.** Since 24 October 2026 the work has run as the
  [restart programme](docs/restart/README.md), one declaration per question:
  interval coverage, adaptive and rank-aware stopping, weighted and noise-gated
  planning, calibrated readout, frozen directions, paired-contrast direction
  rescue and bias-aware coefficient splitting. In the BeH₂ rescue screen
  ([hybrid validation and endpoint splits](docs/restart/BIAS_AWARE_SPLITTING.md#hybrid-validation-and-endpoint-splits),
  PR #206), all 192 endpoints cover their selected direction's frozen
  quotient. The three split arms never kept the roughly 50 mHa BeH₂ joint
  direction (0/32 families, against 6/32 with assigned coefficients). Even so,
  the best arm reaches 1.6 mHa of the bank root in only 7 of 32 BeH₂ families,
  and the earlier [rescue screen](docs/restart/BIAS_AWARE_SPLITTING.md#with-direction-rescue)
  recorded median interval widths of about 0.71–5.43 Ha.
- **Stretched H₂O.** The [matched-budget baseline screen](docs/restart/H2O_NAIVE_BASELINE.md)
  found a 96.98 mHa median error in raw pilot direction selection. The current
  endpoint reduced median error on those fixed directions from 114.03 mHa
  with uniform QWC to 16.53 mHa. Each pilot produced a single candidate.
  A [two-stage pilot follow-up](docs/restart/H2O_DIRECTION_PILOT.md) lowered
  median selection error from 92.38 mHa under uniform allocation to 69.87 mHa
  with direction targeting (22/32 paired wins, sign-test p = 0.050). Its
  declared equal-weight combination of the two stages limits both targeted
  arms: on the same draws, an exploratory shot-weighted combination gives a
  12.68 mHa median. The half-pilot portfolio meets the declared criterion for a
  contrast screen, now reported below. The preregistered
  [pooled-pilot screen](docs/restart/H2O_POOLED_PILOT.md) confirmed this on
  fresh seeds at 1,000,000 shots per arm. Shot-weighted, direction-targeted
  pooling lowered median selection error from 92.65 to 13.43 mHa and median
  held-out bank error from 92.46 to 23.34 mHa (32/32 each). Endpoint error
  (14.32 mHa) is comparable to selection error. Removing the dense 2,048-word
  cap with an exact degree-1-reduced sparse/matrix-free Jacobi-PCG solver, a
  preregistered [scalable-splitting endpoint screen](docs/restart/H2O_SPLIT_ENDPOINT.md)
  (32 fresh families, 1,000,000 shots/arm, stage-one-only covariance) showed
  that the existing default ridge (`0.001`) overfits rank-deficient 186-shot
  covariances (14.44 vs. 14.05 mHa assigned, 34.8× observed/predicted variance
  inflation), whereas regularized splitting (`ridge = 0.10`) cut median
  absolute held-out endpoint error by 57.5% to **5.97 mHa** (23/32 paired wins,
  sign-test p = 0.020, 5.53× implied endpoint shot efficiency; outcome
  `adopt_regularized`) and lowered median bank error to 12.96 mHa (vs. 12.84 mHa
  shared pilot selection error). A subsequent [pooled covariance and contrast
  study](docs/restart/H2O_POOLED_CONTRAST.md) lowered median variance
  underprediction from 2.67× to 1.43× at fixed counts. The independent
  half-pilot rule failed its selection test (0 wins, 1 loss, 31 ties).
  At 16M ideal shots the pooled control reached 1.6 mHa of the bank root
  in 8/8 families, with median bank error 0.78 mHa. At 4M shots with simulated gate
  errors, even perfect readout correction left a median +9.45 mHa
  population shift in the control. [Calibrated gate mitigation](docs/restart/H2O_GATE_MITIGATION.md)
  reduced median absolute frozen-direction bias with fitted readout from
  9.29 to 0.68 mHa at 1.081× shot variance. All eight 4M-shot estimates
  still missed the bank threshold. The [fresh pilot comparison](docs/restart/H2O_GATE_TRANSFER.md)
  found 4/8 and 2/8 selection wins for gate correction at 4M and 16M.
  At 16M, endpoint-only gate mitigation left 1.95 mHa population bias
  with stable heterogeneous rates and 4.13 mHa with 20% upward drift.
  [Spatial refresh](docs/restart/H2O_SPATIAL_REFRESH.md) reduced these
  biases to 0.36 and 0.50 mHa. It missed the paired improvement criterion
  with falling rates (4/8) and the bank accuracy target in two channels.
  [Endpoint allocation and refits](docs/restart/H2O_ENDPOINT_VARIANCE.md)
  reduced conditional shot variance by 16.2–16.3% at 16M shots on eight
  fresh pilots and patterns. The bank criterion still failed (3/8 in
  each channel). The [basis and sector comparison](docs/restart/H2O_BASIS_CONSTRAINTS.md)
  reduced graph endpoint variance by about 81% on these same families
  using equality within the three-alpha, three-beta sector. Stable shot SE
  reached 1.16 mHa. The 6/8 bank accuracy requirement still failed.
  [Fresh fixed-spin pilots](docs/restart/SECTOR_PILOT.md) improved selection
  in all 24 pairs across water, H₄ and LiH. The projected water policy
  reached 5/8, 7/8 and 6/8 bank hits. Adjacent protection exceeded the
  variance limit. [Explicit preparation leakage](docs/restart/DIAGONAL_BUDGET.md)
  confirmed diagonal protection on mixtures. At fixed cost, moving 3.92M
  pilot shots to the endpoint lowered loss on water and H₄ at 0% and 0.1%
  leakage. No smaller pilot passed at every level. [Independent confirmation](docs/restart/ORDINARY_SEQUENCE.md)
  supports 3.92M on water and H₄ and retains 7.84M on LiH. The ordinary
  estimator remains preferred. Repeated calibration reads helped at 1%
  loss but missed the joint low-loss test. [Fresh water confirmation](docs/restart/WATER_PLANNER.md)
  supports forward planning at the 3.92M pilot. It reduced median paired
  shot variance by 12.3–12.5% and met the accuracy floor in all channels,
  including calibration mismatch. Hit counts did not consistently improve.
  [Correlated readout and spectator faults](docs/restart/WATER_CROSSTALK.md)
  preserved lower shot variance. Gate crosstalk missed the accuracy floor
  by one hit in the stable channel. Readout correlation increased bias
  and reversed the loss advantage. [Joint assignment and spectator probes](docs/restart/WATER_JOINT.md)
  restored the precision and accuracy criteria in all four cases on
  fresh families at 16M shots. [Mixed inputs and hidden readout graphs](docs/restart/MIXED_CHANNEL.md)
  reached the 1.6 mHa RMS target at 6–12M on four banks with twirled ZZ.
  Randomized readout was competitive. Next measure mask-gate costs and
  interval transfer across hardware calibration epochs.
- **Closed lines.** The residual-packet line closed on 23 October 2026
  ([campaign log](docs/plan/00-log-2026-10.md)); G2–G3 are retired on G1's
  result; stabilizer-seeded residual ADAPT is a negative-result section of
  Paper A.

## Manuscripts

| | Manuscript | State | Source | Plan |
|---|---|---|---|---|
| P1 | Adaptive operator-generated subspaces for effective many-body Hamiltonians, [arXiv:2608.00560](https://arxiv.org/abs/2608.00560) | public | [`paper_acase/`](paper_acase/README.md) | §1.2 |
| P2 | DA-CASE: reusable measurements for adaptive quantum subspaces, [arXiv:2608.08739](https://arxiv.org/abs/2608.08739) | public; revision 2 in the tree | [`paper_dacase/`](paper_dacase/README.md) | §1.2 |
| P3 | clifford_qc: A Python Toolkit for Quantum Simulation, [arXiv:2609.23059](https://arxiv.org/abs/2609.23059) | public; v2 prepared as a replacement | [`paper_architecture/`](paper_architecture/README.md) | §1.2 |
| Paper A | Confidence-certified, measurement-efficient operator selection for ADAPT-VQE | written and drift-checked; not submitted | [`paper/`](paper/README.md) | §9 |
| — | How compact is a compact subspace? (residual packets) | draft | [`paper_compactness/`](paper_compactness/README.md) | §12 |
| — | Variance-weighted measurement planning and rank-aware adaptive precision for quantum subspace eigensolvers, [arXiv:2611.39733](https://arxiv.org/abs/2611.39733) | public | [`paper_weighted_precision/`](paper_weighted_precision/README.md) | §12 |
| — | Calibrated finite-shot energy estimation in molecular subspaces | draft | [`paper_calibrated_subspace/`](paper_calibrated_subspace/README.md) | §12 |
| — | Adaptive, noise-aware measurement design for quantum subspace energies | draft | [`paper_adaptive_measurement/`](paper_adaptive_measurement/README.md) | §12 |
| Paper B | Certified finite-shot confrontation with QSCI and classical selected CI | planned | — | §12, item 1 |

What the public preprints report is prior art for the project's own later
claims: a new manuscript may extend or contradict them but may not re-claim them
([§1.2](docs/plan/01-scope.md#12-public-preprints--what-is-already-reported)).

## Paper B

"Paper B" names the A-CASE/QSCI manuscript line. P1 and P2 are its public
outputs, and the label now means the next paper in that line. As decided on
8 December 2026, it is **one paper**. Every measured arm of the Phase 12 ladder,
plus preconditioned residual Davidson, passes through the restart programme's
certified finite-shot pipeline (calibrated readout, independent pilot,
validation and endpoint stages, direction rescue and bias-aware splitting). The
arms are then compared with QSCI and classical selected CI at accuracy-matched
cost, with Pareto frontiers computed only inside one evidence category.

It answers the forward claim of §1.2(3): P1 reported compactness in exact
arithmetic, and the open question is whether that compactness survives
finite-shot energy accuracy. Before its declaration the plan requires five
things: the Phase 12 producer connected to the readout pipeline; the usual
uncorrected practice measured on the same seeds; shots to the accuracy target
rather than coverage at one budget; one noise model beyond the depolarizing gate
envelope, or a small hardware run; and a bank on which published
coefficient-splitting results can be compared. If QSCI or selected CI dominate,
or no arm reaches the target at a feasible budget, that is the result. The full
specification is [§12, item 1](docs/plan/12-manuscripts.md).

This is not the retired "Paper B — stabilizer-seeded residual ADAPT" of the old
Paper A plan (§9).

## Status at a glance

<!-- PHASE-STATUS-SUMMARY:START -->
| numbered phase scope | lifecycle | implementation |
|---|---|---:|
| Phases 0--14 | complete | 15 / 15 |
| Phase 15: Second-moment bank | complete | 100% |
| Phase 16: Time-evolved inputs | complete | 100% |
| Phase 17: Mapping validation and breadth | complete | 100% |
| Phase 18: Embedding boundary | complete | 100% |
| Phase 19: Anticommuting-clique partitioning | complete | 100% |

Strict complete-phase score: **20 / 20 = 100.00%**.
Progress-weighted score: **20.00 / 20 = 100.00%**.
Retired and conditional adjunct phases are tracked separately and do not change this denominator. Source: `PHASE_STATUS.json`; validate with `python benchmarks/check_phase_status.py`.
<!-- PHASE-STATUS-SUMMARY:END -->

The machine-readable block above reports implementation progress only. The detailed
ledger below preserves scientific outcomes, evidence boundaries, retired work, and
conditional phases.

| phase | subject | status |
|---|---|---|
| — | **arXiv:2608.00560** — A-CASE, operator-generated subspaces | **public arXiv preprint** (§1.2) |
| — | **arXiv:2608.08739** — DA-CASE, reusable measurements | **public arXiv preprint** (§1.2) |
| — | **arXiv:2609.23059** — the software and its evidence (P3) | **public arXiv preprint** (§1.2); v2 is prepared as a replacement |
| — | **Paper B** — certified finite-shot confrontation with QSCI and classical selected CI | **planned** (§12, item 1); the Phase 12 producer is not yet connected to the readout pipeline |
| A0–A5 | Paper A: exact research layer, measurement/confidence layer, scaling and layering, stabilizer initialization, chemistry | **done**; the manuscript is written and checked (§9.6.1), and is the one manuscript not yet submitted |
| 0–7 | exterior layer, subspace solver, bank, adaptive growth, finite-shot certification, lattice models, sector backend, validation ladder | **done** |
| 4R | pooled reconstruction and rank selection | **done**, off by default |
| 8–12 | QSCI baseline, selected-CI controls, hybrid, overlap/multiresolution selection, Paper B ladder | **done and read**; the result motivated the PRD programme below |
| PRD | orthogonal-residual regression, Davidson/preconditioned expansion, packet pricing, matched A-CASE, exact and finite-shot suites | **done and read**; exact compactness is positive, complete-bank QWC finite-shot energy accuracy is negative |
| 13 | parity/X-rank invariant | **done**; one shared GF(2) implementation is tested across every declared spin-conserving JW construction path before grouping |
| 14 | fully commuting grouping | **done on the frozen BeH₂/JW comparison** — the public compiled-plan API, exact joint sampler, preregistered finite-sample record, covariance audit, and device-card costing ship; Q9 is positive within the declared one-bank oracle boundary |
| 15 | second-moment bank | **complete** on declared scope; exact blocks and roots remain, and bounded sampled S/H/K, simultaneous finite-shot convergence and folded-direction spectral inclusion now ship on TFIM2/TFIM3/Hubbard dimer. Historical Q18 successor cost failures remain unchanged. See `docs/restart/PHASE15_16_COMPLETION.md` |
| 16 | time-evolved inputs | **complete** on declared scope; 16A QSCI inputs ship with their unchanged NO_GO result. The explicitly truncated 16B alternative now ships with support/work, norm, fidelity, energy and conditioning budgets and sampled integration. The old CONDITIONAL result still does not authorize a circuit-native backend. See `docs/restart/PHASE15_16_COMPLETION.md` |
| 17 | mapping validation and breadth | **complete (100%)**; mapping invariance and exact CEO comparisons ship, and the dedicated twelve-cell MORE-ADAPT/native multi-root A-CASE comparison has a VALID independently replayed record; mixed target outcomes limit the scientific claim (§5, Phase 17) |
| 18 | embedding boundary | **done**; the versioned effective-Hamiltonian schema ships in `models/effective.py`, and the common fragment-solver callback returning energy and one- and two-particle density matrices ships in `subspace/fragment.py`, implemented by QSCI, selected CI, the hybrid, and a sector-FCI reference. The embedding loop itself stays outside the package |
| 19 | anticommuting-clique (spin-factor) partitioning | **complete (100%)**; the fixed Hartree–Fock energy comparison ran once and is recorded VALID, with independent sampled-result checking. Its instance/card outcomes are in §5. Lever 2 remains outside the numbered deliverables and unbuilt; exact reference-preserving projection is ruled out for genuine multi-word cliques on computational determinants (§3.6(iv)) |
| G1 | GA structural preconditioner: Majorana pool and filters A–E | **done**; both gates pass and QG1's falsifier does not fire, but E's content is pool-dependent — `522` of `549` removed on the §3.5 Majorana pool, `0` on the excitation pool the mapping records use |
| G2–G3 | mapping-invariance test on the restricted pool, PRD/WISE integration with a cost decomposition | **retired by G1's own result**; the G1-admissible pool reconstructs the pool R2b already builds, so QG2's falsifier holds by construction rather than by measurement (§5, Phase G2) |
| R1 | hardware-aware cost model and pooled-estimator ledger | **done**; asymptotic and exact-oracle nonlinear shot-search tiers are recorded |
| R2a | shared restriction primitive (`subspace/restriction.py`) | **shipped and consumed by the completed R2b record** |
| R2b | raw-pool mapping axis | **done, negative QR3 result** — QR2 passes, but mapping spread is not smaller than instance spread on either independent fixed-QWC metric |
| R3 | protocol axis and accuracy-matched cost regions | **done**; the structural and exact-tier records ship, and `protocol_cost.json` abstains on QR3 because H4-converged is right-censored at the frozen endpoint ceiling. That abstention stands as a statement about that record; R3S opened the route to a second priced instance without widening the grid, and R3c walked it |
| QR3b | chemically independent LiH exact-tier extension preflight | **done, negative scope decision** *for the intrinsic-stop bank* (`M = 13`, `W = 7740`); the bias gate passes, but 21/40 cells are unresolved and 9 more resolve only at the frozen ceiling, so no full run is authorized on that bank. The screened `M = 2` bank is a separate candidate — R3b |
| R3S | priceability screen — which candidates a declared screen admits for a probe | **done, positive**; under a stopping rule that reserves the accuracy target for shot noise, LiH is admissible at a two-generator prefix (`W = 1439` against BeH₂'s `1814`), so QR3b rejected the greedy's stopping point rather than the instance |
| R3b | LiH `margin_stop` probe — the QR3b 2+2 preflight re-run on the bank R3S admitted | **done, mixed**; the target-environment redraw rejects the bank (29/40 cells resolve, versus 30/40 in the historical 3.11 draw; the gate needs 40), so that probe authorized no full run and left the exact tier with one priced instance — but both draws reduce QR3b's grid-fit failures `15 → 0`, leaving the `2+2` probe's confirmation power rather than `W`, which is what R3c went on to test directly |
| R3c | LiH `margin_stop` headline exact-tier cost run | **done, positive**; executed once under the frozen 3.12 / 2.5.2 stack. 38 of 40 cells supply a confirmed finite interval and 2 stay right-censored, so LiH is the exact tier's second priced instance. QR3 is re-derived on two instances and comes back `indeterminate_at_this_shot_grid`: the point estimates order 17.5x against 1.02x, and the cost brackets overlap |
| R3d | QR3 within-grid resolution | **done, indeterminate**. The one frozen 30+100 execution narrows four of five parent cells; BeH2's `8192` midpoint is environment-marginal and cannot tighten. The mapping-support minimum is `2.1906x` against an instance-support maximum of `3.9998x`, so strict positive separation fails. The targeted design licenses no negative or mapping-wide readout |
| R4 | contextual-subspace comparator | **R4a structural screen complete, negative**; no contextual rung admits all four arms, so the frozen rule stops R4a without sampling and leaves QR5 undetermined |

"Shipped" means the module, its tests, and where applicable its benchmark
producer exist. It does not mean the phase's go/no-go has been read: those
verdicts live in the committed records and in §7, and a phase can be built and
still be waiting on the comparison that decides it.

## Section map

| § | File | Contents |
|---|---|---|
| — | [00-log-2026-10.md](docs/plan/00-log-2026-10.md) | Dated campaign notes from 19–23 October 2026 (residual packets, caching, frame coordinates, phase pivot) and how the single-file plan was assembled |
| §1 | [01-scope.md](docs/plan/01-scope.md) | Scope; identity, naming and terminology; §1.1 materials-facing showcase; §1.2 public preprints and what they foreclose |
| §2 | [02-repository-facts.md](docs/plan/02-repository-facts.md) | Architecture audit, matrix-free boundary, extension seams, the QSCI contract, configuration Haar packets; §2.6 reviewed improvement backlog |
| §3 | [03-algebra.md](docs/plan/03-algebra.md) | The geometric-algebra contract and standing invariants; §3.5 GA structural preconditioner; §3.6 anticommuting cliques as spin factors |
| §4 | [04-method.md](docs/plan/04-method.md) | Core loop, basis hierarchy, selection criterion, second-moment residuals |
| §5 | [05a-phases-0-14.md](docs/plan/05a-phases-0-14.md) | Phase-ledger introduction; Phases 0–14, with 2M, 4R, 8–12 and PRD |
| §5 | [05b-phases-15-19-g-r.md](docs/plan/05b-phases-15-19-g-r.md) | Phases 15–19, G1–G3 and R1–R4, including R2a–R2b, R3, QR3b, R3S, R3b–R3d and R4 |
| §6 | [06-resource-accounting.md](docs/plan/06-resource-accounting.md) | Accuracy-matched cost, what the mapping can move, the cost model, the metric ledger, `k*`, compression classes |
| §7 | [07-validation.md](docs/plan/07-validation.md) | Validation ladder, what it supports, benchmark inventory, deferred excited states |
| §8 | [08-observables.md](docs/plan/08-observables.md) | Projected observables |
| §9 | [09-paper-a.md](docs/plan/09-paper-a.md) | Paper A: positioning, hypotheses H1–H5, statistics, benchmarks, A0–A5 status, the stabilizer-seeding NO-GO |
| §10 | [10-questions.md](docs/plan/10-questions.md) | Falsifiable questions |
| §11 | [11-literature.md](docs/plan/11-literature.md) | Literature index and citation discipline |
| §12 | [12-manuscripts.md](docs/plan/12-manuscripts.md) | Publication state, positioning rules and the Paper B specification |
| §13 | [13-execution-order.md](docs/plan/13-execution-order.md) | Execution order and tracks |
| §14 | [14-non-claims.md](docs/plan/14-non-claims.md) | What this plan does not claim |

## Rules that apply throughout

- **Prior art.** P1–P3 are prior art for this project's own claims; every
  novelty statement says what it adds on top of them (§1.2, §12).
- **Preregistration first.** A declaration lands in its own result-free commit
  before any declared seed runs (§13).
- **History stays put.** Frozen declarations, committed records and historical
  identifiers are not rewritten to match a later result; corrections sit beside
  them ([documentation guide](docs/README.md)).
- **Non-claims.** §14 lists what the plan deliberately does not claim.

## Editing the plan

Edit the section's own file under `docs/plan/`. Keep section numbers global and
stable: a new top-level section takes the next number and a row in the section
map. This page carries the generated status block and the detailed status table;
`python benchmarks/check_phase_status.py` validates both, rejects stale status
phrases here and in `docs/plan/`, and checks that the section map, every plan
file and every `PLAN.md §N` citation in the repository still resolve.
