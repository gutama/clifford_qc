> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 7. Validation ladder and benchmark inventory

### 7.1 The ladder (Phase 7 — done)

`benchmarks/run_acase_ladder.py` and `summarize_ladder.py`: H₂ → LiH → H₄ (equilibrium
and stretched) → stretched H₂O CAS(4e,4o) → H₂O CAS(8e,6o) → 2×2/2×3 Hubbard → one
Kitaev cluster with link correlations. Comparison set: the reference determinant,
exact diagonalization, plain QSE, fixed Krylov, generator-coordinate-style fixed
subspaces, ADAPT-VQE (exact and finite-shot), A-CASE (exact and finite-shot
certified). Every row carries the §6 metrics, shots, circuits, and abstentions beside
the energy, plus the `evidence` label that says what kind of number it is.

Three conventions decide what the table means:

- *The error column is measured against the reference's own symmetry sector.* A-CASE
  never leaves the sector its reference lives in, and a grand-canonical Hubbard
  cluster's global minimum sits at a different filling — scoring against the global
  ground state would charge every method for a particle-number difference none of them
  can cross.
- *The generator-coordinate arm takes an even stride through the candidate family, not
  its prefix.* The excitation family lists singles first and every single is
  Brillouin-dead on a Hartree–Fock reference, so a prefix of eight reproduces the
  reference energy to machine precision. That is a fact about the ordering, not about
  non-adaptive subspaces. With the stride, the arm clears HF on H₄ (−2.1307 against
  −2.1243) and is still beaten.
- *Wide generators fall back to the cyclic contraction.* Above `max_tracked_support`
  the row is solved through `Tr((HA_j)(ρA_i†))` and marks its support columns `n/t`
  rather than reporting guessed ones.

*A configuration error the ladder caught, which would have published as a method
failure.* `sector_leakage` measures `||[A,N]||/||A||` and the same for `S_z` — the
*fermionic* symmetries — and it takes a generator alone, so it cannot know that the
Kitaev cluster is one qubit per site with no Jordan–Wigner transformation behind it
and no particle number to conserve. Applied there, the §4.2 sector filter rejected all
72 candidates (the whole pool leaks at 0.94 or above) and A-CASE reported a basis of
size one sitting at the reference energy, `−4.0` against the cluster's `−4.9624`. Read
off the table that is "A-CASE cannot grow on a frustrated spin cluster." It is nothing
of the kind: with the filter correctly not applied, A-CASE reaches the exact energy to
`7e-13` at `M = 6`. The tolerance is now dropped for models with no fermionic sector
and the row records that it was dropped, so the failure cannot recur silently.

That recovered row is worth reading carefully rather than banking as a win, because it
is exactly the reading §6 exists to block. A-CASE's selected basis is
`I, H¹, H², H³, H⁷, H⁸` — six of the nine Krylov powers sitting in its own candidate
pool, with every `pauli_orbit` and `commutator_response` candidate passed over. So it
did not find a more compact *kind* of basis; it pruned the Krylov basis by a third. And
the resources do not follow the basis size down: the word universe is identical
(`W = 140`, `S_H = 76`, the same words either way) and the conditioning is marginally
*worse* (`κ_S = 3.8e+04` against Krylov's `3.3e+04`).

*The measurement layer, not the shot budget, was what confined certified growth to four
qubits.* The QWC partition is greedy and quadratic in the word universe, and that was
the obvious suspect — but it is memoized on the word set, and the certified loop's
universe is the same index set at every growth step, so it was computed **once**, not
per step, and it was never the binding cost (15 846 words, 1 689 groups: ten seconds of
a batch that took hours). The binding cost was `computational_probabilities`: 11.4 s per
eight-qubit readout, called once per QWC group per batch. A Z-basis readout only sees
the *diagonal* Pauli content of the state, so with `|b⟩⟨b| = Π_j (I + s_j Z_j)/2`,

    p(b) = Σ_z ρ_z (−1)^popcount(z ∧ b),

the Walsh–Hadamard transform of the diagonal coefficients — `O(2^n n)` for all outcomes
at once, against `O(4^n)` word products for building each projector and multiplying it
out. With that, plus holding the shot-independent part of each group's sampling plan
instead of rebuilding it every batch, a warm batch over those 1 689 groups is 0.19 s.
The partition was separately made output-preserving-but-fast: 15 846 words, 77 s →
2.3 s. The lesson is the one §6 keeps making in a different register: the quantity that
looked expensive by inspection was not the quantity that was expensive, and only
measurement distinguished them.

*Certified growth at eight qubits* (`acase_certified_n8`, 32 000 shots per group,
`max_size = 4`):

| rung | M reached | error | shots | outcome |
|---|---|---|---|---|
| h4_equilibrium | 2 | +3.66e-02 | 216 M | abstained |
| h4_stretched | 5 | +4.09e-02 | 461 M | budget reached |
| h2o_cas4e4o_stretched | 4 | +1.03e-01 | 432 M | abstained |
| hubbard_2x2 | 5 | +1.28e+00 | 442 M | budget reached |
| kitaev_2x2 | 2 | +1.20e-01 | 151 M | abstained |

This is the first Q2 evidence above four qubits. Two rungs grow to the full budget
without a single uncertified step; three stop by abstention rather than by growing on a
decision the shots do not support. At 4 000 shots per group — the four-qubit budget —
H₄ abstains immediately, so the certified arm is *shot-limited* at eight qubits rather
than structurally blocked. Every certified energy here sits well above chemical
accuracy, so this establishes that the certificate keeps working at `n = 8`, not that
certified A-CASE is accurate there.

*Measured* (`benchmarks/reference_results/acase_ladder.jsonl`, 72 runs; error in Hartree
against the reference's own sector, `—` where the config does not run that arm):

| rung | n | reference | QSE | Krylov | gen-coord | ADAPT | A-CASE |
|---|---|---|---|---|---|---|---|
| h2 | 4 | +2.1e-02 | −2.7e-15 | −1.8e-15 | −2.4e-15 | −2.0e-15 | −2.4e-15 |
| lih_2e2o | 4 | +2.6e-04 | +3.0e-14 | +9.8e-12 | +3.1e-14 | +2.8e-14 | +3.1e-14 |
| h4_equilibrium | 8 | +5.6e-02 | +4.2e-02 | **+1.0e-08** | +5.0e-02 | +2.4e-03 | +3.0e-03 |
| h4_stretched | 8 | +2.6e-01 | +1.8e-01 | **+1.5e-05** | +1.8e-01 | +7.4e-03 | +3.9e-02 |
| h2o_cas4e4o_stretched | 8 | +3.2e-01 | +1.7e-01 | **+7.1e-03** | +1.6e-01 | +1.2e-02 | +5.5e-02 |
| h2o_cas8e6o | 12 | +5.0e-02 | +4.7e-02 | — | +4.2e-02 | — | **+1.4e-02** |
| hubbard_2x2 | 8 | +2.1e+00 | +1.5e+00 | +2.6e-03 | +1.9e+00 | +4.0e-01 | +8.6e-01 |
| hubbard_2x2 (level 4) | 8 | — | — | — | — | — | **−1.1e-14** |
| hubbard_2x3 | 12 | +3.6e+00 | +3.4e+00 | — | +3.2e+00 | — | **+2.2e+00** |
| kitaev_2x2 | 8 | +9.6e-01 | +9.6e-01 | −1.1e-14 | — | +9.6e-01 | **+7.4e-13** |

Read with §6 beside it, at the equal budget `M = 9` on the six rungs where both
non-adaptive and adaptive arms ran:

| rung | gen-coord `W` | A-CASE `W` | gen-coord `κ_S` | Krylov `κ_S` | A-CASE `κ_S` |
|---|---|---|---|---|---|
| h4_equilibrium | 13 646 | 7 371 | 1.0 | 6.6e+10 | 1.0 |
| h4_stretched | 13 646 | 7 715 | 1.0 | 2.6e+10 | 1.0 |
| h2o_cas4e4o_stretched | 12 734 | 7 783 | 1.0 | 6.0e+07 | 1.0 |
| h2o_cas8e6o | 232 515 | 143 117 | 1.0 | — | 1.0 |
| hubbard_2x2 | 6 258 | 5 537 | 1.0 | 9.7e+09 | 1.0 |
| hubbard_2x3 | 27 870 | 5 358 | 1.0 | — | 1.0 |

### 7.2 What the ladder does and does not support

- **Q1, against blind selection: supported.** At equal `M = 9` and drawing from the
  *same* candidate family, adaptive selection beats the strided generator-coordinate
  subspace on every rung — in error (by 1.5× on the 2×3 Hubbard up to 17× on
  equilibrium H₄) and in word universe simultaneously (7 371 against 13 646 on H₄;
  5 358 against 27 870 on the 2×3 Hubbard, a 5.2× saving). The `W` column is what makes
  it a resource claim rather than a basis-size claim.
- **Q1, against fixed Krylov: not supported.** Krylov wins the energy on every fermionic
  rung where it ran, at the same `M` and by up to five orders of magnitude (1.0e-08
  against 3.0e-03 on equilibrium H₄). The compactness claim does not survive that
  comparison and should not be advertised as if it did. What Krylov pays is conditioning
  — `κ_S` from 3.3e+04 to 6.6e+10, against A-CASE's `1.0` on every fermionic rung — and
  at eight qubits its generators are too wide to bank at all. The honest summary is a
  trade, not a win: Krylov buys accuracy with an overlap matrix no finite-shot run could
  invert, and A-CASE buys a conditioned, measurable subspace at a worse energy.
- **A-CASE does not beat ADAPT-VQE.** ADAPT is better on stretched H₄ (7.4e-03 against
  3.9e-02), stretched water (1.2e-02 against 5.5e-02), and the 2×2 Hubbard (4.0e-01
  against 8.6e-01), and ties at equilibrium H₄. This reproduces the Phase 3 finding
  rather than overturning it. The one place ADAPT collapses is the Kitaev cluster, where
  its exact gradient is below threshold at the reference and it selects *zero* operators:
  the reference is a stationary point, and a first-order selection rule has nothing to
  see. A-CASE's 2×2 generalized lowering is not a gradient and does grow there.
- **Q4: the span half is answered, the compactness half only on the smaller cluster.**
  With levels 0–3 the singles-and-doubles family saturates 0.86 Ha above the 2×2 sector
  ground energy and 2.2 Ha above the 2×3, and no arm but Krylov comes close. Level 4
  removes the span barrier outright. From the committed record, both arms grown
  adaptively at the same budget:

  | rung | family | M | error | `κ_S` | `W` | level-4 picked | stop |
  |---|---|---|---|---|---|---|---|
  | hubbard_2x2 | levels 0–3 | 23 | +2.55e-01 | 1.00 | 13 665 | 0 | saturated |
  | hubbard_2x2 | levels 0–4 | 26 | **−1.07e-14** | 1.00 | 15 191 | 5 | budget |
  | hubbard_2x3 | levels 0–3 | 26 | +1.09e+00 | 1.00 | 85 264 | 0 | budget |
  | hubbard_2x3 | levels 0–4 | 26 | +1.09e+00 | 1.00 | 85 264 | 0 | budget |

  On the 2×2 that is the sector ground state at machine precision with `M = 26` against a
  **36**-state sector, at `κ_S = 1` and 11 % more words than the saturated levels-0-3
  basis — a compact, well-conditioned, measurable basis rather than a re-derivation of
  full CI. It is the only arm on that rung to reach chemical accuracy at all; fixed
  Krylov gets to `+2.6e-03` and misses, at `κ_S = 9.7e+09`. The five generators selected
  are `afm*E(2<-0)`, `afm*E(1<-3)`, `afm*E(1,2<-0,3)`, `afm_flipped*E(6<-4)` and
  `afm_flipped*E(5<-7)` — the antiferromagnet and its spin-flipped partner, each dressed
  by an excitation. The levels-0-3 arm stops on its own at `M = 23` with predicted
  lowering below threshold: it is not budget-limited, it is out of directions. The 2×3
  cluster is the honest negative: identical rows, zero level-4 generators selected.
- **Q2: supported as far as the ladder reaches.** Certified growth runs at eight qubits
  on five rungs; no run grows on a step the shots do not certify, and abstention rather
  than silent growth is what stops three of them. Coverage itself is calibrated in the
  Paper A experiments, not here.
- **Q3 has a concrete instance in the record.** The certified H₂ row reports
  `−1.13821296` against a reference of `−1.13727017` — 0.94 mHa *below* the exact energy.
  The variational bound does not survive thresholding a noisy overlap matrix, which is
  why the summarizer refuses to rank on energy without the evidence label.

### 7.3 Benchmark inventory — what each rung can support

| rung | `n` (JW) | exact reference | frozen artifact | role |
|---|---:|---|---|---|
| H₄ `r = 0.9` | 8 | yes | `matched_h4.json`, `clifford_hierarchy_h4.json` | primary; the frozen bank both cost axes reuse |
| BeH₂ CAS(4e,4o) | 8 | yes | `clifford_hierarchy_beh2.json` | second instance; the 29× break-even spread; the one bank priced inside the frozen grid |
| LiH CAS(4e,4o) | 8 | yes | `qr3b_instance_preflight.json`, `priceability_screen.json`, `r3b_margin_stop_probe.json` | chemically independent second instance; rejected at its intrinsic stop (`W = 7740`); the `M = 2` bank (`W = 1439`) resolves 29/40 cells in the target-environment 2+2 redraw (30/40 historically), and its separate 30+100 cost run prices 38/40 cells, making LiH the second exact-tier priced instance; QR3 remains indeterminate after R3d (§13, 13b–d) |
| H₂O CAS(4e,4o) stretched | 8 | yes | ladder | strong-correlation control |
| H₂O CAS(8e,6o) | 12 | yes | ladder | size stress for `W` and grouping |
| Hubbard 2×2 / 2×3 | 8 / 12 | yes | ladder | strongly correlated control, non-molecular weight profile |
| Kitaev 2×2 | 8 | yes | ladder | **excluded from the mapping axis** — one qubit per site, no fermionic encoding behind it |
| TFIM `n = 4` | 4 | yes | `finite_shot_rethink.json` | where the accuracy-matched cost search is calibrated first |
| HCl | 20 | **no** | — | resource-only unless given a declared active space |

**HCl.** STO-3G HCl is ten spatial orbitals, so twenty qubits under JW — past this
project's exact-reference reach, and the ladder already runs without ADAPT/Krylov arms
at `n = 12`. It enters on one of two terms, declared in the row: with an explicit active
space small enough for an exact reference (a full rung), or **resource-only** — weights,
`W`, `G`, gates, depth, no error column, no accuracy-matched cost, and an evidence label
saying the row carries no accuracy claim. It is worth running on the second term because
the contextual-subspace literature reports its largest operator-pool compression there,
and a resource-only row can still falsify a compression claim. It is not worth running on
terms that let a reader mistake it for an accuracy result.

### 7.4 Excited states — deferred, with the reason

A-CASE's projected generalized eigensolver already returns multiple Ritz roots
(`acase_states`, `roots: 3`), so root-aware or state-balanced selection is a natural
extension and contextual-subspace methods are a relevant comparator. Two things must land
first.

*The metric changes.* The word universe is shared across roots — one bank, one measurement
campaign, `R` roots — so the right figure is the **amortized** `C(ε)` per root, and that is
where A-CASE should be structurally ahead of running `R` separate variational
optimizations. Report `C(ε)/R` beside the per-root accuracy, never the total alone.

*The certificate does not cover it.* The current machinery certifies a ground-state Ritz
interval; interior roots need interval statements that the delta-method scoring in
`SharedMeasurement.solve_selected_rank` does not supply, and inventing one is theory work,
not benchmark work. Until then, excited-state rows carry heuristic evidence labels and no
certified cost. This track is scheduled after R1–R4 and is explicitly not on the critical
path.

*Partial answer, exact arithmetic only.* The exact folded-spectrum layer (Phase 15,
item 19l) gives every root an inclusion interval with no spectral reference: the target
interval `ω ± √μ` and the Weinstein interval `E ± σ`. Each interval holds an eigenvalue.
When it holds only one, that level is isolated, as for interior levels of the converged-H₄
and BeH₂ bases. These are exact-block statements: they bound which level a root tracks, not
its finite-shot uncertainty. The measured certificate and the amortized cost above remain
open.
