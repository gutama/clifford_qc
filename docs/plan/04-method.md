> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 4. The method

### 4.1 Core loop

Given reference state `ρ` (pure), Hamiltonian `H`, and current generator set
`{A_i}`:

1. Build `O_ij^S = A_i†A_j` and `O_ij^H = A_i†HA_j` as sparse MVs, cached in the
   bank (products computed once; Hermitian pairs share work).
2. Assemble `S_ij`, `H_ij` by `trace_pairing` (exact) or shared measurement
   reconstruction (finite-shot, Phase 4).
3. Solve the **normalized**, thresholded generalized eigenproblem:
   - drop zero-norm rows; scale `D_ii = √S_ii`, `S̄ = D⁻¹SD⁻¹`, `H̄ = D⁻¹HD⁻¹` —
     thresholding raw `S` would make the retained subspace depend on arbitrary
     generator scaling;
   - hermitize; diagonalize `S̄ = UΛU†`; drop modes by absolute threshold `τ_S`,
     relative threshold, and a maximum retained condition number;
   - form `H̃ = Λ^{-1/2}U†H̄UΛ^{-1/2}`, diagonalize;
   - fix deterministic eigenvector phases and a deterministic order inside
     degenerate overlap eigenspaces;
   - record effective rank before and after truncation.
4. Select the next generator by certified residual coupling or predicted Ritz
   lowering (§4.3); add it, or abstain and stop.

### 4.2 Basis hierarchy

- **Level 0**: current reference `|ψ⟩` (HF, ADAPT warm start, or stabilizer
  configuration).
- **Level 1** (tangent / Pauli-orbit): `P_j|ψ⟩` — tangent directions of the
  Pauli-rotor ansatz at `θ=0`.
- **Level 2** (commutator response): `G_j|ψ⟩` — rows already materialized by
  `CommutatorBank`.
- **Level 3** (Krylov response): `H^k|ψ⟩`, one candidate family among others, not
  the organizing principle.
- **Level 4** (compound / Clifford-group orbits) — **done**
  (`subspace/generators.py`, `models/lattice.py`): selected `P_iP_j|ψ⟩`,
  `P_iG_j|ψ⟩` via `compound_response` (deduplicated up to a scalar, since the
  solver normalizes and `P_jP_i` is `±P_iP_j`; `max_support` and `max_generators`
  make the width and pool size declared rather than discovered), and stabilizer
  configurations `V|0…0⟩` via `configuration_generator`. A configuration enters as
  the operator that *reaches* it: with `|ψ⟩ = R|0…0⟩` and `|φ⟩ = V|0…0⟩` the
  generator is `A = VR†`, so `A|ψ⟩ = |φ⟩` exactly and no second state is prepared.
  Between two determinants that operator is a single `X`-string, so a whole
  competing order costs `S_A = 1`. `models.lattice.competing_orders` names them
  for a Hubbard cluster (antiferromagnet on the *bond-coloured* sublattice — site
  index parity gets the 2×2 grid wrong — its spin-flipped partner, two charge
  density waves, and the stripe the numbering produces), emitting only
  configurations at the reference's own `(N, S_z)`.

  *Configurations need a different sector test, and this is the trap.*
  `sector_leakage` asks whether the **operator** commutes with `N`; an `X`-string
  does not, so a leakage filter rejects every competing-order configuration — the
  same failure mode as the Kitaev misconfiguration in Phase 7, in a new place.
  What matters is the sector of the configuration, so `state_sector` reports
  `⟨N⟩`, `⟨S_z⟩` **and their variances** for `A|ψ⟩` as expectations on the
  reference (nothing prepared). The competing orders come out sharp: variance `0`
  to machine precision.

**Chemistry basis modes.** Two distinct modes, with the second as the chemistry
default:

- *Word-level benchmark mode*: individual Pauli words `P_j|ψ⟩`, for direct
  comparison with qubit-ADAPT pools.
- *Symmetry-preserving mode*: `T_μ|ψ⟩` where `T_μ` is the **complete** JW image of
  a particle-number- and `S_z`-conserving fermionic excitation, kept as one
  multivector rather than split into words. A word split from a conserving
  generator need not itself conserve `N` or `S_z`
  (`fermionic_sector_diagnostics`); without this the subspace can gain energy by
  leaking into unphysical sectors. Candidate records report `N`/`S_z` leakage, the
  sector of each stabilizer configuration, and rejection of sector-incompatible
  candidates.

### 4.3 Selection criterion

For candidate `|χ_a⟩` against current Ritz pair `(E_m, |Ψ_m⟩)`:

- residual coupling `r_a = ⟨χ_a|(H−E_m)|Ψ_m⟩`;
- predicted lowering `ΔE_a` from the **generalized** 2×2 problem in
  `span{Ψ_m, χ_a}` — both blocks, `(E_m, h_a; h_a*, h_aa)` against
  `(1, s_a; s_a*, s_aa)`. The overlap block is mandatory: without it the score is
  biased exactly in the near-linearly-dependent direction the method must reject;
- acceptance score `ΔE_a / cost_a^γ`, with rejection when the candidate's
  `S`-orthogonal component falls below the conditioning floor.

A known limitation, exposed by level 4 (Phase 7): the generalized 2×2 score
cannot see a bare competing-order configuration. Such a determinant has zero
overlap with the reference *and* zero Hamiltonian matrix element to it, so the
predicted lowering is exactly zero and greedy growth never takes one, however
useful it would be in combination. A selector weighing second-order coupling
would change this; the present one cannot, and that is a property of the
criterion rather than of the family.

### 4.4 Residual norms need a second-moment bank

The true Ritz residual `‖(H−E)|Ψ⟩‖² = (c†Kc)/(c†Sc) − E²` requires
`K_ij = ⟨ψ|A_i†H²A_j|ψ⟩`, which the projected `(H,S)` pair cannot supply and whose
Pauli support can be much larger. Policy: `residual_norms` is **optional** —
computed either from the Phase 15 `SecondMomentBank`, which now ships with exact
pairings, or, in small exact runs, from a dense reconstructed state. Never expose the *projected* residual
under that name: it is zero by construction for a solved Ritz pair and says
nothing about error outside the subspace.
The same three blocks give the folded operator `K − 2ωH + ω²S`. Its roots,
refined Ritz vectors and inclusion intervals ship in `subspace/folded.py`
(Phase 15, item 19l), under the same exact-pairing licence.
