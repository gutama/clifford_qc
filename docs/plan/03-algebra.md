> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 3. Conceptual layer (geometric-algebra contract)

Every phase states its algebra, objects, and validation invariants before its
implementation substrate.

### 3.1 Algebra and its two representations

**Algebra.** `Cl(2n,ℂ) ≅ M(2^n,ℂ)` throughout. Two representations of the *same*
algebra are used, and they must not be conflated:

| Representation | Object | Storage | Role |
|---|---|---|---|
| Operator-centric (current) | density multivector `ρ ∈ Cl(2n,ℂ)`, Pauli-word basis | up to `4^n` words | operators, ADAPT, A-CASE matrix elements |
| Witt-ideal spinor (Phase 6) | `Ψ ∈ Cl(2n,ℂ)·P₀`, `P₀ = ∏_j c_j c_j†` | `2^n` ideal components; `C(n,k)` in a particle sector | large-n pure states, Lanczos |

The Witt/minimal-left-ideal representation is the GA-native name for the
"symmetry-restricted determinant basis": computational determinants are the
occupation words `(c†)^{x₁}…(c†)^{xₙ}·P₀`, particle-number and `S_z` sectors are
subspaces of the ideal spanned by fixed-weight occupation words, and
Jordan–Wigner dressing is built into the Witt basis rather than bolted on. This
is the minimal left ideal of the same algebra, consistent with the operator-centric
identity. The storage saving comes from representing a pure state by `2^n`
amplitudes, or `C(n,k)` amplitudes in a preserved particle sector, instead of
expanding its density operator into up to `4^n` Pauli words. Choosing a primitive
idempotent alone does not provide that saving. The engineering surface is plain
(`SectorStatevectorBackend`); the ideal language describes the representation in
the theory sections, not the API.

### 3.2 The three pairings

Conflating them produces silent conjugation or sign errors:

| Pairing | Formula (word coordinates) | Character |
|---|---|---|
| `scalar_product` | `Σ_w a_w b_w (−1)^{k_w(k_w−1)/2}` | bilinear, reversion sign (`⟨A~B⟩₀`) |
| `hs_product` | `Σ_w conj(a_w) b_w` | sesquilinear (`Tr(A†B)/2^n`) |
| `trace_pairing` (Phase 1, shipped) | `Σ_w a_w b_w` | bilinear, no reversion, no conjugation (`Tr(AB)/2^n`) |

Matrix elements need `trace_pairing`: `A_i†HA_j` is non-Hermitian, so its word
coefficients are complex and `hs_product` would conjugate them wrongly, while
Hermitian test cases (real coefficients) would mask the bug. `trace_pairing` is a
distinct primitive, not an overload, and it is the exact foundation of the
matrix-element bank. It also avoids forming the full product `O·ρ` just to read
one scalar.

### 3.3 Objects

- Pauli words: blades (up to phase) under the JW correspondence; the exterior
  layer (`reverse`, `wedge`, `scalar_product`, `is_blade`) makes grade/blade
  structure first-class in that fixed JW frame. These operations do not transport
  the fermionic generator frame through parity or BK encoding; use the JW image
  before encoding or register reduction for fermionic grade/blade interpretation
  ([CONVENTIONS.md](../../CONVENTIONS.md#jordan-wigner-clifford-generators)).
- A-CASE generators `A_i`: multivectors from the hierarchy in §4.2. Stabilizer
  configurations (genuine Clifford-group orbits of `|0…0⟩`) admit tableau-cheap
  overlaps through the Stim bridge; they are the "competing mean-field /
  magnetic-order configurations" of the materials strategy.

### 3.4 Standing invariants

Checked in tests, not prose:

- `E_sub ≥ E₀` for every exact-arithmetic subspace (variational bound); monotone
  non-increasing under nested basis growth.
- `S ⪰ 0`, `S = S†` exactly; `H` Hermitian exactly (enforced structurally, not
  numerically).
- Generator-scaling invariance: replacing `A_i` by `cA_i` must not change which
  physical directions survive thresholding (§4.1 normalization).
- Reproduction: a subspace containing the exact ground state returns the FCI
  energy to solver tolerance (validated against `exact_ground` and PySCF
  `fci_energy` metadata for every chemistry model).
- Do **not** truncate by GA grade. Grade is not a good quantum number for
  JW-dressed Hamiltonians; truncation criteria are particle number, `S_z`, Pauli
  support, excitation rank, residual coupling, and conditioning. §3.5A restates
  this in Majorana language, where it is the same statement about products of
  creation and annihilation operators mixing Clifford grades.

### 3.5 The GA structural preconditioner (contract; G1 measured, G2–G3 retired)

The filters below specify conditions on abstract Majorana candidates and the
reference without consulting a fermion-to-qubit encoding. This is the conceptual
meaning of **before encoding**. G1 starts from JW Pauli words, and filter C uses
the declared `parity+2q` restriction to transport the Hamiltonian, reference, and
candidates through the chosen encoding and sector compression. Its execution is
encoding-backed. The benchmark and tests call
`structural_preconditioner`; no shipped solver or pipeline calls it as an
execution stage. This section is the contract Phase G1 was built against; its
measured outcome is in §5 (Phases G1–G3) and §10 (QG1), and the boundary on what
that outcome licenses is §1.2(5) and §14. It establishes no comparison of the
cost of checking admissibility before versus after encoding.

**Where the algebra actually lives.** For `n` fermionic modes introduce `2n`
Majorana generators with

```text
γ_μ γ_ν + γ_ν γ_μ = 2 δ_μν ,      a_p = (γ_2p + i γ_2p+1)/2 ,
                                  a_p† = (γ_2p − i γ_2p+1)/2 .
```

The Majorana generators generate the **real** `Cl(2n,0)`. The `i` in `a_p`
does not live there, so ladder operators and their complex linear combinations
require its complexification `Cl(2n,ℂ)` — the same algebra §3.1 already fixes,
reached through a Majorana rather than a Pauli generating set. Sector projectors
do not by themselves force that extension: when every `S_α` is real, the
projector in §3.5C is already an element of the real algebra. The complex working
algebra is fixed by the ladder operators, complex coefficients, and Hilbert-space
adjoint structure, not by the projector formula.

That real-projector branch is nevertheless empty for the stabilizers this plan
actually uses. A product of `k` distinct Majoranas squares to `(−1)^{k(k−1)/2}`,
so real involutions exist only for `k ≡ 0, 1 (mod 4)` — while occupation,
per-mode parity, and `S_z` are built from `k = 2` products,
`n_p = (1 + i γ_2p γ_2p+1)/2`, which square to `−1` and therefore carry the `i`
explicitly. So the conditional above is correct in general and vacuous here: a G1
implementation that chooses the real algebra on the strength of it meets the
complexification at its first stabilizer.

JW and BK then become two qubit representations of one fermionic algebra rather
than the place where the physics is defined (P-BK, P-ENC in §11).

**A — parity / even-subalgebra restriction.** Electronic Hamiltonians satisfy
`[H, (−1)^N̂] = 0`, so parity-preserving candidate operators lie in the even
subalgebra `𝒜⁺ ⊂ Cl(2n,ℂ)`. Whole classes of odd candidates disappear before
encoding.
Parity is the robust invariant here; **grade is not** — products of creation and
annihilation operators generally resolve into mixtures of Clifford grades, so
grade may be recorded as an additional structural descriptor but never used as
excitation rank (§3.4).

**B — conserved-quantity centralizer.** For conserved `Q_α` (particle number,
`S_z`, fermionic parity, point-group and molecular symmetries), the centralizer

```text
𝒞_Q = { A ∈ 𝒜 : [A, Q_α] = 0  ∀α }
```

is a mapping-independent **sufficient** restriction when the pool contract requires
each operator to conserve every `Q_α` globally. It is not necessary for
reference-conditioned admissibility. If `Q_α ψ_ref = q_α ψ_ref`, the exact
same-sector condition is `(Q_α − q_α) A ψ_ref = 0`; §§3.5C–D test that action
directly. G1 must not discard a candidate merely because global commutation fails
when its projected action on the reference remains in sector, or it cannot satisfy
the gate requiring agreement with the existing reference-aware leakage filter.

For a deliberately targeted *different* irrep — the excited-state case of §7.4 —
the requirement is a declared target character (or target eigenvalue) on
`A ψ_ref`, not unconditional commutation. Any implementation that hard-codes
`[A,Q]=0` forecloses the excited-state track, so the character is a parameter
from the start.

**C — sector idempotents.** For commuting `S_α` with `S_α² = 1` and signs
`s_α = ±1`,

```text
P_s = ∏_α (1 + s_α S_α)/2 ,        A_phys = P_s A P_s ,     keep iff A_phys ≠ 0 .
```

This is the CS-QSE structural rule `{A, S_k} = 0 ⟹ π_ν(A) = 0` expressed as a
Clifford projection: an operator anticommuting with a selected stabilizer moves
the state to an orthogonal sector and vanishes under projection. Projections and
idempotents are native structures in Clifford formulations of quantum mechanics
rather than bolted-on matrix constructions (P-IDEM, §11). This filter is the
same object R4 studies as the contextual-subspace comparator, which is why R4 and
G1 must share one implementation (§5, Phase G1).

**D — reference ideal.** Choose a primitive idempotent `f` generating the
minimal left ideal `Cl(2n,ℂ) f`, and represent the reference spinor as
`ψ_ref = Ψ_ref f` in that ideal. The idempotent, the ideal it generates, and a
particular spinor in the ideal are distinct objects; `ψ_ref = f` is only the
special case where the chosen primitive idempotent itself represents the reference.
A candidate's action is `A ψ_ref`. Then

```text
discard  A ψ_ref = 0                 (A may be nonzero but annihilates the reference)
require  P_phys A ψ_ref = A ψ_ref   (does not leave the target sector)
```

This is the GA form of the reference-aware leakage restriction the project has
been converging on from the Pauli side.

**E — action-equivalence quotient.** Inside a fixed sector
`S_α ψ_ref = s_α ψ_ref`, hence `A S_α ψ_ref = s_α A ψ_ref`: the operators `A`
and `A S_α` generate the same physical direction up to sign. More generally define

```text
A ∼ B   iff   P_phys A ψ_ref = λ P_phys B ψ_ref ,   λ ≠ 0
```

and carry one canonical representative of `𝒜_candidate / ∼`. This is **not**
Pauli-word deduplication: it removes candidates whose *physical action on the
reference* coincides. The equivalence is representation-invariant and can also be
tested after encoding by comparing projected actions. The G1 benchmark implements
this quotient on JW Pauli images; the existing solver path has no additional
quotient stage. G1 therefore reports its marginal separately from A–D (§5, Phase
G1): it removes redundant actions on the broad Majorana pool and removes nothing
on the excitation pool used by the mapping and cost records.

**G1's benchmark filter order:**

| Stage | Condition | Surviving domain |
|---|---|---|
| A, B | Symmetry / parity | `𝒜_sym` |
| D | Reference ideal | `𝒜_ref` |
| C | Sector projection | `𝒜_phys` |
| E | Action-equivalence quotient | `𝒜_unique` |

The benchmark stops at `𝒜_unique` and records per-filter marginals. PRD ranks
candidate usefulness in its own solver path; G1 does not establish a saving in
its residual evaluations.

**The congruence rule, inherited from CS-QSE and non-negotiable.** Whatever
restriction is introduced must be applied congruently to the Hamiltonian, the
reference and ansatz operators, and the expansion operators. Inconsistent
projection generates symmetry contamination and spurious or ill-conditioned
directions — this is exactly the failure mode §5's `Restriction` object exists to
prevent for R2/R4, and G1 uses the same object rather than a second one.

**Specification and regression certificate.** The GA conditions state the
structural property without choosing an encoding. G1 evaluates them on JW Pauli
inputs, with filter C using the declared encoding-backed restriction, and compares
the accept set against the existing Pauli reference-aware test; agreement is its
**regression** certificate for the same admissibility property. This is not a
second encoding-free execution path. Disagreement is a bug in the implementation
or transport, not a finding.

**Deliberately out of scope here.** Pauli words are blades up to phase and Clifford
transformations have a clean GA description (P-GAGATE, §11), which could eventually
inform the dyadic measurement hierarchy of §6.6. That is kept out of §3.5 on
purpose: *should this operator be in the basis?* and *how should surviving
operators be measured together?* are different questions, and merging them would
make both harder to defend. Measurement grouping stays in §6 and Phase 14.

---

### 3.6 Anticommuting cliques are spin factors (contract; Phase 19)

§3.5 specifies which abstract *candidates* are admissible. This subsection is about a
different structure in the same algebra: what a set of **pairwise anticommuting**
Pauli words is, and what may and may not be concluded from it.

**Conceptual object.** By `A_iA_j + A_jA_i = 2δ_ij`, `m` pairwise anticommuting
Hermitian involutions `{A_1, …, A_m}` represent an orthonormal `Cl(m,0)` vector
frame in `Cl(2n,ℂ)`. This identifies the spin-factor vector sector, not necessarily
a faithful copy of the full Clifford algebra: at odd maximal size `m = 2n+1`,
the complex representation selects a central sector. Two sharp yes/no questions
are mutually unbiased exactly when their involutions anticommute, so a clique is a
set of mutually unbiased questions and its state space is the `m`-ball of the spin
factor `V_m` (§11, row 18). **Substrate:** ordinary Pauli words — nothing new is
stored. **Domain interpretation:** the operator layer only, for the reason in the
no-go below.

Three measurement facts follow, and Phase 19 uses each for a different thing.
The fourth fact below limits the separate contextual-projection proposal.

**(i) Closure — one setting per clique.** For real `|c| = 1`,
`(Σ_i c_i A_i)² = 1`: the combination is *itself* a Hermitian involution, and for
`m ≥ 2` a product of `m − 1` rotors with generators `i A_1 A_k` carries it to
`A_1`.

```text
V (Σ_i c_i A_i) V†  =  A_1,        V = Π_k rotor(i A_1 A_k, θ_k),   m ≥ 2
```

The `m ≥ 2` precondition is not decoration. At `m = 1` the product is empty and
the identity is simply false for `c_1 = −1`: `V(−A_1)V† = −A_1 ≠ A_1`. A singleton
clique is not rotated at all — it carries its sign in the measured coefficient, and
an implementation that assumes `+A_1` reports the negated mean. For `m ≥ 2` a
Givens sequence whose accumulated first component is taken as `+√(c_1² + c_k²)`
lands on `+A_1` for every sign pattern, including `c = (−1, 0, …)`, because the
`θ = π` rotation still fires. Which convention is in force is part of the
estimator contract, not an implementation detail.

This needs no new primitive. `clifford_qc.rotor` *is* the rotor, and `i A_1 A_k`
is Hermitian with square `1` by construction. Verified in-session at `m = 7`,
`n = 3` against the dense bridge to `1e-9`. The rotors are **Pauli rotations, not
Clifford**, and their cost may not be read off `m`. `SettingResources` carries
two-qubit *count* (`n_2q`) and *critical-path depth* (`d_2q`) as separate fields,
each rotation's contribution depends on its Pauli support and on the synthesis
used, and independent rotations may partly parallelise — so `m − 1` bounds the
number of rotations and nothing else. The per-setting resource is synthesised and
measured like any other compiled setting (§6.4), never inferred from the clique
size.

**(ii) The ball bound — an exact variance floor.** `Σ_i ⟨A_i⟩² ≤ 1` on every
state — this is `|x| ≤ 1` in the ball, the Brukner–Zeilinger invariant — so

```text
Σ_i Var(A_i)  =  m − Σ_i ⟨A_i⟩²  ≥  m − 1
```

exactly, for every state. Two things this is not. It is a statement about the
**intrinsic** `Var_ρ(A_i)`, not about the sampling variance of any estimator of
it; and it is therefore a floor on what a perfect estimator faces, not a floor on
what a finite-shot record reports. Unlike the intervals in
`subspace/uncertainty.py` it is not asymptotic in the shot count — it is an
algebraic identity plus one inequality — but that exactness transfers only to
**exact** reconstructions.

Its contrapositive is a consistency gate on that same boundary: a reconstruction
in exact arithmetic returning `Σ_i ⟨A_i⟩² > 1` is inconsistent whatever it was
estimating, and belongs with the structural checks. A finite-shot estimate may
exceed `1` from statistical noise alone and must be gated against a declared
tolerance derived from its own shot count and confidence family, never against
`1` itself — a hard gate there would reject valid noisy data.

**(iii) The ceiling — `2n+1`, already constructible in the package.** On `n`
qubits the largest anticommuting set has `2n+1` members, and the package builds
it: `gamma(n, i)` for `i < 2n` together with
`hermitian_majorana_monomial(n, range(2n))`. Verified as `2n+1` pairwise
anticommuting Hermitian involutions for `n = 1, 2, 3`, and verified *maximal* at
`n = 2` by exhaustion over all sixteen Pauli words; for general `n` the
maximality is the `2q+1` result of §11, row 18, not an in-repo measurement. The
same exhaustion shows the four Majoranas alone extend by exactly one word — `ZZ`,
which is `parity_operator(2)`. The four-word set is of course perfectly
expressible; what that extension rules out is a *closed* four-question theory,
because the fifth question is the product of the four and is therefore already
present in any algebra containing them. A four-question model must forbid
products, not merely omit the fifth — which is what makes §11 row 18's hyperbit a
foundations construction rather than something a Pauli algebra can host.

This is also why `hermitian_majorana_monomial` carries `i^{k(k−1)/2}`. That is the reversion sign
of §3.2, and a bare `k`-fold Majorana product is Hermitian iff `k ≡ 0, 1 (mod 4)`.

**The no-go, which bounds every use above.** The `m`-ball is the state space of
the questions, and the image of this package's *fermionic* states in it is the
single centre point. Odd-grade Majorana monomials anticommute with parity, so
every parity-commuting state — every physical state of a fermionic problem — has
`⟨γ_i⟩ = 0`. Verified: `max |⟨γ_i⟩| = 0` over 200 random parity-commuting
two-mode states, and `hubbard(1×3)` carries **zero** terms of odd Majorana grade,
so no such question appears in a fermionic Hamiltonian this package builds.

The scope of that sentence is exactly the fermionic models, and stating it
loosely would be wrong in two directions. `kitaev_honeycomb` also carries no
odd-grade term, but it is a **direct spin model with no Jordan–Wigner
transformation at all** (`models/lattice.py`), so its even blade grades are a
property of how it was written down and witness nothing about parity
superselection; it is not evidence here. In the other direction the spin builders
`tfim` and `random_ising` carry single-qubit `X_i` field terms, which *are*
odd — four of seven terms at `n = 4` in both — so "no odd-grade term" is false of
the package as a whole and true only of its parity-conserving fermionic sector.

Within that sector the reading is settled: the hyperbit and the `m`-ball are not
a state space of anything this package computes, and §14 blocks wording that
treats them as one. What survives is the operator content: (i), (ii), (iii).

**(iv) Exact determinant-reference obstruction to contextual projection.** Let
`|b>` be a computational-basis determinant, let the Hermitian Pauli words `A_i`
anticommute pairwise, and let `S = sum_i chat_i A_i` with real coefficients and
`sum_i chat_i**2 = 1`. Then `S**2 = I`. A Pauli word has expectation `0` on
`|b>` unless it contains only `I`/`Z`, in which case its expectation is `+1` or
`-1`. Two diagonal words commute, so at most one clique member, `A_d`, can have
a nonzero expectation. Consequently

```text
<S>_b = 0                              if no diagonal member exists,
<S>_b = sign_d * chat_d                 otherwise,
Var_b(S) = 1 - <S>_b**2
         = sum_(i != d) chat_i**2       when A_d exists.
```

If at least two coefficients are nonzero, `|<S>_b| < 1` and `Var_b(S) > 0`:
the reference is not an eigenstate of `S`. A simultaneous rotation of reference
and observable preserves this expectation and variance. Thus rotating `S` to
`A_1` cannot make exact projection onto one eigenvalue preserve the reference.
This is an algebraic proof, not a sampled result or a new Brukner–Zeilinger
theorem. It also holds for pure stabilizer references with the correspondingly
transformed Pauli clique: a nonzero Pauli expectation requires membership in
the reference's commuting stabilizer group, so again at most one member qualifies.

The **numerical** selector uses `abs_tol=tol` with zero relative tolerance. Its
reference-eigenstate check rejects only when `delta = 1 - |<S>_b| > tol`.
Nonzero off-diagonal coefficients can make `delta` positive but arbitrarily
small; for example `S = sqrt(1-epsilon**2) Z + epsilon X` on `|0>` is not an
exact eigenstate for `epsilon != 0`, yet `epsilon = 1e-6` passes a `1e-9`
expectation tolerance. A future approximate projection must declare its gap,
residual/trace error and bias budget rather than interpreting that pass as
exact preservation. The favorable Hamiltonian sign and compatibility with other
fixed stabilizers are independent conditions too.

**Scope decision.** Close the exact reference-preserving lever-2 proposal on
computational determinants and Clifford-equivalent stabilizer references with
genuine multi-word support. Singletons or one nonzero coefficient retain the
ordinary Pauli-stabilizer case. Correlated non-stabilizer references can be
eigenstates of a multi-word `S`; their eligibility and transport cost remain a
separate, unbuilt proposal. This adds no qubit saving or completed deliverable
to Phase 19's already completed lever-1 scope.

**Executable fixtures (GA-3).** `tests/test_clique_reference_obstruction.py`
exercises the lemma, the closed forms and the selector boundary above, using
exact rational determinants and every stabilizer state at `n <= 3`. It also
pins the scope limit and the transport caveats of §2.6. It adds no transport
or projection primitive.
