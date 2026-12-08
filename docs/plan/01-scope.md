> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 1. Scope and positioning

`clifford_qc` is a **correlated active-space and lattice-model solver**, not a
general materials suite:

```text
DFT / Wannier / embedding  →  effective many-body Hamiltonian
                           →  clifford_qc (this plan)
                           →  energies, states, correlations, response
```

It does not compute band structures, forces, phonons, or geometry optimization;
established DFT codes own that layer. `clifford_qc` solves the small-but-hard
correlated subproblem (active spaces, Hubbard/Kanamori clusters, impurity
models, spin lattices) that downfolding or embedding produces, and returns
energies, low-lying spectra, and material observables — and, through the
Phase 18 fragment-solver callback, the one- and two-particle density matrices
an embedding loop consumes.

**Method stack (three tiers).**

1. **WISE–A-CASE (PRD)** — Davidson/preconditioned residual growth is the
   primary accuracy engine; the WISE layer reuses the global Pauli-word bank and
   owns stabilized measurement and inference. A-CASE supplies the
   operator-response span machinery and the matched infrastructure comparator.
2. **Exact references** — dense `exact_ground`, PySCF FCI metadata, the
   scipy-sparse `eigsh` tier (`sparse.py`), and the sector-restricted spinor
   backend with matrix-free Lanczos for `n` beyond dense reach. Baselines, not
   the identity.
3. **ADAPT-VQE** (Paper A machinery, complete) — the variational comparison
   point at matched operator budget.

### Identity, naming and terminology

*Moved from the former front page; the short form is in [PLAN.md](../../PLAN.md).*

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

**Conceptual contract and implemented paths.** Geometric algebra supplies the
specification language for structural admissibility (§3.5). Candidate builders,
reference-aware Pauli checks, and the shared `Restriction` primitive enforce the
corresponding conditions on encoded operators. JW, parity, and BK provide qubit
representations of the same fermionic problem (§6.2); the shipped solvers and
pipeline do not invoke a separate GA structural-preconditioner stage.

| Responsibility | Specification or implementation |
|---|---|
| Structural admissibility | Stated in GA through parity, sectors, reference action, and action equivalence (§3.5) |
| Encoded admissibility checks | Pauli candidate construction, reference-aware leakage checks, and congruent restrictions |
| Dynamical usefulness | A-CASE / PRD numerical basis selection (§4) |
| Measurement and inference | Shared Pauli-word calculations and WISE (§6); cost depends on encoded locality |

The division of labour is **admissibility stated in GA and checked in Pauli;
dynamical usefulness ranked numerically**. Sector membership and nonzero reference
action are algebraic conditions, not questions for a residual score to settle
statistically. Their specification does not decide which admissible direction
lowers the energy.

The G1 benchmark starts from JW Pauli images; "pre-encoding" describes the
representation-independent specification, not every implementation step. Filter C
executes through the declared `parity+2q` arm using `Restriction.transport`, which
applies the chosen encoding and sector compression. Filter E removes redundancy
from the broad Majorana pool but removes nothing from the excitation pool the
package already builds.
At the matched cap the chain reconstructs that pool, so G2–G3 are retired (§5).
These results establish neither an additional solver stage nor a resource saving
or a smaller Hilbert space (§1.2(5), §14).

The method is A-CASE, never "ACSE": in quantum chemistry ACSE is the
anti-Hermitian contracted Schrödinger equation (Mazziotti and successors), still
active in contracted quantum eigensolver research, and colliding with it would
corrupt literature searches and referee context. Terminology discipline: the
working space is a **Clifford-algebra operator-response subspace**. `P_j|ψ⟩` are
Pauli-orbit directions; `G_j|ψ⟩` with `G_j = -i/2·[H,P_j]` are commutator-response
directions (Pauli sums, not Clifford transformations); `H^k|ψ⟩` are Krylov
response states; genuine **Clifford-group orbit** states (versor/stabilizer
transforms of a reference) are one candidate family among several, not the
generic case. Compound generators need not be versors.

### 1.1 Minimum viable materials-facing showcase — shipped

`models/effective.py` is the narrow boundary the diagram above was missing. It
reads the versioned schema `clifford_qc.effective_hamiltonian.v1`: a Hermitian,
spin-independent Wannier one-body matrix, local `U_i`, chemical potential,
energy-unit label, explicit interleaved spin-orbital reference, and optional
provenance. It builds the ordinary second-quantized Hamiltonian and maps it
through the package's existing Jordan-Wigner layer. It does **not** claim to run
DFT, Wannierization, cRPA, or DMFT.

The canonical integration rung is the two-site Hubbard dimer (`t=1`, `U=4` eV,
four qubits, sector `N=2, S_z=0`) — the smallest system that exercises the whole
output contract while retaining an independent oracle:

| output | A-CASE showcase | independent check |
|---|---:|---:|
| ground energy | `-0.828427125 eV` | `(U-sqrt(U^2+16t^2))/2`, and the sector-exact backend |
| average double occupancy | `0.073223305` | `dE_0/dU / 2` (Hellmann-Feynman) |
| `<S_0.S_1>` | `-0.640165043` | `-3/4 (1-2d)` |
| `<S^2>` | `< 1e-12` | singlet invariant |
| staggered-spin line | `omega=0.828427125 eV` | `0 - E_0` (the `S_z=0` triplet sits at 0) |
| staggered-spin weight | `0.853553391` | `1-2d`, and the Lehmann sum rule |
| `chi(0)` | `2.060660172 1/eV` | `2w/omega` |
| response basis | `M=4`, rank `4`, `kappa(S)=1` | sector dimension `4` |

Every row but the last is checked against arithmetic that shares no code with
the projected-observable route that produced it, which is what makes it an
oracle: comparing a projected observable against another projected observable
would agree with itself under a systematic error. The last row is not a
compactness result and is not offered as one — `M = 4` **is** the sector
dimension, so the response arm is full configuration interaction in that sector,
chosen deliberately so the Lehmann lines are exact while the adaptive arm is
scored separately on the energy.

The benchmark is intentionally labelled synthetic: it proves that an effective
Hamiltonian can cross the software boundary and produce energies, projected
state coefficients, correlations, and response. It does not establish materials
accuracy or a quantum advantage.

### 1.2 Public preprints — what is already reported

Three manuscripts from this repository are public. They are the project's own prior
art: a future manuscript may **extend, sharpen, or contradict** them, but it may
not present their content as new, and any claim of novelty has to say what it adds
on top of these three.

| # | arXiv | Title | Submitted | Source in tree |
|---|---|---|---|---|
| P1 | [2608.00560](https://arxiv.org/abs/2608.00560) | Adaptive operator-generated subspaces for effective many-body Hamiltonians | 1 Aug 2026 | `paper_acase/`, restored from `67ea0dd` |
| P2 | [2608.08739](https://arxiv.org/abs/2608.08739) | DA-CASE: reusable measurements for adaptive quantum subspaces | 9 Aug 2026 | `paper_dacase/` (current) |
| P3 | [2609.23059](https://arxiv.org/abs/2609.23059) | clifford_qc: A Python Toolkit for Quantum Simulation | 19 Sep 2026 | `paper_architecture/`; v1 is `fcceae2`, v2 is prepared as a replacement |

All three are Utama & Dipojono. P1 and P2 originally shared one manuscript directory in
sequence: `paper_acase/manuscript.tex` carried P1's title through commit `67ea0dd`
and was retitled to P2 afterwards. The published P1 text sources are now restored
byte-for-byte under `paper_acase/`, with their source-commit/blob
manifest and independent snapshot/manuscript checks, and P2 lives in
`paper_dacase/`. Before 14 November 2026 those two trees were named
`paper_a_case_subspaces/` and `paper_acase/` respectively, so an older
reference to `paper_acase/` means the P2 tree.

The P2 tree is at revision 2 (14 November 2026); revision 1 is preserved at
the tag `dacase-arxiv-v1.0.0`. Revision 2 moves the
dyadic-hierarchy and finite-shot tables, and the prose quoting them, to the
committed records, so the manuscript now carries the §6.6 values rather than the
August ones. `paper_dacase/README.md` lists every changed value; none of the
numbers quoted below changes.

**What P1 established.** A-CASE as a single-reference, operator-generated
Rayleigh–Ritz method: matrices reconstructed from one shared Pauli-expectation
bank; adaptive growth scoring overlap-aware local pencils and rejecting symmetry
leakage and near-linear dependence; the mapped sector of linear H₄ / STO-3G
CAS(4e,4o) matching independent determinant FCI; comparison against ADAPT-VQE
variants at matched budget; and the executable path from an effective Hamiltonian
to energies, correlations, and response (§1.1). Explicitly **not** claimed there:
materials accuracy, favourable scaling, quantum advantage.

**What P2 established.** The measurement-reuse layer: basis states generated from
a single reference; Hamiltonian and observable matrices reconstructed from cached
Pauli expectations rather than from separately prepared states; identical
nine-dimensional subspaces and energy precision across generator resolutions while
the required word bank falls 7371 → 2240; commuting settings 913 → 64 across the
dyadic hierarchy; and covariance-aware shot allocation cutting projected-matrix
variance by 68.9%. Explicitly **not** claimed there: hardware demonstration,
scaling result, quantum advantage — the authors' own words are "small-instance
exact and Monte Carlo results".

**What P3 established.** The software and its evidence: the operator-centric
representation, the prepare/solve/validate molecular pipeline, measurement reuse
on a fixed reference, the interfaces, numerical assumptions and memory policies,
and the quantitative benchmark record with its CI census. Device costs use
illustrative card assumptions, and the fixed-functional shot certificate is not a
certificate of total ground-state error. The prepared v2
(`paper_architecture/ARXIV.md`) adds exact Ritz residuals and folded-spectrum
roots, the preregistered anticommuting-clique comparison (Phase 19), the negative
measured-residual result, the process-isolated storage matrix and the restart
interfaces; until it is uploaded, those additions are reported only in this
repository. Explicitly **not** claimed there: a package-index release, a direct
speed comparison with other operator backends, or measured hardware gains.

**Consequences for the rest of this plan, stated once so they are not re-litigated
per section:**

1. **Word-bank and setting-count reduction on the frozen H₄ bank is already
   reported in P2.**
   `7371 → 2240` and `913 → 64` are P2's numbers. §6.6 and the
   `clifford_hierarchy_*` records reproduce them; they are a regression baseline
   now, not a finding. A new claim in this area has to be about *accuracy-matched
   cost* (§6.1), not about counts.
2. **Covariance-aware allocation is already reported in P2.** The 68.9% variance
   reduction is P2's. Phase 4R and the WISE inference layer may be cited, not
   re-announced.
3. **The exact-arithmetic compactness of operator-generated subspaces is
   already reported in P1.** What remains open — and what the PRD suite's
   negative finite-shot result (§5, Phase PRD) makes the live question — is
   whether that compactness
   survives finite-shot energy accuracy. That, not compactness, is the forward
   claim.
4. **Paper A (§9) is the one written manuscript still unsubmitted.** Its subject,
   certified ADAPT-VQE operator selection, is disjoint from P1 and P2, so it is
   unaffected by the two publications except that it may now cite them as
   companion work rather than as forthcoming.
5. **The GA structural preconditioner (§3.5) is the first newly proposed
   scientific direction in this plan after P2.** Phase G1 is now built and
   measured (`g1_structural_preconditioner.json`); G2 and G3 are not, and are
   retired rather than pending. What G1 established is a structural agreement
   and one pool-dependent marginal, not a resource result: nothing in §3.5 has
   been shown to reduce any cost, any word universe, or any Hilbert space, and
   no part of it may be described as one.
6. **"Paper B" is a manuscript line, not a manuscript.** It named the A-CASE/QSCI
   work of §1–§8; P1 and P2 are its public arXiv outputs. The label survives in
   Phase 12, §7, and the committed records, so it is not renamed — but where the
   text says "Paper B" it now means the unwritten successor in that line (§9,
   naming collision 3). Since 8 December 2026 that successor is one paper,
   defined in §12, item 1: the restart programme's certified finite-shot
   pipeline run across the Phase 12 arms, confronting QSCI and classical
   selected CI at accuracy-matched cost.
7. **P3 is prior art for software and evidence claims.** Capabilities, census
   counts and benchmark results that P3 reports may be cited, not re-announced.
   Once v2 is uploaded, the same holds for its residual, folded-spectrum and
   anticommuting-clique material.
