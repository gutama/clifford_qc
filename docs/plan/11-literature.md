> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 11. Literature index and citation discipline

| # | arXiv | Theme | Integrated disposition |
|---|---|---|---|
| 1 | 2302.11320 | QSCI | Mandatory sampled-subspace baseline; Track A. |
| 2 | 2411.00468 | ext-SQD excited states | Direct chemistry/excited-state comparator; Track A. |
| 3 | 2407.08696 | CEO-ADAPT-VQE | Constrains Paper A framing; pool benchmark deferred until after Track A. |
| 4 | 2409.03747 | Oscillator-qubit | Qumode layer declined; retain symmetry-post-selection accounting only. |
| 5 | 2301.10196 | Overlap-ADAPT-VQE | Motivates overlap-targeted A-CASE selection; Phase 11. |
| 6 | 2412.13839 | Time-evolved QSCI | Time-evolved QSCI input; Phase 16A, shipped as an input with no comparison run. |
| 7 | 2302.03052 | Projection-based embedding | Interface boundary only; Phase 18. |
| 8 | 2606.30551 | Generative-ML QSCI | Withdrawn; do not cite. Use paper 14 instead. |
| 9 | 2501.14968 | Measurement review | Fully commuting grouping context; Track B. |
| 10 | 2305.04783 | Folded-spectrum VQE | Second moments, variance, folded spectrum; Phase 15. |
| 11 | 2606.05968 | BK symmetry trap | Not evidence for the headline claim; mapping regression motivation only. |
| 12 | 2409.11210 | MORE-ADAPT-VQE | Positioning reference; the declared uniform-weight shared-QE variant now has a twelve-cell exact breadth comparison, with mixed target outcomes (§5, Phase 17). |
| 13 | 2311.01393 | FLDC barren plateaus | Positioning only; build nothing. |
| 14 | 2607.20585 | ML-compact QSCI subspaces | Compactness comparison structure; unrefereed benchmark claims require reproduction. |
| 15 | 2011.10027 | Contextual subspace VQE | Kirby, Tranter & Love. The method family R4a's contextual arms sit in; `subspace/contextual.py` implements its commuting half only. Cite for the noncontextual/contextual split. |
| 16 | 2207.03451 | Unitary partitioning × CS-VQE | Ralli, Weaving, Tranter, Kirby, Love & Coveney. Owns the anticommuting-clique half of CS-VQE, which is Phase 19's lever 2. Reusable; never announceable. |
| 17 | 1907.09040 | Unitary partitioning | Izmaylov, Yen, Lang & Verteletskyi. The measurement-side clique reduction behind Phase 19's lever 1. |
| 18 | 2609.10078 | Unbiased questions, spin factors, hyperbit | Hance. Source of §3.6's framing — unbiased ⟺ anticommuting, maximal sets odd (`2q+1`), and the Majorana/parity-superselection reading that supplies §3.6's no-go. A foundations paper: cite for those algebraic statements only, never as chemistry-method evidence. |

**This project's own public preprints** — cite as prior art, never as forthcoming
(§1.2): **P1** [2608.00560](https://arxiv.org/abs/2608.00560), A-CASE;
**P2** [2608.08739](https://arxiv.org/abs/2608.08739), DA-CASE.

**GA structural-preconditioner sources** (§3.5). These entered through an external
design note; each row records what the source actually supports, because two of the
four were cited there for a slightly stronger claim than their abstracts carry.

| # | arXiv | Work | Integrated disposition |
|---|---|---|---|
| P-BK | 1208.5986 | Seeley, Richard & Love, *The Bravyi–Kitaev transformation for quantum computation of electronic structure* | The `O(log n)`-vs-`O(n)` support argument behind the encoding-locality axis. Cite for BK's asymptotic operator support; it is **not** evidence about `W`, which §6.2 shows is encoding-invariant. |
| P-ENC | 2602.07151 | Chien, Chiew, Harrison, Necaise, Wang, Mudassar, McLauchlan, Henderson, Scuseria, Strelchuk & Whitfield, *Putting fermions onto a digital quantum computer* | Review of fermion-to-qubit encodings; the reference for §3.5's framing of JW/BK as two representations of one fermionic algebra. Treat as a review: attribute the Majorana→Pauli formulation to it only after checking the text, which the design note did not do. |
| P-IDEM | 1705.06600 | Ul Haq & Kauffman, *Iterants, Idempotents and Clifford algebra in Quantum Theory* | Supports §3.5C: projections/idempotents are native Clifford structures, not bolted-on matrix constructions. It does **not** establish the minimal-left-ideal treatment §3.5D uses — that needs a separate source or an in-repo derivation before any manuscript leans on it. |
| P-GAGATE | 2606.12480 | Amraoui & Toffano, *Geometric Algebra Quantum Gate Decomposition* | Pauli group identified with blades up to global phase; Clifford operators as products of π/4 Pauli rotors. Confirms §3.3's existing "blades up to phase" reading and is the natural source if the measurement-grouping idea of §3.5's out-of-scope note is ever pursued. Not used for structural restriction. |
| 15 | 2607.16869 | Correlation rank and Clifford-accessible measurement | Test the explicit invariant first; benchmark claims remain unverified. |

**Actionable hygiene.**

- **arXiv:2606.30551** was withdrawn by arXiv administrators because the submitter did not
  have the rights to agree to the licence at submission. It must not enter either
  bibliography. For related RBM/configuration-recovery content, cite **arXiv:2607.20585**
  and label its benchmark evidence as unrefereed until reproduced.
- **arXiv:2606.05968** is not evidence for an intrinsic Bravyi–Kitaev symmetry trap or
  one-cycle FCI convergence. Its stated fixed-UCCSD derivative and ADAPT commutator gradient
  are the same derivative for the same anti-Hermitian generator, while its claimed FCI states
  retain large commutator gradients. Use it only to motivate mapping-consistency regression
  tests.
- **arXiv:2607.16869** supplies an explicit structural claim that can be tested
  independently. Separate a reproduced parity/X-rank invariant from its unreproduced
  shot-reduction benchmarks.

The mapping regression suite motivated by paper 11 must check exact energy invariance across
mappings; correctly encoded reference states; equality of finite-difference, analytic, and
commutator gradients; and separate measurement of Pauli weight, distinct-word count, grouping
cost, and compiled circuits (R2, §5).

**Completed breadth and positioning limits.** The dedicated MORE-ADAPT comparison
now ships (§5, Phase 17). It tests the explicitly declared uniform-weight shared-QE
variant, without claiming a reproduction of the paper's full pools, references
or enhanced circuits. FLDC barren plateaus remain positioning for
finite-depth ADAPT circuits only — A-CASE solves a generalized eigenproblem and has no
variational trainability landscape. Circuit-native real-time A-CASE: Q8 and Phase 16B, not an
incremental generator; 16B's decision programme ended `CONDITIONAL` and did not authorize it.
