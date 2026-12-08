> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 8. Projected observables

Material observables are conceptually `PauliSum` expectations of Ritz states, but the Ritz
state is never stored natively. For every observable `Q`, build
`Q_sub[i,j] = ⟨ψ|A_i†QA_j|ψ⟩` through the same bank machinery and evaluate
`⟨Q⟩_k = (c_k†Q_sub c_k)/(c_k†Sc_k)` and transition elements between Ritz roots. A
Hermitian `Q` is mirrored from its upper triangle like `(S, H)`; a non-Hermitian one is not
(`Q_sub[j,i]` is then an independent element), and `expectation` refuses it rather than
quietly returning the real part. The extra word and measurement cost of each projected
observable enters the §6 accounting.
