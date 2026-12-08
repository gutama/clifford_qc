> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 5. Phase ledger

Phases are ordered by dependency; each has a go/no-go invariant. The bank comes
**before** adaptive growth: adaptive selection repeatedly adds rows and columns,
and without cached pair products it would recompute `A_i†A_j` and `A_i†HA_j` many
times — making a sound method look uncompetitive because of a deliberately
temporary implementation.

### Phase 0 — done (merged main)

Exterior layer on `MV` (reversion, wedge, k-vector dot, blade tests), O(1) exact
gradients, deterministic selection, `fermionic_sector_diagnostics`, gate
preconditions, generated paper tables.

The active-support simplicity optimization and named contraction API in §2.6
are follow-up maintenance; their pending implementation does not reopen this
completed original scope.

### Phase 1 — done (`clifford_qc/subspace/`)

`MV.trace_pairing`; `solver.py` with the normalized, thresholded, deterministic
GEP of §4.1 and `SubspaceResult(energies, coefficients, basis_labels,
overlap_eigenvalues, condition_number, effective_rank, resources)`;
`generators.py` for the level-0..3 families; `reference.py` for the dense-matrix
cross-check; `models.chemistry.excitation_multivectors` for the
symmetry-preserving chemistry mode. Two assembly routes, verified equal: the
element-operator route forms `A_i†A_j` and `A_i†HA_j` (the operators Phase 2
caches and Phase 4 must measure, and the only route that can report `W` and
`S_H`); the cyclic route contracts `Tr(A_i†HA_j ρ) = Tr((HA_j)(ρA_i†))` in `2M`
products and `M²` sparse pairings and is correspondingly blind to those metrics.

*Validated* (`tests/test_subspace.py`, `tests/test_subspace_chemistry.py`, and
the `A-CASE` section of `clifford_qc.verify`): `E_sub ≥ E₀` and nested
monotonicity on TFIM, XXZ, and both H₄ legs; exact agreement with the dense
route; `S = S†` bitwise (structural, from the upper-triangle layout, not a
numerical symmetrization); FCI reproduction on H₂ and LiH(2e,2o) to 1e-9 with
four generators, and by a ground-state-projector generator on TFIM; invariance of
the retained subspace, its spectrum, and `κ_S` under random complex generator
rescaling; deterministic eigenbases inside degenerate overlap and Ritz
eigenspaces (canonicalized from the spectral projector, so independent of the
LAPACK basis); Ritz states staying in the reference `(N, S_z)` sector.

*Measured* (H₄ chain, sto-3g, 8 qubits; `E₀ = -2.180317` at r=0.9 and `-1.924431`
at r=1.8; `S_A = max_i |supp(A_i)|`):

| fixed basis | M | rank | ΔE (r=0.9) | ΔE (r=1.8) | κ_S | S_A |
|---|---|---|---|---|---|---|
| A-CASE symmetry-preserving level 1 | 27 | 27 | 7.7×10⁻⁴ | 3.5×10⁻² | 1.0 | 8 |
| word-level QSE, matched budget | 27 | 11 | 4.8×10⁻² | 1.6×10⁻¹ | 8.0 | 1 |
| word-level QSE, full odd-Y pool | 161 | 27 | 7.7×10⁻⁴ | 3.5×10⁻² | 8.0 | 1 |
| fixed Krylov `H^k`, k ≤ 6 | 7 | 7 | 1.5×10⁻⁶ | 2.5×10⁻⁴ | 1.0×10⁸ | 4224 |
| fixed Krylov `H^k`, k ≤ 10 | 11 | 9 | 5.3×10⁻⁹ | 6.4×10⁻⁵ | 3.4×10¹⁰ | 4224 |

*Go/no-go: conditionally met, and not in the way the criterion assumed.* The
symmetry-preserving level-1 basis reaches chemical accuracy at equilibrium with
`M = 27` against a 36-state `(N=4, S_z=0)` sector, spans the same subspace as the
161-word QSE pool at a sixth the basis size, and does so at `κ_S = 1` — but it
does **not** beat fixed Krylov on energy per basis vector, at either geometry.
Krylov wins that column by orders of magnitude. What it pays is exactly the §6
currency: generators 500× wider (`S_A = 4224` vs 8, so wide that the
element-operator route is not affordable on H₄ at all, while the A-CASE basis
assembles in seconds) and `κ_S` of 10⁸–10¹⁰, the conditioning regime where noisy
PSD repair and finite-shot certification (Q2, Q3) are least likely to survive. So
the compactness claim Q1 is **not** established by fixed bases: it rests on
adaptive selection, which is Phase 3.

*TFIM premise check.* `examples/acase_premise_check.py` runs on the shipped
solver: the variational bound and nested monotonicity hold at every level, the
level-0..3 hierarchy closes the gap from 1.76 to 1.8×10⁻², and 37 generators
yield only 12 independent directions — the near-singular-`S` regime that makes
conditioning-aware adaptive selection load-bearing rather than an optimization.

### Phase 2 — done (`subspace/elements.py`)

`MatrixElementBank`: canonical generator IDs (a repeated operator returns the id
it already has; a label rebound to a different operator is an error, since labels
are what records report); cached `A_i†A_j` and `A_i†HA_j` with Hermitian-pair
reuse (upper triangle only — `S_ji = conj(S_ij)` is a property of the layout);
global word-union tracking, including new-versus-reused words per accepted
generator; exact `trace_pairing` assembly reproducing Phase 1 **bit for bit** —
the product order is deliberately identical, since floating-point addition is not
associative and a "mathematically equivalent" rearrangement would make the two
routes' records irreproducible; support/conditioning metrics per build, plus
cached-operator bytes and an opt-in QWC group count (quadratic in `W`, so never a
hidden cost). No finite-shot machinery: the cached coefficient maps *are* the
sufficient statistics Phase 4 reconstructs from measured word means, so that
layer attaches without disturbing this one. Pair products are lazy, so a
candidate that is never scored costs nothing.

**Projected observables (§8) ship with it.** `project_observable(Q) → Q_sub`
through the same element machinery, then `result.expectation(Q, k)` and
`result.transition(Q, i, j)` contract it with the Ritz coefficients.

*Measured (the reason the bank comes before adaptive growth).* Solving every
nested prefix of a basis — the access pattern Phase 3 generates — costs
`M(M+1)(M+2)/6` pair products when each solve reassembles, and `M(M+1)/2` through
the bank:

| trajectory | pair products | wall clock |
|---|---|---|
| TFIM n=4, M=37, reassembling | 9139 | 0.28 s |
| TFIM n=4, M=37, banked | 703 | 0.15 s |
| H₄ r=0.9, M=27, reassembling | 3654 | 13.9 s |
| H₄ r=0.9, M=27, banked | 378 | 2.3 s |

The gap widens with `M` (ratio `(M+2)/3`) and with generator width, which is why
the TFIM speedup is modest — its solves are dominated by the eigendecomposition,
not the products — while H₄'s is 6×. The cost side is memory, and it is not
small: H₄'s 378 cached element operators hold 15 847 distinct words and ~10.6 MB.
That figure is the §6 metric to watch as Phase 3 grows bases, not a footnote.

### Phase 2M — memory-bounded matrix-element bank (adjunct; A–D done, disk-backed storage deferred)

Phase 2 made repeated adaptive solves computationally credible by retaining every
built pair. The larger molecular records expose the other side of that decision:
the resident Python-object bank, rather than the numerical `H` and `S` pencils or
the fixed A-CASE reference, is now the dominant classical-memory allocation. Phase
2M changes only storage and lifetime policy; it may not change the generator family,
selection rule, measurement estimand, or scientific evidence category.

**Evidence and claim boundary.** The committed molecular records provide one
measured anchor and two independent OOM failure witnesses.

- Stretched BeH2 at 14 qubits, candidate pool 204 and final `M = 31` built 5,890
  cached pairs and reached `11,543,863,296` bytes = 10.75 GiB peak RSS
  (`adaptive_peak_rss_bytes`) with a 9.98 GiB adaptive delta
  (`adaptive_peak_rss_delta_bytes`). Its
  `cached_operator_bytes = 2,306,582,856` corresponds exactly to
  `T_coeff = 96,107,619` stored nonzero coefficient occurrences under the current
  24-byte payload estimator.
- The attempted stretched-H2O `M = 31` endpoint was killed by the OOM reaper on a
  15 GiB machine. **The 17.5 GiB this bullet used to attribute that to was wrong,
  and Phase 2M-D has now measured the endpoint instead of extrapolating it.** The
  old arithmetic scaled BeH2's `M = 31` peak by the Hamiltonian word ratio,
  `(1086/666) * 10.75 GiB = 17.5 GiB`; but H2O's own committed `M = 21` run
  already carries its larger word count, so multiplying by the ratio counts it
  twice. Scaling that run's own `6.53` GiB linearly in `M` predicts `9.64` GiB,
  and `run_packed_h2o_feasibility.py` measures `9.69` GiB on a clean process --
  agreement to `0.5%`. So the `M = 31` configuration *fits* under 15 GiB on the
  object backend, and the kill had a different cause. The bullet below is the
  candidate: `11.2 + 9.7` does not fit, and that is the defect the producer's
  explicit inter-molecule delete already repaired.
- A separate sequential run retained BeH2's 11.2 GiB bank as H2O's starting point
  and was also killed on the 15 GiB machine. The producer now writes each molecule
  before continuing and explicitly deletes the preceding bank and runs garbage
  collection. That operational fix is evidence that bank lifetime, not merely
  Hamiltonian input size, controls the process peak.

The A-CASE reference in these runs is not the exponential culprit:
`rho0 = ExactMVBackend().state(model.reference, ())` is a fixed Clifford-stabilizer
density operator with exactly `2^n` Pauli terms and is never evolved during A-CASE
growth. A possible `4^n` density-multivector support belongs only to exact classical
arms with non-Clifford rotor evolution, such as simulated VQE or ADAPT-VQE.

**Aligned storage currencies.** For the cached element-operator family
`O_alpha in {A_i^dagger A_j, A_i^dagger H A_j}`, define

`W_res = | union_(resident alpha) supp(O_alpha) |`,

`T_coeff = sum_(resident alpha) nnz(O_alpha)`, and

`R_reuse = T_coeff / W_res`.

`W_sel` remains the distinct Pauli expectations needed by the selected subspace.
`T_coeff` prices every resident nonzero, including rejected/frontier rows kept by
`retain_all`. `R_reuse` is therefore cross-element word reuse over the *same*
resident population, not removable duplication: the same word normally has a
different coefficient for every pair. The mixed ratio `T_coeff/W_sel` is reported
separately as resident coefficients per selected word; it is not called reuse.
The seven old molecular records preserve `W_sel` but not `W_res`, so their true
reuse multiplicity cannot be recovered without rerunning them. Packed storage
removes representation overhead around intrinsic nonzeros; it does not claim a
reuse-factor deduplication gain. Under the current code
`cached_operator_bytes = 24*T_coeff` exactly, but that estimate excludes Python
dictionary, integer, complex-object and
allocator overhead. The 116-to-24 comparison entered this plan as a packing
hypothesis rather than a promised RSS ratio, and 2M-A has since measured it: one
resident coefficient costs `85.24`--`96.19` bytes, `89.92` pooled, so the headroom
is `3.75x` and not the `4.8x` that estimate implied. The measured figure is the one
2M-B is gated against.

**2M-A — storage ledger and frozen baseline. Done.** The declared extension ships
(`clifford_qc/subspace/projection.py`): `resources()` carries `T_coeff` as
`coefficient_occurrences`, `resident_word_universe`, their aligned reuse
multiplicity, the separate coefficients-per-selected-word ratio, retained and
selection pair counts with their fraction, resident and peak rows, the policy label, and
the evicted/recomputed/spill counters — structurally zero under `retain_all`,
which the checker requires rather than assumes. Measured bytes are deliberately
*not* in `resources()`: the walk is linear in `T_coeff` with an identity set
beside it, and `resources()` runs once per adaptive step, so
`measured_storage_bytes()` is opt-in on the same grounds `qwc_group_count()`
already is. The triple is `run_bank_storage_ledger.py`,
`reference_results/bank_storage_ledger.json` and `check_bank_storage_ledger.py`,
on the five frozen mapping-axis banks, two small exact-A-CASE arms, and the seven
committed molecular records read rather than rerun.

*Three results, one of which corrects this plan.* First, the packing hypothesis
measures **3.75x pooled** (`85.24`--`96.19` bytes per resident coefficient against
the packed `24`, so `3.552`--`4.008x` per bank), not the `116`-to-`24` figure
below: it clears 2M-B's `3x` go/no-go with less margin than that estimate implied,
and the working number is now a measurement. Second, the rate is deduplicated by
object identity — the memoized word product hands every row carrying a word the
same integer object, and a per-row sum overstates the recoverable bytes by `4.7%`,
in the direction that flatters the phase. Third, applying the minimum *observed*
small-bank rate to each committed row's recovered `T_coeff` attributes
`63.4%`--`72.4%` of recorded peak RSS to resident coefficient payload on all four
large banks. This is a measurement-calibrated extrapolation, not a direct
measurement and not a proven lower bound for a larger CPython dictionary. Read
beside the two independent OOM witnesses above, it supports the diagnosis that the
bank, not the pencils or fixed A-CASE reference, dominated the failed runs. The
three small rows are reported separately — `hf` carries a `2.94` GiB peak against
`0.06` GiB of attributed payload — because a per-run baseline sets their peak.

*Peak, not delta, is the denominator used by that attribution.*
`adaptive_peak_rss_delta_bytes` subtracts the resident size at the start of the
adaptive block, so a process that had already allocated and freed memory hands the
bank pages the allocator still holds and the delta understates it. That is the
sequential-run mechanism recorded above, not a hypothetical, so the delta fraction
is a lower bound whose denominator depends on run history.

*And one allocation neither remaining lever reaches.* `_word_mul_unchecked` is
memoized at `maxsize=1_000_000`. Counting only the per-entry key and value tuple
containers gives a `120,000,000`-byte = `0.112` GiB floor; boxed referents are
excluded because they may be shared, as are the cache hash table and LRU nodes.
That allocation is a ceiling of at least `0.112` GiB that 2M-B's
packing and 2M-C's eviction both leave in place. On the small banks it exceeds the
resident coefficient payload; on the committed molecular banks it is a constant beside rows one
to three decades bigger, so it is not a competing explanation for the two OOM
failures — but a packed bank meeting its `3x` target still carries it, and the
end-to-end 15 GiB test is where that shows up.

Recovering `T_coeff` for the existing records from `cached_operator_bytes/24` is
exact — the checker fails a nonzero remainder rather than rounding — and none of
their scientific results is rerun or relabelled. Retained-pair fraction is reported
separately and re-derived per row: the committed molecular rows retain
`M(M+1)/2 = 3.0--8.8%` of the pairs they built, so 91.2--97.0% are frontier or
rejected-pair storage, and the two adaptive arms reproduce the effect at `16.7%`
and `10.2%` on a live frontier. That ratio is eviction headroom, not an achieved
speedup. The record carries no go/no-go outcome at all — its verdict is
`baseline_only_no_go_no_go_evaluated` and the checker fails any other value —
because 2M's gate asks for a measured reduction from an implementation that does
not exist yet.

**2M-B — packed CSR/SoA coefficient bank. Done; first go/no-go clause graded.**
`clifford_qc/subspace/packed.py` ships one canonical global word table and CSR rows
over it — `indptr`, word indices, contiguous coefficient data — in both an
interleaved `complex128` layout and a structure-of-arrays real/imaginary one.
`MatrixElementBank` selects it with `storage="packed"`; the triple is
`run_packed_bank_storage.py`, `reference_results/packed_bank_storage.json` and
`check_packed_bank_storage.py`. The `MatrixElementBank` public semantics are
unchanged, and the **object backend stays the default**: 2M-A's committed record
prices it and 2M-D has to rebuild it, so changing the default before this phase
was graded would have invalidated the baseline it is graded against.

*"Canonical word order" had to mean generation order, and that is a correction to
the sentence above.* `MV.trace_pairing` iterates the *smaller* operand's dict in
insertion order, and 54–84% of resident rows are smaller than the reference, so the
row drives the summation for most matrix entries. Storing a row's words ascending —
the natural CSR reading of "canonical" — moves 4–17% of `S`/`H` entries by up to
`3.1e-13`, which breaks Phase 2's promise that the bank reproduces
`solver.projected_matrices` to the last bit. Each row therefore carries ascending
`indices` for binary-search probes *and* a `generation` permutation replaying
emission order; `4 + 4 + 16` is the same `24` bytes `MV.memory_estimate` already
modelled. Both backends agree bitwise on `S`, `H`, every entry, materialized
operators, `W`, `T_coeff` and selected labels, and the producer refuses to emit a
priced row whose equivalence check fails.

*The reduction is a function of coefficient reuse, and that is the finding.* Packed
rows cost exactly `24.00` bytes per coefficient on every bank — row-only that is
`3.55`–`4.01x`. The rest is paid per distinct *word*, so the total is
`24 + (table + shared codes)/reuse` with reuse `= T_coeff/W`. Measured over ten
banks spanning `33.8x` in reuse, the total runs `1.72x` at reuse `1.51` to `3.73x`
at reuse `50.88`.

*The word table holds no Python objects, and shrinking it moved the threshold.*
A `list` of codes beside a `dict` mapping code to index measured `101.4` bytes per
word — `8.5` of list pointers, `36.9` of dict slots, `28.0` of boxed codes and
`28.0` of boxed *index* integers. An int64 code array beside an open-addressed
int32 slot array at half load measures `16.3`–`22.7`. Before that change
`hubbard_2x2` at reuse `1.51` came out at `0.94x` — packing cost *more* than the
dictionaries it replaced — and the lowest reuse clearing `3x` was `17.49`. After
it, no bank is a net loss and the threshold falls to `9.60`. Retained bytes now
decompose into three terms rather than two: the packed rows, the numpy table, and
the distinct word-code integers, which the table no longer references but which
stay resident through `_universe` under either backend — so both sides charge them
once, and the checker fails a record reporting zero for them.

The measured ladder separates its observed 3x crossings: lowest clearing reuse
is `9.60`, highest failing is `7.16`. The historical molecular ratios
`35.1`–`154.9` use selected-subspace words, so they are **upper bounds** on
resident reuse. They cannot establish that those banks clear 3x. The corrected
outcome is `reached_on_measured_banks_historical_banks_ungraded`; historical
measurements are preserved, and only their interpretation changes.

*Graded: one clause of three.* This record grades the `3x` storage reduction only.
It does not grade 2M-C's separately tested streaming bound, and it does
not grade the stretched-H₂O `M = 31` end-to-end test, which stays 2M-D's. **Nothing
in it licenses a claim that Phase 2M passes.** Two costs are recorded rather than
smoothed over: an uncached re-solve is ~20x slower, because every coefficient
crosses a numpy-to-Python boundary to keep the arithmetic bit-identical; and the
numpy table's probe is a Python loop where a `dict` lookup was C. That probe is now
vectorised over a whole row — `intern_many` settles the first probe for the batch in
numpy and falls back to the scalar path only on an empty slot or a collision —
measuring `289` ns a word against the scalar `859` and a dict's `94`, which brings a
packed bank build to `1.48x` the object backend from `1.58x`.
`interleaved` and `soa` hold identical bytes on every bank — checked, not assumed —
with `soa` marginally slower, so `interleaved` is the default.

**2M-C — explicit frontier lifetime policies.** `retain_all` and opt-in
`stream_recompute` now ship with object or packed rows. Streaming retains compact
support/scalar history and a selected block plus a bounded pair frontier. Packed
segments release array capacity on eviction. Small-system tests preserve matrices,
adaptive decisions and sampled reconstruction; the full molecular performance
matrix is now complete; see 2M-D. Disk-backed storage is deferred until a measured workload
requires it. See [molecular/PIPELINE.md](../../molecular/PIPELINE.md) for the separated preparation, solve
and optional validation commands and the exact memory boundary.

The intended policy interface is:

| policy | retained data | intended use |
|---|---|---|
| `retain_all` | every materialized operator row | current baseline; minimum recomputation |
| `stream_recompute` | scalar `S,H` entries, retained-basis rows, and one bounded candidate batch | exact selection when memory is binding |
| `disk_backed_csr` | packed functionals in an mmap/spill store plus the active batch | finite-shot compilation or repeated reconstruction beyond RAM |

For exact selection, an operator may be discarded after its scalar entry, support
ledger and canonical packed row have served the chosen policy. For finite-shot
selection it may be discarded only after its word functional is durably compiled;
measurement reconstruction still needs every intrinsic coefficient. Eviction must
therefore expose recomputation and I/O as costs rather than present memory reduction
as free.

**2M-D — equivalence and performance matrix.** On H4, equilibrium and stretched
BeH2, and equilibrium and stretched H2O, compare all policies at identical candidate
ordering and basis budget. Require exact equality of `W_sel`, cumulative logical
coefficient occurrences and pair ownership, selected labels, rejection decisions,
stopping reason, evidence label and resource scope. Resident `W_res`, `T_coeff`
and rows may differ under eviction; compare them as storage outcomes, not
numerical invariants. Require bitwise `S`, `H` and energies where canonical accumulation order is
preserved; otherwise use a declared tight tolerance and record the first source of
rounding-order divergence. Report bank-build time, recomputation time, spill I/O,
peak and delta RSS, packed bytes and actual bytes per coefficient.

**The process-isolated C/D matrix is complete on its declared exact workloads.**
`benchmarks/PHASE2M_POLICY_DECLARATION.md` and
`benchmarks/configs/bank_policy_matrix.json` freeze five systems and four storage/lifetime
arms. `run_bank_policy_matrix.py` launches every arm in a fresh interpreter, with
full candidate pools, identical 30-addition budgets and stopping rules, a 32-pair
streaming frontier, a 15 GiB RSS ceiling and explicit failure records. The worker
records all projected pencils, candidate decisions and logical resource history;
`check_bank_policy_matrix.py` independently checks them and optionally rebuilds
final pencils by direct products in separate reference processes. The frozen
campaign ran from clean execution source `e00d64a` on a 32 GiB container; its
record was committed alone in `337ae73`. All twenty cells completed below the
unchanged 15 GiB ceiling and six-hour deadlines, with exact scientific/logical
equality. Both observation checking and strict IEEE-byte direct pencil rebuilds
pass. The checker preserves the frozen generator registration order, including
conjugation's signed zeros, and checks the recorded Python minor release and
each worker's full interpreter identity. The unit tests use undeclared fixtures.

On the stretched-H2O full-pool `M = 31` case, peak process RSS was
`9.873 / 3.666 / 3.201 / 2.626 GiB` for object retain, packed retain, object stream
and packed stream respectively. Parent wall times were
`14.39 / 25.31 / 20.89 / 26.15 minutes`. Packing and streaming reduce observed
process memory here while taking longer; their savings do not multiply.
These instrumented, single-host costs are distinct from intrinsic coefficient
storage bytes. The prior same-process measurements remain historical evidence,
not directly comparable timings. Disk-backed storage remains conditional on a
measured finite-shot need and is not implemented. See the complete matrix and
interpretation in `REPRODUCING.md`.

*The end-to-end feasibility clause has run, and it passes without discriminating.*
`run_packed_h2o_feasibility.py` and `reference_results/packed_h2o_feasibility.json`
execute the stretched-H2O `M = 31` configuration under a 15 GiB ceiling enforced by
a sampling thread rather than by the OOM killer, from the FCIDUMP the failing run
wrote, at the pipeline's own uncapped 140-candidate pool and unchanged basis budget.
**Both backends complete.** Object peaks at `9.69` GiB in `31.6` minutes, packed at
`5.56` GiB in `140.9` minutes; both reach `M = 31`, build the same `3,906` pairs and
the same `T_coeff = 91,969,227`, and return *bitwise identical* ground energies and
basis labels — the strongest equivalence evidence in the phase, and at production
scale rather than on a test bank.

So the clause is satisfied, and it is also **not a discriminating test**: its premise
was that this configuration fails on a 15 GiB machine, and on a clean single-molecule
process it does not. A gate both arms pass cannot measure what packing contributed.
What packing did contribute is measured beside it — peak `9.69 -> 5.56` GiB
(`1.74x`), and adaptive delta `9.54 -> 1.76` GiB (`5.4x`) — with two caveats stated
rather than smoothed: the two arms shared one process and the packed arm ran second,
so its *peak* carries the allocator's retained pages from the object arm while its
*delta* does not, which makes `1.74x` an understatement and `5.4x` the cleaner
figure; and the packed arm is `4.46x` slower here against `1.48x` at `n = 8`, a
scaling regression this phase has measured but not diagnosed.

**Go/no-go.** The packed representation must reduce resident coefficient-storage
bytes by at least 3x at unchanged `T_coeff`. A streaming policy must bound live
operator rows by the retained block plus its declared candidate batch, rather than
by all historically scored candidates. The primary end-to-end feasibility test is
the previously failing stretched-H2O `M = 31` configuration completing below 15 GiB
without shrinking its candidate pool, word universe, or basis budget. Packing and
eviction effects are reported separately and together; no multiplicative
`4.8x * 12x` or approximately 58x claim is allowed until the combined implementation
is measured.

Phase 15's runtime storage gate now checks a finite coefficient-occurrence
budget before each scoped `SecondMomentBank` construction (§5, Phase 15).
It supplies admission beyond the five frozen banks without claiming a Phase
2M pass or a peak-memory bound. Packed and streaming `(S, H)` backends still
retain second-moment observable rows as object multivectors.

### Phase 3 — done (`subspace/adaptive.py`)

`run_acase` grows the basis one generator at a time on top of the bank:
generalized-2×2 predicted lowering (closed form, overlap block carried
explicitly), scale-free residual coupling, linear-dependence rejection,
`energy_history`, per-step `GrowthRecord`s carrying conditioning and word costs,
an optional cost-aware score `ΔE/(1+new words)^γ`,
`fermionic_excitation_generators` as the chemistry default with `sector_leakage`
reported per accepted generator (and sector-breaking candidates rejected when
`leakage_tol` is set), and `adapt_warm_start` for growing around an ADAPT-VQE
state.

Three details are load-bearing, and each is pinned by a test that fails under the
obvious alternative:

- *The overlap block is not optional.* Assume the candidate is orthonormal to the
  current Ritz vector, and a candidate that **is** that vector times 3.5 scores
  over a Hartree of predicted gain; the generalized 2×2 scores exactly zero.
- *Rejection is measured against the retained subspace, not the Ritz vector.* A
  candidate duplicating some other basis direction sits at a perfectly healthy
  angle to the Ritz vector, passes the weaker test, and makes `S` singular — the
  thresholded solve then discards it after it has been paid for.
- *The 2×2 deflation needs a floor.* Below an orthogonal fraction of ~1e-12 the
  deflated diagonal is a genuine 0/0, and double precision returns noise that is
  not small: a parallel candidate lands at −6 instead of −4, two Hartree of
  fabricated lowering. The conditioning floor sits four orders above it, so live
  scoring never reaches the cliff.

*Validated:* `E_sub ≥ E₀` and monotone `energy_history`; **predicted lowering ≤
actual lowering** at every step (`span{Ψ_m, χ}` sits inside `span{basis ∪ χ}`, so
the 2×2 can only underestimate); adaptive ≤ fixed basis at equal size on TFIM,
XXZ, and both H₄ legs; deterministic and scale-invariant selection; convergence
cross-checked against the dense `dense_residual_norm` that §4.4 keeps out of the
projected API.

*Measured, TFIM n=4 from the model's own reference `|++++⟩`
(`examples/acase_adaptive.py`):*

| M | A-CASE | κ_S | fixed Krylov | κ_S | fixed QSE | ADAPT-VQE |
|---|---|---|---|---|---|---|
| 3 | 4.1×10⁻⁸ | 3.6×10² | 2.3×10⁻² | 1.8×10² | 7.6×10⁻¹ | 2.7×10⁻¹ |
| 5 | 4.0×10⁻¹⁰ | 8.8×10² | 1.6×10⁻⁶ | 1.2×10⁴ | 5.2×10⁻¹ | 1.3×10⁻² |
| 7 | 8.9×10⁻¹⁶ | 9.2×10² | −1.8×10⁻¹⁵ | 1.8×10⁷ | 5.2×10⁻¹ | 7.1×10⁻¹⁵ |

The criterion is met on the spin model: A-CASE matches or beats every baseline at
matched budget, and where fixed Krylov finally catches up it does so at
`κ_S = 1.8×10⁷` against A-CASE's `9.2×10²` — five orders of conditioning, the
currency Q2 and Q3 are denominated in. Warm-starting from a 2-operator ADAPT state
improves M=5 further, 4.0×10⁻¹⁰ → 2.0×10⁻¹¹.

*Measured, H₄ chain (symmetry-preserving candidates, `leakage_tol=1e-9`; every
accepted generator leaks < 1e-12 and `κ_S = 1` throughout):*

| M | A-CASE (r=0.9) | fixed prefix | ADAPT-VQE | A-CASE (r=1.8) | ADAPT-VQE |
|---|---|---|---|---|---|
| 4 | 1.87×10⁻² | 5.61×10⁻² | 1.87×10⁻² | 8.54×10⁻² | 3.86×10⁻² |
| 6 | 9.36×10⁻³ | 5.61×10⁻² | 9.72×10⁻³ | 4.09×10⁻² | 2.33×10⁻² |
| 9 | 3.02×10⁻³ | 5.61×10⁻² | 2.38×10⁻³ | — | — |

Against the fixed prefix the gain is decisive at every size — the natural ordering
emits singles first, and on a closed-shell determinant those contribute almost
nothing, so the fixed basis stalls at 5.6×10⁻² while adaptive selection takes the
doubles that matter. Against ADAPT-VQE the honest reading is a draw at equilibrium
(ahead at M=6, behind at M=9) and a **loss on the stretched geometry**, where
ADAPT reaches 3.9×10⁻² against A-CASE's 8.5×10⁻² at M=4. A linear span of singles
and doubles on an HF reference is the wrong object for a strongly multireference
state; the answer is compound generators and competing-order references (§4.2
level 4), not more of the same family.

### Phase 4 — done (`subspace/measured.py`)

Certification here is a **new nonlinear statistical problem**: `(H,S)` are
estimated, the retained eigenspace is data-dependent, the Ritz pair `(c,E)` is
data-dependent, and residual couplings and 2×2 lowerings are nonlinear functions
of correlated estimates. The gradient best-arm code assumed linear estimators; it
did not transfer unchanged. What did transfer is the shape: everything the
subspace needs is a linear functional of Pauli-word means, and `WordFunctional`
is that object — the single place shots enter, with `estimate`, `variance`, a
covariance-vector product, an exact (infinite-shot) evaluation, and arithmetic,
so a difference of functionals is a functional.

- *4A — shared grouped measurement.* `SharedMeasurement` measures a subspace's
  whole word universe through QWC groups and reconstructs every entry from the
  same shots; the lower triangle stays the conjugate by construction rather than
  an independent noisy estimate. Its `exact_matrices()` walks the same
  reconstruction with exact means and reproduces the Phase-2 matrices to
  5×10⁻¹³, which is the acceptance criterion for the infinite-shot limit. The
  identity word is never measured: `⟨I⟩ = 1` is known, and reporting it as
  measured would inflate the empirical-Bernstein range of every group reading it.
- *4B — asymptotic uncertainty.* `ritz_uncertainty` linearizes:
  `dE = Σ_w q_w dμ_w` with `q` the word coefficients of `B†(H−E)B`,
  `B = Σ_i c_i A_i` — one *real* functional (that operator is Hermitian), so the
  Jacobian of the Ritz value with respect to every word mean is a single
  bank-derived object. `bootstrap_ritz` resamples the grouped histograms and
  reruns the whole nonlinear pipeline as the cross-check. Both are labelled
  `asymptotic` / `heuristic`; `Interval.certified` is False for both.
- *4B-R — nonlinear response uncertainty (`subspace/measured_response.py`).*
  `ResponseMeasurement` extends the shared universe to a Hermitian projected
  observable `Q_sub`; `bootstrap_response` resamples the grouped joint histograms
  and reruns `(S,H,Q_sub)` reconstruction, overlap thresholding, the generalized
  eigensolve, transition amplitudes, squared weights, gaps, susceptibility, and
  optional broadening. Root-resolved lines are emitted only for isolated ordered
  roots; rank changes and root collisions are counted. The result is always
  `heuristic` and never certified. A finite-sample response certificate remains a
  separate matrix-pencil confidence-set problem.
- *4C — finite-sample growth certificate by sample splitting.*
  `run_certified_acase` spends a construction batch on `(S,H)`, freezing the
  thresholded subspace, its Ritz pair, **and the candidate norms**; an independent
  certification batch bounds each candidate's residual coupling with those held
  constant. `|r| = √(Re² + Im²)` is not linear, so the interval is a rectangle
  over the two real functionals with the union bound paid explicitly over
  `2·(#candidates)` events. Growth happens only when a candidate's lower bound
  clears the threshold; otherwise the run **abstains** and stops.

The norm subtlety is worth stating because it was easy to get wrong: the coupling
must be normalized by `‖A_a|ψ⟩‖` or the ranking would depend on how a candidate
happens to be scaled, but dividing by a quantity estimated from the *same* batch
would make the statistic a ratio of correlated estimates and void the
certificate. The construction batch is what makes the norm a constant.

**Covariance discipline** (honored): no dense covariance over `(H,S)` entries is
ever formed. The grouped joint histograms stay the sufficient statistic and
`WordFunctional.covariance` computes one covariance-vector product on demand;
comparisons need no covariance object at all, since a difference of linear
functionals is a linear functional. One bug found this way and worth recording:
several QWC groups can be *able* to read the same word, and attributing it to
each capable group inflated every variance by that multiplicity — caught only by
comparing the predicted `σ` against a Monte-Carlo spread, which is now the test.

*Measured (TFIM n=4, 40 measurement seeds, `examples/acase_finite_shot.py`):*

| basis | shots/group | MC std | mean σ̂ | median σ̂ | bias | 95% coverage |
|---|---|---|---|---|---|---|
| κ_S = 1 | 2000 | 3.2×10⁻² | 3.7×10⁻² | 3.6×10⁻² | −1.5×10⁻² | 0.95 |
| κ_S = 1 | 20000 | 1.15×10⁻² | 1.10×10⁻² | 1.10×10⁻² | −4.9×10⁻³ | 0.93 |
| κ_S ≈ 2×10² | 2000 | 1.85 | 2.34 | 6.6×10⁻³ | −3.0×10⁻¹ | 0.97 |
| κ_S ≈ 2×10² | 20000 | 1.65×10⁻³ | 1.95×10⁻³ | 1.81×10⁻³ | −1.7×10⁻⁵ | 0.97 |

With a well-conditioned overlap the delta method is accurate (within ~15% of the
Monte-Carlo spread) and the grouped bootstrap agrees to three digits (2.49×10⁻²
vs 2.51×10⁻² at 4000 shots). Two findings cut the other way and are the reason
for the labels. First, the measured Ritz value carries a **systematic downward
bias** that shrinks with shots (−1.5×10⁻² at 2000 shots/group, −4.9×10⁻³ at 20000
for `κ_S = 1`): the noisy energy is not an upper bound on `E₀`, and at low budgets
the bias is a large fraction of the standard deviation. Second, at `κ_S ≈ 2×10²`
and 2000 shots/group the error distribution is **heavy-tailed** — a handful of
runs in forty admit a near-null overlap mode and land whole Hartrees away, giving
an MC std of 1.85 Ha against a median `σ̂` of 6.6×10⁻³. A mean-and-variance
description of the error is inadequate there. That is the strongest argument in
the code base both for conditioning-aware growth and for never calling these
intervals certified. The variational-bound violation is a test, not a caveat: at
200 shots/group most seeds put `E_sub` below `E₀`, by up to 2×10⁻². Quantifying
it in terms of `τ_S`, shot covariance, and conditioning remains **Q3**.

*Measured (4C certified growth, δ = 0.05, EB bounds):*

| shots/group | threshold | certified steps | final gap | shots | circuits |
|---|---|---|---|---|---|
| 4000 | 0.05 | 3, then abstain | 1.2×10⁻¹ | 2.6×10⁶ | 648 |
| 40000 | 0.05 | 4, then abstain | 1.4×10⁻² | 3.2×10⁷ | 810 |
| 40000 | 0.40 | 3, then abstain | 1.1×10⁻¹ | 2.6×10⁷ | 648 |

Every accepted step is `finite_sample`, and every run ends in abstention rather
than uncertified growth — the behavior the plan asked for, at the cost the plan
predicted. The cost is the headline: two independent full-universe batches per
step put certified growth four orders of magnitude above the exact-arithmetic
path in shots, and the certified trajectories stop at gaps (10⁻²) that Phase 3
reaches at 10⁻¹⁰ exactly. Note also what is *not* certified: the statement is
about the accepted candidate's coupling with the frozen Ritz pair, conditional on
the construction batch. It is not a claim that the candidate is the best available
(`resolution` records separately whether the leader also cleared every rival's
upper bound — at these budgets it usually does not), and it is emphatically not a
bound on the energy. Confidence-set reuse across steps, which would recover much
of the shot cost, is the obvious next stage and is not attempted here.

Two further gaps are left open on purpose. The certified path ranks candidates by
**residual coupling**, not by the generalized 2×2 lowering Phase 3 uses: the
lowering is a nonlinear function of `s_aa`, `h_aa`, and a square root, so it
admits only a delta-method treatment, and the certified gate has to be the linear
statistic. And shot allocation is a predeclared uniform budget per group — fixed
endpoints are what the empirical-Bernstein validity argument needs.

### Phase 4R — the acquisition stage was the wrong one to optimize

Producer `benchmarks/run_finite_shot_rethink.py`; the checker
`benchmarks/check_finite_shot_rethink.py` regenerates the
[committed record](../../benchmarks/reference_results/finite_shot_rethink.json).
The experiment uses the
same bank, seed, and published budget. The full-budget numbers below come from
that record. Its assigned fixed and per-mode calibrated rows agree with the
corresponding [DA-CASE table](../../paper_dacase/tables/finite_shot.tex) at the
table's displayed precision.

Phase 4 left the finite-shot projected eigensolver with one good property and two
bad ones. Good: everything the subspace needs is a linear functional of Pauli-word
means, measured once through shared QWC groups. Bad: (1) **the tail, not the
median, is the error** — at 104 000 setting-shots the median absolute error is
`4.49 mHa` and the RMSE is `1786 mHa`, because four replicas in two hundred land
whole Hartrees away when a near-null overlap mode is resolved the wrong way; and
(2) **every fix cost accuracy** — thresholding overlap modes at their own shot
noise removed the tail (`RMSE 13.19 mHa`) but raised the median to `10.45 mHa`,
carried a `+10.21 mHa` truncation bias, and recovered the exact rank in `72/200`
replicas.

Covariance-aware allocation cut the summed projected-matrix variance by 68.9% and
moved the median error from `4.49` to `4.44 mHa`. That is the finding that
reframes the problem: a near-null overlap mode is dangerous through its variance
*relative to its eigenvalue*, and no reallocation of a fixed budget changes that
ratio by the orders of magnitude needed. There are three stages between shots and
an energy, and only the first had ever been varied:

```text
   acquisition           reconstruction              rank rule
shots -> settings  ->  histograms -> (S_hat, H_hat) -> retained modes -> E_hat
```

The two that had not are the ones worth attacking, and both change without
spending a shot.

- *Reconstruction.* QWC grouping partitions the word universe to answer "how few
  circuits cover everything" — a scheduling question. It had also been answering
  "which shots estimate this word" — an estimation question, and wrongly: a
  setting's histogram records **every** word supported inside its basis with
  matching letters, not only the one the partition assigned there. On the frozen
  bank a word is recorded by 3.72 settings on average and by up to 23.
  `pooling='shots'` reads all of them, weighted by shot count — exactly the
  inverse-variance weighting, since a word's per-shot variance `1 - mu_w^2` does
  not depend on which compatible basis read it. Unbiased, exact in the reported
  covariance (the coefficient is *split* across reading groups, not duplicated
  into each — that duplication is the multiplicity bug above), and
  outcome-independent, so fixed-endpoint bounds survive.
- *Rank rule.* The calibrated cutoff asks whether an overlap mode stands above its
  own noise, which is a question about `S`. `solve_selected_rank` asks the one
  that matters — solve at every attainable rank and take the minimizer of
  `E_hat(k) + gamma·sigma_hat(k)`, with `sigma_hat` the delta-method error of
  `ritz_functional` at that solution. Ties resolve to the smaller rank.

Three properties make pooling the right combination rather than merely a bigger
one. *Unbiased:* each reading group's estimate is unbiased for the same mean and
the weights sum to one over the reading groups — a reweighting, not a second copy.
*Optimal:* the marginal law of a word's ±1 outcome does not depend on which
compatible basis read it, so every reading group has the same per-shot variance
and shot-count weights are exactly the inverse-variance weights.
*Certificate-safe:* the weights depend only on the predeclared shot schedule,
never on outcomes, so a fixed-endpoint empirical-Bernstein argument survives.

- *Third experiment — smooth spectral damping instead of truncation (negative).*
  Truncation is a binary decision taken on noisy data, which invites the obvious
  alternative: keep every mode and damp it. `solve_projected(..., overlap_ridge=)`
  replaces `S_bar` with `S_bar + Σ_k δ_k u_k u_k'`, so a mode contributes
  `1/(λ_k + δ_k)` to the inverse metric and the whitening identity still holds
  exactly in the ridged metric. **Worse than truncation at every scale tried, by
  orders of magnitude:** at the calibrated radii it gives `50 mHa` median and
  `5743 mHa` RMSE where truncation gives `2.56` and `5.06`, and sweeping the ridge
  up by factors of 3 to 300 trades the tail for a uniform positive bias reaching
  `3.4 Ha` without ever passing truncation. The reason says something about the
  problem rather than the knob: the ridge bounds the *metric*, and the damage is
  in the *numerator* — along a near-null mode the measured `H_bar` is noise, and
  the Rayleigh quotient descends into it for any damping that leaves the direction
  in the space. A factor of `λ/(λ + r)` — one half, at the noise radius — is
  nowhere near enough, and a ridge large enough to suppress it also distorts the
  well-resolved modes, since it acts on all of them. Removing a direction is
  qualitatively, not quantitatively, different from shrinking it. The knob is
  retained, off by default, so the negative stays reproducible.

*Measured.* One bank (four-qubit TFIM, `M=9`, exact rank 8, `κ_S = 194.94`, 189
words, 52 QWC groups), uniform allocation, 200 replicas. Every arm at a budget
reads the same caches, so the table compares estimators, not budgets. Errors in
mHa against the exact projected energy.

**104 000 setting-shots per replica** (the published budget):

| reconstruction | rank rule | median | p95 | max | RMSE | bias | >0.1 Ha | rank 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| assigned | fixed | 4.49 | 37.01 | 22760.20 | 1786.21 | −178.06 | 4/200 | 200/200 |
| assigned | calibrated | 10.45 | 23.96 | 34.84 | 13.19 | +10.21 | 0/200 | 72/200 |
| assigned | selected | 4.62 | 16.27 | 21.80 | 7.78 | +1.71 | 0/200 | 162/200 |
| assigned | ridge | 97.26 | 2754.89 | 21589.19 | 2150.64 | −427.55 | 74/200 | 1/200 |
| pooled | fixed | 2.56 | 10.19 | 152.64 | 11.79 | −2.53 | 1/200 | 200/200 |
| **pooled** | **calibrated** | **2.56** | **10.59** | **21.59** | **5.06** | **−1.19** | **0/200** | **195/200** |
| pooled | selected | 2.56 | 10.36 | 21.29 | 4.93 | −1.35 | 0/200 | 197/200 |
| pooled | ridge | 50.08 | 11637.25 | 46061.65 | 5743.15 | −1961.28 | 65/200 | 0/200 |

**13 000 setting-shots per replica** (eight times smaller):

| reconstruction | rank rule | median | p95 | max | RMSE | bias | >0.1 Ha | rank 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| assigned | fixed | 21.61 | 1812.02 | 23859.85 | 2254.42 | −446.49 | 34/200 | 160/200 |
| assigned | calibrated | 32.63 | 93.65 | 119.75 | 53.88 | +37.86 | 7/200 | 5/200 |
| assigned | selected | 11.19 | 42.73 | 84.19 | 20.97 | +1.88 | 0/200 | 64/200 |
| assigned | ridge | 240.42 | 3245.81 | 549587.63 | 39254.96 | −3444.74 | 190/200 | 2/200 |
| pooled | fixed | 11.48 | 173.93 | 14303.83 | 1186.45 | −171.95 | 14/200 | 198/200 |
| pooled | calibrated | 12.73 | 32.05 | 44.56 | 17.08 | +9.72 | 0/200 | 48/200 |
| **pooled** | **selected** | **10.11** | **26.62** | **44.56** | **14.33** | **+1.58** | **0/200** | 130/200 |
| pooled | ridge | 130.07 | 5292.96 | 76476.77 | 5986.66 | −1267.71 | 174/200 | 1/200 |

Read together: **pooling is what to change first, and the rank rule is what still
matters once shots are scarce.** The recommended pair is `pooling='shots'` with
`solve_selected_rank` — the best or tied-best arm at both budgets, and the only
arm besides pooled/calibrated with no catastrophic replica anywhere. Pooling does
not make the rank rule redundant: `pooled`/`fixed` still leaves one catastrophic
replica in two hundred at the full budget. The manuscript's trade of median
accuracy against tail control does not survive pooling — the pooled arms beat the
published best median *and* the published best RMSE at once. Both are off by
default; every committed record predates them.

Two things the tables do not say. It is one bank at one conditioning, four qubits,
in simulation with no device noise — the recommendation is a default to try, not
an established scaling law. And no arm's value is a variational bound: the same
data supply the matrices, the retained rank, and the error bar, so `bias` stays a
measured property of an estimator, not a certified one.

*Considered and not done, with the measurement that decided it.*

- **Redesigning the settings themselves.** Once pooling exists the partition is no
  longer the right object — settings could be chosen to *overlap* deliberately,
  maximizing coverage-weighted readings rather than minimizing circuit count.
  Measured on this bank: a greedy cover from the 81 full four-qubit bases needs 57
  settings (against the partition's 52) to reach mean readers `4.09` (against
  `3.72`). About 10% more readings for 10% more settings — much smaller than the
  3.72× pooling already recovers from the existing partition, so the partition
  stays.
- **Completing each setting's basis** on qubits its words do not touch (free on
  hardware, which measures them anyway). Measured: mean readers `3.72 → 3.78` at
  four qubits and `4.41 → 4.43` at six. Negligible; not implemented.
- **Anytime-valid confidence sequences** in place of fixed-schedule
  empirical-Bernstein bounds. This is the remaining large win on the *certified*
  path, where two independent full-universe batches per step put certified growth
  four orders of magnitude above the exact path in shots; a confidence sequence
  would license outcome-dependent allocation and confidence-set reuse across
  growth steps. It is a genuine piece of work, not a knob. Alongside it: pooling
  helps the estimator more than it helps the current certificate — on the Ritz
  functional at 2 000 shots/group it cuts `sigma` from `5.87e-3` to `3.60e-3` (and
  the normal radius likewise) but the EB radius only from `0.208` to `0.183`,
  because that bound is a sum of per-group radii under a union bound over the
  groups touched, and pooling touches at least as many. Bounding the sum directly
  is the companion piece.
- **A variance-penalized Rayleigh quotient** — the continuous version of
  `solve_selected_rank`, minimizing `R(c) + γ·σ(c)` over the coefficient vector
  rather than over the rank. Better motivated than the ridge, since it penalizes
  the numerator noise the ridge fails to reach, but each `σ(c)` evaluation is a
  covariance-vector product over the whole word universe inside an optimization
  loop.
- **Wiring pooling into noisy ADAPT selection.** `GroupedWordCache` is also what
  `run_adapt` builds when `grouping=True`, and an ADAPT gradient is the same shape
  of object — a linear functional of word means — so pooling applies unchanged. It
  is deliberately not wired through: `run_adapt` carries a structured/legacy
  keyword reconciliation and a certified selector whose calibration records are
  committed, and a free variance reduction is not worth half-changing that surface
  in the same pass. The cache supports it today; only the plumbing is missing.
- **Bias correction** by grouped bootstrap or jackknife. The measured bias of the
  recommended arms is `1.1`–`1.6 mHa` against median errors of `2.6`–`10`, so
  there is little left to correct once pooling and rank selection are in.

### Phase 5 — done (`models/lattice.py`, `models/observables.py`, `sparse.py`)

`models/lattice.py`: Hubbard, extended Hubbard, Kanamori, small Anderson
impurity, Kitaev honeycomb cluster. The fermionic models are built from the
package's *own* Jordan-Wigner operators, so the materials layer needs no
chemistry extra at all; the Kitaev cluster is a native `PauliSum` with one qubit
per site and no transformation. Hopping is written once and added to its own
adjoint, so hermiticity is structural. Every model carries
site/orbital/bond/sector metadata, which is what lets an observable be asked for
by site rather than by spin-orbital index.

*Observables through the projected-matrix route* (§8): occupations, double
occupancy, per-site spin operators, spin correlations, the antiferromagnetic
structure factor, Kitaev per-link bond operators, and `S²` — each a `PauliSum`
handed to `result.expectation(Q)`, so no Ritz state is ever formed, and every one
checked against the dense exact state A-CASE refuses to store.

*Excited states*: `run_acase(roots=k, aggregation='mean'|'max')` — state-averaged
growth (objective = average of the tracked roots) or block growth (whichever root
gains most decides). Records carry `root_energies` and `per_root_lowering`. The
per-root variational bound `E_k^sub ≥ E_k` holds by Cauchy interlacing and is
tested; the *objective* is monotone only from the step where the effective rank
first reaches `k`.

*Ingestion*: `models.fcidump.fcidump_model` reads the restricted real FCIDUMP that
a downfolding or embedding step actually hands over, with NumPy only. It restores
packed one- and two-body symmetries, validates `NORB`, `NELEC`, `MS2`, sentinel
patterns, duplicates, and finite coefficients, rejects unsupported `IUHF=1`, fixes
the interleaved-spin reference sector, records the source SHA-256, and maps
chemist integrals directly with the package's own fermion operators. The
chemist/physicist ordering remains the trap; the chemistry-extra test compares all
185 H₄ coefficients against the independent OpenFermion/PySCF construction
(maximum mismatch `8.7×10⁻¹⁶`).

*Committed active-space rung*: the linear H₄ STO-3G CAS(4e,4o) FCIDUMP is frozen
with geometry, PySCF 2.14 provenance, SHA-256, RHF energy, and a determinant-space
FCI oracle. It maps to 8 qubits, 185 Pauli terms, and a 36-state `(N=4,S_z=0)`
sector; the mapped sector energy agrees with external FCI to `3.1×10⁻¹⁵ Ha`. At
eight adaptive additions A-CASE has `M=9`, `W=7,371`, `kappa(S)=1`, and a
`3.019 mHa` error. The complete singles/doubles coordinate space has `M=27`,
`kappa(S)=1`, and a `0.766 mHa` error. This is a reproducible chemistry benchmark,
not evidence of quantum advantage; the adaptive arm does not reach chemical
accuracy at the declared budget.

*Sparse reference tier*: `sparse.py` writes each Pauli word as the signed
permutation matrix it is (`W = i^{n_Y} X^x Z^z`) instead of summing dense
Kronecker products, giving `eigsh` a Hamiltonian with `≤ (#terms)·2^n` nonzeros —
a 12-qubit XXZ ground state in 0.1 s. Two findings are baked in:

- **`which='SA'` is not safe here.** On the `t = 0` Hubbard cluster (diagonal,
  eigenvalues in `{0, U, 2U, …}`, 256-fold zero eigenspace) ARPACK returns `U`,
  converged and residual-free, for a matrix whose minimum is 0. A residual check
  cannot catch it — `U` really is an eigenvalue. The fix is in how the problem is
  posed: solve for the largest-magnitude eigenpair of `H − σI` with
  `σ = Σ_w|h_w| ≥ ‖H‖`, which costs one diagonal and no factorization.
- **A grand-canonical cluster does not minimize at the filling its name implies.**
  With `μ = 0` the 4-site Hubbard chain's global ground state sits in the *two*-
  electron sector. `hubbard` therefore defaults to `μ = U/2` (and Kanamori to
  `U/2 + (M−1)U'`, the interaction's linear residue under `n → 1−n`), and
  `sparse_ground_in_sector` restricts to a `(N, S_z)` block when a specific filling
  is wanted — the honest comparison for A-CASE, since the subspace stays in its
  reference's sector.

*Measured (`examples/acase_materials.py`).* Analytic limits first, because they
are what catches a hopping sign or a JW string: the `U = 0` Hubbard chain
reproduces `2Σ_{ε_k<0} ε_k` to 10⁻⁸ for 2, 4, and 6 sites; the `t = 0` cluster
gives `−UN/2`; free-fermion double occupancy is exactly 1/4; the singlet ground
state has `⟨S²⟩ = 0`; and the Kitaev cluster's energy is reproduced by its three
per-link correlators alone (`⟨XX⟩_x = ⟨YY⟩_y = 0.4527`, `⟨ZZ⟩_z = 0.7879`,
non-link pairs at `−0.015`) — the spin-liquid signature.

The load-bearing negative result is on the Hubbard clusters. From the Néel product
reference, the **entire** singles-and-doubles response space saturates at a gap of
3.2×10⁻¹ (4-site chain) and 2.6×10⁻¹ (2×2) against the sector ground energy at
`U = 4`, and adaptive growth reaches that same limit and then correctly stops —
the space does not contain the state. Adding Krylov candidates helps the chain
(1.8×10⁻¹ at M=11) and not the 2×2. Observables converge in the right direction
along the trajectory (double occupancy 0 → 0.053 against an exact 0.072, `⟨S²⟩`
2.0 → 0.82 against 0) without the energy converging.

*That debt is now paid, and it settles the span half of Q4.* Level 4 ships (§4.2),
and on the 2×2 cluster it does exactly what was predicted: levels 0–3 saturate at
`−9.8475` against a sector ground energy of `−10.1027`, adding the competing-order
configurations *by themselves* changes nothing (they are determinants `H` does not
connect to the reference at first order), and adding the compound products
`configuration × excitation` reaches `−10.102748` — the sector ground state, to
`1e-8`. The barrier was the span, and it was the one-reference structure of levels
0–3 that imposed it.

### Phase 6 — done (`backends/sector_statevector.py`)

`SectorStatevectorBackend` stores a pure state on the occupation words of one
`(N, S_z)` sector — `C(n,k)` amplitudes, never `2^n` — and applies a Pauli word as
a bit-mask gather, `W|b⟩ = i^{n_Y}(−1)^{|z∧b|}|b⊕x⟩`. Words are **grouped by
X-mask**: every word in a group shares the permutation `b → b⊕x`, so the gather is
resolved once per group and only the diagonal phases differ — and those phases do
not depend on the state either, so each group collapses to one coefficient vector
and a matvec is a few gather-multiply-scatter passes. `SectorOperator` exposes
that as a `LinearOperator` for `eigsh`, with a numpy-only `lanczos_ground`
fallback. `sector_projector` builds the ideal's projector as an `MV` for
theory-facing checks; the backend never forms it.

Three implementation points are load-bearing:

- *Term-wise projection is exact, not approximate.* Individual words of a
  number-conserving Hamiltonian do **not** conserve `N`, so most words map part of
  the sector out of it, and the backend drops those components. That is legitimate
  because `H` commutes with the sector projector: `H|ψ⟩ = P H|ψ⟩ = Σ_w h_w
  (P W_w|ψ⟩)`, and `P` distributes over the sum. The out-of-sector pieces cancel in
  the total; projecting each term is the same arithmetic reordered.
- *No `2^n` index table.* The permutation `b → b⊕x` is resolved by binary search on
  the sorted sector, not by a lookup array over the full space — which would
  reintroduce exactly the memory the backend exists to avoid. Basis construction is
  combinatorial for the same reason (`C(40,2)` states out of `2^40` in
  milliseconds).
- *Lanczos converges on the residual, not the eigenvalue.* Ritz values converge
  quadratically faster than their vectors, so stopping when the eigenvalue settles
  returns vectors an order of magnitude short of the advertised tolerance. The
  criterion is `β_k|s_k[i]|`, with full reorthogonalization (the bare three-term
  recurrence starts manufacturing duplicate eigenvalues, which on a degenerate
  spectrum is indistinguishable from real degeneracy).

*Validated:* ground energies match `exact_ground` and `sparse_ground_in_sector` on
every lattice model for `n ≤ 12`, through both `eigsh` and the numpy-only Lanczos;
the matvec matches the sparse submatrix; `P² = P`, `P† = P`, `tr P = |sector|`,
`[H,P] = 0`; the sector basis agrees with the independent dense enumeration;
expectations of *non*-conserving observables agree with the dense restriction; and
the `t=0` degenerate spectrum that defeats ARPACK's `which='SA'` is handled by both
solvers.

*Measured (`examples/acase_sector_backend.py`, half-filled Hubbard chains):*

| sites | n | sector dim | 2^n | ratio | state | sparse nnz it avoids |
|---|---|---|---|---|---|---|
| 4 | 8 | 36 | 256 | 7.1× | 0.6 kB | 4 352 |
| 6 | 12 | 400 | 4 096 | 10.2× | 6 kB | 110 592 |
| 8 | 16 | 4 900 | 65 536 | 13.4× | 78 kB | 2 424 832 |
| 10 | 20 | 63 504 | 1 048 576 | 16.5× | 1.0 MB | 49 283 072 |
| 12 | 24 | 853 776 | 16 777 216 | 19.7× | 13.7 MB | — |

Ground energies: 20 qubits in 1.8 s, 24 qubits in 54 s. The compiled operator is
19 X-mask groups from 47 words at `n = 20` (matvec 6.6 ms, 22 MB held) against
93 ms recomputing per matvec — the compile-once/solve-many trade a DMFT-style outer
loop wants, and `precompute=False` is there because at `n = 24` the compiled passes
want 355 MB against the state's 14 MB.

*A Phase-5 bug this phase caught.* The lattice metadata hardcoded `S_z = 0` at half
filling, which is wrong for an odd site count. The backend refuses to build an
empty sector, which surfaced it; sector metadata is now read from the reference
determinant's own gates, so it cannot disagree with the state it describes.

### Phase 7 — done (`benchmarks/run_acase_ladder.py`, `summarize_ladder.py`)

The validation ladder and everything it settled are in §7.

### Phase 8 — trusted sampled-subspace baseline — shipped

`subspace/qsci.py`, `tests/test_qsci.py`, ladder arm `qsci`. QSCI is a
first-class method rather than a benchmark stub. The contract below is what it
implements and what its rows must carry.

**8A — sampling contract.** A result object carrying at least: raw and accepted
shots; unique basis configurations and duplicate fraction; discarded or repaired
fraction; cumulative retained probability; sampled subspace dimension `M`;
projected-matrix measurement words `W=0`; classical matrix nonzeros, build time,
solve time, and peak memory; energy, variational gap, and evidence label. The
initial implementation samples exact probabilities from existing state backends;
hardware-noise emulation and configuration recovery are later layers over the same
contract.

**8B — sampled Hamiltonian restriction.** Reuse `sector_basis`, sector indexing,
and the compiled `SectorOperator`; add a safe API that restricts a sector operator
to a declared set of sector indices. An exact row/column restriction of the
validated sector operator is preferable to writing Slater–Condon rules
prematurely. Required invariants: (1) the sampled Hamiltonian is Hermitian; (2)
increasing nested sampled sets give non-increasing Ritz energies; (3) for every
retained root `k`, the `k`-th sampled Ritz value is not below the `k`-th exact
sector eigenvalue (Cauchy interlacing); (4) selecting the entire sector reproduces
the sector spectrum; (5) permutation of sampled configuration order changes no
eigenvalue.

**8C — fermionic recovery and generic spin sampling.** For fermionic systems,
post-selection and optional recovery against particle number and `S_z`, reporting
every discarded or repaired sample. For spin systems such as Kitaev, do **not**
report that QSCI has no arm: the fermionic SQD recovery rule is unavailable, but
raw computational-basis sampled subspace diagonalization remains a valid baseline.
The question is whether the basis is compact, not whether it is definitionally
excluded.

**8D — state inputs.** Declared inputs: reference determinant; exact ground-state
sampling oracle (validation only); existing ADAPT-VQE state; later, a time-evolved
state. Never mix oracle and implementable inputs in one evidence category.

**8E — ladder integration.** Add QSCI to the ladder. Equal-`M` remains one
comparison, but the ladder must also emit Pareto records for error versus quantum
shots and unique configurations; versus state-preparation cost; versus classical
matrix nonzeros and solve time; and versus memory.

**Go/no-go:** the full-sector limit, Hermiticity, interlacing, and permutation
invariants must hold on H₄, Hubbard, and at least one spin model before QSCI is
used in manuscript claims.

### Phase 9 — classical selected-CI controls — shipped (mandatory)

`subspace/selected_ci.py`, `tests/test_selected_ci.py`. Without it, a successful QSCI × A-CASE hybrid may be indistinguishable from
ordinary determinant-space expansion. For each sampled determinant set `D`:

1. **QSCI:** diagonalize only `span(D)`.
2. **Excitation closure:** add every unique determinant reached by the same
   singles/doubles used for operator dressing.
3. **One-step selected CI:** add determinants using a declared HCI-, CIPSI-, or
   perturbative-style score.
4. **Budget-matched selected CI:** stop at the same determinant count or classical
   matrix cost as the hybrid.
5. **Matched selected CI:** the same score at the same budget, ranked from the
   reference determinant rather than the sample, so the row is what classical
   selection reaches without ever seeing the quantum draw.
6. **Chance floor:** the same number of determinants drawn uniformly from the
   arm's own symmetry sector, scoring nothing. (1)–(5) ask whether the sample
   beats classical selection; this asks whether it beats chance at its size,
   which has to be settled first — without it, "this subspace is good" and "a
   subspace of this size is good" are the same number.

Record determinant count, Hamiltonian nonzeros, classical selection work, energy,
variance, and memory.

**Span-equivalence diagnostic.** For each dressed family compare
`span{E_mu |D_k>}` with the determinant closure generated from the same `D_k` and
excitation operators; compute numerical ranks and principal angles.

- Equal spans mean the operator form is a representation or measurement-cost
  choice, not a richer variational space.
- A smaller operator rank means the operator family spans strictly *less* than the
  closure. This is not by itself a compactness result and must not be reported as
  one: a closure's columns are distinct determinants, hence independent, so no
  smaller set of vectors spans a larger-dimensional space. Compactness is an
  energy-at-matched-size claim against the controls above, not a span property.
- Directions outside the declared closure require an algebraic explanation and an
  independent check.

The comparator must be the closure of the **declared generator family** — the
determinants those operators actually reach — not a re-derivation of singles and
doubles from each determinant's own occupancy. A fixed pool built relative to the
reference annihilates many sampled determinants and moves different electrons in
the rest: on the 2×2 Hubbard sector three sampled determinants reach 15
determinants under the pool and all 36 under the per-determinant rule. Against the
larger comparator every operator direction is trivially contained and the
diagnostic decides nothing.

Containment is directional and principal angles alone cannot answer it: there are
only `min(rank A, rank D)` of them, so a rank-2 operator span sharing one direction
with a rank-1 closure yields the single angle `0` and reads as contained. Measure
`||(I - Q_D Q_D^dagger) Q_A||` and require `rank(A) <= rank(D)`.

**Go/no-go:** Phase 10 may claim a hybrid gain only after it beats or differs
structurally from these controls.

### Phase 10 — QSCI × A-CASE hybrid — shipped

`subspace/hybrid.py`, `tests/test_hybrid.py`, `tests/test_phase10_driver.py`.

**10A** — convert retained QSCI configurations through `configuration_generator`.
**10B** — operator-response dressing in declared families: configuration ×
conserving excitation; configuration × commutator response; optional
support-bounded compound families. Every family reports candidate count, generator
support `S_A`, projected element support `S_H`, incremental word universe, and
conditioning impact. **10C** — required arms: bare sampled configurations; sampled
configurations plus individual dressed generators; sampled configurations plus
support-pruned Haar packets followed by the ordinary dressed pool (the third arm
integrates the existing wavelet result without creating a separate state-vector
compression project). **10D — honest claim:**

> A sampled determinant set, enriched by selected operator-response directions,
> may reach a target accuracy with fewer retained variational directions or a
> better measured-resource Pareto point than either bare QSCI or bare A-CASE.

Do not claim that operator dressing is strictly richer until Phase 9 proves it.
Primary systems: `hubbard_2x2`, `hubbard_2x3`, H₄ equilibrium/stretched, and one
molecular FCIDUMP rung with matched multiplicity.

### Phase 11 — overlap-targeted and multiresolution selection — shipped

`subspace/multiresolution.py` and the `OverlapTarget`/`score_target_overlap`
path in `subspace/adaptive.py`; `tests/test_phase11.py`.

**11A** — extend A-CASE scoring with a target-overlap criterion using the QSCI Ritz
vector or a classical selected-CI vector. Preserve existing scale invariance and
orthogonality rejection; keep the target outside `CandidateScore` so lowering and
overlap criteria remain independently testable. **11B** — coarse-to-fine packet
selection using the existing configuration Haar transform: order sampled
configurations using declared physics metadata; score support-pruned coarse
packets first; refine only selected or competitive intervals; hand the retained
basis to the convergence-complete individual/dressed pool. Candidate blocks may use
`acase_step`, but the score stays A-CASE-specific — do not create a shared
ADAPT/A-CASE runner. **11C** — ordering ablations: probability order; excitation
rank plus occupation-pattern metadata; determinant-graph traversal; random-order
controls. A packet result is publishable only if it is not an accident of one
ordering. **11D** — stopping and uncertainty: duplicate-rate stopping, bootstrap set
stability, or an unseen-mass estimate first; wavelet/block allocation only if it
improves those controls.

**Go/no-go:** on `hubbard_2x3`, the new criterion or hierarchy must select useful
configuration/dressed directions that the lowering-only pool misses, or the blind
spot is attributed to the family rather than the selector.

### Phase 12 — integrated Paper B ladder — producer shipped

`benchmarks/run_phase12_paper_b.py`, normalizing every arm onto one schema so a
Paper B comparison cannot silently drop an inconvenient cost column, with Pareto
frontiers computed only inside one evidence category — an oracle-sampled QSCI
hybrid never dominates an implementable arm merely because the oracle has no
state-preparation cost to report.

Arms: reference and exact-sector results; fixed QSE and Krylov; ADAPT-VQE and
A-CASE; QSCI; excitation-closure and selected-CI controls; QSCI × dressed A-CASE;
QSCI × Haar-stage × dressed A-CASE. Required fields: `M`, retained rank, and
`kappa(S)`; energy error, variance or true residual where available; sampling
shots, unique yield, duplicate rate, discard/recovery rate; state-preparation
metadata; `W`, grouping contexts, and certified shot cost for measured arms;
classical matrix nonzeros, build/solve time, and peak memory; generator and element
supports; evidence category and seed.

Paper B must follow the Pareto frontier that survives. If QSCI and classical
selected CI dominate chemistry, narrow A-CASE to systems and representations where
operator-generated or packet directions add measured value.

### Phase PRD — preconditioned residual Davidson and WISE split — done

PRs #54 and #55 replace the proposed residual-oracle phase with the question that
survived the theorem and the data. Unpreconditioned orthogonal residual expansion is
Lanczos in an orthogonal basis and remains only a regression arm. Davidson is the
principal accuracy method: its shift is selected by the projected Ritz energy, the
entire shift curve and its work are retained, and the exact ground energy is not used
for selection. Packet Davidson is separately priced because a cheap classical
preconditioner is not automatically a bounded-support measurable generator.

The completed exact suite fixes the method hierarchy. At matched `M = 7`, Davidson
reaches the 1.6 mHa threshold on 9/12 systems, orthogonal residual on 6/12, and
A-CASE and matched selected CI on 0/12. Across the 49 valid exact points, Davidson
is in the minimum-error set at 46 points (ties included), orthogonal residual at 6,
and A-CASE and matched selected CI at 0. The 12 effective-rank rejections remain
explicit negative feasibility evidence; results must not be collapsed onto one
nominal-`M` axis when the effective ranks differ.

Word resolution is measurement infrastructure rather than a competing accuracy
method: it preserves the determinant-resolution A-CASE span and energy while
reducing retained-bank `W` by 58.2–91.4% (median 79.8%). The full selection cache
falls by only 5.2–56.8% (median 36.5%), so retained-bank compression must never be
reported as the cost of adaptive selection.

The preregistered finite-shot extension is a retained negative result. Frozen packet
Davidson (`M = 7`, `K = 16`) was measured with complete shared-QWC banks on H₄
stretched, Hubbard 2×2 at `U/t = 4`, and stretched H₂O, with 20 seeds at 10k, 100k,
and 1M aggregate state-preparation shots (180 cells). At 1M shots the primary median
errors are 6.35, 28.00, and 196.80 mHa; variational-violation rates are 65%, 50%,
and 95%; chemical-accuracy rates are 5%, 0%, and 0%. Packet selection and
coefficients came from exact simulation, the regularization floors are diagnostics
rather than finite-sample energy certificates, and no hardware-readiness or
implementable-selection claim follows.

**Architectural consequence.** PRD owns accuracy and basis growth; WISE owns word
reuse, measurement design, and inference stabilization; A-CASE remains the matched
span/measurement infrastructure and comparator. The next study is measurement-first:
price and reduce word/group width, then optimize a centered energy/Ritz functional
under a newly frozen protocol. R1 is the first accounting step and does not repair or
supersede the finite-shot negative result.

### Phase 13 — structural invariant first (Track B, done)

`clifford_qc.pauli_structure` now computes the GF(2) rank of Hamiltonian X masks
through `word_masks` and provides an explicit validator that rejects an operator the
caller declares spin conserving when `r_X > 2(N - 1) = n_qubits - 2`. The elimination routine is the same one that
validates the fermion-encoding matrices; the phase does not keep a second binary
algebra implementation that can drift.

`tests/test_pauli_structure.py` applies the invariant to the native fermion
construction, all four
committed FCIDUMPs, Hubbard, extended-Hubbard, Kanamori and Anderson-impurity
lattices, and versioned effective-Hamiltonian JSON ingestion. Their pinned
`(r_X / ceiling)` values are respectively `2/4`; H4 `5/6`, BeH2 `3/6`, LiH `5/6`,
H2O `8/10`; Hubbard `6/6`, extended Hubbard `6/6`, Kanamori `5/6`, Anderson
`4/4`; and the effective dimer `2/2`. A total-parity-preserving but
spin-nonconserving counterexample reaches `3/2` and is refused, so the gate is not
a vacuous range check. Passing is necessary rather than sufficient evidence of spin
conservation; any future test-matrix violation still stops Phase 14 grouping work.
The generic constructors do not enforce a spin-conservation claim. The Phase 14a
compiler invokes the validator only when its caller explicitly supplies a Hamiltonian
through `spin_conserving_jw_hamiltonian=`; it never infers the claim from a generic
word universe. This phase is deterministic and carries no sampled record.

### Phase 14 — QWC plus fully commuting groups

Extend measurement grouping with fully commuting groups and Clifford simultaneous
diagonalization. The metric is not group count alone: report certified leading shot
cost at fixed word universe, allocator, and confidence target, plus diagonalizing
circuit depth and two-qubit gates; connectivity assumptions; covariance-aware
reconstruction; Monte Carlo agreement between predicted and empirical uncertainty.
The multiply-capable-word variance bug remains the gate: lower group count with
inflated or double-counted variance is failure.

The dyadic block-commuting hierarchy already covers both endpoints and their
interior (§6.6); the device card, accuracy-matched shot counts, fidelity term, and
pooled re-measurement that were missing here are Phases R1 and R3, and both have
now shipped them — `protocol_cost.json` carries all four across the `mapping × k`
grid.

**Phase 14a — public compiled-plan boundary (done).**
`clifford_qc.measurement.compile_block_measurement_plan` now freezes a distinct word
universe and block size into one exact-once partition, executable `CompiledSetting`
objects, signed Z-parity readouts, the full setting-by-word compatibility matrix, and
the matched synthesis-resource ledger. Supplied partitions are independently checked
for block-wise commutation and complete assignment; every compiled readable word is
rechecked against the global Clifford tableau. The sampled Clifford is built from the
same reduced circuit whose gates and depths are priced. The compiler remains generic
unless the caller explicitly supplies `spin_conserving_jw_hamiltonian=`, which runs
the Phase 13 gate before grouping.

`tests/test_measurement_planning.py` pins the `k=1` QWC and `k>=n` fully commuting
endpoints, signed Bell readouts, the declared-JW validator hook, invalid supplied
partitions, and the multiply-readable-word failure mode. In the last case pooled
weights sum to one and the covariance prediction agrees with Monte Carlo rather than
duplicating the coefficient across capable settings. Existing exact-shot and protocol-
cost producers now consume the library compiler instead of a benchmark-private copy.
This is a deterministic library/test change: it creates no sampled record.

**Phase 14b — done; preregistered protocol executed once.**
`benchmarks/configs/phase14b_qwc_vs_fc.json` freezes the BeH2/JW five-vector bank,
the 1,814 measured-word universe (identity analytic), the `k=1` QWC and `k=8`
fully commuting endpoints, one outcome-independent coefficient-range Neyman
allocator, familywise `delta=0.05` over both protocols and 17 independent total-
shot endpoints, the 1.6 mHa criterion, all three existing device cards, and fresh
seed namespaces. The primary comparison uses single-assignment covariance-aware
Ritz reconstruction; a crossed assigned/pooled 1,000-replica audit is a blocking
check against inflated or duplicated multiply-readable-word variance. Exact `S`
and `H` reconstruction must agree within `5e-13`, and every card is reported
separately rather than collapsed into a hardware-universal winner.

The result-free declaration merged first as `bb7a76a`; the separate sampled
producer then executed its fixed streams without changing that config. All four
covariance-audit ratios pass (`1.0042`, `1.0114`, `1.0471`, `1.0320`) and exact
signed-readout reconstruction gives zero observed maximum error for both `S` and
`H`. QWC first certifies at `2^29 = 536,870,912` total physical shots, while the
fully commuting endpoint first certifies at `2^24 = 16,777,216`, a `1/32` ratio
that passes the preregistered `<= 1/2` material-reduction rule. At matched
shots, the covariance-aware variance is only 2.22 times lower for fully
commuting; most of the 32-fold certified-endpoint gap comes from the frozen
empirical-Bernstein certificate's per-group union bound over 179 touched QWC
groups versus 7 fully commuting groups. The audit validates the covariance
variance model, not empirical coverage of that radius. Ion-like and
logical-all-to-all card projections also favor the fully commuting endpoint;
the superconducting-like fully commuting plan is inadmissible under that card's
fidelity floor and therefore carries no runtime winner. The sampled state is the
Hartree-Fock computational-basis determinant `|11110000>`, whose stabilizer
variance structure is a special case. This is a positive Q9 answer only for
oracle-sampled measurement of that state on this frozen BeH2/JW bank, not a
state-preparation, hardware, noise, mapping, or cross-instance claim.
