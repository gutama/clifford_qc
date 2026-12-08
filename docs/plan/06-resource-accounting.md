> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 6. Resource accounting (equal partner to basis size)

A 20-dimensional basis is not compact if its projected entries carry millions of
words. The compactness question is not "is `M` small?" but: **does the adaptive
basis stay small while its projected operator bank stays measurably smaller than
competing QSE/Krylov constructions — at a cost a device would actually pay?**

The completed PRD suite sharpens that question: Davidson already supplies the
strongest exact compact basis in the matched study, while complete-bank QWC
measurement fails to convert that compactness into finite-shot energy accuracy at
up to one million aggregate shots. Resource accounting therefore evaluates the
WISE measurement layer around a frozen basis; it is not evidence that the basis can
be selected on hardware or that the resulting energy estimate is certified.

### 6.1 Cost is only meaningful at a fixed accuracy, on a declared evidence tier

Phase 4R settles the first half on this codebase: at 104 000 setting-shots on the
frozen four-qubit TFIM bank, changing nothing but the estimator and the rank rule
moved the RMSE from `1786` to `4.86` mHa. A cost quoted at fixed shots is therefore a
statement about the estimator, not about the hardware, and it can be moved by two
orders of magnitude without touching a circuit. So `N_g` is never an input: it is the
output of a shot-to-target search, and two protocols are compared at equal accuracy or
not at all.

The second half is which accuracy statement the target is made against, and here the
plan has to obey its own certificate contract. **There is no finite-sample certificate
on the Ritz energy in this codebase.** Phase 4C certifies a candidate's residual
coupling with a frozen Ritz pair, conditional on the construction batch, and says
explicitly that this is not a bound on the energy; Phase 4R's `solve_selected_rank` is
a selection rule whose returned value is not a variational bound; and R1 forbids
touching the solver or the certificate. A cost defined through a *certified* energy
interval would therefore be `∞` for every arm, and R1–R4 would produce no comparisons
at all.

`C(ε)` is consequently defined on a **declared evidence tier**, using the labels the
package already carries (`exact`, `asymptotic`, `heuristic`, `finite_sample`), and the
tier is a required field of every cost row:

| tier | `ε` measured as | available today | used by |
|---|---|---|---|
| `exact` (default for R1–R4) | replica RMSE of the nonlinear estimate's absolute error against the rung's exact reference, which §7.3 supplies for every rung but HCl | yes | the accuracy-matched shot search in R1–R4 |
| `asymptotic` | half-width of the delta-method Ritz interval at declared nominal coverage | yes, uncertified | reported beside the `exact` tier as the estimator's own view |
| `structural` | no accuracy claim: counts, biases against an exact reference, and synthesis resources in deterministic double-precision arithmetic, nothing sampled | yes | the R3 structural layer (`protocol_axis.json`) and the R3S screen (`priceability_screen.json`); a structural record may authorize or withhold a sampled run and may not price one. The QR3b and R3b probes sample, so they are `exact`-tier evidence with a `scope_decision_only` role: they resolve or fail to resolve a crossing without pricing it |
| `finite_sample` | half-width of a finite-sample Ritz-energy certificate | **no** | nothing, until such a certificate exists |

The default tier is an **oracle** target: it uses the exact answer, which a device run
would not have. That is legitimate for comparing *protocols and mappings* on frozen
benchmark banks, which is all R1–R4 do — the oracle enters identically in every arm, so
it cannot favour one — and it is illegitimate as a claim about what a hardware run
would cost. Every row says which tier produced it, and no row mixes tiers.

Promoting the cost model to a certified tier is a *prerequisite*, not a knob: it needs
a finite-sample Ritz-energy certificate, which is the anytime-valid confidence-sequence
work Phase 4R names and Phase 15's second moments would support. Until that lands, no
certified `C(ε)` may be published, and `k*` (§6.7) is an oracle-accuracy statement.

### 6.2 What the fermion mapping can and cannot move

For the linear (encoding-matrix) family — Jordan–Wigner, parity, Bravyi–Kitaev,
segment codes — two encodings differ by an invertible `GF(2)` change of basis on
occupation vectors, realized on qubits by a **CNOT network**. A CNOT network is
Clifford, so `H_B = U H_JW U†` with `U` Clifford, and conjugation by a Clifford is an
algebra automorphism mapping Pauli words bijectively to Pauli words up to sign:

| quantity | under `U · U†` | why |
|---|---|---|
| spectrum, Ritz values, `M`, rank, `κ_S` | **invariant** | same operator, similarity transform |
| `W`, `S_A`, `S_H`, `nnz` | **invariant** | word-to-word bijection, products map to products |
| per-word variance `1 - μ_w²` | **invariant** | `μ_w` invariant up to the conjugation sign |
| full-commutation conflict graph (`k = n`) | **isomorphic** | commutation is preserved |
| Pauli weight distribution `w̄, w₅₀, w₉₀, w_max` | **variant** | weight is not Clifford-invariant |
| QWC compatibility, `G(k)` for `k < n` | **variant** | qubit-wise commutation is basis-dependent |
| single-qubit rotation count, CX count, two-qubit depth | **variant** | synthesis depends on the tableau |

So `W_JW = W_BK` **exactly**, and a measured difference in `W`, `M`, `κ_S`, or energy
between mappings is a bug in the transformation, the reference, or the generator
pool — not a finding. Two riders, both of which go in the record:

- **The greedy coloring is not canonical.** At `k = n` the conflict graph is
  isomorphic, so the chromatic number is invariant, but the largest-degree greedy
  partition can differ by tie-breaking. The check compares degree-sequence and
  component invariants of the conflict graph, and reports `|G_JW − G_BK|` at `k = n`
  as tie noise with its own tolerance.
- **Diagonalizer cost is not invariant even where the grouping is.** If `V_g`
  diagonalizes a group, `V_g U†` diagonalizes its image, so
  `cost_BK ≤ cost_JW + cost(U)` — a bound, not an equality, because synthesis starts
  from the image tableau rather than composing. A measured `cost_BK` far above the
  bound means the synthesizer, not the mapping, is what is being measured.

**Qubit reduction is a different operation.** The literature's BK advantage is largely
the two-qubit reduction, which is conjugation **plus fixing** stabilizer qubits and
deleting them. Deletion is where `W` can genuinely fall (distinct words collide on
fewer qubits), where `n` falls, and where every downstream cost falls with it. Hence
the separate `+2q` arms in R2: comparing JW at `n` against reduced BK at `n−2` and
attributing the difference to "the mapping" would publish a confound.

### 6.3 Fewer settings is not automatically cheaper

**Pooling coverage.** Under the pooled estimator a word is read by every compatible
setting, so at a fixed *total* budget `N_total = G·N_g` the effective shots on word
`w` are `f_w · N_total` with coverage fraction `f_w = m_w / G` (`m_w` = settings that
record `w`). Coarser protocols raise `W/G` — the frozen H₄ record goes `8.07 → 115.17`
from `k = 1` to `k = 8` — and `f_w` moves with it in a direction no one has measured,
because the frozen hierarchy predates the pooled estimator. The protocol trade must
be re-measured with `pooling='shots'` before any `k*` is claimed.

**Fidelity.** A depth-versus-time model with no error model monotonically prefers the
deepest protocol, because it only ever removes state preparations. Depth actually
enters through infidelity, and protocols whose damping exceeds a declared floor are
**inadmissible**, not merely expensive.

### 6.4 The cost model

**Device card — a declared, versioned artifact.** No scalar cost may be printed
without one. Schema `clifford_qc.device_card.v1`, stored beside the benchmark configs
and stamped into every record that consumes it:

```json
{
  "schema": "clifford_qc.device_card.v1",
  "name": "logical-alltoall",
  "t_prep_us": 0.0, "t_1q_us": 0.05, "t_2q_us": 0.3,
  "t_readout_us": 1.0, "t_reset_us": 1.0,
  "eps_1q": 0.0, "eps_2q": 0.0, "eps_readout": 0.0,
  "connectivity": "all-to-all",
  "routing": false
}
```

The all-zero-error, all-to-all card reproduces the current logical model exactly,
which is what makes the extension checkable (R1 gate 1).

**Time cost.** For each setting `g` the synthesized diagonalizer supplies `N_1q,g`,
`N_2q,g`, `D_1q,g`, `D_2q,g`; the readout covers all `n` qubits regardless of group:

```
C_time(ε) = Σ_g N_g(ε) · [ t_prep + t_1q·D_1q,g + t_2q·D_2q,g + t_ro + t_reset ]
```

*The A-CASE-specific term.* A-CASE measures every setting on **one** reference state,
so `t_prep` factors out: `C_time = N_total·t_prep + Σ_g N_g·(measurement + readout +
reset)`. On the current pipeline the reference is a Hartree–Fock determinant — a
computational basis state, prep depth zero up to `X` gates — and under any linear
encoding it stays one, so the prep term is very nearly free. That inverts the usual
VQE accounting in which preparation dominates: the currency the frozen table reports
(`state_preparations_at_uniform_shots`, `7.304 M → 0.512 M` on H₄) is the right
currency only on a device where reset and readout are cheap relative to preparation.
On a superconducting card where `t_ro + t_reset` dominates, `C_time` tracks total
executions and the deep-protocol advantage is near its maximum; on a trapped-ion card
with slow gates and fast state prep, near its minimum.

**Fidelity and admissibility.** With a depolarizing surrogate,
`F_g = (1-eps_1q)^{N_1q,g}·(1-eps_2q)^{N_2q,g}·(1-eps_ro)^n`. An unbiased estimator
built on damped readings inflates variance by `F_g^{-2}`, so `N_g(ε) ∝ F_g^{-2}` and
the record reports effective as well as raw shots. A setting is inadmissible when
`F_g` falls below the declared floor (default `0.5`, recorded per run); runs report
the admissible `k` set before reporting `k*`. This is deliberately a surrogate, not a
noise simulation: it exists so the cost model cannot recommend a protocol a device
could not execute, and claiming a calibrated error prediction from it would be exactly
the overreach §14 forbids.

**What may be printed.** Default output is a **break-even surface** — the admissible
region and the `k*` boundary over the `(t_2q/(t_ro+t_reset), ε_2q)` plane with the
accuracy target fixed. The frozen table's `c_CX/c_prep` column is its one-parameter
version and is kept. A scalar `C_time(ε)` may be printed **only** under a named device
card, with the card's name and hash in the row; a cost with no card is a schema error,
not a default.

### 6.5 The metric ledger

Every run records `M`; `W = |⋃_ij supp(O_ij^H) ∪ supp(O_ij^S)|`;
`S_A = max_i |supp(A_i)|` and `S_H = max_ij |supp(A_i†HA_j)|`; `r_S` retained rank at
threshold `τ`; `κ_S` retained condition number; bank build time and peak memory;
reused vs. newly introduced words per accepted generator; QWC group count. Added by
this section, with the axis on which each is measured:

| metric | measured on |
|---|---|
| `w̄, w₅₀, w₉₀, w_max` | three distinct multisets, reported separately: (a) Hamiltonian words, (b) the A-CASE element-operator universe `⋃ supp(A_i†HA_j)`, (c) per-setting support. (b) is what A-CASE actually pays for, and it is *not* predicted by (a) — see R2-P4 |
| `G(k)`, `W/G`, coverage `f_w` (mean, min) | per protocol rung |
| `N_1q`, `N_2q`, `D_1q`, `D_2q` (mean, max) | per setting, summed per sweep |
| `F_g`, `N_eff`, admissibility | per setting, under the device card |
| `N_g(ε)`, `C_time(ε)`, `ε`, evidence tier, coverage, abstention | per arm, at the accuracy target (§6.1); the tier is required, never defaulted |
| encoding, reduction, taper qubits, `n_eff` | per mapping arm |

Each projected observable's word universe, and the words it adds beyond what `(S, H)`
already require, enter this accounting too (§8).

### 6.6 What the measurement layer already reports

`benchmarks/run_clifford_hierarchy.py` implements the dyadic block-commuting
hierarchy: for `n = 2^L` qubits and block size `k = 2^ℓ`, partition the register into
contiguous blocks and call two words `k`-compatible when their restrictions commute
inside every block. The endpoints are QWC at `k = 1` and full Pauli commutation at
`k = n`; each group is diagonalized by block-local stabilizer Clifford circuits
synthesized with stim, and every word — not only an independent stabilizer basis — is
verified to map to a `Z`-only word. The hierarchy leaves the subspace and `W`
unchanged while trading fewer settings for more logical CX gates and depth.

Frozen (`reference_results/clifford_hierarchy_{h4,beh2}.json`, schema
`clifford_qc.clifford_measurement_hierarchy.v3`, 8000 shots per setting; the
schema-v2 controls these columns are gated against sit beside them with the
`_v2.json` suffix):

| system | `k` | `G` | `W/G` | `N_CX` | mean `D_CX` | max `D_CX` | preps (10⁶) | `c_CX/c_prep` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| H₄ (`M=9`, `W=7 371`) | 1 (QWC) | 913 | 8.07 | 0 | 0.00 | 0 | 7.304 | — |
| | 2 | 647 | 11.39 | 2803 | 2.25 | 4 | 5.176 | 0.095 |
| | 4 | 238 | 30.97 | 3277 | 7.91 | 14 | 1.904 | 0.206 |
| | 8 (full) | 64 | 115.17 | 1886 | 24.16 | 35 | 0.512 | 0.450 |
| BeH₂ (`M=5`, `W=1 815`) | 1 (QWC) | 353 | 5.14 | 0 | 0.00 | 0 | 2.824 | — |
| | 2 | 41 | 44.27 | 112 | 0.98 | 1 | 0.328 | 2.786 |
| | 4 | 26 | 69.81 | 193 | 4.46 | 10 | 0.208 | 1.694 |
| | 8 (full) | 14 | 129.64 | 296 | 17.86 | 23 | 0.112 | 1.145 |

Every column above is a field of those two records, so the table is a transcription
and not a separate calculation; it drifted once by being copied from a generated
fragment that predated the records rather than from the records themselves.

This is a tunable logical trade, not a preferred block size, and the instance spread
is the reason: the `k = 2` break-even ratio is `0.095` on H₄ and `2.786` on BeH₂ — 29×
under an identical logical model, before any device enters. Connectivity, routing,
device noise, and error mitigation are excluded.

**Two word-universe conventions are in the tree, and they differ by one.**
`mapping_axis.json` counts the identity word (`word_universe_after`: BeH₂
full-width `1815`); `protocol_axis.json`, the QR3b probe and the R3S screen do
not (`1814`). Every gate calibrated on a word count — the `2048` ceiling above
all — was calibrated in the second convention, and the identity is the one word
a shot budget never buys, so the second is canonical for gates. A producer that
compares counts across the two records is off by exactly one on every arm and
learns nothing from it. Until `mapping_axis` is regenerated under the canonical
convention, every new consumer states which convention it counts in, as
`priceability_screen.json` does through `word_universe_convention`.

### 6.7 `k*`, defined

```
k*(ε, device card, instance) = argmin_{k admissible} C_time(ε; k)
```

— the smallest-cost *admissible* block size at a fixed accuracy on a named device card
and a declared evidence tier (§6.1, `exact` by default), reported with the argmin's
margin over its neighbours. It is not a
function of `W` alone, it is not an instance-independent constant, and it is reported
as a region over the break-even plane whenever the margin is within the estimator's
own uncertainty.

*How the region is computed, once there is a measured `C_time`.* The uncertainty
that matters is the shot search's own resolution. A confirmed crossing brackets
the shot count in `(confirmed_fail, confirmed_pass]`, so the rung's cost lies in
`(C_time(confirmed_fail), C_time(confirmed_pass)]`, and a crossing R1 flags
environment-marginal widens that interval by one grid step on the side that could
move — a marginal pass could fail in another environment and push the count up, a
marginal failure could pass and pull it down. `k*` is then every admissible rung
whose interval reaches the smallest upper bound, and the point argmin of the
reported counts is recorded beside it. The point is always inside its own region,
since `C_time(pass) ≤ C_time(upper)` rung by rung. `run_protocol_cost.py` builds
this and `check_protocol_cost.py` re-derives it; on the BeH₂ grid every one of the
thirty determinations comes out a region rather than a single rung, so nothing in
this project currently publishes a `k*` integer.

### 6.8 Three compression classes stay separate

In every table: **Hilbert-space compression** (qubits, sector, restriction);
**operator-pool compression** (`M`, candidates evaluated); **measurement/hardware
compression** (`W`, `G`, weight, gates, depth, `C_time`). Contextual-subspace methods
attack the first two; word reuse, pooling, and grouping attack the third. A table that
sums them into one number cannot show which mechanism paid.

The GA structural preconditioner (§3.5) attacks the first two as well, which is
precisely why Phase G3's deliverable is the decomposition

```text
C_HW^raw  →  C_HW^GA  →  C_HW^GA+PRD  →  C_HW^GA+PRD+WISE
```

rather than a single ratio: GA, PRD, and WISE act on different classes, and only a
per-arrow margin at fixed accuracy shows which one paid. Reporting the chain in
counts instead of accuracy-matched cost would reproduce exactly the error §6.1
forbids — and P2 already reports the count reductions on this bank (§1.2(1)).

The anticommuting cliques of §3.6 are the sharpest case of why the classes stay
separate, because there one algebraic fact — `(Σ_i c_i A_i)² = 1` — is claimed in
two of them. In the **first** class a clique would become one more fixed
stabilizer, so one more qubit leaves the register; in the **third** it becomes one
measurement setting of a fixed linear functional, at up to `m − 1` Pauli rotations
of synthesised cost. The two are at different readiness: the third is available
once a cover and its synthesis are priced, while the first is conditional on a
non-Clifford transport primitive the package does not have and on contextual
admission conditions that must be rechecked after the rotation (§5, Phase 19).
They are not the same gain, they do not add, and a table reporting "clique
partitioning saved X" without naming the class has already made the error this
subsection exists to block.
