> Part of the [`clifford_qc` research plan](../../PLAN.md). Section numbers are global and unchanged from the former single-file plan, so a `PLAN.md §N` citation resolves through the plan's section map.

## 14. What this plan does not claim

**On Paper A.** Its claim discipline is separate and stated where it belongs: the defensible
novelty statement and the five things not to claim are §9.1, and its non-goals are §9.9.
Stabilizer seeding is reported as a negative result (§9.7), not as a deferred success.

**On method.** No claim to the first subspace/QSE method, the first quantum Krylov or
non-orthogonal eigensolver, a speedup over dense linear algebra at small `n`, DFT
replacement, or an exponential-complexity escape via geometric algebra. The Clifford
representation is an algebraic backend that makes the measurement-sharing and certification
layers natural; the physics guarantees (variational bounds, Ritz theory) come from the same
eigensolver principles as always.

**On the GA structural preconditioner (§3.5).** It does not find a smaller Hilbert
space, and no wording suggesting that it does may survive review. It is a
pre-encoding language for restrictions, most of which the package already imposes
after encoding; its filters are asserted to *agree* with those, and that agreement
is a gate rather than a discovery. Grade is not excitation rank (§3.4, §3.5A).
Working in a Majorana generating set does not change the algebra — it is the same
`Cl(2n,ℂ)`, not a smaller one (§3.5). No claim to originate Majorana
representations of fermionic algebras, contextual-subspace projection, symmetry
tapering, or idempotent/ideal formulations of quantum mechanics; §11's P-BK,
P-ENC, P-IDEM, P-GAGATE rows record who does own them and, in two cases, what they
do *not* establish. Phase G1 has now reported the per-filter marginals, and they
bound the section rather than releasing it. Filters A–D reproduce the existing
post-encoding accept set exactly, which §5 makes a *gate* — agreement is the
condition for proceeding, not a discovery, and it may not be reported as one.
Filter E's marginal is real but pool-dependent: it removes `522` of `549`
candidates on the wide Majorana pool and nothing at all on the excitation pool
every mapping and cost record is built on, and at the matched degree cap the two
pools reach the identical set of determinants. So the defensible statement is
that the pre-encoding chain *reconstructs* the pool the package already builds.
Wording that reports E's Majorana-pool marginal as a reduction of the pool R2b
uses, or as any resource quantity at all, is the specific error this paragraph
exists to block.

**On anticommuting cliques and the hyperbit (§3.6).** The `m`-ball is the state
space of a set of unbiased questions. It is a perfectly good state space; what is
degenerate is its *image* under this package's physics. Every parity-commuting
state — every physical state of a fermionic problem — maps to the single centre
point, and no fermionic Hamiltonian the package builds contains such a question at
all, so the ball carries one point of physical content and no structure. That is
the claim, and the loose version of it ("the ball is empty") is wrong twice over:
the centre *is* reachable, and the package's non-fermionic spin builders do carry
odd-grade terms, so the statement is scoped to the parity-conserving fermionic
sector and nowhere else. No wording that treats the hyperbit, the `m`-ball, or a
spin factor as a state space of this package's systems, a representation, or a
compression of anything computed here may survive review.

What §3.6 does claim is three operator facts — closure under unit combination for
`m ≥ 2`, an exact floor on the *intrinsic* variance, and a `2n+1` ceiling — and
the ceiling is a *limit* on the measurement lever, not evidence for it. The
variance floor is not a bound on any estimator's sampling variance and may not be
used to gate finite-shot data against `1`. No claim to originate unitary partitioning, contextual-subspace projection,
anticommuting-set measurement reduction, or the maximality of anticommuting sets;
§11 rows 15–18 record who owns each. Phase 19's lever-1 sizing is now reproducible
structural input bound by the energy preregistration; it is not a sampled
measurement or a price and may not be carried into §6 as one. Lever-2 sizing
remains an in-session probe with no committed producer, config, record or checker.

**On the priceability screen (R3S).** It is not a price, and it does not establish
which instances are priceable. Its ceiling is an operational admission threshold
calibrated on one priced bank, not a demonstrated necessary condition; coefficient
magnitudes, grouping, estimator variance and pencil conditioning all bear on whether
a bank resolves, so an admission is not a demonstration that a bank will resolve and
a rejection is not a demonstration that it cannot. Its margin factor is declared, not
preregistered, and the record says so. Its quantities are deterministic
double-precision compared to tolerance, not exact arithmetic. No wording that
upgrades any of these may survive review.

**On Phase 16B.** v2's `GO` was earned under a cost model that charged every
Pauli word its own shots. It is not a standing result that real-time Krylov
saves `10×` against A-CASE, and no wording may quote it without v3's
`CONDITIONAL` beside it. Nor does v3 establish the converse: it is a
logical-shot comparison on three `h4_chain` geometries, with no gate depth,
controlled-evolution cost or state preparation, and it is labelled `deviating`
for a failed continuity rule. The refinement sizing in §5 is an in-session
estimate, not a bound and not a record.

**On this project's own prior work.** P1 and P2 (§1.2) are public arXiv preprints. Their results
— exact-arithmetic subspace compactness, the `7371 → 2240` word bank, the
`913 → 64` setting reduction, the 68.9% covariance-aware variance reduction — are
not available for re-announcement, and a successor manuscript that reports them as
new would be self-plagiarism regardless of intent.

**On prior art.** No claim to originate QSCI, selected CI, overlap-guided adaptation, Haar
transforms, folded-spectrum methods, real-time Krylov, fully commuting measurement, the BK
mapping, CEO operators, MORE-ADAPT, or embedding. The possible contributions are narrower: a
resource-honest comparison of sampled determinant and measured operator subspaces; a tested
hybrid whose distinction from classical determinant closure is made explicit; a
support-pruned multiresolution staging policy built on the existing virtual-configuration
transform; and certified measurement and convergence diagnostics around those methods.

**On hardware.** No device-runtime prediction: the cost model is a logical model plus a
declared card, with no routing, no crosstalk, no mitigation, and a depolarizing surrogate
standing in for a noise simulation. No mapping, protocol, or restriction is preferable in
general — every `k*` is a function of an instance, an accuracy target, and a card. Lower
Pauli weight does not imply lower `W`, fewer settings, or lower cost; §6.2 says the first
implication is false by construction. And hardware-aware accounting is not assumed to favour
A-CASE: the honest form of the target statement is that the subspace-level resource claims
are *mapping-invariant by construction*, and the open question is whether the
measurement-compilation layer, which is not invariant, preserves or erodes them.

**On failure.** Failure remains acceptable. If QSCI or classical selected CI dominates
chemistry and the hybrid span collapses to ordinary excitation closure without a compactness
advantage, Paper B must narrow its claim rather than hide the comparison.
