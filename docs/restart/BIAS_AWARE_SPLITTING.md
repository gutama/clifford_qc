# Bias-aware overlapping coefficient splitting

The opt-in `bias_weight=1.0` policy in `plan_readout_measurement` and
`acquire_readout_ritz` extends [calibrated readout](CALIBRATED_READOUT.md).
It requires explicit per-setting gate expectation bounds. It neither corrects
gate errors nor assumes ideal gates from a simulator or device capability.
The ordinary `run_workflow` legacy contract and the existing guarded auto
policy without the new option are unchanged.

## Model and solver

For each frozen linear functional with word coefficients `c_w`, let `x_gw`
be the signed coefficient allocated to reader `g` for word `w`. Its constant
is unchanged and `sum_g x_gw = c_w` exactly (to floating-point tolerance).
With fixed planned counts `N_g`, fitted prior-data joint-score covariance
`C_g`, calibration Jacobian `J_g`, shared parameter covariance `C_cal`, and
the existing positive score-unit ridge `R_g`, solve

```
minimize  V(x,N) + lambda * B(x)^2
V(x,N) = sum_g x_g^T (C_g + R_g) x_g / N_g
         + (sum_g J_g^T x_g)^T C_cal (sum_g J_g^T x_g)
B(x)   = sum_g epsilon_g sum_w |x_gw|
subject to sum_g x_gw = c_w, N_g >= 2, sum_g N_g = budget.
```

The bound `epsilon_g` applies jointly to each readable Pauli expectation in
setting `g`. It is deliberately worst-case: if absolute setting-specific
errors are at most `epsilon_g`, then the gate bias of this fixed linear
functional is at most `B(x)`, including signed cancellations. `lambda=1`
has the units and interpretation of a robust squared-error proxy. This is
not an exact quotient MSE: fitted shot/delta calibration covariance is an
estimate, the gate envelope can be conservative, and ratio/selection bias
is separate. Finite-calibration bias remains in the confidence bound.

The fixed-count problem is convex, and each target column is an
independent problem: minimize `x^T P x + lambda (b^T|x|)^2` subject to the
word-sum constraints. Since PR #206 the NumPy solver treats each column on
its own. Relaxed ADMM (relaxation 1.6, per-column penalty balancing on
normalized residuals) alternates an affine quadratic solve (block/word-dual
Woodbury) with the exact proximal map of the squared weighted L1 norm, a
sorted weighted threshold. Every 100 steps a feature-sign active-set polish
starts from the sparse ADMM iterate: it solves the quadratic exactly on a
fixed support and sign pattern (the envelope is then linear, a rank-one
Woodbury term), drops coordinates whose sign flips and adds readers that
violate the optimality conditions, for up to 12 rounds. Each column starts
from the best feasible candidate among assigned coefficients,
variance-optimal coefficients and the minimum-gate-envelope assignment.

Lower bounds: the variance-only minimum (computed inside the solver) plus
the squared minimum envelope `sum_w |c_w| min_{g reads w} epsilon_g`, and a
Fenchel dual bound built from the incumbent. For any `y` with `y_i=0` where
`b_i=0`, `min_{Ax=c}[x^T P x + 2 y^T x] - max_i(|y_i|/b_i)^2/lambda` is a
lower bound; the solver takes `y = nu[word] - P x`, chooses `nu` per word on
the multiplier family that is exact at the optimum (a one-dimensional
concave search in the envelope multiplier). Both quadratic minima use a
residual correction. At an approximate point `x`, with word multiplier `v`,
the solver subtracts `(Px+y-A^T v)^T D^-1 (Px+y-A^T v)` and adds
`2 v^T (c-Ax)`, where `D` is a diagonal lower bound on block curvature.
This accounts for the stationarity and conservation errors in the affine
solve. If a multiplier search or correction exceeds finite precision, the
solver keeps the existing valid lower bound. Each incumbent is repaired on
the word-sum constraints before it is considered.

A column stops when its incumbent is within a relative tolerance of `1e-4`
of the certified bound, or after 4,000 ADMM steps (`tolerance` and
`max_iterations` are keyword parameters of `robust_split`); the receipt's
`iterations` is the largest step count over columns. The returned feasible
incumbent never exceeds the assigned or variance-only robust objective **at
the same counts**, per target. `dual_gap` is upper minus certified lower
bound in floating point (not a rigorous floating-point certificate).
`optimal_proxy` still describes covariance only and can exceed the assigned
covariance in robust mode. The `BiasSplitRisk` receipt records all three
risk and envelope values, the per-target gap, requested weight and
iteration count. Zero gate envelopes recover the legacy covariance split
and allocation; the robust receipt still commits the requested weight.
With unknown gate bias the robust request is invalid. The records of
PR #204 and PR #205 were produced by the earlier 400-step ADMM with an
ADMM-dual bound; their gaps describe that solver.

For joint planning, alternate fixed-count robust fitting with the existing
variance/range-protected Neyman allocation. The bias term does not directly
depend on counts for fixed `x`; it influences the counts through the fitted
coefficients. Retain the best visited weighted risk at positive declared
gate bounds. This is a protected discrete allocation heuristic, not a
guarantee of a globally optimal joint design. It uses no endpoint data.
Confidence intervals still use the actual frozen coefficients, observed
joint score covariances, shared calibration variance, calibration radius,
and the full declared gate envelope, without subtracting a modeled bias.

## Usage

```python
from clifford_qc.measurement import depolarizing_gate_bias
from clifford_qc.subspace import SampledAutoOptions
from clifford_qc.workflows import run_workflow

# calibration belongs to this reference and has its own independent seed.
# These rates/routing must be justified for the actual compiled circuits.
gate = depolarizing_gate_bias(provider.plan.settings, p1=0.001, p2=0.003,
                              routing_multiplier=2)
options = SampledAutoOptions(calibration=calibration, gate_bias=gate,
                             bias_weight=1.0)
result = run_workflow(provider, problem="molecular bank", unit="Ha", seed=17,
                      total_budget=1_400_000, auto_options=options)
```

The option requires calibrated or explicitly ideal assignment and a complete
gate envelope for the compiled settings. Auto still checks overlaps and
resource limits before drawing, otherwise assigns coefficients with a recorded
reason. The lower-level `acquire_readout_ritz(..., split=True, gate_bias=gate,
bias_weight=1.)` applies robust fitting to both validation contrasts and the
independent endpoint. All existing stage independence and shot-budget rules
remain intact. Do not declare a gate envelope from a device's nominal
fidelity without a justified model. Product calibration does not mitigate
correlated assignment noise or arbitrary coherent/preparation errors.

## Fresh fixed-direction validation

Both screens isolate measurement design: each family uses an independent
finite product calibration, common assigned complete-bank pilot, the same
pilot-frozen joint incumbent (raw only if no joint direction), and the same
centering shift for all three arms. Actual endpoint seeds are independent.
The exact frozen quotient and exact *population* gate-only quotient are
evaluated only for assessment, not used for planning. The latter uses the
simulator's native Pauli error model before assignment; it isolates gate
systematic error from shot and finite-calibration error. All comparisons
charge identical per-arm physical budgets including calibration and pilot.
There is no unusually accurate reference anchor.

The initial declaration, published before results at `a5fdad2`, completed
64 families / 192 arms / 55,358,400 distinct simulated shots, counting each
shared pilot/calibration once. Its robust arm reduced median sampled fixed-
quotient discrepancy versus variance-only splitting in all five nonzero-gate
cells. However, all 52 positive-gate robust endpoint solves hit the iteration
cap, with median worst-target relative gaps as large as 89.5% (natural BeH2).
The first record is retained; it is not evidence of the refined solver.

After adding the numerical refinement, a *separate* declaration at `ead9230`
fixed 32 fresh families / 96 arms / 27,679,200 distinct simulated shots, with
unchanged scientific method, noise and penalty. Median absolute discrepancy
from the exact frozen quotient (mHa, lower better):

| Fresh cell | Shots/arm | Assigned | Variance-only | Bias-aware |
| --- | ---: | ---: | ---: | ---: |
| Compact LiH, combined | 208,000 | 3.862 | 5.117 | 3.934 |
| Compact BeH2, combined | 200,000 | 3.012 | 4.285 | 2.514 |
| Compact BeH2, doubled gate noise | 200,000 | 5.655 | 8.053 | 5.401 |
| Compact BeH2, assignment-only | 200,000 | 0.626 | 0.652 | 0.551 |
| Natural LiH, combined | 1,030,000 | 2.837 | 4.502 | 2.279 |
| Natural BeH2, combined | 1,400,000 | 1.376 | 4.397 | 1.047 |

The assignment-only control has the same counts and fitted covariance proxy
in the variance and robust arms; observed differences reflect independent
endpoint draws, not an algorithmic benefit. The same holds for robust versus
assigned in both compact BeH2 gate cells: there the robust solve returns the
assigned design (identical counts in all 12 refined families, fitted risk
ratio 1.000), so 2.514 versus 3.012 and 5.401 versus 5.655 mHa are endpoint
noise. Under combined noise, robust splitting lowered observed median
fixed-quotient error against variance-only in every cell. Against assigned
the sampled evidence is mixed and small:

| Robust versus assigned, median fixed-quotient error (mHa) | Initial screen | Refined screen | Fitted robust/assigned risk (refined) |
| --- | ---: | ---: | ---: |
| Compact LiH | 3.769 vs 3.583 | 3.934 vs 3.862 | 0.496 |
| Compact BeH2 | identical design (11/12) | identical design (6/6) | 1.000 |
| Compact BeH2, doubled | identical design (12/12) | identical design (6/6) | 1.000 |
| Natural LiH | 4.418 vs 2.165 | 2.279 vs 2.837 | 0.544 |
| Natural BeH2 | 1.659 vs 1.324 | 1.047 vs 1.376 | 0.381 |

Paired by family over the five gate cells, robust beat assigned in 22 of 52
initial and 16 of 26 refined families (two-sided sign tests p = 0.33 in
opposite directions). The firmer evidence is noise-free: lower fitted risk at
the same counts in the cells where the designs differ, and equal (compact) or
6-7% lower (natural) population gate-only discrepancy below. This small
follow-up is descriptive and does not establish an advantage over assigned
coefficients.

| Fresh nonzero-gate cell | Assigned gate-only discrepancy (mHa) | Variance-only | Bias-aware | Robust residual risk / variance-only risk at same counts | Robust/assigned risk | Median worst-target relative gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact LiH | 3.993 | 5.086 | 3.993 | 0.435 | 0.496 | 0.0017% |
| Compact BeH2 | 2.699 | 4.172 | 2.699 | 0.264 | 1.000 | <0.001% |
| Compact BeH2, doubled | 5.331 | 8.053 | 5.331 | 0.276 | 1.000 | <0.001% |
| Natural LiH | 3.371 | 5.268 | 3.139 | 0.111 | 0.544 | 4.05% |
| Natural BeH2 | 0.601 | 3.245 | 0.566 | 0.099 | 0.381 | 20.88% |

Risk ratios are medians over families for the energy (residual) target.

For natural BeH2 the refined median residual gate envelope falls from 253.5
to 67.7 mHa and the gate-only discrepancy falls 82.6% versus variance-only.
The robust fixed-quotient error is 1.047 mHa (three of four within 1.6 mHa),
but its **bank-root** error is still 50.454 mHa: we intentionally fixed the
same pilot joint direction to isolate measurement design. Robust measurement
does not repair selected-span bias. Direction rescue remains necessary.
All 192 initial and 96 refined endpoints provide bounded fixed-quotient
intervals and cover the exact frozen quotient under the declared model.
These intervals can be very wide; coverage is not a chemical-accuracy or
full-bank ground-root guarantee. Twelve of 26 nonzero-gate refined robust
endpoint solves still hit the cap; retain the gap diagnostic rather than
label them exact optima.

## Reproduction and decision

- [Initial declaration](bias_aware_split_declaration.json),
  [initial record](bias_aware_split_results.json.gz).
- [Refined declaration](bias_aware_split_refined_declaration.json),
  [refined record](bias_aware_split_refined_results.json.gz).
- [Producer](../../benchmarks/run_bias_aware_split_validation.py),
  [structural audit](../../benchmarks/check_bias_aware_split_validation.py).

The compressed SHA-256 values are `4592fd364839cbfc7b1fa08145fca28142dc4eed552e9e05d9145cd0bdad3275`
(initial) and `40ba2189be8f621b25d775ca2692eeb2c5a46b0a960df8beee5c4ea3213c36c2`
(refined). Run the structural checker on the current checkout; it verifies
declaration/source binding, exact frozen targets, count and seed ledger,
plan identities, covariance and interval algebra, risk dominance and gap
sanity, population discrepancies against envelopes, and all summaries.
It does not reconstruct all pilot histograms and split coefficients; replay
the committed scientific source for that purpose. A second clean-worktree
execution of the refined campaign reproduced the compressed record byte for
byte. For example:

```sh
git worktree add --detach /tmp/robust-replay ead923001e104022d78525fad5ca5559876ee8b5
cd /tmp/robust-replay
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python benchmarks/run_bias_aware_split_validation.py \
  --declaration docs/restart/bias_aware_split_refined_declaration.json \
  --jobs 6 --output /tmp/robust-replay.json.gz --execute
```

**Decision:** implement the bias-sensitive policy as an explicitly requested
research path. Keep assigned protected estimation as the comparator under
uncertain or nonzero gate biases, and retain variance-only splitting for
declared zero bounds. The robust path is not a new default: stronger tests of
full multi-stage rescue, broader noise including correlated/coherent/drifting
models, calibrated word-specific bounds, tighter optimization/denominator
certificates, and hardware experiments remain needed.

## With direction rescue

The screens above fix the pilot joint direction to isolate measurement
design. On natural BeH2 that direction is about 50 mHa from the bank root,
so a follow-up [declaration](bias_aware_rescue_declaration.json), committed
and pushed at `beb7bca0` before any declared seed was run, combines the
splits with the existing validation rescue. Two natural cells (LiH and
BeH2, combined noise, 10,000 shots per setting equivalent including
calibration), 16 fresh families each, four arms per family: assigned,
variance-only and bias-aware (`lambda=1`) splitting with rescue, and
bias-aware splitting on the fixed joint direction. Every arm runs the full
`acquire_readout_ritz` pipeline from one common calibration and one common
pilot per family; validation and endpoint streams are independent per arm,
and all arms start from equivalent candidate directions and centering
shifts to numerical precision. Assigned and overlapping modes have
different byte identities because of floating-point arithmetic and frame
gauge; the audit checks phase-adjusted coefficients, frame spans, labels,
unavailable candidates, exact quotients, and the deduplicated candidate
order. A pre-declaration timing probe and a producer smoke test used seeds
outside the declared rule and did not inform the declaration. The
record holds 32 families, 128 arms and 91,368,000 distinct simulated shots;
all 128 endpoints are bounded and cover the selected direction's exact
frozen quotient. The intervals remain wide (median widths approximately
0.71–5.43 Ha across cells and arms), so this coverage is not evidence of
chemical-accuracy certification.

**Protocol clarification (review of PR #205).** The immutable declaration
describes target weights `(1, 0.1)`, which are the endpoint weights.
Validation inherits `_contrast_targets`: `(0.1, 0.1)` for the incumbent
residual and denominator, and `(1, 0.1)` for each challenger residual
contrast and denominator. No choice was changed between the declared
source and execution; the original declaration and recorded outcomes
are retained unchanged.

Median absolute error against the exact bank root (mHa), with the number of
families within 1.6 mHa:

| Arm | Natural LiH | Natural BeH2 | BeH2 selected-span bias | BeH2 measurement error | BeH2 families kept on the biased joint direction | BeH2 p90 bank error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Assigned + rescue | 3.851 (2/16) | 4.455 (3/16) | 0.548 | 2.705 | 4/16 | 48.53 |
| Variance-only + rescue | 5.587 (0/16) | 3.833 (3/16) | 0.531 | 3.181 | 0/16 | 8.00 |
| Bias-aware + rescue | 2.847 (4/16) | 4.216 (3/16) | 0.546 | 3.234 | 2/16 | 29.41 |
| Bias-aware, fixed joint | 3.629 (3/16) | 50.547 (0/16) | 49.818 | 1.722 | 16/16 | 53.92 |

The best candidate in each BeH2 family has a median bias of 0.458 mHa
(an oracle over the frozen family, assessment only). On natural LiH no arm
ever left the joint direction, whose bias is 0.052 mHa.

- **Rescue removes the BeH2 direction bias at the median.** Every rescue
  arm brings the median selected-span bias from 49.8 mHa to about 0.55 mHa,
  close to the best available candidate. Paired by family, bias-aware
  splitting with rescue beats the same split on the fixed direction in
  15 of 16 BeH2 families (sign test p = 0.001). By the declared reading,
  direction choice is no longer the median constraint at this budget:
  measurement error (2.7-3.2 mHa) now dominates.
- **The tail still depends on selection reliability.** Validation kept the
  50 mHa joint direction in 4 of 16 assigned families and 2 of 16
  bias-aware families, against none with variance-only splitting, which
  sets the BeH2 p90 at 48.5, 29.4 and 8.0 mHa. Variance-only validation
  switched in every family here; the cause and generality of that pattern
  are not established by this screen. For assigned versus variance-only,
  the four discordant matched families give an exact two-sided paired
  McNemar p-value of 0.125 (post-hoc and descriptive). Using variance-only
  splits for validation and bias-aware splits for the endpoint is a hypothesis for a fresh
  declaration, not a result.
- **An advantage over assigned after rescue is not established.**
  Paired by family on bank-root error, bias-aware beats assigned in 10 of
  16 families in each cell (descriptive exact sign-test p = 0.45). It beats
  variance-only in 13 of 16 on LiH (p = 0.02) and 8 of 16 on BeH2. These
  unadjusted comparisons are exploratory, not evidence of significance or
  equivalence, consistent with the declared descriptive screen.
- **Optimization caps persist.** All 64 bias-aware endpoint solves hit the
  400-iteration cap; the median worst-target relative gap is 3-4% on LiH
  and 21-24% on BeH2. As before, the intervals do not depend on it.

**Reading.** Direction rescue is necessary for natural BeH2 and works at
the median; bias-aware splitting does not replace it, and this screen does
not establish an advantage over assigned coefficients once rescue is in
place. At 1.0-1.4 million
shots no arm reaches 1.6 mHa of the bank root in more than 4 of 16
families: measurement error and occasional failed switches, not direction
bias, now limit accuracy. Defaults are unchanged. Reproduce with
`benchmarks/run_bias_aware_rescue_validation.py` at the source commit and
audit with `benchmarks/check_bias_aware_rescue_validation.py`; the record is
[bias_aware_rescue_results.json.gz](bias_aware_rescue_results.json.gz)
(compressed SHA-256
`99141618a0e78062ae51d3e5ffe8300458d872c0521ffbd1eed0aa176847a44b`).

## Hybrid validation and endpoint splits

The PR #205 screen suggested, post hoc, that variance-only validation
switches away from the biased natural BeH2 joint direction more reliably
(0/16 failures against 2/16 bias-aware and 4/16 assigned). A fresh
[declaration](hybrid_rescue_declaration.json), committed and pushed at
`39475764` before any declared seed was run, tests a hybrid policy:
variance-optimal splitting for validation and bias-aware (`lambda=1`)
splitting for the endpoint (`acquire_readout_ritz(...,
validation_bias_weight=0, bias_weight=1)`). It also uses the certified
solver at the result-free commit identified below. The solver was developed
on inputs captured with non-declared seeds and judged only by optimization
diagnostics. Natural LiH (16 families) and natural BeH2 (32 families, the
primary cell), combined noise, 10,000 shots per setting equivalent including
calibration; four arms on the full rescue pipeline with a common calibration
and pilot and independent validation and endpoint streams. The record holds
48 families, 192 arms and 144,008,000 distinct simulated shots; all 192
endpoints are bounded and cover the selected direction's exact frozen
quotient.

Median absolute error against the exact bank root (mHa), with families
within 1.6 mHa; a selection failure is a selected direction more than 10 mHa
from the bank root:

| Arm | Natural LiH (16) | Natural BeH2 (32) | BeH2 p90 | BeH2 selection failures | BeH2 measurement error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assigned + rescue | 3.079 (3) | 4.885 (6) | 50.55 | 6/32 | 3.002 |
| Variance-only + rescue | 5.457 (0) | 6.599 (1) | 10.46 | 0/32 | 6.278 |
| Bias-aware + rescue | 3.266 (4) | 3.733 (7) | 6.93 | 0/32 | 3.452 |
| Hybrid + rescue | 3.788 (2) | 4.160 (4) | 7.46 | 0/32 | 3.558 |

Every selection failure kept the joint direction. The median selected-span
bias is 0.46-0.52 mHa in every BeH2 arm (best available candidate 0.464).

- **Solver.** The 133 retained bias-aware validation and endpoint plans
  reported relative gaps within `1e-4` (largest `9.96e-5`), with a median
  of 100 steps and a maximum of 1,175 under the solver at the declared
  commit. Protected allocation evaluates three fits per stage and records
  the diagnostics for the selected fit. Assessing the declared all-solves
  criterion requires the intermediate diagnostics. These values describe
  the historical solver, whose quadratic bound and overflow handling were
  corrected after review.
- **Selection.** The hybrid had no BeH2 selection failures against 6/32
  for assigned coefficients. The exact two-sided paired McNemar test on
  the six discordant families gives `p = 0.03125`. This corrects the
  Fisher comparison specified in the frozen declaration to account for
  shared calibration and pilots. Bias-aware and variance-only rescue also
  had 0/32 failures in this screen.
- **End-to-end comparison.** The hybrid beat variance-only on bank-root
  error in 23 of 32 BeH2 families (sign test `p = 0.020`) and 9 of 16 LiH
  families (`p = 0.80`). The two arms use the same validation procedure
  with independent draws. Their selected directions differ in 4 of 32
  BeH2 families and their recentering shifts differ in all 32. A comparison
  of endpoint splits for a fixed target would share each validation
  observation, direction, and shift across the two arms.
- **Against assigned and bias-aware.** Hybrid beats assigned in 18 of 32
  BeH2 families (p = 0.60) and 6 of 16 on LiH; it beats bias-aware in 15 of
  32 (p = 0.86). Bias-aware beats assigned in 20 of 32 (p = 0.22) and
  8 of 16 on LiH. All of these unadjusted paired comparisons are
  descriptive.

The three split arms each selected a direction within 10 mHa of the BeH2
bank root in all 32 families. Assigned validation kept the approximately
50 mHa joint direction in six families. The bias-aware arm had the lowest
median bank-root error and reached 1.6 mHa in 7 of 32 BeH2 families, the
highest count in this screen. `validation_bias_weight` is an opt-in parameter.
Reproduce the historical campaign with
`benchmarks/run_hybrid_rescue_validation.py` at the source commit
`394757641cfe93f4b5299f01d3153538032bf81d` and audit with
`benchmarks/check_hybrid_rescue_validation.py`; the record is
[hybrid_rescue_results.json.gz](hybrid_rescue_results.json.gz) (compressed
SHA-256 `41745735c3c77164b6732b3ddb820298e93a6c2c4207535a4a2142446ed3ead8`).
