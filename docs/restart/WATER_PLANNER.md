# Forward planning on stretched water under calibration mismatch

**Use the forward planner for the next stretched-water simulations.**
It passed the registered precision and accuracy rules in all three cases
with a 3.92M pilot. It cut median paired endpoint shot variance by
12.3–12.5% at the same shot budget and lowered conditional loss in
all 32 families in each case. Package defaults are unchanged.

The benefit is mostly lower sampling variance. Under shared preparation
loss, the model reduced RMS error from 1.253 to 1.198 mHa, yet signed
bias rose from +0.594 to +0.639 mHa. Both planners cleared the absolute
hit requirement. There is no consistent improvement in hit counts.

## Design and scope

The [protocol](WATER_PLANNER_PROTOCOL.md) and producer were frozen
before sampling. The 32 new families (208–239) use the same stretched
water geometry, ten qubits and seven-vector bank as the
[initial screen](ORDINARY_SEQUENCE.md). Within a family, empirical
and model planning use the same measured pilot direction, energy
shift, calibration and matched measurement prefixes. The family is
the independent unit across the three gate channels and three cases.
There are 96 family–case records and 576 endpoint estimates.

Each policy spends 16M shots per channel. Assignment and early gate
calibration take 320k and 80k. The 3.92M pilot has two halves, each
with 980k uniform and 980k adaptive shots. The final spatial gate
calibration takes 600k and the independent endpoint takes 11.08M.
The ordinary estimator enforces the operator constraints in the intended
spin sector. Both policies perform three fits before the spatial refresh.

The empirical planner uses the pilot histograms. The forward planner
computes the predicted outcome distribution for the intended Hartree–Fock
(HF) determinant from early fitted readout and gate rates. It scales
each distribution to its setting's actual pilot count. Only the planning
input changes. The direction still comes from the pilot, and the energy
ratio still comes from endpoint shots.

| Case | Total HF loss | Failure probability per intended one in calibration |
|---|---:|---:|
| Clean | 0 | 0 |
| Shared | 0.1% | 0.1% / 6 |
| Mismatch | 0.1% | 0.3% / 6 |

Loss removes at most one electron, uniformly among intended ones.
The HF input has six occupied sites. Assignment calibration has ten
in its all-one branch and gate probes have one in their excited branch.
The final column is a per-site probability for both calibration types.
The amplified mismatch is a sensitivity test. Preparation errors in
calibration are absorbed into the fitted assignment. No estimator
receives a true loss rate or a census.

Every case includes asymmetric readout and spatially varying gate
errors. Clean means zero preparation loss. Triples below use stable,
−20% and +20% measurement gate rates, in that order.

## Precision

Conditional loss is the population shot variance of the linearized
ratio plus the squared difference between its population energy ratio
and the ideal bank root. The latter includes direction, preparation and
calibration offsets. We average the three channel losses within each
family. Ratios compare model to empirical planning. Each interval uses
20,000 paired family bootstrap resamples. It describes uncertainty in
the ratio of mean losses.

| Case | Median paired shot variance ratios | Loss wins | Mean loss ratio [95% interval] | Precision |
|---|---|---:|---:|---|
| Clean | 0.8766/0.8767/0.8765 | 32/32 | 0.8862 [0.8818, 0.8911] | Pass |
| Shared | 0.8758/0.8759/0.8756 | 32/32 | 0.8959 [0.8875, 0.9065] | Pass |
| Mismatch | 0.8753/0.8754/0.8751 | 32/32 | 0.8968 [0.8895, 0.9043] | Pass |

Passing required a median paired shot variance ratio at most 0.90 in
every channel, at least 24 strict wins and both the mean loss ratio and
its upper interval endpoint below one.

| Case | Planner | Median shot SE (mHa) | Median calibration SE (mHa) | Mean shot variance + mean squared offset (mHa²) |
|---|---|---|---|---:|
| Clean | Empirical | 1.032/1.026/1.038 | 0.138/0.137/0.138 | 1.0678 + 0.1044 |
| Clean | Model | 0.967/0.962/0.972 | 0.126/0.125/0.126 | 0.9363 + 0.1025 |
| Shared | Empirical | 1.034/1.028/1.040 | 0.137/0.137/0.138 | 1.0732 + 0.2835 |
| Shared | Model | 0.969/0.964/0.975 | 0.126/0.126/0.126 | 0.9400 + 0.2756 |
| Mismatch | Empirical | 1.036/1.030/1.041 | 0.137/0.137/0.138 | 1.0764 + 0.1854 |
| Mismatch | Model | 0.969/0.963/0.974 | 0.125/0.125/0.126 | 0.9417 + 0.1898 |

Calibration SE is the first-order estimate from the fitted marginal
assignment and gate-probe variances. It omits cross-site correlations
from mutually exclusive losses. The primary loss uses the realized
calibration offset and does not add that SE again.

## Measured accuracy

A hit falls within 1.6 mHa of the ideal seven-vector bank root. Every
model channel must reach 24/32. Gains count empirical misses turned into
hits and losses count empirical hits turned into misses. RMS and signed
mean error use all measured endpoints in each case.

| Case | Empirical hits | Model hits | Gains | Losses | Accuracy |
|---|---|---|---|---|---|
| Clean | 26/27/27 | 28/28/28 | 2/3/2 | 0/2/1 | Pass |
| Shared | 26/25/27 | 25/25/27 | 0/1/1 | 1/1/1 | Pass |
| Mismatch | 28/30/28 | 30/29/31 | 2/0/4 | 0/1/1 | Pass |

| Case | Empirical RMS | Model RMS | Empirical bias | Model bias |
|---|---:|---:|---:|---:|
| Clean | 1.169 | 1.109 | +0.215 | +0.199 |
| Shared | 1.253 | 1.198 | +0.594 | +0.639 |
| Mismatch | 1.013 | 0.976 | +0.254 | +0.231 |

All errors in the last table are in mHa. The absolute hit criterion
does not test whether the model improves hit probability.

As an exploratory check, average the paired model-minus-empirical hit
indicator over the three channels in each family, then resample those
32 differences using the same indices as the loss analysis. The mean
changes in percentage points and descriptive 95% percentile intervals
are +4.2 [−1.0, +9.4] for clean, −1.0 [−5.2, +3.1] for shared and
+4.2 [0, +9.4] for mismatch. These intervals were not used for adoption.

## Interpretation

The model uses an ideal determinant during planning even when the
actual state has losses. It still lowered conditional loss by 11.4%,
10.4% and 10.3% respectively. With mismatched calibration the mean
squared offset rose slightly, while shot variance fell enough to
compensate. The lower absolute errors in the amplified case do not
establish that increasing calibration errors helps. Different
calibration inputs also change the selected direction and allocation.

The next test should vary the noise channel itself. Compare empirical
and frozen model planning on fresh families with correlated readout
errors, retaining the same budget and separate accuracy requirement.
Record the population offset alongside variance to detect any new bias.

## Verification and limits

The [replay guide](../../REPRODUCING.md#water-planner-confirmation)
covers the [clean](water_planner_clean.json.gz),
[shared](water_planner_shared.json.gz) and
[mismatch](water_planner_mismatch.json.gz) records. They include the
final shot allocations, calibration counts, direction, estimated and
population moments, per-family loss components and digests of the
histograms and weights. Regenerating the latter requires the producer.
The direct statevector check propagated all six possible input losses
through all 1,344 settings. The largest absolute probability difference
from the simulated mixture was below 4 × 10⁻²¹.

This study concerns a fixed bank in a synthetic noise model. The model
uses the same gate and readout channel forms as the simulator, with
fitted parameters and an imperfect preparation assumption. It does
not test coherent preparation errors, other geometries, correlated
readout faults or hardware performance. A bank hit measures error
relative to the projected root. The full-space approximation error
is outside this comparison.

All 96 records resolved. A separate rerun of family 208 reproduced
all three records byte for byte. Family 238 was assigned to another
worker to balance compute time. Its overlapping shared-loss record
matched exactly and was counted once.
