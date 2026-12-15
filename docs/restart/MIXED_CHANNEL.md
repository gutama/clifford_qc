# Mixed-input readout calibration across four molecular banks

**Joint readout and active gate correction reached 1.6 mHa bank-root
RMS error on all four banks. Randomized readout was competitive.**
Across 40 held-out families per molecule at 16M shots, the learned
inverse beat product inversion on all four mean squared errors.
Randomized masks were clearly better on BeH₂. On the other three
banks the paired intervals against randomized readout included zero.
No method comparison was selected using the interval-training families.

## Accuracy-matched cost

Entries are the first tested budget in millions of shots with held-out
RMS at most 1.6 mHa. A dash means no crossing up to 64M. A 6M entry is
the grid floor. The H₄ arm without gate correction passed at 12M, failed
at 16M and passed again at 24M. All other first crossings persisted on
this grid. These are noisy grid estimates. In particular, an H₄ TREX
RMS of 1.661 mHa at 8M makes a precise cost ratio hard to defend.

| Bank | Product | Joint without gate correction | TREX-style | Joint with gate correction |
|---|---:|---:|---:|---:|
| Water | — | — | 12 | 12 |
| H₄ | 12 | 12 | 12 | 8 |
| LiH | — | — | 6 | 6 |
| BeH₂ | 6 | — | 6 | 6 |

## Held-out results at 16M

RMS and signed bias are in mHa. The last column counts hits within
1.6 mHa. All 316 families resolved, including the 156 used only for
interval calibration. Discovery recovered every true edge with no
false edges on all 160 held-out graphs. This stress was easy to
identify at 320k shots. Recovery on weaker, dense or larger connected
components is open.

| Bank | Product RMS | Joint without gates RMS | TREX-style RMS | Joint RMS | Joint bias | Joint hits |
|---|---:|---:|---:|---:|---:|---:|
| Water | 2.400 | 3.815 | 1.260 | 1.128 | +0.500 | 32/40 |
| H₄ | 1.562 | 1.780 | 0.745 | 0.886 | +0.510 | 37/40 |
| LiH | 7.635 | 2.417 | 0.399 | 0.466 | +0.017 | 40/40 |
| BeH₂ | 1.238 | 6.318 | 0.206 | 0.349 | +0.235 | 40/40 |

Each contrast below is learned minus comparator mean squared error
(mHa²). The exploratory 95% intervals use 10,000 paired family
resamples, seed 2301. They are pointwise, without a multiplicity
adjustment. The last two columns give RMS after turning off the
specified faults in the endpoint simulator. The marginal-only
diagnostic replaces the endpoint register fit with a fresh 320k
device-marginal calibration. These diagnostics reuse the stressed
pilot and allocation and are outside the primary cost comparison.

| Bank | Difference vs product [95%] | Difference vs TREX-style [95%] | ZZ off | ZZ and added readout correlation off |
|---|---:|---:|---:|---:|
| Water | −4.489 [−6.341, −2.821] | −0.317 [−1.375, 0.657] | 0.936 | 1.047 |
| H₄ | −1.657 [−2.346, −1.029] | 0.230 [−0.153, 0.617] | 0.769 | 0.901 |
| LiH | −58.071 [−69.473, −46.869] | 0.059 [−0.062, 0.189] | 0.459 | 0.215 |
| BeH₂ | −1.411 [−2.019, −0.884] | 0.079 [0.032, 0.134] | 0.340 | 0.284 |

## Does propagating calibration uncertainty restore coverage?

We replayed the 160 held-out families after the registered comparison.
The extra interval uses the same shots and no labeled training families.
For each trial it fixes the learned graph, pilot direction and plan,
then propagates calibration covariance through the energy ratio.
It includes correlations between all fitted blocks and the assignment
marginals used by refreshed gate fits. The original shot-only and
split conformal methods remain unchanged.

Each entry gives the number of covered roots out of 40 at 16M and
mean full interval width in mHa. The last column gives the exact
binomial interval for the covariance method's coverage.

| Bank | Shot only | Shot + calibration | Split conformal | Covariance 95% bounds |
|---|---:|---:|---:|---:|
| Water | 37 / 3.792 | 37 / 3.872 | 37 / 4.227 | 79.6–98.4% |
| H₄ | 35 / 2.887 | 35 / 2.951 | 37 / 3.330 | 73.2–95.8% |
| LiH | 19 / 0.517 | 39 / 2.311 | 38 / 2.108 | 86.8–99.9% |
| BeH₂ | 10 / 0.235 | 32 / 0.929 | 39 / 1.442 | 64.4–90.9% |

On LiH the cheap interval recovered near-nominal coverage. On BeH₂
it remained short of the target, even with exact graph recovery. At
64M it covered 31, 33, 39 and 32 families respectively. Reducing
endpoint shot noise leaves bias and direction-selection error.
There is no general coverage guarantee from the plug-in covariance.
The shot-only and covariance intervals need no known-root trials.
Split conformal alone needs labeled trials to set its radius. We used
39 families per bank, equivalent to 624M simulated shots per method
at 16M before accounting for shared measurements.

### Post hoc diagnostics

At 64M the covariance interval covered the bank root and the selected
energy in 31 and 38 water families, respectively. The corresponding
counts were 33 and 36 on H₄, 39 and 39 on LiH and 32 and 32 on BeH₂.
The [two-target comparison](../../paper_calibrated_subspace/targets.csv)
includes all budgets. On BeH₂, holding the fit fixed and removing
endpoint preparation loss changed the mean error of the ratio of
expectations from +0.234 to −0.044 mHa. See the
[oracle controls](../../paper_calibrated_subspace/oracle_summary.csv).

[Independent validation](../../paper_calibrated_subspace/validation.csv)
uses families 500–539 for normalized intervals and a joint allocation
experiment. At the same 16M per policy, increased calibration spending
reduced MSE on LiH and BeH₂. The intervals for changes on water and H₄
included zero. These analyses and the
[water array and BeH₂ stress tests](../../paper_calibrated_subspace/README.md)
are exploratory. The original registered results above are unchanged.

[All arms and budgets](../../paper_calibrated_subspace/intervals.csv) ·
[Interval derivation and replay](../../paper_calibrated_subspace/README.md#fixed-graph-calibration-covariance)

[Methods draft](../../paper_calibrated_subspace/manuscript.pdf) · [Source and figure generation](../../paper_calibrated_subspace/README.md)

## Experimental design

[Preregistered design](MIXED_CHANNEL_PROTOCOL.md) · [producer](../../benchmarks/run_mixed_channel.py) · [audit](../../benchmarks/check_mixed_channel.py) · [reproduction](../../REPRODUCING.md#mixed-input-calibration-and-cost-curves)

The unit of replication is a family. Each family independently draws
a hidden graph, gate rates, endpoint drift, calibration counts, a
two-stage pilot and endpoint histograms. We retain the
[pooled pilot](H2O_POOLED_PILOT.md), [regularized coefficient split](H2O_SPLIT_ENDPOINT.md),
[location-specific refresh](H2O_SPATIAL_REFRESH.md),
[fixed-spin constraints](H2O_BASIS_CONSTRAINTS.md) and
[forward allocation](WATER_PLANNER.md). All four methods share the same
direction, shift, coefficients and counts. This isolates endpoint
mitigation. Comparing planners themselves was the question in the
[previous study](WATER_JOINT.md).

The four archives retain all trial receipts, graph estimates, errors,
denominators, shot SEs and numerical summaries. The last column
measures how far the ideal bank root lies above the exact reference
ground energy in the active space.

| Bank | Qubits | Directions | Words | Settings | Gap (mHa) |
|---|---:|---:|---:|---:|---:|
| [Stretched water](mixed_channel_water.json.gz) | 10 | 7 | 16,811 | 1,344 | 0.04381 |
| [Stretched H₄](mixed_channel_h4.json.gz) | 8 | 7 | 2,719 | 433 | 0.01956 |
| [LiH](mixed_channel_lih.json.gz) | 8 | 7 | 1,411 | 213 | 0.03223 |
| [BeH₂](mixed_channel_beh2.json.gz) | 8 | 5 | 295 | 32 | 0.00330 |

BeH₂ uses the phase-19 Hamiltonian and the four nonzero direct couplings
from HF. The pilot now takes the dimension from its Ritz vector. Every
family spends 320k shots on assignment, 80k on early probes, 3.92M on
the pilot and 60k per qubit on spatial refresh. At 16M this leaves
11.08M endpoint shots for water and 11.20M for each eight-qubit bank.
Other budgets rescale the 16M endpoint allocation. Each budget has a
fresh endpoint and reuses the same planning observations within a family.
The cost curves condition on this pilot policy. They cannot locate an
optimum below 6M or between grid points.

### Device data and simulated faults

The [Guadalupe extract](../../benchmarks/configs/guadalupe_marginals.json)
contains the 20 conditional error probabilities on IBM sites 0, 1, 2,
3, 4, 5, 7, 8, 9 and 10 from the
[20 April 2021 snapshot](https://github.com/Qiskit/qiskit-ibm-runtime/blob/main/qiskit_ibm_runtime/fake_provider/backends/guadalupe/props_guadalupe.json).
The source Git blob is `884cf3c40e519e3d0c4bbb84a39b4872c5495d8b`.
Eight-qubit trials use the first eight sites. These are measured
marginals with asymmetric errors, including a 9.12% false negative on
site 8. Interpreting them as a classical assignment channel is a
modeling choice. They may absorb device preparation error. The simulated
loss is an additional stress. No hardware shots were requested.
The hidden graph, spectator geometry and gate noise are synthetic.

The two triples have overlapping pair interactions. Each edge adds
excess probability to double flips and correct reports and subtracts
it from the two single flips. In a triple the perturbation is multiplied
by the uninvolved site's marginal. The four excesses vary fivefold
across true inputs. Each family also has 0.1% total HF loss, occasional
one-preparation failure in calibration and refreshed spatial gate
depolarization. A routed CZ induces an additional coherent rotation
on its even site and the next spectator. Randomizing the sign of each
rotation independently gives the exact average channel

$$
\mathcal{E}(\rho)=\cos^2(0.04)\rho+\sin^2(0.04) ZZ\rho ZZ .
$$

We propagate the two Z factors together through the remaining Clifford
gates. This assumes ideal independent sign control. It tests a twirled
coherent fault. Persistent phases, imperfect twirls and feedback to
active probes remain untested. The earlier X-spectator correction is
disabled because the present fault has different Pauli support.

### What is estimated from the mixed registers

Each method uses 320k calibration shots spread across all input strings.
The learned method estimates the covariance of **flip indicators**
averaged over uniformly weighted true inputs, using intended labels
as a proxy. It scans all 45 or 28 pairs and joins components in descending
covariance order above 0.00052, with a three-site cap. For each group
it estimates every column of the assignment matrix by marginalizing
over other sites. For a true-string score vector s and a column-stochastic
matrix A, the reported-string scores solve Aᵀ t = s. This permits
input-dependent correlations and incurs estimation noise even on
unrelated sites. It still assumes small independent components and
requires exponentially many calibration settings in this experiment.

Product inversion uses the same shots with singleton groups. The
no-gate arm applies the learned inverse without active gate rescaling.
[Randomized readout mitigation](https://arxiv.org/abs/2012.09738)
uses a uniform X mask and undoes it in software. The simulator integrates
out masks exactly, then samples histograms under the resulting XOR
convolution. Each Walsh parity is divided by its attenuation estimated
from the mixed register, with equal weight per intended string. This
is a local implementation of the TREX principle with ideal endpoint
mask gates. It runs in the simulator. The other three arms rescore
the same observed histograms. The masked arm needs its own endpoint draws.

### Scope of the intervals

For each molecule, method and fixed budget, the 38th smallest absolute
bank-root error in families 304–342 gives the half-width. The rank of
a new exchangeable error among 40 scores is uniform under random tie
breaking. Including ties gives marginal coverage of at least 38/40.
The [split conformal guarantee](https://arxiv.org/abs/2411.11824)
averages over the calibration families and a new trial, assuming their
errors are exchangeable. Each family repeats both instrument calibration
and direction selection. The guarantee does not apply conditionally on
the observed radius or extend to a budget chosen after inspecting the
results, another bank or an unknown device distribution. All 40 test
families share one radius. Binomial bounds describe conditional
performance given that realized radius. The original shot-only comparator fixes
all calibration estimates and propagates only the joint endpoint
residual and denominator shot covariance.

### Relation to the earlier studies

The [weighted-precision noisy table](../../paper_weighted_precision/tables/part_b_noisy.tex)
has large unmitigated biases under its full superconducting noise card.
The [water baseline](H2O_NAIVE_BASELINE.md) reports 96.98 mHa median
selection error under ideal sampling at a one-million total budget.
The [joint correction study](WATER_JOINT.md) reports 1.084 mHa RMS
endpoint error at 16M under its own stress. Different targets, metrics,
budgets and noise laws prevent a common improvement ratio. Only
within-study paired comparisons support intervention claims here.
