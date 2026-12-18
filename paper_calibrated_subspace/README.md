# Calibrated finite-shot energy estimation in molecular subspaces

**Ginanjar Utama and Hermawan Kresno Dipojono**

Department of Engineering Physics, Institut Teknologi Bandung, Bandung, Indonesia

This study uses the [preregistered mixed-input study](../docs/restart/MIXED_CHANNEL_PROTOCOL.md)
and its [four-bank results](../docs/restart/MIXED_CHANNEL.md). The prior
screens provide design context. The four-bank coverage results come from
simulations with archived IBM readout marginals. Both split conformal
intervals and the exploratory allocation fit use known-root training families.
A separate [hardware test](#ibm-kingston-hardware-test) uses two BeH₂ runs
on IBM Kingston.

From the repository root with NumPy, SciPy, Matplotlib and TeX Live installed,
check the records and rebuild the generated tables, six figures and paper.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD"
python benchmarks/check_mixed_channel.py
python paper_calibrated_subspace/check_readers.py
# Includes review_summary.py and review_verify.py on all seven S8 CSVs.
# Also exercises review_stress.py and review_reference.py on three keys.
python paper_calibrated_subspace/check_diagnostics.py
python paper_calibrated_subspace/check_followup.py
python paper_calibrated_subspace/boston_beh2.py
python paper_calibrated_subspace/check_hardware.py
cd paper_calibrated_subspace
python make_assets.py
python new_assets.py
python pipeline_figure.py
pdflatex -halt-on-error manuscript.tex
pdflatex -halt-on-error manuscript.tex
```

The prebuilt PDF is a review copy.
See [reproduction instructions](../REPRODUCING.md#mixed-input-calibration-and-cost-curves)
for the full producer and calibration replay.

## Fixed-graph calibration covariance

The retrospective comparison holds the fitted graph, direction, weights
and counts fixed. It differentiates all block inverses and the gate
attenuations through the **same** assignment register before taking the
stratified multinomial variance. Independent refresh branches add
binomial variance. For the mask arm it differentiates the Walsh
attenuations instead. This comparison uses the existing shots only.
It requires no reference energy to construct an interval. The exact
root is used to check replay and score coverage. Only the two split
conformal variants use the same 39 labeled families to set their radii.

[intervals.csv](intervals.csv) includes all four methods at all seven
budgets. The hit columns count covered roots out of 40. Widths are
mean full widths in mHa. The bounds are exact 95% binomial intervals
for covariance coverage. The last three fields are square roots of
mean component variances in mHa. [heldout_covariance.json.gz](heldout_covariance.json.gz)
retains the family components in budget order and hashes the four
parent archives.

Run from the repository root. The lightweight check recomputes every
aggregate, compares shot variances with the original records and tests
the ratio derivatives of all four methods by central differences on a
small dense problem with unequal calibration stratum sizes.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python paper_calibrated_subspace/check_covariance.py
```

For an independent full replay use the [original numerical environment](../REPRODUCING.md#mixed-input-calibration-and-cost-curves)
and allow about 5 GiB for the temporary arrays. Use a fresh directory.
The replay verifies the mixed register, probes, pilot digests, allocation,
fitted coefficients, learned graph and both endpoint histogram hashes.
The analysis also checks every observed quotient, denominator and shot SE.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
python paper_calibrated_subspace/replay.py "$work/cache"
python paper_calibrated_subspace/covariance.py "$work/cache" "$work/components"
python paper_calibrated_subspace/check_covariance.py --assemble "$work/components"
python paper_calibrated_subspace/check_covariance.py
```

Both computational passes accept disjoint `--part 0 --parts 8` through
`--part 7 --parts 8` after initializing the shared water cache. Complete
the first pass before the second. The assembly command regenerates the
two tracked analysis records. The manuscript labels this comparison as
post hoc because the original preregistration specified only the shot
and split conformal intervals.

## Selection, calibration and allocation

[Manuscript with S1–S3](manuscript.pdf) · [Study supplement](supplement.tex) · [Two-target coverage](targets.csv) · [Fresh-family validation](validation.csv)

Everything below is exploratory. The registered simulation and the four original family archives are unchanged. The primary coverage target is the frozen bank root. Conditional on the chosen vector, the corresponding noiseless quotient is a second, simulation-only target. Fresh endpoint shots remove direct reuse of pilot outcomes. The two stages still share the assignment fit.

| Record | Interpretation |
|---|---|
| [targets.csv](targets.csv) | Learned blocks on 343–382. Root and selected-energy coverage, signed error decomposition, denominator diagnostics, bootstrap RMSE and exact hit bounds, absolute and scaled split conformal widths and hits at all seven budgets. |
| [diagnostics.json.gz](diagnostics.json.gz) | Component variances in squared mHa for 304–382 in ascending budget order. Test rows also include relative denominator SE and linearized estimates of ratio curvature in mHa. |
| [validation.json.gz](validation.json.gz) | Paired policies on 500–539, with shot counts in pilot, endpoint, assignment and refresh order. Add 80,000 early probes. Each policy spends 16M per family. |
| [array.json.gz](array.json.gz) | Water 343–382 with new calibration and endpoints. Hidden conditions, initial pilot stream and probe outcomes match the original. Assignment inputs change from 1,024 to 32. Direction, weights and allocation are recomputed. |
| [oracle.csv](oracle.csv) | 72 BeH₂ interventions per family. Gate and assignment corrections vary independently. The stored fitted gate factors retain the original calibration register. The population assignment inverse includes loss in calibration, the physical inverse excludes it. |
| [stress.csv](stress.csv) | Controlled BeH₂ endpoint stresses, with the original pilot and plan. Graph and condition diagnostics refer to the learner even on comparator rows. Register budget changes are isolated, with no reallocation. |
| [robust.csv](robust.csv) | BeH₂ shared and method-specific covariance plans, with and without a penalty on lost-electron diagonal error. All rows use the same pilot and refresh within a family. The dense solve is for this small bank only. |

In the CSV summaries, errors and full widths are in mHa, squared errors and variances are in squared mHa. Coverage counts are out of 40. The width change is normalized minus absolute. The MSE change is alternative minus original. Percentile intervals resample entire paired families 10,000 times. Interval-width bounds hold the 39 training families fixed. The conformal target is marginal over calibration and a future exchangeable trial. The scale floor is 0.01 mHa on both sides of the split.

### Reproduction

The fast structural check runs inside the mixed-channel gate. It compares the two coverage tables, checks the new aggregate CSVs against the family data, cross-checks the original covariance archive, enumerates failed mask flips, checks the scale floor, tests the array and simulates the exported logical circuits. It does not rerun the expensive producer.

For full regeneration start at the repository root in the numerical environment above. Use the published diagnostics archive to fit the allocation, or rebuild it from the first two replay commands and the diagnostic pass as shown. Allow approximately 10 GiB of scratch space. The original pilot, histogram and solver digests require matching floating-point and BLAS behavior. A failed digest is not evidence of scientific disagreement. Do not overwrite original archives on another numerical stack.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
p=paper_calibrated_subspace
python "$p/replay.py" "$work/cache"
python "$p/replay.py" "$work/cache" --training
python "$p/diagnostics.py" "$work/cache" "$work/diag"
python "$p/allocation.py" "$work/cache" "$work/alloc" --training-dir "$work/diag"
python "$p/water_array.py" "$work/cache" "$work/oa"
python "$p/oracle.py" "$work/cache" "$p/oracle.csv"
python "$p/stress.py" "$work/cache" "$p/stress.csv"
python "$p/robust.py" "$work/cache" "$p/robust.csv"
python "$p/results.py" --assemble "$work"
python "$p/hardware.py" --write
python "$p/ablation.py" "$work/cache" "$work/abl"
python "$p/refit.py" "$work/cache" "$work/refit"
python "$p/water_array.py" "$work/cache" "$work/reply" --followup
python "$p/loss_constraints.py" 0 "$work/cache" "$work/reply"
python "$p/loss_constraints.py" 2 "$work/cache" "$work/reply"
python "$p/review_checks.py" --assemble "$work"
python "$p/check_diagnostics.py"
```

The outer optimization uses labeled selection errors on 304–342. The 624M simulated training shots per bank at 16M are reused from the conformal study. They are separate from the 16M evaluation budget. In particular the empirical pilot law and coefficient estimates are not free on a new bank. The four fresh validation cohorts evaluate two 16M policies each. The water array simulation regenerates the common pilot with the new assignment fit and samples fresh endpoints. All simulated settings and seed schedules are in the scripts.

### IBM Kingston hardware test

[beh2_settings.json](beh2_settings.json) contains 32 eight-qubit logical settings, including HF preparation, the ordered Clifford operations and sign/parity readers for 295 distinct Pauli words. Read qubit zero as the most significant output bit. Each reader scores its sign times minus one raised to the parity of the masked outcome. The settings are checked against the ideal probability of every output, including the unrotated setting.

Sections 9 and S7 report two runs on 17 December 2026. Both used native CZ edges, 32 calibration inputs and separate unmasked and TREX endpoints. The second run changed the layout, timing, probe depths, target orientation and shot counts. It cannot isolate a causal effect or validate coverage. Neither run used the constrained reweighting of Section 8.1.

From the repository root, replay the [archived records](kingston_hardware.json.gz) without an IBM account.

```bash
PYTHONPATH=. python paper_calibrated_subspace/check_hardware.py
```

The [verifier](check_hardware.py) checks histogram hashes, circuit audits and the job ledger, then regenerates the [scores](kingston_summary.csv) in memory. The CSV identifies each row by `epoch`, `fit` and `arm`. Both epochs report `single_depth`. Epoch 2 also reports `depth_one` on the same records with unchanged planning weights. Raw and no-gate scores appear once per epoch with `fit=none`. Each TREX row uses its own fit for the model mask SD. The verifier checks the probe derivatives numerically, including the median replacement and clipping in the sensitivity analysis. Use `--write` to refresh the tables. The 14 jobs account for 2,035,712 shots, 570 seconds and 9.392467 RUs including finalized smoke usage. The recorded account total of 9.488776 RUs leaves 0.096309 RUs unattributed.

The optional `--assemble DIR` command is only for rebuilding the archive from the original acquisition folders. It also reads `DIR/kingston_account.json` with the separately recorded `smoke_finalized_ru`, `smoke_finalized_seconds`, `total_consumed_ru` and `total_consumed_seconds` fields. These values are preserved in the archive's `account_usage_summary`. The runner leaves a new total blank if a receipt is missing or pending.

**Uncertainty.** The archive pools TREX counts within settings. The reported standard errors condition on the realized randomizations and exclude drift and model error. S7.1 estimates the scale of mask variation under a product model. This diagnostic is separate from the reported intervals. New runs retain each mask's counts and use variation across independently randomized circuits to estimate the TREX endpoint variance.

**Provenance.** Both epochs ran from an uncommitted runner on top of commit 08417a9, and the archive stores no hash of it. The committed runner was revised afterwards and now writes its own SHA-256 into each record. Every reported number comes from the offline verifier. [kingston_learner.csv](kingston_learner.csv) shows that the readout learner's threshold sat 26 and 33 median standard errors above zero, so learned blocks equal product inversion in both epochs.

For a local simulation with Qiskit, Aer and IBM Runtime installed, exercise the [runner](../examples/beh2_ibm_hardware.py) and rescore the saved record.

```bash
python examples/beh2_ibm_hardware.py --mode offline --probe-depth-2q-short 2 --include-trex --output-dir work/kingston_offline
python examples/beh2_ibm_hardware.py --mode rescore --input work/kingston_offline/run_record.json
```

For two-depth records, add `--probe-model single` to the rescore command to change the gate correction at the original weights. This reproduces the Epoch 2 comparison in Section 9. The product error is +0.962 mHa for the single-depth correction and −0.405 mHa for the depth-one correction. Add `--replan` only to study a different question, how refitting the weights changes the estimate on those same shots. Neither replay submits circuits.

The preflight estimate counts each job needed to split a stage at `--max-pubs-per-job`. It excludes resumed stages and uses the mean setting duration for the endpoints until the pilot establishes the allocation. Actual device usage may differ.

The runner checks device, ordered layout, calibration snapshot, settings, acquisition metadata and counts before resuming from saved calibration and pilot stages. Older checkpoints without that provenance can be analyzed as completed records but cannot be resumed.

### Constraint and allocation checks

[followup.json.gz](followup.json.gz) holds the per-family inputs to [review_checks.py](review_checks.py). Running the latter without arguments checks the two summary CSVs and prints the remaining diagnostics. All follow-ups are exploratory. The archive uses the following keys.

- Bank and family 343–382 provide [the constraint comparison](ablation.csv). The two endpoint plans use the same pilot direction, fit, settings and budget. The wordwise solve substitutes the identity for the sector map. Each plan makes three allocation updates. Both integrate over the noisy endpoint. The bias is relative to the noiseless selected direction, the error is relative to the bank root, and the loss contrast removes only endpoint preparation loss. Counting and calibration variances use first-order propagation. Paired variance ratios bootstrap the ratio of means, with seed 17 and 10,000 resamples.
- Bank and family 500–539 provide [the paid-budget refit](refit.csv). The original allocation archive remains the count-rescaled comparison. The new alternative supplies the paid endpoint budget before the first weight solve. The same seeds couple the two simulations, but a different count vector changes the endpoint realizations. LiH and BeH₂ also include the registered-order baseline and the result of aligning validation draws to that order.
- The water list pairs the full register (x) and array (y). Each vector contains population error and counting variance in that order. Predicted MSE averages squared population error plus counting variance. Calibration variation already enters the squared error. The true edges are the consecutive sites in each hidden chain.
- The loss0 and loss2 lists tabulate all six BeH₂ plans on families 343–382 and 900–939. The latter are new draws. Every plan after the shared plan uses the fitted block counting model. The hard constraints cancel both full diagonals on the four specified states. Loss shifts use population ratios and a fixed fitted channel. Sampled errors use paired seeds across policies.

Strict replay is the default. For a separate check run `python paper_calibrated_subspace/replay.py "$work/cache" --numerical`. This mode recomputes without writing or reusing family caches. It keeps register, pilot, allocation, probe and endpoint draws exact, reports changed weight digests, requires constraint defects below 1e-8, and compares selection, all four errors, shot SEs (mHa) and denominators to absolute tolerance 1e-7. A different discrete allocation stops the comparison. This check cannot establish portability across arbitrary processors. The dense four-qubit derivative check exercises two branch counts, including 7,232 shots, and compares the ratio curvature and denominator uncertainty with numerical derivatives.

## Reader and calibration audit

Sections 2.2 and 8.1 report an exploratory reanalysis. Every setting
already exposes all its compatible target words. Reweighting can still
change sensitivity to a shared fit. The experiments use the original
16M shot counts, the selected direction and the learned assignment blocks.
They add no measurement settings or shots to a family.

- [readers.csv](readers.csv) counts signed setting–word pairs. The
  [decoder](readers.py) propagates every nonempty output parity through
  the circuit backwards, independently of the stored reader lookup.
  Off-list observables fall outside this check.
- [cancellation_summary.csv](cancellation_summary.csv) reports averages
  over 40 paired families, beginning at 343 (all four banks) or 1200
  (new draws on the three eight-qubit banks). The paired-interval columns
  compare both predicted and sampled MSE with the original plan using the
  same 10,000 paired bootstrap resamples (seed 17) and pointwise 95%
  percentile limits; `check_readers.py --write` refreshes the CSV and
  [paired_rows.tex](paired_rows.tex).
- [cancellation.csv.gz](cancellation.csv.gz) retains all 2,240 family and
  plan combinations. Errors are in mHa, variances and MSE in mHa².
  The loss shift removes only endpoint preparation loss. Predicted MSE
  adds counting variance to squared population-ratio error. Sampled RMSE
  rescores the actual endpoint draws. The calibration diagnostic is
  already reflected in between-family errors.

| Source | Input to the weight solve |
|---|---|
| original | Archived sector plan with its early product-model penalty |
| endpoint | Exact noisy endpoint distribution, a simulation diagnostic |
| population | Exact pilot distribution before drift, a simulation diagnostic |
| finite | Pooled 3.92M pilot counts with sample covariance |
| protected | Finite pilot with both full diagonals zero on each modeled loss state |

For each of the three paired sources, `coupled=1` includes the shared
learned-block and refresh covariance and `coupled=0` omits it. Both
use the same ridge, counts and correction. No endpoint observations or
reference labels enter either finite-pilot fit. The original plan uses
its own early approximation. The protected plan includes the full penalty.
See [Rowland et al.](https://arxiv.org/abs/2604.07156) and
[Huidobro-Meezs and Vargas-Hernández](https://arxiv.org/abs/2607.02794)
for related approaches to choosing overlapping groups.

### Reproduce the audit

Use Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1 for strict regeneration.
From the repository root, run the fast check and then the optional full
replay. A new scratch directory suffices. Existing strict replay caches
can be reused for families 343–382.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=paper_calibrated_subspace
python "$p/check_readers.py"
work=$(mktemp -d)
python "$p/readers.py" "$work/cache" "$work/readers.csv"
diff "$p/readers.csv" "$work/readers.csv"
for bank in water h4 lih beh2; do
    python "$p/cancellation.py" "$work/cache" "$work/pairs" "$bank"
    if [ "$bank" != water ]; then
        python "$p/cancellation.py" "$work/cache" "$work/pairs" "$bank" --fresh
    fi
done
python "$p/check_readers.py" --assemble "$work/pairs"
python "$p/check_readers.py"
```

The assembly command regenerates the cancellation records and TeX table rows after checking
the complete family grid and agreement with the published ablation.
To divide a bank across processes, supply disjoint `--part` values
from 0 through 3 with `--parts 4` after running the reader audit.

## Endpoint noise and interval coverage

[endpoint_checks.json.gz](endpoint_checks.json.gz) contains 160 family records.
Run `PYTHONPATH=. python paper_calibrated_subspace/check_followup.py` from the
repository root to recompute the S5.1 and S6.1 summaries. The check compares the
sampled errors against the earlier allocation and reweighting records.

- Water families 500–539 store sampled error, population-ratio error, counting
  variance and population denominator, in that order. The key `allocated`
  denotes the refit. At 16M, predicted RMSE was 1.0817 mHa for the original
  plan, 1.0832 for rescaling and 1.0823 for the refit. Calibration fluctuations
  already enter the population errors. The prediction adds only counting variance.
- Families 1200–1239 on H₄, LiH and BeH₂ store selection error and seven
  plans. Each plan records sampled error against the bank root, denominator,
  three interval variances (`parts`, ordered as counting, assignment and
  refresh), predicted MSE, signed loss shift and calibration variance at
  the population endpoint. Errors are in mHa and variances in mHa².
- `off`, `on`, `loss` and `both` cross the shared penalty with the two
  loss constraints. All four use the same counts and pilot moments.
  Section 8.1 promotes the fresh BeH₂ row and its paired sampled MSE
  interaction (`Both - Loss - On + Off = -0.069 [-0.107, -0.033]` mHa²).
  `original` uses the earlier forward model. Intervals use the observed
  histogram with fixed weights and graph. Selection error is subtracted
  only to evaluate coverage of the selected energy.
- `separate_penalty` estimates only the shared penalty from a second
  calibration. `separate_score` keeps the original combined weights but
  switches correction and interval estimation to that second calibration.
  The controls share the extra draw and each would require 16.8M shots.
  Their coverage counts cannot rule out small effects of calibration reuse.

To regenerate the records with the same environment as the reader audit,
run the following commands. The first script also verifies the loss ranks
and disjoint CZ gates. The water and interval simulations support
`--part` and `--parts` for splitting the work.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=paper_calibrated_subspace
work=$(mktemp -d)
mkdir -p "$work/cache"
python "$p/check_loss_rank.py" "$work/cache"
python "$p/water_endpoint.py" "$work/cache" "$work/checks"
for bank in h4 lih beh2; do
    python "$p/fresh_intervals.py" "$work/cache" "$work/checks" "$bank"
done
python "$p/check_followup.py" --assemble "$work/checks"
python "$p/check_followup.py"
```

## Recent-device readout rates

Section 10.2 reruns families 304–382 on all four banks with the readout
marginals of qubits 0–9 of the ibm_boston snapshot dated 17 April 2026,
taken from the `props_boston.json` file in qiskit-ibm-runtime 0.52.1
([extract](../benchmarks/configs/boston_marginals.json), with its SHA-256).
The registered additive correlations would make 22.5% of ordered pair
inputs on these sites negative, so
[`run_recent_device.py`](../benchmarks/run_recent_device.py) caps each edge
at half of `min(p_k(1-p_{k+1}), (1-p_k)p_{k+1})` for the intended input. The
cap never binds on the registered Guadalupe sites, and
[`tests/test_recent_device.py`](../tests/test_recent_device.py) checks both
facts. The registered producer and channel are unchanged. Family keys,
drift, gate rates, loss and shot counts follow the registered study, so
each family pairs with its registered namesake.

[transfer_records.json.gz](transfer_records.json.gz) holds the 316 family
records and the held-out covariance components. Rebuild the tables from
it with `PYTHONPATH=. python paper_calibrated_subspace/transfer.py summarize`.
To regenerate the records, use NumPy 2.5.5 and SciPy 1.18.1. The run here
used Python 3.12.13, so water bypasses the producer's 3.12.16 interpreter pin.
Two replayed registered families each of BeH₂ and LiH reproduced their
histograms exactly under this environment.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
for bank in water h4 lih beh2; do
    python benchmarks/run_recent_device.py --system "$bank" --cache "$work/cache" --dest "$work/rows"
done
python paper_calibrated_subspace/transfer.py intervals "$work/rows" "$work/cache" "$work/components"
python paper_calibrated_subspace/transfer.py pack "$work/rows" "$work/components"
python paper_calibrated_subspace/transfer.py summarize
```

### Boston BeH₂ four-fit replication

[boston_beh2.py](boston_beh2.py) repeats the fixed-count BeH₂ four-fit
comparison (`original`, `off`, `on`, `loss`, `both`) under the 2026
`ibm_boston` readout profile on both the held-out Table 15 cohort
(families 343–382, replayed from [transfer_records.json.gz](transfer_records.json.gz))
and 40 fresh Boston families (1200–1239). Within each family, the pilot,
learned readout graph, calibration, weights within each fit, and shot
counts stay fixed when toggling endpoint loss.

- [boston_beh2.json.gz](boston_beh2.json.gz) stores all 80 family records
  (40 held-out + 40 fresh) with population loss shifts, sampled errors,
  denominators, interval variances, graph-recovery flags, and SHA-256 digests of
  `transfer_records.json.gz`, `benchmarks/configs/boston_marginals.json` and
  `benchmarks/configs/phase19_banks/beh2.json`. The offline check validates all
  three input files and the recorded profile before comparing the tables.
- [boston_beh2_summary.csv](boston_beh2_summary.csv) and
  [boston_beh2_rows.tex](boston_beh2_rows.tex) tabulate the summary rows
  and high/low miss counts for both $E_*$ and $E(v)$ (Table 16).
- Run `PYTHONPATH=. python paper_calibrated_subspace/boston_beh2.py` to
  verify the archive, summary CSV, and LaTeX table offline (also called by
  `check_followup.py`, `check_diagnostics.py`, and `tests/test_recent_device.py`).
  Run with `--run` to regenerate the archive from scratch (using
  `rp.replay(..., numerical=True)` on held-out 343–382 while enforcing
  exact histogram SHA-256 digests and `1e-7` observable agreement with
  `transfer_records.json.gz`).

## Additional BeH₂ checks in Sections 10.3 and S8

This exploratory extension uses 200 new families per readout profile, indexed 1600–1799. Both profiles share the family keys. The primary comparison here averages over the endpoint distribution, with sampled results retained for interval counts. The historical registration remains unchanged.

Under Boston rates the combined fit lowers predicted RMSE from 0.204 mHa for Off to 0.119 mHa. It covers the root 182 times, compared with 194 for loss constraints alone. The register bootstrap refits the graph and gives 183 hits at fixed weights. Replacing uniform single-electron loss by two-electron loss at the same probability raises the combined fit's predicted RMSE to 0.336 mHa.

### Reproduction

Start in the repository root on this revision. The runs used Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. Run with assertions enabled. The S8 commands reject `-O`, `-OO` and nonzero `PYTHONOPTIMIZE` before opening any output files. Keep the profiles in separate Python processes. No IBM credentials are needed. The commands regenerate the CSVs in a temporary directory.

~~~bash
set -e
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
paper="$PWD/paper_calibrated_subspace"
work=$(mktemp -d)
cd "$work"
for part in 0 1 2 3; do
    python "$paper/review_stress.py" boston "$part" 4
done
for part in 0 1; do
    python "$paper/review_stress.py" guadalupe "$part" 2
done
python "$paper/review_reference.py"
for file in boston_beh2.json.gz transfer_budgets.csv; do
    cp "$paper/$file" .
done
python "$paper/review_summary.py"
python "$paper/review_verify.py"
~~~

To check the saved CSVs directly from inside the paper directory, run

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=..
python review_summary.py
python review_verify.py
~~~

The mixed-channel CI gate calls both checks through `check_diagnostics.py`. The summary indexes the Boston cohorts by name and the gate checks the paired changes and intervals against the family ranges in `transfer.tex`. The verifier replays keys 1600, 1601 and 1799 on both profiles and the correlated reference, compares the Boston results with a second in-process five-arm calculation and checks the bootstrap dual against explicit score tables. The two calculations share replay inputs and scoring routines, so agreement checks reproducibility and cannot rule out shared errors. Cross-platform comparisons to saved floating-point observables allow absolute error up to 1e-7 with zero relative tolerance. Identifiers are exact. The in-process checks retain their tighter tolerances.

The graph bootstrap holds each plan's weights and refresh data fixed. The coherence check enumerates all 295 Pauli words and compares phase zero and phase π with the corresponding incoherent mixtures on family 1600. The fixed pair has no ideal cross term at any phase. The vacuum provides a coupled positive control.

The data columns ending in _mse integrate the noisy endpoint distribution to first order for the ratio. Columns ending in _shift toggle the specified endpoint input relative to a clean HF input. Energies use mHa, squared errors use mHa², and the raw residual diagonal rd uses Ha. The graph_half and half columns are half-widths, and plus and minus give the respective lower and upper extensions for the ideal single-loss bound. In review_reference.csv, word and sector are counting variances in mHa². The correlated-input test leaves the original HF plans fixed.

## Pinned analysis digests (SHA-256)

These SHA-256 digests pin the primary analysis archives and offline
verifiers in this directory (for citation alongside a repository commit or
release tag):

| File | SHA-256 |
|---|---|
| `boston_beh2.json.gz` | `b43f76ceaed4cfd0fab2bcd9ba704a82d4389a85f821ea93ec331e16b351148b` |
| `kingston_hardware.json.gz` | `c0a15c21013652608d86e259d86b5db5c95aa2cdb7f59790598b29b8cf0ac074` |
| `transfer_records.json.gz` | `0231859f6d22cfd385805985a22bddc20453d9fe48c8b13160c2e102c99f55ab` |
| `endpoint_checks.json.gz` | `d7368056ba9dd9a215c44fc76c8dd340eaea64bf924445e60cfe056663fd8134` |
| `cancellation.csv.gz` | `ae63e7e6565547beae219f31771018dd9080c10d0070cdacccd4f9d9e8236175` |
| `boston_beh2.py` | `5ce3b9c9f596885055844dad1368fbe1b7303e2260785734baa77fe41cbc731e` |
| `check_hardware.py` | `1a35dc30e61e3cf357637962e3f8cecbff30a95939039a6522cd2aa649de1dc0` |
| `check_readers.py` | `10e08254caaa0c61c412ba076d512a76fa874ca006258f543282d2e15461a40a` |
| `check_followup.py` | `8d46fb4efced428fb0b6af5b90437c1e62afe554f66d969f4d1280b61411b649` |
| `check_diagnostics.py` | `f622bd9fefc5d2483a0995b2571ef38b82e39878b6a816747b7b0576e02ae9d0` |
| `review_stress.py` | `bfd124cfc994729590c89a678b812618c223e9a01adf80b1a0a1e5f9b0227481` |
| `review_reference.py` | `ea5b92e6b2d4c4b581f6cc8e03319f87a30f464c5fbd893ea57ad0aea0f0d6c2` |
| `review_summary.py` | `b29fdde474cc537b46d483bfdcd746396528231966df4a123fb0005bb4142f01` |
| `review_verify.py` | `06f4c585f37c2414527cfcdb74971bb6e0ec937381557bbb3f44e89975df5fc3` |
| `review_boston_0.csv` | `c36fccf1076fddf624b041888a2f87797fd2a83f35256121a95acf36705c4c6b` |
| `review_boston_1.csv` | `1bb1f740a173e86c8d3144babc2c0014c5a3f8e9e2b15f4af1cadcd9b126c2b5` |
| `review_boston_2.csv` | `04c66480f945995b5cddf0e7ce68c6efc63754d1a0959d48a02daf7c0f39f9ff` |
| `review_boston_3.csv` | `14bc832c6013b5b7a0c1de06f3fcf36ee1f22fd43d058916bde2c8f7ccd5934c` |
| `review_guadalupe_0.csv` | `619456b670895f23faed824c4536db814a714b812777f8300ee12eb877e4646b` |
| `review_guadalupe_1.csv` | `6a402ef7451764c80088bb6ddefac7e225b83e3dfa3785f3e1e7ae32894c67d9` |
| `review_reference.csv` | `010683dc990f5bb46a46fb84e206aeef6daf83332d52732728c249950291a917` |
| `replay.py` | `6e5ce514a9f0a393aee8ce96953dda749bf0b00f340efc080f18c8d8c5d9bd05` |
| `kingston_summary.csv` | `47dd930e07e7c0b9a23247bc4859f4824983f0a71f16d900b3f2c1dbec9896ae` |
