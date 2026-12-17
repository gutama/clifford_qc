# Reproducing the benchmark artifacts

This is the detailed, historical reproduction ledger. Start with the
[documentation guide](docs/README.md#research-evidence-and-reproduction) to
find a campaign and its declaration, result and checks. The
[restart replay contract](docs/restart/REPLAY_VERIFICATION.md) distinguishes
recorded numerical verification from strict replay. Commands and environments
below are scoped to their individual records; they are not interchangeable.

## Finite-shot estimator framework and paired PRD regeneration

The opt-in sampled precision policy is documented in
[`docs/restart/FINITE_SHOT_FRAMEWORK.md`](docs/restart/FINITE_SHOT_FRAMEWORK.md).
It retains every compiled joint-shot receipt, reruns the nonlinear estimator
(and, for the raw estimator, any declared sector control variates) in the bootstrap, and offers a
separately labelled conditional time-uniform full-span bound.

The fresh paired PRD comparison uses the original frozen packet bases and
180-cell grid, a different seed namespace, and one histogram cache per cell.
Its policies and bootstrap budget are fixed in the linked producer. It is
an exploratory regeneration, **not** a replay of missing original seed files
or a confirmatory coverage result. Run on committed scientific sources;
outputs are exclusive-create compressed records, outside the tracked archive.

```bash
python benchmarks/run_finite_shot_framework.py --output-directory work/finite-shot-framework
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_finite_shot_framework.py --output-directory work/finite-shot-framework \
    --systems hubbard_2x2_u4 --shot-budgets 100000 --seeds 0 --execute
```

Omit the subset flags for the full new grid; expect substantially greater
classical and storage costs for covariance and bootstrap on the wide H2O bank.
For original matrix-only seed files use the existing `replay_pencil_estimators`
tool instead. Do not overwrite old records or mark regenerated data as archived.

For the independent finite-shot validation, see
[`docs/restart/finite_shot_validation_declaration.json`](docs/restart/finite_shot_validation_declaration.json).
The result-free commit `81c25ef3da6a0f340b9d476175774c617e0175b7`
adds the preregistration and producer; its package tree is identical to the
scientific main `bef71a4975acf26926d3278cd847dfc4648874f3`. Run the PRD producer
on the latter commit, and the acquisition producer on the former. The
execution environment for these new campaigns is Python 3.12.14, NumPy 2.3.5,
SciPy 1.17.0, with all three numerical thread counts set to one. The
compact coverage and larger natural-rank tests are independent of the PRD grid.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_finite_shot_validation.py \
    --output work/finite-shot-validation/calibration --jobs 8 --execute
```

Individual compressed records are exclusive-create and resumable; preserve
completed cells and their source identity. Use the later results commit to
audit the receipt directories, or check the compact committed index without
the external histogram archive; the latter verifies the census and derived
statistics, not a fresh numerical replay.

```bash
python benchmarks/check_finite_shot_validation.py \
  --prd work/finite-shot-validation/prd \
  --acquisition work/finite-shot-validation/calibration \
  --output work/finite-shot-validation/verified-index.json.gz
python benchmarks/check_finite_shot_validation.py \
  --index docs/restart/finite_shot_validation_index.json.gz \
  --posthoc docs/restart/finite_shot_stress_posthoc.json.gz
```

The [validation report](docs/restart/FINITE_SHOT_VALIDATION.md) records the
completed campaigns and limitations. For the separately labelled same-data
exploration, rerun
`benchmarks/reanalyze_finite_shot_stress.py --receipts work/finite-shot-validation/calibration --output work/stress-posthoc.json.gz`
under the original numerical environment. It checks all recorded simulator
observation identities before trying alternative overlap floors.

## Joint-pencil risk admission and energy-centered anytime intervals

See [JOINT_SPAN](docs/restart/JOINT_SPAN.md). The original result-free
declaration and scientific implementation are at
`123fbf4a61e428504859cb4def25cee0e4c5af78` (Python 3.12.14).
The review-amended same-seed rerun is bound to
`f124e1681cd57716b993b3289c0daf0d260ac1d1` (Python 3.12.16);
both use NumPy 2.3.5 and SciPy 1.17.0. Run the following producer from the
review-amended commit, using a new output directory and preserving its
checkpoint header and individual row identities.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_joint_span_validation.py \
    --directory work/joint-span-review-amended --output work/joint-span-review-amended.json.gz \
    --jobs 8 --execute
python benchmarks/check_joint_span_validation.py
```

The second command runs on the later results commit; it audits frozen
input hashes, every parent and child seed, exact incremental physical
shot budgets, header-bound rows and both joint-risk parameters, and independently recomputes exact
selected-span roots from the retained coefficient frames, not every
shot histogram.

## Frozen Ritz direction evaluation

See [FROZEN_DIRECTIONS](docs/restart/FROZEN_DIRECTIONS.md). The result-free
declaration and producer are committed at
`2771c84f0ec131b7d89d827133ca2ed90080611c` (Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0). The 160 matched families use fresh declared seeds and four
arms per family, with a shared pilot and distinct evaluation streams.
Run the simulator on that commit, in a separate checkout, with a new
directory and output (the record binds the commit it ran on):

```bash
git worktree add ../frozen-directions-source 2771c84f0ec131b7d89d827133ca2ed90080611c
cd ../frozen-directions-source
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_frozen_direction_validation.py \
    --directory work/frozen-directions --output work/frozen-directions.json.gz \
    --jobs 8 --execute
```

The checker does not exist on the source commit. From a checkout of the
results commit or later, audit the *new* record by passing it explicitly
(without `--record` the checker audits the committed file instead), then
compare it with the committed record:

```bash
python benchmarks/check_frozen_direction_validation.py \
  --record ../frozen-directions-source/work/frozen-directions.json.gz
cmp <(gzip -dc ../frozen-directions-source/work/frozen-directions.json.gz) \
    <(gzip -dc docs/restart/frozen_direction_validation_results.json.gz)
```

Under the declared environment the decompressed bytes are identical. The
compact result contains the frozen coefficients, exact per-direction
targets, observed estimator moments, selection decisions and physical
costs. The checker verifies those targets, the direction identities,
interval algebra and accounting without replaying shot histograms.

## Covariance-aware discarded-direction contrasts

See [DIRECTION_CONTRASTS](docs/restart/DIRECTION_CONTRASTS.md).
The result-free source and declaration are at
`0f864c3976fd8de538033a3d96a068f57a23b797`; Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0. Run the full anchor-free matched-budget campaign on that commit,
in a separate checkout, with a new output directory and one numerical thread
per worker (the record binds the commit it ran on):

```bash
git worktree add ../paired-contrast-source 0f864c3976fd8de538033a3d96a068f57a23b797
cd ../paired-contrast-source
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_direction_contrast_validation.py \
    --directory work/paired-contrast-validation \
    --output work/paired-contrast-validation.json.gz --jobs 8 --execute
```

The structural checker does not exist on the source commit. From a checkout
of the results commit or later, audit the *new* record by passing it
explicitly (without `--record` the checker audits the committed file
instead), then compare it with the committed record:

```bash
python benchmarks/check_direction_contrast_validation.py \
  --record ../paired-contrast-source/work/paired-contrast-validation.json.gz
cmp <(gzip -dc ../paired-contrast-source/work/paired-contrast-validation.json.gz) \
    <(gzip -dc docs/restart/direction_contrast_validation_results.json.gz)
```

Under the declared environment the decompressed bytes are identical. The
checker verifies exact quotients, stages, contrast bounds, selection
decisions and physical costs; only the full producer replay reconstructs
the pilot allocation and measured covariance.

## Calibrated readout, coefficient splitting, and protected endpoints

See [CALIBRATED_READOUT](docs/restart/CALIBRATED_READOUT.md).
Result-free source `cdf8d13e05c42146bed6ff640b88cdccde5eb3fb`,
Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. The 300-family matched
screen uses distinct calibration, pilot, validation and evaluation streams.
Run on the source commit with a new checkpoint directory:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_calibrated_readout_validation.py \
    --directory work/calibrated-readout \
    --output work/calibrated-readout.json.gz --jobs 8 --execute
python benchmarks/check_calibrated_readout_validation.py
```

Run the checker on the results commit. It verifies committed exact targets,
calibration and evaluation budgets, covariance and interval arithmetic,
selection decisions, stage commitments and summaries. Full simulator replay
rebuilds the joint histograms, calibration diagnostics and signed coefficient
splits, not just the structural record.

The separately preregistered covariance-sensitive confidence comparison
uses source `a538df65c1bba96dde7f729f0983d8e95a884ff4` and the same
numerical environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_calibrated_readout_bernstein_validation.py \
    --directory work/bernstein-readout \
    --output work/bernstein-readout.json.gz --jobs 8 --execute
python benchmarks/check_calibrated_readout_bernstein_validation.py
```

## Bias-aware coefficient splitting

See [BIAS_AWARE_SPLITTING](docs/restart/BIAS_AWARE_SPLITTING.md).
Both fresh paired screens use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0,
common calibration/pilot and independently drawn endpoints. Execute the
initial screen at `a5fdad278547d4644e9692ef32d22e65c1c6d8c5`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_bias_aware_split_validation.py \
    --output work/bias-aware-split.json.gz --jobs 6 --execute
```

Execute the numerically refined screen at
`ead923001e104022d78525fad5ca5559876ee8b5` (not the initial source):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_bias_aware_split_validation.py \
    --declaration docs/restart/bias_aware_split_refined_declaration.json \
    --output work/bias-aware-refined.json.gz --jobs 6 --execute
python benchmarks/check_bias_aware_split_validation.py
```

Run the checker on the results commit; to audit a single record use
`--record` and its `--declaration`. The records distinguish sampled fixed-
quotient error from the exact simulated gate-only population discrepancy.

## Bias-aware splitting with direction rescue

See [BIAS_AWARE_SPLITTING](docs/restart/BIAS_AWARE_SPLITTING.md#with-direction-rescue).
Result-free source `beb7bca00029e3473ad1bf495f864ce7071fad17`, Python 3.13.18,
NumPy 2.5.3, SciPy 1.18.1.
The 32-family screen runs the full calibrated rescue pipeline on the two
natural banks; the record is
`docs/restart/bias_aware_rescue_results.json.gz`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_bias_aware_rescue_validation.py \
    --output work/bias-aware-rescue.json.gz --jobs 2 --execute
```

Run the producer at the result-free source commit and the structural audit
at the results commit (or later), with `--record` if auditing the replay file:

```bash
python benchmarks/check_bias_aware_rescue_validation.py
```

The audit reconciles optimized/assigned risk with the original covariance
proxies and gate radii and checks matched candidates up to phase and frame
gauge. It does not regenerate the sampled histograms.

## Hybrid splitting with direction rescue

See [BIAS_AWARE_SPLITTING](docs/restart/BIAS_AWARE_SPLITTING.md#hybrid-validation-and-endpoint-splits).
Result-free source `394757641cfe93f4b5299f01d3153538032bf81d`, Python 3.13.18,
NumPy 2.5.3, SciPy 1.18.1. The 48-family screen (16 natural LiH, 32 natural
BeH2) compares assigned, variance-only, bias-aware and hybrid splitting on the
full calibrated rescue pipeline with the certified robust solver; the record
is `docs/restart/hybrid_rescue_results.json.gz`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_hybrid_rescue_validation.py \
    --output work/hybrid-rescue.json.gz --jobs 2 --execute
```

Run the producer at the result-free source commit and the structural audit
at the results commit (or later), with `--record` if auditing the replay file:

```bash
python benchmarks/check_hybrid_rescue_validation.py
```

The structural audit applies each stage's bias weight (zero for hybrid
validation) and verifies the recorded risk and iteration diagnostics for
each retained plan. The producer at the historical source commit regenerates
the sampled histograms and allocation fits. The report documents the paired
statistical correction and the scope of the retained-plan diagnostics.

## Stretched-H2O naive baseline

See [H2O_NAIVE_BASELINE](docs/restart/H2O_NAIVE_BASELINE.md). Declared at
`3bb4a70d517837bee3122796fe68e561c1a7fcd6`; the record comes from source
`f1e66af82b6ad09693e08ac74335ef720c162c06`, which only fixes a record-writing
key. Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1. Thirty-two families on the
frozen PRD stretched-H2O bank share one pilot each and compare the
covariance-aware frozen endpoint with plain uniform QWC at 1,000,000 shots per
arm; the record is `docs/restart/h2o_naive_baseline_results.json.gz`.

```bash
git worktree add --detach ../clifford-qc-h2o-replay f1e66af8
(
  cd ../clifford-qc-h2o-replay
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python benchmarks/run_h2o_naive_baseline.py \
      --output work/h2o-naive-baseline.json.gz --jobs 2 --execute
)
```

Run the producer in a separate worktree at the source commit. From the results
checkout, pass the output path to the checker, which rebuilds the exact bank
from the frozen record by an independent dense calculation:

```bash
python benchmarks/check_h2o_naive_baseline.py \
  --result ../clifford-qc-h2o-replay/work/h2o-naive-baseline.json.gz
```

## Stretched-H2O two-stage direction pilot

See [H2O_DIRECTION_PILOT](docs/restart/H2O_DIRECTION_PILOT.md). Replay in
a worktree at execution commit `7d4b68b63d310c182b8408c3af6b614bf882141a`
with Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, and one numerical thread:

```bash
git worktree add --detach ../h2o-direction-pilot-replay 7d4b68b63d310c182b8408c3af6b614bf882141a
(
  cd ../h2o-direction-pilot-replay
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python benchmarks/run_h2o_direction_pilot.py --execute \
      --registered-commit 7d4b68b63d310c182b8408c3af6b614bf882141a \
      --output work/h2o_direction_pilot_results.json.gz --jobs 6
)
python benchmarks/check_h2o_direction_pilot.py \
  ../h2o-direction-pilot-replay/work/h2o_direction_pilot_results.json.gz \
  --registered-commit 7d4b68b63d310c182b8408c3af6b614bf882141a
```

The structural audit rebuilds the exact bank from the frozen determinant data,
resolves the retained measured pencils, and checks the seeds, allocation counts,
direction errors, and reported decision against the record.

The exploratory combination re-analysis is not preregistered. It re-draws the
same families, checks every stage entry vector and allocation against the
record, and writes `docs/restart/h2o_direction_pilot_pooling_exploratory.json`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/explore_h2o_direction_pilot_pooling.py --jobs 2 \
    --output docs/restart/h2o_direction_pilot_pooling_exploratory.json
```

## Stretched-H2O pooled two-stage pilot

See [H2O_POOLED_PILOT](docs/restart/H2O_POOLED_PILOT.md). Registered,
result-free source `4321f48dca1f0e2ac3c8b3de02aa0013790e09ba`, Python 3.13.18,
NumPy 2.5.3, SciPy 1.18.1, one numerical thread. Thirty-two families compare a
uniform pilot with endpoint- and direction-targeted two-stage pilots (pooled
or stage two alone), each followed by the covariance-aware endpoint at
1,000,000 shots per arm; the record is
`docs/restart/h2o_pooled_pilot_results.json.gz`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_h2o_pooled_pilot.py --execute \
    --registered-commit 4321f48dca1f0e2ac3c8b3de02aa0013790e09ba \
    --output work/h2o-pooled-pilot.json.gz --jobs 2
```

Run the producer at the registered commit. The structural audit rebuilds
every pilot direction from the recorded per-word tallies; pass `--result`
to audit a replay file:

```bash
python benchmarks/check_h2o_pooled_pilot.py
```

## Mixed-input calibration and cost curves

See the [protocol](docs/restart/MIXED_CHANNEL_PROTOCOL.md) and
[results](docs/restart/MIXED_CHANNEL.md). Use a checkout with full
history. The structural check verifies the design, ground references,
discovered graph, pilot and endpoint receipts, held-out metrics and
interval ranks. Add `--replay-registers` to regenerate all assignment
histograms and active probes and independently check the XOR moments.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/check_mixed_channel.py --replay-registers
```

To regenerate the histograms, fitted scores and errors use Python
3.12.16, NumPy 2.5.5, SciPy 1.18.1 and the same BLAS and gzip for
byte comparisons. Activate the environment before switching trees.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
producer=8875ede0311158a24c7240e4668c20297a8fefd0
git worktree add --detach "$out/producer" "$producer"
for system in water h4 lih beh2; do
  (cd "$out/producer" && python benchmarks/run_mixed_channel.py --registered-commit "$producer" --system "$system" --dest "$out/rows")
done
python benchmarks/check_mixed_channel.py --assemble "$out/rows" --dest "$out"
python benchmarks/check_mixed_channel.py --dest "$out" --replay-registers
for system in water h4 lih beh2; do
  cmp "$out/mixed_channel_$system.json.gz" "docs/restart/mixed_channel_$system.json.gz"
done
git worktree remove "$out/producer"
```

For parallel acquisition use disjoint `--families` subsets from 304
through 382 after initializing the shared water cache. The producer
resumes from existing results with the same producer SHA.

## Recent-device readout transfer

`benchmarks/run_recent_device.py` reruns the mixed-input study with the
readout marginals of qubits 0–9 of the 17 April 2026 ibm_boston snapshot
(`benchmarks/configs/boston_marginals.json`, taken from qiskit-ibm-runtime
0.52.1). It reuses the registered `trial()` and caps each planted edge at
half of its admissible shift, because the registered additive correlations
produce negative probabilities at these lower error rates. The registered
producer and records are unchanged. This run is exploratory and unregistered.
Use NumPy 2.5.5 and SciPy 1.18.1. The water bank skips the producer's exact
interpreter pin.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
for system in water h4 lih beh2; do
  python benchmarks/run_recent_device.py --device boston --system "$system" --cache "$work/cache" --dest "$work/rows"
done
python paper_calibrated_subspace/transfer.py intervals "$work/rows" "$work/cache" "$work/components"
python paper_calibrated_subspace/transfer.py pack "$work/rows" "$work/components"
python paper_calibrated_subspace/transfer.py summarize
```

## Water joint assignment and spectator probes

The [protocol](docs/restart/WATER_JOINT_PROTOCOL.md) fixes the four
cases and scoring rules. See the [report](docs/restart/WATER_JOINT.md)
for results. In a full checkout retaining the protocol and producer
commits, verify the prior register analysis, fresh calibration counts,
propagated covariance, paired losses, shot budgets and decisions.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/check_water_joint.py
```

Regenerating the pilot, fitted scores, diagnostic estimates and sampled
endpoint histograms requires the producer. For byte comparisons use
Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and matching BLAS and gzip
implementations. Activate the environment before switching worktrees.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
producer=4a130c0b148e1a5c1eb4e172a1cc9bd71a20538c
git worktree add --detach "$out/producer" "$producer"
(cd "$out/producer" && python benchmarks/run_water_joint.py --execute --registered-commit "$producer" --dest "$out/rows")
python benchmarks/check_water_joint.py --assemble "$out/rows" --dest "$out"
python benchmarks/check_water_joint.py --dest "$out"
cmp "$out/water_joint_prior.json" docs/restart/water_joint_prior.json
for case_name in control readout gate both; do
  cmp "$out/water_joint_$case_name.json.gz" "docs/restart/water_joint_$case_name.json.gz"
done
git worktree remove "$out/producer"
```

Use disjoint `--families` subsets of 272–303 for parallel sampling after
initializing the shared water cache. Reusing the output directory skips
completed cases with matching metadata.

## Water readout correlation and gate crosstalk

The [protocol](docs/restart/WATER_CROSSTALK_PROTOCOL.md) defines four
paired cases. See the [report](docs/restart/WATER_CROSSTALK.md) for
decisions, limitations and archives. Use a full checkout with the
registered commits. The structural check verifies parent commits,
calibration histograms, family pairing, shot receipts, projected roots,
ratio moments, counterfactual scores and decisions. The histogram and
weight digests require the full producer to regenerate.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/check_water_crosstalk.py
```

For a complete numerical replay use Python 3.12.16, NumPy 2.5.5 and
SciPy 1.18.1 with matching BLAS. Activate the environment before
switching worktrees. The optional `--direct` check independently
enumerates the assignment matrix and inserts a spectator X explicitly
after every CZ in every graph setting, one event at a time. It can also
be run against the committed archives using a fresh work directory.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
producer=acbcb0ba07cb0a92dcf65a8296c020663b85e34e
git worktree add --detach "$out/producer" "$producer"
(cd "$out/producer" && python benchmarks/run_water_crosstalk.py --execute --registered-commit "$producer" --dest "$out/rows")
python benchmarks/check_water_crosstalk.py --assemble "$out/rows" --dest "$out"
python benchmarks/check_water_crosstalk.py --dest "$out" --direct "$out/direct"
for case_name in control readout gate both; do
  cmp "$out/water_crosstalk_$case_name.json.gz" "docs/restart/water_crosstalk_$case_name.json.gz"
done
git worktree remove "$out/producer"
```

For parallel sampling use disjoint `--families` subsets of 240–271
after initializing the water cache once. Use the same output directory
to resume a run. The producer skips completed family–case files with
matching metadata. Use a new directory for an independent replay.

## Water planner confirmation

The [protocol](docs/restart/WATER_PLANNER_PROTOCOL.md) fixes the three
preparation cases and the two decision criteria. The [report](docs/restart/WATER_PLANNER.md)
distinguishes conditional loss from measured hits. Use a full checkout
with the protocol and producer commits. The structural audit checks the
bank roots, calibration counts, paired family IDs, shot allocations,
ratio arithmetic, error propagation, summaries and decisions. It does
not regenerate the histogram and weight digests. The optional statevector
test directly propagates all six losses through every graph setting.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/check_water_planner.py
```

For a full replay use Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1
with the matching BLAS build. Activate the environment before entering
the worktree. The producer writes one atomic record per family and case
and skips existing records with matching metadata. Resume in the same
output directory if interrupted. To distribute work across processes,
use disjoint `--families` subsets from 208–239 after creating the shared
circuit cache once.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
producer=5af9faa64c734e9cfbfa3824a307d03d6b3802d0
git worktree add --detach "$out/producer" "$producer"
(cd "$out/producer" && python benchmarks/run_water_planner.py --execute --registered-commit "$producer" --dest "$out/rows")
python benchmarks/check_water_planner.py --assemble "$out/rows" --dest "$out"
python benchmarks/check_water_planner.py --dest "$out" --statevectors "$out/direct"
for case_name in clean shared mismatch; do
  cmp "$out/water_planner_$case_name.json.gz" "docs/restart/water_planner_$case_name.json.gz"
done
git worktree remove "$out/producer"
```

## Ordinary allocation, estimator and calibration sequence

Read the [decisions and limitations](docs/restart/ORDINARY_SEQUENCE.md),
[protocol](docs/restart/ORDINARY_SEQUENCE_PROTOCOL.md),
[follow-up design](docs/restart/ORDINARY_FOLLOWUP_DESIGN.md) and
[stream correction](docs/restart/ORDINARY_STREAM_CORRECTION.md).
Use a full checkout with the registered ancestors. The fast audit checks
provenance, family assignments, budgets, calibration and census counts,
directions against rebuilt bank matrices, ratio arithmetic and decisions.
The compact records contain digests for the large histograms and weights.
Verifying those requires running the producers.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python benchmarks/check_ordinary_sequence.py
```

For a numerical replay use Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1
and the same BLAS build. From the repository root with the environment
activated, keep each producer in a clean checkout. The repaired run
reads the same stage 1 confirmations. Do not combine stage 3 replays
as independent families. To resume, reuse the same output directory.
For parallel execution partition the indices with `--families` after
creating the shared water cache and finish confirmation first.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
out=$(mktemp -d)
first=96cbd94bbe6f5659ea071bae4cda1e8661563197
second=1e6d1494babc783e3b814000132c6d4d8f33c654
repair=11414eb578cc404d127e3b18206c2c8557e8f7b8
git worktree add --detach "$out/confirm" "$first"
git worktree add --detach "$out/follow" "$second"
git worktree add --detach "$out/repair" "$repair"
mkdir "$out/fixed"
for system in water h4 lih; do
  (cd "$out/confirm" && python benchmarks/run_ordinary_confirmation.py --execute --registered-commit "$first" --system "$system" --dest "$out/rows")
  cp "$out/rows"/confirm_"$system"_*.json "$out/fixed/"
  for stage in 2 3 4; do
    if [ "$stage" = 4 ] && [ "$system" != water ]; then continue; fi
    (cd "$out/follow" && python benchmarks/run_ordinary_followup.py --execute --registered-commit "$second" --stage "$stage" --system "$system" --dest "$out/rows")
  done
  (cd "$out/repair" && python benchmarks/run_ordinary_followup.py --execute --registered-commit "$repair" --stage 3 --system "$system" --dest "$out/fixed")
done
python benchmarks/check_ordinary_sequence.py --assemble "$out/rows" --repair "$out/fixed" --dest "$out"
python benchmarks/check_ordinary_sequence.py --dest "$out"
for system in water h4 lih; do
  cmp "$out/ordinary_sequence_$system.json.gz" "docs/restart/ordinary_sequence_$system.json.gz"
done
for tree in confirm follow repair; do git worktree remove "$out/$tree"; done
```

## Diagonal protection and shot allocation

The [protocol](docs/restart/DIAGONAL_BUDGET_PROTOCOL.md) fixes the paired
design, preparation channels, loss and choices. The [report](docs/restart/DIAGONAL_BUDGET.md)
separates operator mismatch from actual state-preparation error.
Use a full checkout with Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and the
matching BLAS build. First audit the three archives. The optional second
check also propagates every toggled reference through the actual graph
circuits using statevectors and recovers the original unsplit targets.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python benchmarks/check_diagonal_budget.py
python benchmarks/check_diagonal_budget.py --statevectors
```

To reproduce all outcomes use a separate clean worktree at the registered
producer. Assemble and compare from the results checkout.

```bash
producer=510b859ebfd4907569667fbaecdf777b8d72da75
git worktree add --detach ../diagonal-producer "$producer"
out="$(mktemp -d)"
for system in water h4 lih
do
  (cd ../diagonal-producer && python benchmarks/run_diagonal_budget.py --execute --registered-commit "$producer" --dest "$out/rows" --system "$system")
done
python benchmarks/check_diagonal_budget.py --assemble "$out/rows" --dest "$out"
python benchmarks/check_diagonal_budget.py --dest "$out"
for system in water h4 lih
do
  cmp "$out/diagonal_budget_$system.json.gz" "docs/restart/diagonal_budget_$system.json.gz"
done
```

Resume a partial run with the same destination and environment. The
producer checks existing row metadata. Use `--families` with indices
0 through 7 or `--levels` with indices 0 through 2 for disjoint shards.
Use a single process for the first water cache build. To compare across
gzip versions, use the decoded `sha256` field for each archive.

## Fixed-spin pilot and leakage

The [protocol](docs/restart/SECTOR_PILOT_PROTOCOL.md) freezes the primary
three-policy screen. The [results](docs/restart/SECTOR_PILOT.md) also
include two exploratory population refits. From a full checkout, use
Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and a matching BLAS build.
The first command after setting the environment audits the stored data.
The remaining commands replay all three systems with a fresh cache.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python benchmarks/check_sector_pilot.py
producer=5fe78a197eba67f3efb7e1cd1ed7855f8c5f85b0
git worktree add --detach ../sector-producer "$producer"
out="$(mktemp -d)"
for system in water h4 lih
do
  (cd ../sector-producer && python benchmarks/run_sector_pilot.py --execute --registered-commit "$producer" --dest "$out/rows" --system "$system")
  python benchmarks/sector_diagonal.py --dest "$out/rows" --system "$system"
done
python benchmarks/check_sector_pilot.py --assemble "$out/rows" --dest "$out"
python benchmarks/check_sector_pilot.py --dest "$out"
for system in water h4 lih
do
  cmp "$out/sector_pilot_$system.json.gz" "docs/restart/sector_pilot_$system.json.gz"
done
```

For a different gzip implementation compare the decoded `sha256` values.
To resume primary simulation reuse the destination, which validates
completed family IDs and bank metadata. For the supplement pass
`--families` followed by only the missing indices from 0 through 7.

## Stretched-H2O basis constraints

See the [protocol](docs/restart/H2O_BASIS_CONSTRAINTS_PROTOCOL.md)
and [results](docs/restart/H2O_BASIS_CONSTRAINTS.md). Run the structural
checks from a full checkout. For a complete simulation use Python 3.12.16,
NumPy 2.5.5, SciPy 1.18.1 and the same BLAS build. The producer runs
at the registered commit. Assemble and audit from the results checkout.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python benchmarks/check_h2o_basis_constraints.py
python benchmarks/h2o_basis_diagnostics.py
producer=d31f3670de2eeaf5b63c3cf67aa1a9ed1923dff5
git worktree add --detach ../h2o-basis "$producer"
(cd ../h2o-basis && python benchmarks/run_h2o_basis_constraints.py --execute --registered-commit "$producer" --dest work/basis)
out=../h2o-basis/work
python benchmarks/check_h2o_basis_constraints.py --assemble "$out/basis" --record "$out/primary.json.gz"
python benchmarks/check_h2o_basis_constraints.py --record "$out/primary.json.gz"
cmp "$out/primary.json.gz" docs/restart/h2o_basis_constraints_results.json.gz
python benchmarks/h2o_basis_diagnostics.py --dest "$out/basis" --generate 0 1 2 3 4 5 6 7
python benchmarks/h2o_basis_diagnostics.py --assemble --dest "$out/basis" --primary "$out/primary.json.gz" --record "$out/diagnostics.json.gz"
cmp "$out/diagnostics.json.gz" docs/restart/h2o_basis_diagnostics.json.gz
```

To resume the primary run, reuse the same environment, worktree and bank
cache. The diagnostic generator refuses to overwrite individual records.
For different gzip versions compare the decoded primary `rows_sha256`
to `3b92070076b653fb86a1907d473a8ed40c976209aee9ce395d1b58b38ec6153e`.
The structural audit checks recorded certificates. The full run recomputes
all weights and directly checks both projected 100 by 100 matrices.

## Stretched-H2O endpoint variance

The [protocol](docs/restart/H2O_ENDPOINT_VARIANCE_PROTOCOL.md) compares
protected allocation, pilot-based ratio allocation, and three coefficient
refits. See the [results](docs/restart/H2O_ENDPOINT_VARIANCE.md).
In a full checkout run the two short audits first. For full simulation
use Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and the same BLAS build.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python benchmarks/check_h2o_endpoint_variance.py
python benchmarks/h2o_endpoint_repeats.py
producer=265028d07152ef42942200511dd68a36e4df3762
git worktree add --detach ../h2o-variance "$producer"
(cd ../h2o-variance && python benchmarks/run_h2o_endpoint_variance.py --execute --registered-commit "$producer" --dest work/main)
python benchmarks/check_h2o_endpoint_variance.py --assemble ../h2o-variance/work/main --record ../h2o-variance/work/main.json.gz
python benchmarks/check_h2o_endpoint_variance.py --record ../h2o-variance/work/main.json.gz
cmp docs/restart/h2o_endpoint_variance_results.json.gz ../h2o-variance/work/main.json.gz
```

Start with a fresh worktree and destination. To resume, skip worktree
creation and keep the original cache and environment. Across compression
libraries compare the decoded `rows_sha256` fields. The expected value is
`a2874e6f944190a9982ef2d7f59c455615fb2dd3850e01fe35472c3276c366ee`.

For the supplemental stable-rate repeats, keep the same environment.
Run from the results checkout using the primary record. The generator
checks the regenerated pilot and complete fit trace before drawing.

```bash
python benchmarks/h2o_endpoint_repeats.py --families 0 1 2 3 4 5 6 7 --dest ../h2o-variance/work/repeats
python benchmarks/h2o_endpoint_repeats.py --assemble --dest ../h2o-variance/work/repeats --record ../h2o-variance/work/repeats.json.gz
cmp docs/restart/h2o_endpoint_repeats.json.gz ../h2o-variance/work/repeats.json.gz
```

## Stretched-H2O spatial refresh

See the [registered schedules](docs/restart/H2O_SPATIAL_REFRESH_PROTOCOL.md)
and [paired results](docs/restart/H2O_SPATIAL_REFRESH.md). From a full
checkout, run `python benchmarks/check_h2o_spatial_refresh.py` for the
structural audit. To regenerate the record, use Python 3.12.16,
NumPy 2.5.5 and SciPy 1.18.1 with the same BLAS build. Start in the
repository root and use a fresh worktree. To resume an interruption,
reuse that worktree and its cache and omit the worktree creation step.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
producer=881236477725a335c8d8eb259d87ec806d8c1a20
git worktree add --detach ../h2o-refresh "$producer"
(cd ../h2o-refresh && python benchmarks/run_h2o_spatial_refresh.py --execute --registered-commit "$producer" --dest work/spatial)
python benchmarks/check_h2o_spatial_refresh.py --assemble ../h2o-refresh/work/spatial --record ../h2o-refresh/work/replay.json.gz
python benchmarks/check_h2o_spatial_refresh.py --record ../h2o-refresh/work/replay.json.gz
cmp docs/restart/h2o_spatial_refresh_results.json.gz ../h2o-refresh/work/replay.json.gz
```

If compression libraries differ, compare the decoded `rows_sha256`
fields. The registered run and fresh replay both produced
`e58eec31e53de8c3d696bdc3b137fe77cfb290bc46c1f7c2cc8ffe9853b7dc43`.

## Stretched-H2O gate transfer

Read the [paired protocol](docs/restart/H2O_GATE_TRANSFER_PROTOCOL.md) and
[results](docs/restart/H2O_GATE_TRANSFER.md). Audit
`docs/restart/h2o_gate_transfer_results.json.gz` from a full checkout
with `python benchmarks/check_h2o_gate_transfer.py`. This checks the
calibration draws, costs, seed separation, recorded uncertainty and
decisions. To regenerate the pilot and endpoint histograms and compare
their hashes, run the producer in a separate clean worktree with
Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. Use a fresh destination
and parent directory for each run. Resume only in the same environment
with the same compiled bank cache. Compare the rows_sha256 fields when
using identical BLAS builds.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
producer=5bdffdea73208814965cf30c1fde8bc37140b8d0
git worktree add --detach ../h2o-transfer "$producer"
(cd ../h2o-transfer && python benchmarks/run_h2o_gate_transfer.py --execute --dest work/transfer/run --registered-commit "$producer")
python benchmarks/check_h2o_gate_transfer.py --assemble ../h2o-transfer/work/transfer/run --record ../h2o-transfer/work/transfer/replay.json.gz
python benchmarks/check_h2o_gate_transfer.py --record ../h2o-transfer/work/transfer/replay.json.gz
```

## Stretched-H2O gate mitigation

Read the [protocol](docs/restart/H2O_GATE_MITIGATION_PROTOCOL.md) and
[results](docs/restart/H2O_GATE_MITIGATION.md). From a full checkout
audit the calibration, costs, ratios, covariance and decision in
`docs/restart/h2o_gate_mitigation_results.json.gz`
with `python benchmarks/check_h2o_gate_mitigation.py`.

For a full simulation use Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1
and the registered producer in a clean worktree. Use a fresh output
directory including its parent, which holds the compiled bank cache.
Only resume the same run in the same environment. Assemble and compare
the decompressed records from the results revision. Exact hashes can
depend on the BLAS build.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
producer=f924f43549806392bc62b43a74abccb77a199473
git worktree add --detach ../h2o-gate-run "$producer"
(cd ../h2o-gate-run && python benchmarks/run_h2o_gate_mitigation.py --execute --dest work/gate/run --registered-commit "$producer")
python benchmarks/check_h2o_gate_mitigation.py --assemble ../h2o-gate-run/work/gate/run --record ../h2o-gate-run/work/gate/replay.json.gz
python benchmarks/check_h2o_gate_mitigation.py --record ../h2o-gate-run/work/gate/replay.json.gz
```

## Stretched-H2O pooled covariance, contrasts and noise

See the [protocol](docs/restart/H2O_POOLED_CONTRAST_PROTOCOL.md) and
[results](docs/restart/H2O_POOLED_CONTRAST.md). The structural audit uses
a full Git checkout. It checks the archived observations and decisions
without drawing new shots.

```bash
python benchmarks/check_h2o_pooled_contrast.py
```

For full simulation use Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1.
The retained-histogram producer was committed at `3be2ae9`. The fresh
trials at `7df3f16` include that same producer. Use a new working directory
for each replay. Only resume an interrupted run from the same sources and
environment. The parent directory holds a compiled bank cache. The
checker and packager are in the results revision.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.
python benchmarks/run_h2o_pooled_contrast.py --execute --dest work/pooled/run
python benchmarks/check_h2o_pooled_contrast.py --assemble work/pooled/run --record work/pooled/replay.json.gz
python benchmarks/check_h2o_pooled_contrast.py --record work/pooled/replay.json.gz
```

Compare decompressed JSON, including counts, decisions, weight hashes and
histogram hashes. Different BLAS builds can change floating-point hashes.
The archived pilot data are inputs to phase A. Phases B–D draw fresh pilots.

## Stretched-H2O scalable covariance-split endpoint

See [H2O_SPLIT_ENDPOINT](docs/restart/H2O_SPLIT_ENDPOINT.md). Registered,
result-free source `1847821a5fc687ff2ac063342ae08d45f9fd34bf`, Python 3.12.16,
NumPy 2.5.5, SciPy 1.18.1, one numerical thread. Thirty-two fresh families share
one 499,968-shot two-stage direction-targeted shot-weighted pilot and compare
assigned coefficients against scalable covariance-optimal splitting at
`ridge = 0.001` (existing default) and `ridge = 0.10` (primary) on 500,032 fresh
endpoint shots per arm (1,000,000 shots/arm, 64,002,048 distinct physical
shots); the records are `docs/restart/h2o_split_endpoint_results.json.gz` and
the SHA-256-bound companion
`docs/restart/h2o_split_endpoint_pilot_histograms.json.gz`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_h2o_split_endpoint.py --execute \
    --registered-commit 1847821a5fc687ff2ac063342ae08d45f9fd34bf \
    --output work/h2o_split_endpoint_results.json.gz --jobs 2
```

Run the producer at the registered commit (optionally pass `--checkpoint-dir`
and `--batch-size` for deterministic resumable execution). The structural audit
verifies declaration/source/histogram digests, exact bank and transform parity,
pilot direction rebuilds, solver convergence/conservation diagnostics, endpoint
intervals, coverage, summary and decision; pass `--result` to audit a replay:

```bash
python benchmarks/check_h2o_split_endpoint.py
```

## Automatic sampled workflow dispatch

See [AUTO_SAMPLED](docs/restart/AUTO_SAMPLED.md). Result-free source
`2629572bed993fd894ac74e9279e2634720ab11a`, Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0. The 96-family high-level integration compares actual default
dispatch with explicit legacy and without noise declarations.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_auto_sampled_validation.py \
    --directory work/auto-sampled --output work/auto-sampled.json.gz \
    --jobs 8 --execute
python benchmarks/check_auto_sampled_validation.py
```

Run the checker on the results commit. It reconstructs exact frozen targets,
guard choices, stage seeds, physical costs and summaries, not every joint
histogram; use the pinned producer for simulator replay.

## SoA exact-bank throughput (timing evidence only)

The experimental `auto` policy is deterministic and bank-wide: select SoA
when the Hamiltonian contains at least 128 Pauli words and the register has
at most 31 qubits; otherwise keep the dictionary kernel. This provisional
heuristic is not a demonstrated universal crossover. All historical record
producers retain the `mv` Python API default and new reproductions should pass
`kernel="mv"` explicitly. The prepared-solve and molecular-run CLI entry points
default to `auto` for new runs; use `--kernel mv` to reproduce an older CLI run.
The nondefault route reports both the requested policy (if auto) and the
actual product kernel in the resource ledger.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_soa_bank_throughput.py --systems h4 h2o_stretched \
    --pairs 100 --repeats 2 --solve-system h4 --solve-kernels mv soa auto \
    --output benchmarks/timing_results/soa_bank_throughput_current.json
```

The script requires clean committed package sources, producer and frozen
inputs and records their commit, package tree and input hashes. Its fresh
processes compare selected labels and energy against the matching Phase 2M
cell and report product time, whole-solve time and peak RSS. Use
`--solve-system h2o_stretched --solve-storage packed` for the original
larger workload; the default full comparison can take many minutes.
Use `--skip-solve` to test pair-product parity alone. The original
`benchmarks/timing_results/soa_bank_throughput.json` is retained as an
unverified historical observation because its reported execution commit
could not be retrieved. A new run must never overwrite it or change its
recorded source identity. Timing results are not scientific reference
records and do not license a default switch by themselves.

## Column-budget convergence

`benchmarks/PACKET_BUDGET_CONVERGENCE_DECLARATION.md` and
`benchmarks/configs/packet_budget_convergence.json` freeze a result-free
comparison, revised once before implementation to report every arm's final
overlap with the reference ground state. Exhaustive and early residual packets,
greedy spin-adapted selected CI and a singlet-projected Davidson reference each
add one column per step from a shared CAS(2e,2o) singlet span. The two baselines
are `run_selected_ci` and `run_singlet_davidson` in
`clifford_qc/subspace/sparse_baselines.py`. Growth runs to 512 columns on the
2x4 Hubbard primary and a held-out 8-site chain, and to the complete singlet
span on held-out full-space stretched BeH2 and two small controls.

```bash
python benchmarks/run_packet_budget_convergence.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_packet_budget_convergence.py --execute \
    --directory /tmp/packet_budget_convergence_campaign
python benchmarks/check_packet_budget_convergence.py
python benchmarks/check_packet_budget_convergence.py --full
python benchmarks/check_packet_budget_convergence.py --start-weights
python benchmarks/summarize_packet_budget_convergence.py --check
```

Execution follows the exact-cache campaign's discipline: clean committed
sources after the declaration, pinned threads, fresh workers, supervisor-only
record survey, a durable start/outcome journal, recovery without reruns, and
references computed only after every timed cell. The persisted scientific
payload keeps per-prefix energies, residuals, spin, work counters and span
support, compact decisions and the final Ritz state. Compact decisions hold the
selected key, every score within 1e-8 of the best, admissible and attempted
counts and early shortlists; the checker regenerates directions independently.
By default the checker replays every prefix and rescores every candidate on
inputs up to 1,225 determinants. On larger packet trajectories it rescores every
candidate at sampled steps (the first three, the last two and every 64th) and
the selected candidate elsewhere; `--full` rescores every step.

The published `benchmarks/reference_results/packet_budget_convergence.json`
retains 52/52 timed observations using 20 scientific payloads; repeated cells
of each arm are bitwise identical. Declaration `09b1918`, execution `56c4a5e`
and observation `225d582` are distinct commits restored by the provenance
bundle. The record is about 1.6 MB and the bundle 1.0 MB. Bounded replay
passes in about 12 minutes single-threaded, so CI runs it as its own job.
Every input's sector ground state is a nondegenerate singlet.

Two changes followed observation, each in its own commit after `225d582`.
`e92a064` revised readout wording: readout 3 now names the failing clause and
the sign of early-minus-exhaustive differences, because the chain's early
packets end with lower error than exhaustive ones, and readout 4 notes
Davidson's primary stop without the declared residual-tolerance trigger. The
next commit revised the checker's support test after its first bounded run
failed it. The executed checker allowed max(2, 0.1%) between recorded and
independent counts above 1e-12. Normalizing a small projected direction
amplifies rounding to about 1e-12, so on molecular inputs and 2x4 Davidson an
independent computation of the same span counts different entries: 53 of 4,106
prefixes differ, by up to 3.5% (BeH2 packets record 175 determinants where the
replay counts 181). Re-running those cells reproduces their payloads bitwise.
Every recorded count lies between the replay's counts at 1e-11 and 1e-13, which
the checker now requires; that is exact equality wherever no amplitude falls
in the band, as on every lattice packet and selected-CI prefix. The same commit
adds the declared span support at matched columns, which the executed
summarizer omitted, and a support caveat to the report. No verdict rule,
observation, design or execution source changed after timing.

A later correction withdrew the readout 4 note's claim that Davidson's span
excludes the primary's ground state. `--start-weights` prints each input's
ground-state weight in the shared start span from the checker's independent
reference: 1.7e-6 on the primary, 1.7e-14 on the chain and 7.1e-6 on the 2x3
control, and Davidson reaches the ground state on the latter two. The primary
stop is therefore convergence to an excited root from a weak start, not the
symmetry confinement the pre-implementation revision anticipated. The verdicts
are unchanged.


`benchmarks/EXACT_PROJECTION_CACHE_DECLARATION.md` and
`benchmarks/configs/exact_projection_cache.json` freeze a separate exact-cache
comparison before implementation. Exhaustive arms isolate basis-adjoint and
fixed group/frame caches; early-policy controls compare uncached and combined.
Every scheduled cell is a fresh single-threaded process. A supervisory helper
surveys the record environment; workers verify the passed execution identity.
The process launching workers stays small: Linux can preserve its parent's RSS
high-water mark across exec, so merely surveying in that parent is insufficient.

```bash
python benchmarks/run_exact_projection_cache.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_exact_projection_cache.py --execute \
    --directory /tmp/exact_projection_cache_campaign
python benchmarks/check_exact_projection_cache.py
python benchmarks/summarize_exact_projection_cache.py --check
```

Execution requires clean committed sources descended from the frozen declaration
and the repository's numerical environment. The output directory must be new
and outside the worktree. It retains fsynced start/outcome events, small per-cell
metrics and immutable content-addressed compressed scientific payloads. Explicit
`--resume` requires identical sources/environment and stopped prior jobs; it
never reruns a started cell. Within one PID namespace it checks the supervisor
and unfinished cells by command line, because finished PIDs are reused; across
namespaces it asserts those jobs stopped. A started cell whose worker metrics
were durably written is kept as observed, flagged `recovered`, without the
supervisor's wall time. Post-timing controls are journaled like timed cells and
execute the exact pre-change sparse module, with unchanged native dependencies,
and independent references are computed after all timing. Preflight refuses
evolved dependencies before timing, so re-executing this campaign needs its
execution commit.
For an unpublished external result use the checker's `--record` and `--unbound`
options; normal published checks require observation/source Git bindings.

Setup, solver, cache construction, whole-worker duration and phase high-water RSS
are separate observations. Cache construction is already included in solver
time. Imports/setup can mask smaller solver peaks; output serialization is
included in the final worker high-water mark. Owned cache bytes are numerical
array payloads, not process-memory bounds. Repetitions measure timing variability;
identical scientific trajectories and audits count once. BeH2 is a small
held-out molecular active space, not a molecular scaling result. Cache modes
remain opt-in, and no fixed-budget result establishes matched-accuracy speedups.

The published `benchmarks/reference_results/exact_projection_cache.json` retains
84/84 timed observations and 8/8 historical controls using eight scientific
payloads. Declaration `4942a71`, execution `da5feec` and observation `0163394`
are distinct commits restored by the provenance bundle. The archive is about
1.09 MB and bundle 0.67 MB; immutable per-cell files remain outside the worktree.
Independent replay and exact cache-byte/generation formulas pass. Combined
primary runtime falls 44.41% but worker RSS rises 4.37%, so promotion fails and
defaults remain unchanged. Observations and design bytes are unchanged after
timing, and the record stays bound to execution `da5feec`. Later commits add
publication bindings, documentation and the post-review changes below.

Post-review changes, after timing, alter no scientific payload: within one
environment the old and new solvers give identical scientific digests for every
input, policy and cache mode, and the checker's replay of the record passes. The
solver releases losing candidates and the old span's adjoint before each
extension, frame caches move behind `SparseSingletFrame.snapshot`, and the cached
projection reuses `orthogonal_direction` through its new `adjoint` argument.
The checker counts cache nonzeros from the independent frame and binds each
historical control; the report's promotion verdict requires every input/policy.
An undeclared development rerun of the primary 2x4 exhaustive input (three
fresh processes per mode, in a newer patch-level environment) measured median
solver-end peak RSS of 135.6/142.0/136.4/141.1 MiB for none/basis/frame/combined
before the release change and 123.5/123.3/124.0/123.8 MiB after; serialization
did not raise the peak. The change lowers every mode. Basis-only is level
with the uncached run, while frame arms stay about 0.3-0.8 MiB above it,
near their 0.5 MiB snapshot. This is not a campaign observation: the declared
record still decides, and promotion would need a newly declared comparison.

A later change keeps candidate directions and actions only for scores within the
tie tolerance of the step's best so far; every score is still recorded and the
selected key's pair is always retained, so within one environment all 24 arms
give digests identical to the unpruned solver's. A second undeclared rerun
(three fresh processes per arm, worker peak including serialization) measured
the unpruned code again at 122.6-123.3 MiB median across exhaustive modes on the
primary input (the first rerun gave 123.3-124.0) and the pruned code at
93.0-97.2 MiB; early none/combined fell from 120.5/121.2 to 92.5/92.8 MiB.
Setup alone peaks near 61.7 MiB, so the solver's increment roughly halves.
Exhaustive pruned repetitions vary by 3.2-4.6 MiB, with every mode having runs
near both 93 and 97 MiB, so these runs do not order the modes; early repetitions
vary by under 1 MiB. They remain development observations.

## Sparse packet setup and early screening

The exploratory design is frozen in
`benchmarks/SPARSE_PACKET_WORK_DECLARATION.md` and
`benchmarks/configs/sparse_packet_work.json`. It compares the historical dense
original packet path with sparse exhaustive growth and an opt-in early
residual-group marking heuristic. Every cell is a fresh single-threaded process.
No action cache, quantum preparation or measured matrix entry is supplied.

```bash
python benchmarks/run_sparse_packet_work.py          # result-free design
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_sparse_packet_work.py --execute \
    --journal /tmp/sparse_packet_journal.json --output /tmp/sparse_packet_work.json
python benchmarks/check_sparse_packet_work.py
python benchmarks/summarize_sparse_packet_work.py --check
```

Execution requires full history, clean committed sources, unchanged frozen
input/design bytes and the repository numerical environment. Output paths
must be new. The checker restores digest-bound execution/observation Git
objects and independently replays occupation-sign Hamiltonians, canonical
spin frames, candidate directions, residuals, scores, decisions and counters.
Repeated deterministic trajectories may share one replay; each process's
time/RSS observations are still checked. Report times, accuracy and units per
input; a fixed-column cost comparison is not a matched-accuracy speedup.
The orthogonal-pilot provenance gate checks historical source and observation
digests against their recorded Git commits. Current implementations are covered
by behavioral tests, including sector actions and CSR restrictions against an
independent occupation-sign Hamiltonian and a current-producer pilot replay.
There is no per-file live-source allowlist or syntax-tree compatibility rule.
The journal checkpoints completed process observations outside the worktree.
Version 2 retains immutable compressed per-cell files beside a small manifest;
final outputs are lossless gzip/base64 JSON envelopes written in one operation.
After a stopped supervisor, `--resume` with the same journal requires identical
committed sources and environment. It retains completed and failed cells;
an in-flight cell becomes a disclosed failure with unavailable process time,
and is never rerun. Within one PID namespace it checks that prior jobs stopped;
across namespaces, explicit `--resume` asserts they stopped and records that
assumption without probing unrelated PIDs. The first unjournaled attempt stopped before publishing a
complete record; its 17 worker outputs are preserved in
`benchmarks/provenance/sparse_packet_work_interrupted.json` and excluded from
the restarted comparison. Large output files were truncated during persistence.
The surviving checkpoint is still marked running, with order index 33 in
flight; it does not establish that the remaining scheduled cells started or
completed. A validated checkpoint retained all
9 H2O and 21 larger Hubbard observations, plus one observation per secondary
arm. The six unavailable secondary observations are failures in every
denominator and were not selectively rerun. The publication envelope and
receipt disclose this recovery; reference energies/readouts were rebuilt only
after timed execution. Immutable compressed cell persistence was added after
these observations; completed cells now reuse their checkpoint references on
later manifest saves. Numerical parameters are unchanged. The receipt's
`reporting_correction` supersedes unsupported attempt/completion wording in
the byte-bound original publication metadata. RSS includes the record-survey
preflight floor, so it does not resolve solver-only peaks or small-fixture
regressions. The generated report separates setup/solver times, unique audits,
scheduled-cell timing coverage and the held-out deterministic accuracy loss.

## H2O spin-matched residual-growth follow-up

`benchmarks/H2O_RESIDUAL_COMPARISON_DECLARATION.md` freezes three exact arms
before implementation: refreshed residual packets, spin-adapted selected CI,
and residual-selected active-space enlargement. The fixed H2O CAS(8e,6o)
Hamiltonian has 225 Sz=0 determinants and 105 singlet directions. All arms
start in the same singlet CAS(2e,2o); three fresh processes per arm record
prefix energies, true residuals, H actions, support, wall times and OS peak RSS.
The full-sector reference is used only after all measured solves finish.

In the repository's declared numerical environment, with one BLAS thread:

```bash
python benchmarks/run_h2o_residual_comparison.py
python benchmarks/check_h2o_residual_comparison.py
python benchmarks/summarize_h2o_residual_comparison.py --check
```

The producer defaults to result-free design validation. `--execute --output`
runs a clean committed implementation following the declaration and refuses
to overwrite an existing file. Historical reproduction uses the execution
revision recorded in `benchmarks/reference_results/h2o_residual_comparison.json`.
Default replay verifies an observation-byte receipt and digest-bound Git
bundle, restoring historical objects without creating refs. Shallow checkouts
fail explicitly; `--science-only` labels chronology and observation bindings
unverified. Generated findings are in
`benchmarks/results/h2o_residual_comparison.md`. Timings are descriptive for
this tiny sector; no physical shots or quantum/cost-superiority claim is made.

This guide maps the committed scientific records to their inputs, numerical
environments, producers, and validation checks. Start with the [README](README.md)
for package use and [molecular/PIPELINE.md](molecular/PIPELINE.md) for new repeated molecular solves.
Historical experiments should be reproduced with the producer and source
snapshot documented for their records.

Seeded experiments still depend on the numerical stack and processor. Numerical
comparisons use each gate's declared tolerances; wall times and process-memory
measurements are machine-dependent. Some gates rebuild values, while others
check configuration, provenance, or documentation. Not every committed record
has a numerical rebuild gate.

## Source versions and access

The package is alpha research software preparing for public distribution.
These instructions assume access to a source checkout; they do not claim an
existing package-index release or archival identifier. Review snapshots and
reproductions should identify the exact source revision, include the required
inputs, and record the dependency environment. A moving branch alone is not a
reproducibility reference.

A tagged archival release with a persistent identifier is intended. Until one
is available, preserve the source commit alongside the method citation in
[CITATION.cff](CITATION.cff). The [architecture paper](paper_architecture/README.md)
describes the implemented features and the limits of the evidence they produce.

## Code, records, and environments

**Records and code move together.** A record produced before a change to the
estimator, the selector, or the confidence construction is not comparable with
one produced after, and mixing the two is how stale numbers reach a manuscript.
When any module under `clifford_qc/measurement/` or `clifford_qc/algorithms/`
changes, regenerate every record that depends on it. The manuscript's figures
and tables are then emitted mechanically from those records:

Every runner stamps each JSON object with a
`clifford_qc.execution_provenance.v1` block containing the git SHA and dirty
state, package/Python/dependency versions, platform and BLAS/LAPACK details,
UTC time, and a digest of the complete installed distribution set. Numerical
record comparisons deliberately ignore only this metadata block; all physics,
selection, and resource fields remain value-gated. The versions in it are not
inert, though: `benchmarks/check_record_environment.py` reads them back out,
requires the committed records to agree on one environment, and emits the
interpreter and the pip constraints that CI installs against, so every gate
runs under the versions its own record was produced under. The same versions
are checked before the block is written, too: `stamp_record` refuses to stamp
under an interpreter or library version no committed record declares, so a
producer cannot quietly start the split that check exists to catch.

```bash
python paper/make_figures.py       # -> paper/paper_assets/*.pdf
python paper/make_tables.py        # -> paper/tables/*.tex  (\input by the .tex)
python paper/check_manuscript.py   # balance, refs, bib keys, column counts,
                                   # and figures older than their source record
python paper_architecture/make_tables.py   # -> tables/*.tex + data/source_census.json
python paper_architecture/make_figures.py  # -> paper_assets/*.pdf (needs matplotlib)
python paper_architecture/check_manuscript.py  # the above, plus: no result numeral
                                   # outside the conceptual-notation allowlist,
                                   # and the source census still matches the tree
python benchmarks/check_summaries.py  # *_summary.{csv,md} vs their JSONL
python benchmarks/check_docs.py       # this file vs the code it describes
python benchmarks/check_phase_status.py  # PHASE_STATUS.json vs PLAN/README
python benchmarks/check_evidence.py  # per-quantity labels and bound historical annotations
```

These documentation gates exist because prose drifted while the numbers stayed
correct. `check_docs.py` verifies that every documented command names a real
script, every flag is accepted, the delta/eps table matches the code, and no
benchmark or committed record is left undocumented. `check_phase_status.py`
separately validates the lifecycle vocabulary, numbered 0–19 denominator,
implementation-score arithmetic, evidence paths, and the generated summary
blocks in `PLAN.md` and `README.md`. It also validates PLAN's detailed rows for
Phases 15–19: each must occur once, its initial bold lifecycle and exact or
whole-percent implementation must match the ledger, and an explicit rounding
annotation must agree with the generated summary. Phase 19's completed lever-1
text cannot retain its obsolete pre-execution status; pending lever-2 work and
historical percentages elsewhere are outside that check. The gate validates
both tables and does not regenerate them. `PLAN.md` is an index whose sections
live under `docs/plan/`: the gate also applies the stale-phrase check to those
files, and requires the section map, their relative links and every
`PLAN.md §N` citation in the repository to resolve.

The direct documentation command resolves the repository package without a
user-supplied `PYTHONPATH`, including script-help subprocesses. Each help child
receives the checkout root before any inherited import paths; the parent
environment is unchanged. Optional extras remain explicit skips. The summary gate classifies declared per-seed sweep and
ladder schemas rather than assuming every JSON config produces JSONL; the four
owned sweeps retain required JSONL/CSV/Markdown companions. Malformed sweep
configs, deleted records/companions, orphan companions and stale summaries fail.
Both summaries and evidence metadata are automatic CI gates.

### Sparse GA kernel and shared candidate architecture

The kernel uses `Cl(2n, C)` in the fixed JW generator frame. `mask_to_code`
inverts `blade_mask` on valid subsets, without the phase of the canonical
ordered Majorana product; `blade_from_mask` retains that phase. Named left and
right contractions (`lcontract` / `rcontract`) use the bilinear
reversion conventions in `CONVENTIONS.md`, including scalars and complex values.
The full Plücker simplicity check uses only active contraction masks: at most
`k*t` for grade `k` and `t` stored terms. It preserves the zero, mixed-grade,
odd-grade and tolerance behavior of the exhaustive check.

```bash
python -m pytest tests/test_sparse_ga_kernel.py tests/test_contractions.py \
    tests/test_pool_operator_imports.py tests/test_sparse_ga_profile.py -q
python benchmarks/run_sparse_ga_kernel.py --repeats 31 \
    --out reproductions/sparse_ga_kernel.json
python benchmarks/check_sparse_ga_kernel.py
python benchmarks/check_sparse_ga_kernel.py --record reproductions/sparse_ga_kernel.json
```

`benchmarks/reference_results/sparse_ga_kernel.json` records four named fixtures,
with each fixture/method in a fresh process. Runtime measurements exclude
fixture construction; warm results follow one cold call. Allocation peaks are
from a separate cold `tracemalloc` call and measure Python allocations, not RSS
or total memory. Read the measured values directly from
`benchmarks/reference_results/sparse_ga_kernel.json`; they vary with the machine
and execution environment. The v2 record also stores candidate masks and visits
observed in a separate untimed call to the actual kernel. Its clean execution
commit contains every measured source binding. The gate verifies those historical
Git bytes and the live fixture decisions/enumeration, allowing later kernel
maintenance without refreshing a machine-specific timing record. Full Git
history is required for this audit; automatic CI checks out full history.
Run the producer from a clean committed tree, writing the output to a separate
reproduction file before adding any updated record to Git.

The exhaustive baseline is measured only at `n=3`; no exhaustive `n=12` run or
unmeasured speedup is claimed. CI has no runtime or memory threshold. Regression
tests forbid `range(4**12)` and whole-grade cache construction on sparse `n=12`
inputs; they also compare decisions with exhaustive small-algebra tests and
complex decomposable blades built from independent determinant minors.

`pool_operator.py` is assigned to Program IR because its shared `PoolOperator`
value depends on `PauliWord`. Chemistry builders import it directly, and
`algorithms.pools` re-exports the same type and odd-Y predicate. Core import
tests block solvers and chemistry extras; with OpenFermion installed, a fresh
process verifies the H2/H4 pools' unchanged content/order while blocking solver
imports. Optional chemistry checks are skipped explicitly in the core suite.
The deferred chemistry call from subspace generators remains a runtime edge.

### Evidence metadata without rewriting historical results

`clifford_qc.evidence.declare_evidence(record, quantities)` adds the
`clifford_qc.evidence.v1` contract. Each quantity carries an enumerated `tier`
and a nonempty `scope`; `stamp_record` validates this contract when opted in.
The independent evidence gate requires it on new JSON records. Historical
filenames must also retain their frozen bytes, even when a valid annotation
or top-level declaration is present. The historical set is grandfathered by the frozen
`benchmarks/evidence/legacy_records.json` digest manifest. This checks evidence
metadata, not the scientific values, which retain their own independent gates.

The original `phase19_energy_comparison.json`, `phase17_ceo.json` and
`phase17_ceo_review.json` remain byte-identical. Their digest-bound annotations
in `benchmarks/evidence/annotations/` distinguish exact simulation, finite-sample
endpoints and illustrative prices; no top-level field is silently inserted into
a historical record. The architecture census validates and reads these maps.
An invalid annotation, unknown tier or changed record binding fails the gate.
Digest-bound annotations also cover `clifford_hierarchy_beh2_v2.json`,
`clifford_hierarchy_h4_v2.json`, `h4_exact_trajectory.json`, `krylov_width.json`
and `orbital_basis.json`. Their scopes separate exact simulation and algebraic
counts, observed classical costs, numerical pruning, seeded disorder samples
and illustrative shot prices. The current census has no unlabeled JSON records.

#### Replaying producers and reviewing a re-freeze

Existing producers opt into v1 when they pass an explicit quantity map through
`declare_evidence` before `stamp_record`; legacy producers do not automatically
infer labels. Always use the documented `--out reproductions/...` destinations
for a replay. Some producers default to a committed historical filename, so
omitting `--out` can overwrite it with a new provenance stamp and correctly
fail the frozen-record gate. For example, the Krylov and warm-start commands
below both select separate replay files. Compare their scientific fields with
the original using the record's own checker/comparator, which treats execution
provenance as metadata. A fresh timestamp is not a reason to re-freeze.

To publish a new result, use a distinct JSON filename under
`benchmarks/reference_results/`, add an explicit v1 quantity map to its producer
with `declare_evidence`, and validate it through `stamp_record` and its independent
scientific gate. Keep the historical record and its digest entry. An annotation
for a new file must likewise bind its raw SHA-256 and pass the evidence gate.

A deliberate archival metadata migration requires a reviewed re-freeze in the
same PR. Preserve the original raw bytes as an identified historical snapshot;
preserve every scientific quantity, frozen declaration and original execution
identity in the migrated record. Then update that filename's SHA-256 in
`benchmarks/evidence/legacy_records.json` and recompute the manifest's raw SHA-256
for `LEGACY_MANIFEST_SHA256` in `benchmarks/evidence_metadata.py`. Update any
associated annotation's `record_sha256` and archive manifest's `record_sha256`,
without changing their declaration or execution-source bindings. Run
`check_evidence.py`, the record's independent gate, and the strict and exported
archive checks where applicable; regenerate the architecture census/tables.
The PR must explain the migration and show the preserved quantities and identities.
Do not re-freeze to accept an unexplained result change or rerun a frozen sampled
campaign merely to add metadata; use a digest-bound annotation for that case.

### Full history versus explicit source-archive verification

The default and `--require-git` modes retain full Git ancestry checks. Linked
worktrees are supported; shallow, incomplete and broken worktrees cannot use
archive mode as a fallback. An exported tree has no commit history, so select
archive mode explicitly:

```bash
python benchmarks/check_phase19_preregistration.py --archive
python benchmarks/check_bank_policy_matrix.py --archive
python benchmarks/check_sparse_ga_kernel.py --archive
python benchmarks/check_phase17_more_declaration.py --archive
python benchmarks/check_phase17_more.py --archive
```

Run these commands inside an exported tree, not a Git worktree. They validate
the same frozen inputs and structural/value contracts plus the record/config
bindings in `benchmarks/provenance/archive_manifest.json`. Packaged historical
execution sources under `benchmarks/provenance/execution_sources/` are inert
data; SHA-256 and Git-blob SHA-1 checks bind their bytes to the original record.
The sparse-kernel profile binds its fixture definitions in the frozen producer
as its configuration. MORE binds the frozen declaration and every recorded
execution source. Both gates verify the inspected record's actual bytes, and
neither mode authorizes another campaign. Existing-record and consumed-claim
guards refuse a MORE execution before checking its Git execution environment.
For Phase 19, the declaration's twelve implementation bindings are also
packaged as `lineage_sources` at the original execution commit. Once the
campaign record exists, the declaration/result checkers verify these frozen
source bytes and rebuild structural quantities with today's kernel and rebuild
engine, comparing the results with the frozen manifests. Strict Git mode
additionally checks that the recorded execution contained those bindings.
Before execution, and in the producer's preflight, the live source
bindings remain mandatory; this archival path does not license another draw.
Current source files may have evolved. The output explicitly states
`commit chronology UNVERIFIED`; content consistency does not prove archive
authorship or preregistration ancestry. CI uses the full-history path.
The independent Phase 19 sampled-result replay still requires Git history and
the record's numerical environment; its source checks read the recorded commit
while current producer/checker behavior is exercised by independent toy replays.
No frozen campaign is rerun to add metadata.

Historical provenance and current correctness are separate contracts. Run the
focused migration tests with:

```bash
python -m pytest tests/test_orthogonal_active_space.py tests/test_sparse_packets.py \
  tests/test_phase19_preregistration.py tests/test_phase19_energy_comparison.py \
  tests/test_archive_provenance.py
```

These tests retain digest-tampering, observation-byte and declaration/execution/
record ancestry checks. The current-code tests run small deterministic inputs;
they do not certify current runtime or memory against historical measurements
and do not authorize another preregistered campaign. Reproduce historical
measurements from their recorded source revisions and numerical environments.

Building the manuscript itself needs revtex4-2 and the packages the preamble
loads; on Debian/Ubuntu:

```bash
sudo apt-get install -y --no-install-recommends \
    texlive-latex-base texlive-publishers texlive-latex-recommended \
    texlive-fonts-recommended texlive-science

cd paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

The build must finish with **zero** overfull boxes and zero undefined
references or citations:

```bash
grep -cE 'Overfull \\hbox|LaTeX Warning: (Reference|Citation)' paper/manuscript.log   # -> 0
```

This sequence is a local step, not a CI job: the manuscript build needs a full
REVTeX installation, which is far more expensive to provision than the checks
that gate the code. Run it before a submission, so a regenerated benchmark that
leaves a stale figure or table behind, or an edit that pushes text into the
margin, is caught then rather than at submission.

`check_summaries.py` exists because a regenerated JSONL leaves its
`summarize.py`-derived CSV and Markdown behind unless they are rebuilt too:

```bash
python benchmarks/summarize.py RECORD.jsonl \
    --csv RECORD_summary.csv > RECORD_summary.md
```

No figure or table value in the manuscript is transcribed by hand, and
`check_manuscript.py` exits nonzero if a figure predates the record it plots.

## Environment

### Frame-coordinate packet projection

`benchmarks/FRAME_COORDINATE_PROJECTION_DECLARATION.md` and
`benchmarks/configs/frame_coordinate_projection.json` freeze a new comparison
against merged PR #149. `run_sparse_packets(..., cache_mode="coordinates")`
projects twice in the fixed singlet frame using C=F†V, then applies the physical
norm cutoff and existing phase convention. It owns C, C† and a sparse frame
adjoint; it borrows F and stores no duplicate group blocks. The existing cache
modes and defaults are unchanged. This is exact classical sector-vector work.

The 56-cell comparison runs both exhaustive and early policies against
`combined`, with eight post-timing controls executing the exact baseline Git
source. Reused molecular and lattice inputs are held out of implementation
tests, not previously unseen data. The joint bar requires trajectory equivalence,
all cells, at least 20% lower primary median setup+solver time and no median
worker-RSS increase under each policy. All 56 cells and eight controls are
committed in `benchmarks/reference_results/frame_coordinate_projection.json`.
The original execution is `bd1d80f`, and the observations enter separately in
`94924fb`; the publication receipt and bundle preserve those exact Git objects.

The joint criterion **fails**. Independent replay validates all 14 distinct
payloads. Exhaustive equivalence passes on every input. The primary early
trajectory has the same shortlist members, selected candidates, physical
directions within tolerance, energies/residuals, H calls and audits, but keys
3412 and 3892 swap shortlist order at steps 28, 31, 32 and 36 in every repeat.
The frozen exact order requirement is not relaxed. Primary medians against
combined caching fall 29.101 to 14.485 s exhaustive and 9.483 to 5.991 s early;
worker RSS is essentially flat, while resident cache arrays fall 5.215 to
3.643 MiB. Meeting the performance clauses cannot excuse failed equivalence.
The path remains opt-in and all defaults are unchanged.

The post-observation checker/reporting correction separates a valid record
from a negative criterion, prints the ordering failures explicitly and enforces
the declared schedule length even on a truncated report input. No recorded
byte, numerical implementation or decision rule is changed by that correction.

Use the committed record environment and a clean source commit. The declaration
check and default producer invocation perform no timed solver campaign:

```bash
python benchmarks/run_frame_coordinate_projection.py
python benchmarks/check_frame_coordinate_projection.py --declaration-only
```

Execution requires `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`
and a new output directory outside the worktree:

```bash
python benchmarks/run_frame_coordinate_projection.py --execute --directory /tmp/frame-coordinate-projection
python benchmarks/check_frame_coordinate_projection.py --unbound --record /tmp/frame-coordinate-projection/result.json
```

An interrupted campaign may use `--resume` with the same directory only after
its prior processes have stopped; started cells are recovered or marked
interrupted, never rerun. Timings, OS high-water marks, resident cache bytes,
content-addressed scientific payloads and the durable journal remain distinct.
The producer now refuses execution when its published record exists, before
preflight or creating an output directory. Reproduce an execution from its
preserved pre-observation source; another published campaign needs a new declaration.
The published source bundle/receipt is under
`benchmarks/provenance/frame_coordinate_projection.*`; the generated readout is
`benchmarks/results/frame_coordinate_projection.md`. A VALID checker exit means
the observations replay and their bindings hold; it also prints the separate
frozen-equivalence FAIL. Never read VALID as promotion of the optimization.

```bash
python benchmarks/check_frame_coordinate_projection.py
python benchmarks/summarize_frame_coordinate_projection.py --check
```

### Deterministic phase pivot with tie tolerance

The contract in `docs/deterministic_phase_pivot.md` was declared before
implementation in `7a272aa`, on merged main `97b5286`. The new helpers select
the first nonzero component in a relative magnitude band (default `1e-12`)
and rotate the whole vector without normalizing it. Positive
`phase_tie_tolerance` enables this in ActionSpace and orthogonal_direction;
their default zero preserves the strict historical helper and arithmetic.

The focused correctness tests check exact/near ties, tolerance boundaries,
tiny/large vectors, physical-ray and generalized Ritz invariants, true
residuals and cached H-action counts:

```bash
python -m pytest tests/test_deterministic_phase_pivot.py tests/test_action_space.py
```

This numerical-stability task introduces no timed campaign. Historical packet
records and their ordered-shortlist criterion retain their conventions; the
frame-coordinate comparison above still fails its joint criterion.

### Installed test environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[test,research,stim]       # automatic CI extras
python -m pytest
```

This is the automatic CI dependency set; record gates additionally pin NumPy
and SciPy through `check_record_environment.py`. Optional tests report skips
when OpenFermion, PennyLane, pytket, PyZX or PySCF is absent. Chemistry builders
remain optional: install `.[chemistry]` when running those workflows. Test
collection totals change with the checkout and installed extras; use
`python -m pytest --collect-only -q` for the current count.

The counts above are expected accounting for a successful suite in this
dependency set, derived from collection; they are not a claim that the full
suite ran for each change. `check_docs.py` enforces the pair through the
identity relating them. Each of
the seven dropped files contributes exactly one skip and no collected tests, so
the remaining `13 - 7 = 6` skips are per-test and *are* collected:

```text
collected == passed + (skipped - files dropped at collection)
5138      == 5132   + (13      -   7)
```

Both sides are computed from the tree, so a drift in either quoted number
breaks the identity. The check runs collection only and never executes a test.
Because the identity is specific to one environment, it is enforced only when
the installed extras are the ones the `pip install` line above names — decided
by importability of the guarded modules, not by counting files. Under any other
extras it reports "unverified" and says which modules differ.

Adding the remaining extras therefore *changes both numbers*, which is
expected rather than a failure:

```bash
pip install -e .[chemistry]          # optional molecular model builders
pip install -e .[bridges]            # stim + pytket + pennylane + pyzx + openfermion
```

The standalone DA-CASE paper's dyadic Clifford measurement hierarchy uses the
``stim`` extra to synthesize and verify exact logical diagonalizers for the
retained H4 and BeH2 banks:

DA-CASE is the paper-level name for the complete architecture: *Dyadic
Adaptive Clifford-Algebra Subspace Eigensolver*.  The adaptive subspace engine
is followed by a configurable dyadic Clifford measurement stage; its ``k=1``
endpoint is exactly QWC and remains the matched-ledger choice for comparability.
For provenance and backward compatibility, source identifiers such as
``acase_*`` and stored JSON arm labels containing ``A-CASE`` are not
renamed in-place.

```bash
python benchmarks/run_clifford_hierarchy.py --system h4
python benchmarks/run_clifford_hierarchy.py --system beh2
python benchmarks/check_clifford_hierarchy.py
```

This writes schema-v3 `reference_results/clifford_hierarchy_h4.json` and
`reference_results/clifford_hierarchy_beh2.json`; the frozen schema-v2 controls
`clifford_hierarchy_h4_v2.json` and `clifford_hierarchy_beh2_v2.json` remain
beside them, and are not regenerated. The checker projects every v3
record back onto the v2 contract and requires every legacy field and JSON type to
match before checking the new columns. The H4 bank is reconstructed
from the retained labels in `matched_h4.json`, so the hierarchy and the matched
ledger share one bank by construction; the BeH2 bank is an independent DA-CASE
run on `data/beh2_sto3g_r1.3264.FCIDUMP`, which
`benchmarks/make_beh2_fcidump.py` regenerates from PySCF under the `chemistry`
extra.

R1 adds three versioned device cards from `configs/device_cards/`: the zero-error
`logical-alltoall` regression card and explicitly illustrative
`superconducting-like` and `ion-like` sensitivity scenarios. The latter two are
project-defined parameter sets, not vendor calibration or current-hardware
claims. Sparse-connectivity routing is a declared count/depth multiplier rather
than a routing compiler. Every cost row carries the full card and its canonical
SHA-256; scalar times without a named card are rejected by the schema.

Each protocol rung reports per-setting `N_1q`, `N_2q`, `D_1q`, and `D_2q`, the
independent-error fidelity surrogate and admissibility, fixed-shot and
equal-effective-shot times, and both estimators on exactly the same synthesized
settings. Because the time model charges `t_1q·D_1q + t_2q·D_2q` serially, that
pair comes from one as-soon-as-possible schedule over type-homogeneous layers,
so `D_1q + D_2q` is a genuine critical path; the separate `logical_cx_depth`
column stays the two-qubit critical path on its own, which is what the frozen
v2 ledger reports. `single_assignment` reads each word only from its partition group;
`pooled` reads it from every compatible setting, with weights that sum to one.
The record retains coverage and raw/effective word observations separately, so
free post-processing reads are not confused with physical state preparations.

The schema-v3 hierarchy's 1.6 mHa `C(epsilon)` column is evidence-tiered and remains
`asymptotic`: exact frozen-subspace bias plus first-order covariance-aware propagation
of the Ritz functional. It is not silently relabelled after the nonlinear benchmark
below lands. H4's 3.019 mHa subspace bias exceeds the target, so every arm correctly
reports the target as unattainable rather than printing a runtime. BeH2 is priced, and
every scalar names the card that attains it: a rung some declared card cannot run at
the fidelity floor is `partially_priced`, with the inadmissible cards listed rather
than dropped from a minimum. The committed ordering records whether pooling changes
the ranking of `k` rungs under each
card, comparing only the rungs both estimators admit and abstaining with `null`
where neither admits any. The break-even surface likewise names a winner only
where the two schedules are already accuracy-matched; otherwise it reports
`not_accuracy_matched` rather than ranking protocols by a fixed-shot time that
their differing setting counts dominate. These values are not a nonlinear noisy-GEP
study, a hardware prediction, or a replacement for the negative PRD finite-shot
result.

The tableau elimination remains a constructive synthesis rather than a
CX-minimizing compiler. Mitigation and calibrated topology routing remain outside
this experiment.

#### How much of each rung is the colouring rather than the rule

Every rung above is priced over one constructive colouring of the compatibility
rule, laid out over *contiguous* blocks. Both are choices the rule does not
make, and `benchmarks/probe_grouping_refinement.py` measures what they cost by
varying only them:

```bash
python benchmarks/probe_grouping_refinement.py
python benchmarks/probe_grouping_refinement.py --system h4 --block-size 4
python benchmarks/probe_grouping_refinement.py --output results/grouping_refinement.json
```

The probe reproduces the frozen setting counts first, then re-groups the same
banks with `clifford_qc.measurement.regrouping` — DSATUR, iterated greedy, span
recovery and an isotropic cover — and searches the block assignments, which the
declared all-to-all logical model makes free. Every partition it reports is
re-synthesized by `synthesize_block_settings`, so it passes the same `Z`-only
invariant and its CX columns are the record's own quantities.
`benchmarks/GROUPING_REDUCTION.md` writes up what the probe finds: the QWC rung
is within 10-16% of a hard floor and is close to done, while H4's interior rungs
lose a factor of 2.2 to 2.6 to the colouring and the frame together — and take
fewer gates and no more depth for it, so the ladder's interior was not sitting
on a trade. BeH2 improves at `k = 4` and `k = 8` only, and ends the wide rung at
9 settings against a packing floor of 8.

This is a probe, not a producer. It freezes no record, gates nothing, and
changes no committed number: `block_commuting_partition` still returns its
committed colouring and `check_clifford_hierarchy.py` still regenerates the
frozen records digit for digit. Nothing in the probe licenses a rung, a price,
or a claim of minimality — exact colouring and exact set cover are both NP-hard,
and the only floor it states is a counting bound.

### Phase 14b QWC-versus-fully-commuting sampled record

Phase 14b was split across commits so the comparison could not be redesigned
after seeing its draw. The result-free declaration remains independently gated:

```bash
python benchmarks/check_phase14b_preregistration.py
```

The checker validates `configs/phase14b_qwc_vs_fc.json` against the exact Phase 14a
merge, the committed BeH2 hierarchy and protocol-axis records, the FCIDUMP and its
provenance, and all three device cards. It freezes 1,814 measured words with the
identity analytic, QWC (`k=1`, 353 settings) against fully commuting (`k=8`, 14
settings), the same deterministic coefficient-range allocator, familywise
`delta=0.05` over both protocols and 17 fixed total-shot endpoints, the 1.6 mHa
criterion, fresh streams, and card-specific cost reporting.

That declaration merged as `bb7a76a` before the sampled producer existed. Rebuild
the one registered execution and compare its complete deterministic record with:

```bash
python benchmarks/run_phase14b_qwc_vs_fc.py
python benchmarks/check_phase14b_qwc_vs_fc.py
```

The producer records every endpoint and audit seed, integer shot vector and digest,
empirical-Bernstein radius, estimate error, compiled resource ledger, exact
reconstruction error, covariance cell, and card-specific cost. The checker
independently validates stored fields and first-passing endpoints, re-applies the
shared frozen decision and seed rules, and then replays the exact seeded streams.
The run passes all blocking gates: QWC certifies at `2^29` total shots and fully
commuting at `2^24`, so the `1/32` ratio passes the frozen `<= 1/2` rule. At
matched shots, fully commuting has a 2.22-fold covariance-aware variance advantage;
most of the 32-fold certified-endpoint gap comes from the empirical-Bernstein
certificate's per-group union bound over 179 touched QWC groups versus 7 fully
commuting groups. The four assigned/pooled empirical-to-predicted variance ratios
are `1.0042`, `1.0114`, `1.0471`, and `1.0320`; they validate the covariance
variance model, not empirical coverage of the radius that sets the endpoint. Both
matrices reconstruct with zero observed maximum error. Ion-like and
logical-all-to-all card projections favor fully commuting, while that endpoint is
inadmissible under the superconducting-like card's fidelity floor. The sampled
state is the Hartree-Fock computational-basis determinant `|11110000>`, whose
stabilizer variance structure is a special case. These are oracle measurement
results on one frozen BeH2/JW bank, not calibrated-device or instance-independent
evidence.

### R1 exact-oracle nonlinear shot search

The separate exact-tier search reuses the frozen H4 and BeH2 banks and the same
dyadic settings, but replaces the hierarchy record's first-order variance propagation
with actual finite-shot joint sampling and the complete nonlinear selected-rank solve:

```bash
python benchmarks/run_exact_shot_search.py --workers 4
python benchmarks/check_exact_shot_search.py
```

The producer writes schema `clifford_qc.exact_shot_search.v1` to
`benchmarks/reference_results/exact_shot_search.json`. It uses 30 paired exploratory
replicas on the fixed `64…65536` geometric endpoint grid, then an independent block of
100 paired replicas at every grid point through the pilot crossing. This downward
extension makes the priced endpoint the smallest confirmed pass and requires an
actual confirmed failure below it; a nonmonotone confirmation is not priced. Every
phase, rung, replica, estimator, and bootstrap stream has a disjoint NumPy
`SeedSequence` namespace. An endpoint passes only with no solver failure and a
one-sided 95% nonparametric-bootstrap upper bound on replica RMSE at or below 1.6 mHa.
Endpoints are nested; assigned and pooled estimators consume the same joint
histograms. The exact tier names the unavailable-on-hardware oracle comparator; the
bootstrap uncertainty is explicitly heuristic, not a finite-sample energy certificate
or deployable stopping rule.

H4 exits without sampling because its 3.019 mHa exact bank bias already exceeds the
target. On BeH2 the confirmed assigned/pooled passing endpoints are `4096/1024` at
`k=1`, `16384/4096` at `k=2`, `4096/16384` at `k=4`, and `16384/4096` at `k=8`.
All 3,500 confirmatory solves succeed. Device-card costs are computed only from the
smallest confirmed passing endpoints. The fidelity layer remains the same
illustrative `F^-2` surrogate, not a device-noise simulation.

**Three of the eight crossings are not resolved by this experiment**, and the record
says so rather than reporting them as settled counts. Each arm stores the distance
from the target for both deciding endpoints — the smallest confirmed pass, which sets
the reported count, and the largest confirmed failure, which sets that the count is
not smaller — and flags the crossing when either sits within ±10% of 1.6 mHa:

| arm | reported | passing margin | failing margin | marginal side |
|---|---:|---:|---:|---|
| `k=1` assigned | 4096 | −4.6% | +124.8% | passing |
| `k=4` assigned | 4096 | −1.8% | +280.0% | passing |
| `k=4` pooled | 16384 | −72.3% | +6.3% | failing |

The band is measured, not chosen: rebuilding this record under numpy 2.5.2 rather
than the 2.4.6 above moved the `k=4` assigned upper bound at 4096 shots from 1.5705
to 1.6054 mHa — 2.2% of the target, and across it, changing that arm's reported
count from 4096 to 16384. Nothing was wrong with either run. The endpoint deciding
that arm sits on the target, so which side it lands on is a property of the build
environment rather than of the protocol, and `±10%` is roughly four times the
observed sensitivity. `k=4` pooled shows the failing side matters equally: its
passing side is a comfortable −72.3% while its failing side sits at +6.3%, one
environment away from moving 16384 down to 4096 as well.

Applied to both environments the flag names the same three arms even where the
reported count differs, so it is stable exactly where the count is not. Read a
flagged arm as a region rather than an integer; §6.7's `k*` regions are the
downstream consumer of that distinction.

`check_docs.py` verifies the documented commands. The optional
`--require-test-count` audit checks the installed extras and reports the current
collection total. Ordinary CI does not collect twice to enforce a rolling
pass/skip number: the full pytest run is the authority.

The core package imports with numpy alone; without SciPy the optimizer
falls back to pure-Python Adam (numerically equivalent results at looser
tolerance — the committed artifacts were produced with SciPy's L-BFGS-B).

R8 keeps dense matrices as a small-system oracle rather than an execution
representation. The diagnostic below compares the packed Pauli matvec against
dense BLAS and dense `einsum`; both dense variants intentionally share the same
`O(4^n)` operator allocation so the timing cannot hide that memory cost:

```bash
python benchmarks/compare_pauli_action.py --n 6 8 --terms 64 --repeats 7
```

R7 performance work starts from a deterministic diagnostic rather than an
optimization guess. This profiles cold packed-word multiplication and element
construction, cold QWC grouping, repeated projected solves, sector and R8
full-space matrix-free matvecs, bootstrap re-solves, and the storage implied by
100-vector full-reorthogonalization Krylov bases:

```bash
python benchmarks/profile_hotpaths.py --repeats 5 --bootstrap-replicates 30 --sites 6
```

The script prints JSON to stdout and deliberately writes no reference artifact;
wall-clock profiles are machine-dependent diagnostics, not scientific records.

## Continuous integration

The declared [molecular interval coverage study](docs/restart/MOLECULAR_INTERVAL_COVERAGE.md)
uses the already frozen LiH/H4 molecular cases at two fixed shot budgets.
See `benchmarks/run_molecular_interval_coverage.py` and
`benchmarks/check_molecular_interval_coverage.py`; the protocol records the
execution and replay commands. The molecular coverage full run is never a PR gate.

The [adaptive molecular stopping study](docs/restart/MOLECULAR_ADAPTIVE_STOP.md)
uses the same banks and tests finite-schedule stopping on fresh seeds. See
`benchmarks/run_molecular_adaptive_stop.py` and
`benchmarks/check_molecular_adaptive_stop.py` for reproduction and short checks;
the full acquisition and bootstrap run is not a PR gate.

The [stretched molecular rank-instability stress study](docs/restart/STRETCHED_MOLECULAR_STOP.md)
uses larger frozen-core LiH/BeH2 banks with an intentionally weak overlap mode.
See `benchmarks/run_stretched_molecular_stop.py` and
`benchmarks/check_stretched_molecular_stop.py`; only the short structural
checker runs in regular CI.

The [rank-aware stopping comparison](docs/restart/RANK_AWARE_STOP.md) tests
the opt-in full-rank margin and bootstrap-width guards against SE-only and
fixed-budget policies. See `benchmarks/run_rank_aware_stop.py` and
`benchmarks/check_rank_aware_stop.py` for the frozen execution and cheap
history/ledger check. Routine CI does not rerun the bootstrap campaign.

For new independent fixed-bank precision acquisitions use the public
`acquire_ritz_precision` entry point. Its default rank-aware policy incurs
no bootstrap draws; opt into the tighter interval guard with both a width
target and a resampling budget. The examples are small and need no chemistry
extras:

```bash
python examples/acase_precision_acquisition.py
python examples/acase_precision_acquisition.py --bootstrap-half-width 0.02 --bootstrap-replicates 64
```

For density-free sampled execution, see the [unified sampled precision
workflow](docs/restart/UNIFIED_WORKFLOW.md). Its fast regression tests replay
identical compiled joint histograms through the same controller and check
physical costs, failure receipts and bootstrap accounting. The optional
molecular smoke reuses existing FCIDUMPs and does not run in routine CI:

```bash
python -m pytest -q tests/test_sampled_precision.py
OPENBLAS_NUM_THREADS=1 python examples/sampled_precision_molecules.py
OPENBLAS_NUM_THREADS=1 python examples/sampled_precision_molecules.py --stretched
```

For variance-first, Ritz-weighted, and GALIC noise-gated measurement planning
on top of the NumPy-only `graph_state` default compiler (see the [weighted
measurement guide](docs/restart/WEIGHTED_MEASUREMENT.md)), run the focused
regression suite and illustrative H4/BeH2/TFIM4 script (no Stim or SciPy
required):

```bash
python -m pytest -q tests/test_weighted_measurement_planning.py
python examples/measurement_planning_upgrade.py
```

The [preregistered weighted measurement and adaptive precision study](docs/restart/WEIGHTED_PRECISION.md)
combines weighted $k$-commuting grouping, paid-pilot Ritz replanning, and
GALIC-style gate-level noisy readout validation (`benchmarks/noisy_readout_sim.py`)
under the density-free `sampled_precision` controller. Executed at the frozen
declaration commit `73e48cc6f9fce7d0d0a568f5edf88ae441816423` under the pinned
stack (`python 3.12.14`, `numpy 2.5.2`, `scipy 1.18.0`, single-threaded BLAS),
the committed record `docs/restart/weighted_precision_results.json.gz` retains
all 1,408 acquisitions (3,144,593,750 shots; 0 failures; 4 `beh2_8q`
`si_fc_width` exhaustions). See `benchmarks/run_weighted_precision.py` and
`benchmarks/check_weighted_precision.py`; routine CI audits history, manifests,
all 36 independent Part B noisy anchors, and all 1,408 rows:

```bash
python benchmarks/check_weighted_precision.py --verify-history
python benchmarks/check_weighted_precision.py --report --spot-replay --full-anchor --verify-history
python -m pytest -q tests/test_noisy_readout_sim.py tests/test_weighted_precision.py
```

`.github/workflows/ci.yml` runs on every pull request and on every push to
`main`. Each value gate builds its environment out of the record it verifies
rather than out of a hand-written pin:

```bash
python benchmarks/check_record_environment.py \
    --record protocol_cost.json --python       # -> 3.12
python benchmarks/check_record_environment.py \
    --record protocol_cost.json --constraints  # -> numpy==2.5.2, ...
python benchmarks/check_record_environment.py  # global consistency check
```

The first two read one named provenance block and emit its interpreter and a pip
constraints file; the composite action installs `test`, `research`, and
`stim` against that exact stamp. Every matrix row names its own reference
record. Omitting `--record` retains the stronger all-record consistency check,
which is also a manual `environment-consistency` job. Selecting a record is not
a majority vote and does not certify the other records; it lets independent
value gates run under the environments their own evidence declares while a
cross-record migration is pending.

Disagreement is a failure, not something to resolve by majority: if one record
was rebuilt under a newer NumPy than its siblings, no single environment
reproduces all of them, and the odd one out has to be rebuilt rather than
pinned to. That case is not hypothetical — it is how `exact_shot_search.json`
came to be committed under `numpy 2.5.2` while the other eight records were
built under `2.4.6`, which read as scientific drift for as long as the versions
were treated as metadata.

A gate can only report a split after it is committed, so the same contract is
enforced where a split starts. `stamp_record` refuses to stamp a record under
an interpreter or library version that no committed record declares, and every
producer stamps:

```text
UndeclaredEnvironment: this environment produces records nothing else in the
repository can reproduce:
  numpy 2.4.6 is declared by no committed record; they were built under
  2.5.2 (clifford_hierarchy_beh2.json, clifford_hierarchy_h4.json, ...)
```

Membership, not agreement, is what it tests, so a repository already split can
still be repaired: a rebuild runs under one of the versions in the split, and
demanding agreement would refuse the only run that ends it. What it refuses is
a *third* environment, which is how a split starts. The committed set is
surveyed once per process, so a producer writing ten thousand JSONL rows pays
for one directory read. Outside a checkout — an installed wheel — there are no
committed records to disagree with and the guard stands down.

Migrating the whole set is the one legitimate way to introduce a version no
record declares yet, and it is spelled out rather than inferred:

```bash
CLIFFORD_QC_ALLOW_ENVIRONMENT_MIGRATION=1 \
    python benchmarks/run_protocol_cost.py --workers 4
```

That authorizes one run. It does not migrate the set — the records left behind
still declare the old stack, and `check_record_environment.py` keeps failing
until every one of them is rebuilt.

### What the survey covers, and what it is still owed

Both record shapes are surveyed. Reading only `*.json` was a silent
under-count rather than a policy: a JSONL record stamps its rows exactly as a
JSON record stamps its document, so one that had drifted off the agreed
environment was invisible to the gate *and* uncounted by the producer guard.
Every stamped row is read, because a bench that writes rows as it runs can
straddle a version change; a record contributes its name once however many rows
it has.

Closing that gap exposed one record, and it is named rather than excused.
`benchmarks/migrations/pending_environment_migration.json` lists
`acase_ladder.jsonl`, whose twenty `qsci` rows were produced on 2026-08-06
under Python 3.11 / NumPy 2.4.6 / SciPy 1.17.1 — before the migration in #69 —
while its other seventy-two rows predate execution stamping and claim nothing.
It is not rebuilt here because it is manuscript evidence rather than a
value-gated record: no `check_*.py` rebuilds it, `paper_dacase` and
`paper_acase` read it for figures and tables, and regenerating it
moves published inputs across all five families rather than only the stamped
rows. That is an authorship decision.

Each entry is anchored to its record's SHA-256, because the survey never opens
a file it is skipping: exempting a *name* would let the record be deleted,
corrupted, or re-stamped to any environment at all while the gate kept passing.
Absence, unreadability and drift are failures, and an entry carrying no digest
exempts nothing. Naming an outstanding record with `--record` is a failure too,
in every mode: it would otherwise survey to nothing and emit a constraints file
with no pins at all, which the composite action installs against and then
reports as a match.

A listed record is passed over by the default survey, so its declaration does
not set the pin and does not widen what the producer guard accepts — which is
the point of listing it. It stays readable, and the gate names it on stderr on
every run, reading the versions back out of the record itself: the manifest
says why a record is outstanding and never what it declares, since a version
written down twice is a version that can disagree with itself. Were the entry simply dropped
without a rebuild, `3.11` would become a version the committed set declares,
and a producer run under it would be authorized again by exactly the guard that
exists to refuse it. Deleting an entry is the last step of rebuilding its
record, never a way to quiet the report; losing the manifest exempts nothing,
since a manifest that cannot be read lists no records.

The shared [runner/artifact contract](docs/restart/RUNNER_ARTIFACTS.md) and
`benchmarks/ci_gates.json` now own the execution policy. All previous checker
commands, record-local environment pins and timeout allowances are retained.
The workflow selects commands from that registry instead of maintaining a
second list in YAML.
Restart verification uses the separate [recorded numerical replay contract](docs/restart/REPLAY_VERIFICATION.md):
all recorded scientific comparisons retain their original tolerances and exact
discrete checks; exact frozen-plan fingerprint differences are reported.
The original strict producer replay commands remain available unchanged.
The optional `execution-declaration` action input takes its exact Python,
NumPy, SciPy and thread contract directly from a frozen declaration for full-seed
replay. This preserves the cross-domain protocol's Python 3.12.14 / NumPy 2.3.5 /
SciPy 1.17.0 runtime while ordinary checker jobs retain their record-local pins.
The spin replay pins Python 3.12.14 and NumPy 2.5.2 directly from its published
record; unrecorded library versions are not presented as historical pins.

| job | when | contents |
| --- | --- | --- |
| `test` | every PR, main push, schedule and dispatch | full pytest/lint plus global environment, documentation, evidence and manuscript gates |
| `extras` | every PR, main push, schedule and dispatch | minimum-Python NumPy-only and full bridge/chemistry test suites |
| `compatibility` | schedule and dispatch | full advertised Python-version matrix with research/stabilizer extras |
| `records` | every PR, main push, schedule and dispatch | all structural/report checks in bounded, pinned-environment batches; affected spin replays run separately; full cross-domain molecular replay runs only on schedule or explicit dispatch; dispatch additionally runs legacy sampled instruments |

Sunday 09:17 Asia/Jakarta runs deterministic and restart full-seed verification.
Every structural batch retains the sum of its constituent command timeout
allowances (plus setup/upload headroom); distinct execution declarations and
sampled replays retain independent jobs and receipts.
The planner balances structural batches with the committed runtime profile
(`benchmarks/ci_runtime_profile.json`), keeping the original job-count and
timeout caps. Measured runtimes are scheduling hints, never evidence criteria.
The legacy sampled instruments remain **manual-dispatch only**, preserving
R3d's frozen reporting contract. The planner reports affected manual work
separately. Tests, examples, documents and PHASE_STATUS updates do not trigger
multi-hour sampled rebuilds. All deterministic checks still run on every PR,
so an incomplete import/literal-path graph cannot defer failures to main.
Environment records and live literal byte bindings are explicit replay inputs.

Push and dispatch runs have unique concurrency identities; later main pushes
cannot cancel or displace earlier obligations. Only superseded PR runs may be
cancelled. The runner reserves three minutes from the actual remaining job
budget for cleanup/upload, handles SIGTERM/SIGINT by stopping detached workers,
and writes failure summaries for interruptions, input drift and budget blocks.
Artifact uploads use `always()` and retain receipts/logs for 14 days. Per-gate
log limits are declared in the registry (16 MiB deterministic, 64 MiB sampled).
Input digests are computed once and refreshed only after filesystem changes.
Maintenance metadata parsing/publication shares `metadata_io`; frozen campaign
serializers and source snapshots retain their historical contracts.

A PR changing legacy sampled producers, declarations or evidence must name an
explicit dispatch against its exact head before merge. The spin replay still
runs automatically for affected changes. The expensive full cross-domain
replay is deferred to weekly verification or explicit dispatch; the planner
reports it when affected, and the short independent cross-domain checker
remains mandatory on every PR/main push. Changes to the molecular campaign's
scientific sources, declaration or evidence should be verified by full replay
against the exact proposed head before merge. Each replay uses existing
evidence; the workflow never invokes a new campaign's `--execute`.

```bash
python -m benchmarks.ci_gates --plan --event workflow_dispatch
python -m benchmarks.ci_gates --gate check_sampled_ratio --output .ci-receipts/sampled
python -m pytest tests/test_experiment_runner.py tests/test_ci_gates.py
```

### The python 3.12 / numpy 2.5.2 / scipy 1.18.0 migration

The earlier migration rebuilt every record that existed at the time on this stack.
`priceability_screen.json` (PR #72) and `r3b_margin_stop_probe.json` (PR #73)
were then produced under Python 3.11 / NumPy 2.4.6 / SciPy 1.17.1 — the stack
this repository used *before* the migration, and the default of the containers
the runs happened in — so the repository became split again and the default
all-record check correctly failed. Nothing chose the older libraries: NumPy
2.5.2 and SciPy 1.18.0 both require Python >= 3.12, so an interpreter one minor
version back resolves the newest releases that still support it. Those two
records have now been genuinely rebuilt rather than relabelled, so the global
check is green again. SciPy 1.18.0 remains the accepted target; moving to 1.18.1
is out of scope. No pin is chosen by majority: record-local jobs read one named
stamp, while the global check refuses any split.

The repair is itself gated:

```bash
python benchmarks/check_r3_environment_migration.py
python benchmarks/check_record_environment.py
```

`benchmarks/migrations/r3_environment_3_12.json` binds the old and new SHA-256
and Git-blob identities, the frozen configs, the exact source `main` commit and
the target environment. The R3c config remains byte-for-byte unchanged. Its
historical rationale therefore still names the 3.11 draw (30 resolved, 10
confirmation failures), while the live target-environment R3b record reports
29 resolved and 11 confirmation failures. Both reject the bank, both have zero
grid-fit failures and one ceiling cell, and neither authorizes a full run.

A repeat is what the producer guard above now prevents: run under an
undeclared interpreter today and the run refuses to stamp, naming the versions
the committed records were built under, instead of writing a twelfth record
that reproduces beside none of them.

What moved in the earlier whole-set migration is worth stating precisely,
because the two halves behave
differently and a reader comparing figures across this boundary needs to know
which half they are looking at.

**Nothing this project publishes moved.** All thirty `k*` regions in
`protocol_cost.json` are identical and none moved. All sixteen confirmed
shot-to-target crossings in `exact_shot_search.json` are identical — every
`confirmed_passing_effective_shots_per_setting`, every `confirmed_failing`,
every environment-marginal flag. Every resource count is identical: `W`,
setting counts on all twenty-five mapping-axis arms, group counts, basis sizes,
retained selections. Both negative verdicts stand — QR3 still abstains at the
exact tier, and the LiH candidate is still
`rejected_unresolved_at_frozen_grid`. The two `clifford_hierarchy_*.json`
records preserve their scientific payload but carry regenerated provenance;
`protocol_axis.json` preserves its discrete decisions and resource counts while
small floating diagnostics move in the last bits. None of those three files is
byte-identical.

**The replica statistics underneath them did move.**
`numpy.random.Generator` carries no cross-version bit-stream guarantee (NEP 19
froze `RandomState` for exactly this purpose), so the draws differ, a few
replicas out of two hundred land on a different selected rank, and the
aggregates follow. In `exact_shot_search.json` that is 489 floats and nine
`below_exact_count` integers, moving the millihartree statistics by roughly one
to three percent. In `finite_shot_rethink.json` it is eleven integers and 103
floats, including a 423 mHa move in the `pooled_ridge` arm — an arm that record
exists to characterise as a catastrophic failure mode, so the size of that move
is a property of the arm and not of the migration. The QR3b preflight moved one
cell from resolved to unresolved, 19 to 18, which reinforces its rejection
rather than threatening it.

So: **a bias, an RMSE or a percentile read from a pre-migration record is not
comparable with the same field read after it. A crossing, a `k*`, a setting
count or a verdict is.** The distributional statistics describe a different
draw; the decisions taken on them are the same decisions.

The exact-arithmetic records confirm the split from the other side. No integer
moved in any of them, and the largest float movements are last-bit: 8.0e-15 Ha
(8.0e-12 mHa) on `matched_h4`'s `error_hartree` and 7.0e-6 microseconds on a
`fixed_shot_time_us` of 1.0e9. Those two are the reason
`CROSS_MACHINE_ATOL`/`_RTOL` needs both legs — the first clears only on the
absolute one, the second only on the relative one, and they are seventeen
orders of magnitude apart.

One dependency the migration exposed is now fixed. For BeH2,
`configs/mapping_axis.json` pins `selection_payload_sha256`, the digest of a
canonical selection payload containing the record schema, system, selected
labels, selected ground energy, and bank provenance. Regenerated top-level
provenance therefore does not invalidate an unchanged bank, while a changed
selection does. The `h4` row continues to hash its selected ladder row.

### What a record gate can and cannot reproduce

The gates compare a committed record against one rebuilt on the spot, and those
two numbers come from different machines. That distinction is the whole of the
tolerance story, and it was worth measuring rather than assuming.

*Within one machine these records are bit-exact.* Rebuilding
`finite_shot_rethink.json` and diffing every compared field against the
committed one gives a worst drift of exactly `0.0` — no differing field at all
— and it stays `0.0` at `OMP_NUM_THREADS=1` and `=4` alike. So the position
these checkers have always taken, that widening is the wrong response because
nothing here is noisy in the run-to-run sense, is correct and is not being
retreated from.

*Across machines they are not.* On `main`, the same gates drift by `3.4e-12` to
`1.0e-11` absolute and up to `9.8e-11` relative, on millihartree quantities of
order `0.07` to `2.6`. OpenBLAS selects its kernels by instruction set as well
as by thread count, so a runner with a different CPU sums a reduction in a
different order. Part of that is closable and now is: `ci.yml` pins
`OMP_NUM_THREADS=1`, because the same `eigvalsh` call returns four distinct
last bits across thread counts 1–4 — deterministically within each, spread
`4.5e-15`, and only on the 256-dimension arms, since the 64-dimension `+2q`
arms sit below the threading threshold. The instruction-set half is not
closable from a workflow.

So a committed-versus-rebuilt comparison is a cross-machine comparison, and
`clifford_qc.reproducibility.CROSS_MACHINE_ATOL` / `_RTOL` is the floor it has
to clear: `1e-9`, an order above the worst observed drift. On the measured
energy-difference fields of order `0.07` to `2.6` mHa, a change of `1e-8` mHa
still fails the gate and the floor remains nine orders below the 1.6 mHa target.
Fixed numerical contracts do not inherit that blanket allowance: their checkers
use exact path or key overrides, including the finite-shot overlap threshold and
the QR3b invariant tolerances. Before this floor existed the cross-machine
comparisons ran at `1e-12` — inside their own noise — which is why three gates
were red on `main` across five merges and why `check_exact_shot_search` once
went red and then green on inputs that had provably not changed.

Re-derivations keep the tight comparison, because they cross no machine
boundary: `check_protocol_cost.py` recomputes its verdicts from the record's
own contents at `atol=0.0`, and `check_mapping_axis.py` recomputes the QR3
summary at `1e-12`. Both run in the process that holds the record.

`check_summaries.py` is deliberately not a gate yet: five `*_summary` pairs
declared by configs have no committed JSONL, so it fails on `main` today for
reasons that predate the workflow. `paper/check_manuscript.py` and
`paper_acase/check_manuscript.py` stay out for the reason given
above — they need a REVTeX installation.

`paper_architecture/check_manuscript.py` does run in CI, because it needs
neither REVTeX nor a plotting stack: it reads the manuscript as text, the
committed records as JSON, and the source tree as a census. That last part is
why it is worth a CI step rather than a release step. The architecture tables
in that paper describe the package itself, and no experiment rebuilds them, so
a module added without a layer assignment or a `check_*.py` added without a
declared gate class would otherwise age the paper silently. It fails the build
instead.

## Spin-model matrices (Phase 3)

```bash
# 30-seed development matrix (TFIM n=4 + random-field Ising n=4, 7 methods)
python benchmarks/run_benchmark.py --config benchmarks/configs/spin_small.json \
    --out benchmarks/reference_results/spin_small.jsonl
python benchmarks/summarize.py benchmarks/reference_results/spin_small.jsonl \
    --csv benchmarks/reference_results/spin_small_summary.csv \
    > benchmarks/reference_results/spin_small_summary.md

# 100-seed headline matrix (TFIM h-sweep, periodic TFIM, random Ising; n=4)
python benchmarks/run_benchmark.py --config benchmarks/configs/spin_headline_n4.json \
    --out benchmarks/reference_results/spin_headline_n4.jsonl
python benchmarks/summarize.py benchmarks/reference_results/spin_headline_n4.jsonl \
    --csv benchmarks/reference_results/spin_headline_n4_summary.csv \
    > benchmarks/reference_results/spin_headline_n4_summary.md

# 20-seed exploratory matrix at n=6 (TFIM, random Ising, XXZ)
python benchmarks/run_benchmark.py --config benchmarks/configs/spin_n6.json \
    --out benchmarks/reference_results/spin_n6.jsonl
python benchmarks/summarize.py benchmarks/reference_results/spin_n6.jsonl \
    --csv benchmarks/reference_results/spin_n6_summary.csv \
    > benchmarks/reference_results/spin_n6_summary.md
```

Long sweeps shard across k workers: run k processes with
`--shard 0/k … --shard k-1/k`, each with its own `--out`, and concatenate
the JSONL files (the committed 100-seed matrix used 4 shards; row order
differs between shardings but content does not). Approximate costs: one
noisy run is ~3.5 s at n=4 and ~5 min at n=6 on one laptop-class core;
n ≥ 8 sweeps need dedicated hardware.

## Stabilizer seeding go/no-go (Phase 4, `stim` extra)

```bash
python benchmarks/run_stabilizer_seeding.py \
    --out benchmarks/reference_results/stabilizer_seeding.jsonl
```

## Chemistry (Phase 5, `chemistry` extra)

```bash
python benchmarks/run_chemistry.py --seeds 3 \
    --out benchmarks/reference_results/chemistry.jsonl
```

PySCF computes SCF/FCI on the fly (no cached integrals), so the last
decimals of its energies differ across platforms. Those differences do not
move the reported energies, but they used to move the *selection*: the H4
pool is degenerate by symmetry, and a perturbation of ~1e-11 was enough to
hand an exactly tied step to a different operator. Two runs at four BLAS
threads on one machine exchanged nine of twelve labels that way.

The selector now resolves the argmax over a relative tolerance and takes the
lowest-indexed member of the tied class — the choice exact arithmetic would
have made — so tied selections no longer depend on reduction order, thread
count, or BLAS vendor. On well-separated candidates it is plain `max`.

The expensive exact-gradient H4 row can be reproduced independently without
rerunning the complete chemistry matrix:

```bash
python benchmarks/reproduce_exact_h4.py \
    --out reproductions/h4_exact.jsonl \
    --trajectory-out reproductions/h4_exact_trajectory.json \
    --with-reference
```

`--threads` pins the BLAS thread count before NumPy loads (default 1, which
is no slower here since the trajectory is dominated by the multivector
kernel rather than by BLAS).

`--with-reference` runs the trajectory a second time in the same process and
embeds the agreement between the two runs as `reference_comparison`, which is
what backs the reproducibility statement in the paper. It doubles the wall
time, and is how the committed
`benchmarks/reference_results/h4_exact_trajectory.json` was produced.

To run that row alongside the 200-seed certification calibration, use the
watcher. It keeps independent logs and outputs, records the environment in a
manifest, and atomically refreshes `status.json` until it writes a `DONE` or
`FAILED` marker:

```bash
python benchmarks/watch_reproduction.py \
    --run-dir reproductions/h4-certification
```

Write these long-running reproductions outside `benchmarks/reference_results/`
unless intentionally regenerating committed artifacts.

## Effective-Hamiltonian end-to-end showcase (numpy only)

The smallest complete materials-facing path uses the synthetic, canonical
two-site record in `examples/data/wannier_hubbard_dimer.json`:

```bash
python examples/acase_effective_model.py
```

This is an integration benchmark, not a DFT result. It validates the boundary
an upstream Wannier/embedding workflow would use:

```text
Hermitian one-body matrix + onsite U + explicit reference sector
    -> Jordan-Wigner Hamiltonian -> DA-CASE
    -> energy + state coefficients + correlations + Lehmann response
```

Expected invariants (minor last-digit formatting may vary):

- sector exact and adaptive DA-CASE energies both `-0.828427125 eV`;
- absolute energy mismatch below `1e-12 eV`;
- complete response basis `M=4`, rank `4`, `kappa(S)=1`;
- singlet diagnostic `<S^2>` below `1e-12`;
- staggered-spin line at `0.828427125 eV` with weight `0.853553391`.

The program accepts another record as its sole argument. The schema is
`clifford_qc.effective_hamiltonian.v1`; spin orbitals are interleaved
(`2*site=up`, `2*site+1=down`), and complex one-body entries are `[real, imag]`.

## Orbital-basis cost sweep (numpy only)

Every fermionic cost this repository quotes is a site-basis number, and the
site basis is a choice. The single-particle rotation `b_p = sum_i W_pi a_i`
with `W W^T = 1` leaves the spectrum exactly invariant and changes all three
reported currencies:

```bash
python benchmarks/run_orbital_basis.py \
    --out benchmarks/reference_results/orbital_basis.json
```

Roughly four minutes at the default 8-site ring, `U = 4t`, half filling,
periodic. Invariance is asserted rather than reported: every basis must
reproduce the site-basis ground energy to `1e-8` or the script raises and no
record is written, so a subtly wrong rotation cannot produce an attractive cost
table for the wrong Hamiltonian.

Expected invariants of the committed record:

- ground energy `-20.603526300` in all seven bases (site, momentum, db1–db4,
  non-interacting natural orbitals);
- Pauli-word count spanning `41` (site) to `3833` (db4) — a factor of 93 at
  identical physics;
- determinants for `1.6e-3` accuracy spanning `906` (momentum) to `4310` (db1)
  out of a `4900`-determinant sector;
- adjacent-mode Givens counts `0` (site) to `28`.

The disorder arm is the reason no basis can be standardised on. Averaged over
three seeds of uniform diagonal disorder, the most compact basis changes with
disorder strength: momentum at `W = 0` (906 determinants against the site
basis's 3658), the site basis by `W = 6`, and natural orbitals at `W = 12`
(956 against momentum's 3692). Wavelets (db2) are never competitive on either
axis, which is the negative result the sweep exists to record.

Parameters are predeclared at the top of the script (`CHEMICAL_ACCURACY`,
`INVARIANCE_TOL`, `DEFAULT_SITES`, `DEFAULT_U`, `DEFAULT_DISORDER`,
`DEFAULT_DISORDER_SEEDS`); `--sites`, `--interaction`, `--disorder`,
`--disorder-seeds`, and `--accuracy` override them for exploration, and a
`--sites 4` run finishes in a second.

## Configuration-space Haar packet tier (research benchmark)

The negative orbital-basis result above does not test a change of basis among
virtual DA-CASE configurations.  This separate benchmark orders every
non-reference determinant in the fixed `(N, S_z)` sector by excitation rank,
doublon count, charge pattern, and spin pattern; constructs an orthogonal
finite tree-Haar basis over that order; keeps only details with `S_A <= 16`;
and offers those details only during the first `M=20` directions before
handing the retained basis to the ordinary level-4 pool:

```bash
python benchmarks/run_configuration_packets.py \
    --out benchmarks/reference_results/configuration_packets.json
```

The declared selector cost exponent is `gamma=0.5`; both arms use it.  On the
open-boundary `2x2`, `U=4t`, half-filled Hubbard cluster, the committed record
has 35 non-reference determinant leaves and an actual packet-state overlap
residual `max|S-I| = 4.44e-16`.  The comparison is:

| Arm | `M` | energy error (Ha) | `W` | `S_A` | `S_H` |
| --- | ---: | ---: | ---: | ---: | ---: |
| level 4, coarse | 20 | 0.288203 | 9919 | 8 | 768 |
| level 4 + packets, coarse | 20 | 0.253170 | 6245 | 9 | 1224 |
| level 4, converged | 28 | 0 | 14762 | 8 | 1152 |
| packets then level 4, converged | 27 | 0 | 9869 | 9 | 1224 |

The staged arm reaches the same exact sector energy with 33.1% fewer projected
Pauli words and one fewer direction.  The tradeoff is explicit: its largest
projected element is wider and `kappa(S)=12.47` instead of 1.  This is one
exact-arithmetic finite-instance result, not a convergence theorem or a
default basis policy; the packet tier remains opt-in and small-sector only.

## FCIDUMP H4 CAS(4e,4o) benchmark (numpy only)

The larger active-space rung starts from the immutable interchange artifact
`benchmarks/data/h4_sto3g_r0.9.FCIDUMP`, not from an SCF calculation rerun
during the benchmark:

```bash
python benchmarks/run_fcidump_h4.py \
    --out reproductions/fcidump_h4.json
```

The source digest and generation metadata are in the adjacent provenance JSON.
The committed reference record is
`benchmarks/reference_results/fcidump_h4.json`. Expected results:

- 4 electrons in 4 spatial orbitals, 8 qubits, sector dimension 36;
- 185 mapped Pauli terms;
- sector exact `E0 = -2.180316614324 Ha`;
- difference from the external PySCF determinant-space FCI result below
  `1e-10 Ha`;
- adaptive DA-CASE at 8 additions: `M=9`, `W=7371`,
  error `3.018781 mHa`;
- complete singles/doubles coordinate space: `M=27`,
  error `0.765862 mHa` (chemical accuracy).

The adapter itself needs no chemistry extra. With that extra installed,
`tests/test_fcidump.py` additionally compares its 185 Pauli coefficients
against the independent OpenFermion/PySCF construction; CI does not install it,
so that comparison is a local step.
FCIDUMP orbital signs are a gauge; the committed digest fixes one gauge rather
than weakening coefficient tolerances.

### Varying the reference state

The adaptive arm above misses chemical accuracy at its declared DA-CASE budget.
This experiment asks whether changing the reference is sufficient to cross the
accuracy threshold without increasing that nine-vector subspace:

```bash
python benchmarks/run_warm_start.py \
    --out reproductions/warm_start_h4.json
python benchmarks/check_warm_start.py
```

Same FCIDUMP, same DA-CASE candidate pool, and same eight additions; `rho`
changes from the Hartree-Fock determinant to an ADAPT-VQE state. The ADAPT
stage is additional work, and the record includes its pool-gradient
evaluations, optimizer evaluations, and state-preparation rotor count.
Expected results
(`benchmarks/reference_results/warm_start_h4.json`):

- Hartree-Fock reference: `M=9`, error `3.019 mHa`, `kappa(S)=1`, `W=7371`;
- 2-operator ADAPT reference: `M=9`, error `0.342 mHa` (chemical accuracy),
  `kappa(S)=1.02`, `W=7510`, 319 active-pool gradient evaluations,
  15 optimizer evaluations, and 2 state-preparation rotors;
- the ADAPT state alone is `27.091 mHa`, an order of magnitude worse than the
  cold DA-CASE result it improves;
- deeper warm starts are better states and give worse subspaces: `0.612 mHa`
  at `k=4` and `0.768 mHa` at `k=6`.

This benchmark stays NumPy-only: the ADAPT pool is built from the odd-Y words
of the determinant excitations rather than through the OpenFermion-backed
`models.chemistry.excitation_pool`.

Selection and optimization are exact in this record. Therefore its zero
selection-shot count is an exact-simulation label, not an end-to-end hardware
resource estimate. The hybrid result holds the DA-CASE budget fixed; it does
not claim that the total ADAPT+DA-CASE cost equals the cold DA-CASE cost.

### Matched-contract cost comparison, including exact ADAPT-GCIM

Every arm on one H4 contract, with the sector, Hartree-Fock reference, operator
pool, eight-addition budget, and stopping rule held fixed:

```bash
python benchmarks/run_matched_h4.py \
    --out reproductions/matched_h4.json
python benchmarks/check_matched_h4.py
```

The checker uses the same exact-discrete/tolerant-float comparison as
`check_warm_start.py`, and for the same reason: every count reproduces exactly,
while the ADAPT and warm-started arms carry a parameter optimization whose last
bits depend on the runner's BLAS. A byte comparison of this record fails CI on
a `sector_weight` of `1.0` serialized as `0.9999999999999999`.

The record does not assign an exchange rate between a state preparation and a
Pauli word. A physical measurement shot prepares one state in one measurement
setting, while a QWC setting can return several compatible words. Expected
results
(`benchmarks/reference_results/matched_h4.json`):

- the exact workflow has 1 state-evaluation context for fixed-reference arms,
  8 or 16 distinct generating-function contexts for ADAPT-GCIM, and 90
  ADAPT-VQE selection/optimizer contexts. These are **not** physical
  preparation executions; physical preparations occur once per setting-shot;
- ADAPT-VQE's 2424-word selection union has 452 QWC settings and is paid on
  eight changing selection states, giving 3616 selection setting-evaluations.
  DA-CASE's fixed-reference selection banks contain 15783/14401 words but only
  1681/1672 QWC settings at determinant/word resolution, paid once. Under
  uniform `R` shots per setting the selection circuit/preparation counts are
  therefore `3616*R` versus `1681*R`/`1672*R`;
- weighting each ADAPT-VQE selection setting by adaptive-rotor depth gives
  12656 rotor-setting evaluations. Its 82 optimizer evaluations add a lower
  bound of `82*68 = 5576` Hamiltonian setting-evaluations for energy alone;
  physical gradient cost is deliberately unpriced because this exact
  benchmark specifies no hardware gradient protocol;
- ADAPT-GCIM uses the published cumulative-surrogate gradient, fixed
  `theta=pi/4`, no parameter optimization, and `M=2k`. The near-size arm
  (`k=4`, `M=8`) has `13.364 mHa` error, effective rank 6, and
  `kappa(S)=32.9`; the iteration-matched arm (`k=8`, `M=16`) has
  `10.674 mHa` error, rank 12, and `kappa(S)=1.09e3`. Both use the published
  exact overlap cutoff `1e-13` without DA-CASE's additional condition cap;
- those ADAPT-GCIM pencils require 36 Hamiltonian/28 off-diagonal overlap
  pairs and 136/120 pairs, respectively. They are transition measurements
  between separately prepared states, so the record deliberately does not
  mislabel them as DA-CASE's single-reference final `W`;
- ADAPT's final Hamiltonian has 185 words/68 QWC settings; DA-CASE's retained
  word-resolution bank has 2240 words/465 settings and its determinant bank
  has 7371 words/913 settings;
- DA-CASE at determinant resolution and at word resolution return the same
  energy to `4e-16 Ha`, the same `M=9` and `kappa(S)=1`, and the same subspace
  (all nine principal angles zero) at `W=7371` and `W=2240` respectively;
- the word pool is rejected outright under the declared leakage tolerance
  (every odd-Y word has operator leakage `sqrt(2)`), yet with the rule disabled
  the Ritz vector has sector weight 1 to machine precision.

The selection width is the whole element cache, including rows for candidates
that were then rejected; it is strictly larger than the retained `W` the
manuscript's ledger reports.

The warm-started arm appears twice. The first keeps the sector-mixed ADAPT
reference and the operator-global generator rule, and carries no
reference-conditioned certificate: with sector weight `0.999882` there is no
sharp `(N, S_z)` to condition on, and inference refuses rather than rounding an
average occupation into an undeclared convention. The second post-selects that
reference onto the declared sector, `rho -> P rho P / tr(P rho)`. That makes
the sector weight one by construction, so the cascade and the whole-span
certificate apply; it improves the arm from `0.342` to `0.199 mHa`, and the
`1/weight = 1.00012` retry factor is reported in the row's
`sector_post_selection` block rather than folded into any count. It applies to
the A-CASE stage's preparation executions only — every accepted shot there
needs `1/weight` attempts on average — and to no setting count, since
`selection_qwc_group_evaluations` and its rotor-weighted companion are
structural counts of distinct measurement settings rather than shots. The
prelude's ledger is unchanged, because its measurements preceded the
projection. The non-demolition `(N, S_z)` measurement circuit that would
realize `P rho P` without resolving the determinant is explicitly unpriced.

### Finite-shot allocation and overlap regularization

One fixed four-qubit TFIM projected bank, one physical shot budget, and a
`2 x 3` cross of acquisition policy against overlap-truncation rule:

```bash
python benchmarks/run_finite_shot_optimization.py \
    --out reproductions/finite_shot_optimization.json
python benchmarks/check_finite_shot_optimization.py
```

Expected results
(`benchmarks/reference_results/finite_shot_optimization.json`), at 200 replicas
of 104,000 physical setting-shots:

- covariance-aware allocation reduces the median summed projected-matrix
  variance from `272.46` to `84.75` (68.9%) and the exact-Ritz first-order
  variance by 19.9%. Against the fixed overlap cutoff this moves the median
  absolute error only from `4.49` to `4.44 mHa`, but cuts `>0.1 Ha` failures
  from `4/200` to `1/200`;
- the calibrated cutoff must be read **per mode**. Thresholding every mode at
  the worst mode's noise radius retains six or seven modes and never the exact
  rank eight, leaving median errors of `21.0`/`81.8 mHa`. Comparing each mode
  against its own radius recovers rank eight in `72/200` and `67/200` replicas
  and gives median errors of `10.5`/`8.7 mHa`;
- against the fixed cutoff at matched allocation, per-mode calibration trades a
  factor of two in median error for a `22x` RMSE reduction (`12.85` versus
  `285.41 mHa`), a maximum error of `39.4 mHa` rather than `4.03 Ha`, and no
  catastrophic replica. The calibrated arms carry an `8-10 mHa` upward bias
  that a truncated rank cannot avoid.

This is a fixed-bank Monte Carlo diagnostic with a data-derived rank rule. It
is not a coverage certificate, a hardware result, or an end-to-end advantage
claim.

### Finite-shot reconstruction and rank rule

The same bank, seed, and budget, with acquisition held at uniform and the two
*later* stages crossed instead: how a word mean is reconstructed from the
recorded histograms, and how the retained rank is chosen. See
[`PLAN.md` §5, Phase 4R](docs/plan/05a-phases-0-14.md#phase-4r--the-acquisition-stage-was-the-wrong-one-to-optimize) for the argument.

```bash
python benchmarks/run_finite_shot_rethink.py \
    --out reproductions/finite_shot_rethink.json
python benchmarks/check_finite_shot_rethink.py
```

Expected results (`benchmarks/reference_results/finite_shot_rethink.json`), at
200 replicas of 13,000 and 104,000 physical setting-shots. The `assigned`
`fixed` and `calibrated` arms at 104,000 shots reproduce the previous section's
`uniform` rows exactly, which is what makes the rest comparable to them:

- **pooling** reads each word from every QWC setting whose basis records it
  rather than from the one the partition assigned it to — the same circuits,
  shots, and histograms. On this bank a word is recorded by `3.72` settings on
  average. It moves the fixed-cutoff arm from `4.49`/`1786.21 mHa`
  median/RMSE to `2.56`/`11.79`, and the per-mode calibrated arm from
  `10.45`/`13.19` to `2.56`/`5.06`, with exact-rank recovery rising from
  `72/200` to `195/200`. The published trade of median accuracy against tail
  control does not survive it;
- **`solve_selected_rank`** picks the rank minimizing `E_hat + 2*sigma_hat`
  instead of thresholding overlap modes against their own noise. Without
  pooling it gives `4.62 mHa` median and `7.78 mHa` RMSE with no catastrophic
  replica — the fixed rule's median with better than the calibrated rule's
  tail. At the eight-times smaller budget it is the best arm on both
  reconstructions (`10.11 mHa` median, `14.33 mHa` RMSE, `0/200` catastrophes
  pooled);
- **`overlap_ridge`** — smooth per-mode damping in place of truncation — is a
  recorded **negative** result: `50.08 mHa` median and `5743 mHa` RMSE against
  truncation's `2.56` and `5.06`, and no ridge scale between `1x` and `300x`
  the noise radius recovers. The damage is in the numerator, not the metric;
  damping a direction is not truncating it.

Same caveats as above, plus one more: `pooling='shots'` and
`solve_selected_rank` are both off by default, because every committed record
in this repository was produced under the single-assignment estimator and the
fixed cutoff.

This is an exact implementation of the published ADAPT-GCIM algorithm on the
matched local 26-excitation pool. It is not a reproduction of the original
paper's molecular curves, generalized pool, transpilation, or hardware shot
model.

### Krylov measurement width

The ladder leaves the Krylov arm's `W` blank because the tracked element route
is quadratic in the basis and the powers are dense. For `A_k = H^k` with
Hermitian `H` the union collapses to `H^0 ... H^(2m+1)`, which is linear:

```bash
python benchmarks/run_krylov_width.py \
    --out reproductions/krylov_width.json
```

Expected results (`benchmarks/reference_results/krylov_width.json`), at the
`1e-8` coefficient threshold the record reports:

- `h2` `W=24` and `lih` `W=64`, reproducing the ladder's own tracked counts;
- `h4_chain(r=0.9)` `W=4224` against DA-CASE's `7371`;
- `h2o_4e4o(scale=2.0)` `W=8192` against DA-CASE's `7783`, the one rung where
  the operator-generated basis is the narrower of the two;
- `kitaev` `W=140`, equal to DA-CASE, which there is a pruned Krylov basis.

The threshold matters: repeated multiplication accumulates round-off, so the
raw Krylov count on `h4_chain(r=0.9)` fluctuates near `8184` rather than
`4224`. Every threshold is applied independently to the same unpruned powers;
thresholded powers are never multiplied recursively, so the support sweep is
nested. The script then rebuilds the full overlap and Hamiltonian pencils at
each cutoff. A count is reportable only when effective rank matches and the
normalized pencil entries, Ritz energy, and condition number reproduce the
unpruned construction within the tolerances stored in the v2 record. At
`1e-8` all quoted rungs pass and the stored numerical differences are zero.
`tests/test_krylov_width.py` checks the collapse identity, nested sweep, and
certificate gate.

### Symmetry-adapted excitation pools

`docs/restart/SYMMETRY_POOLS.md` documents native spin-free closed-shell
singles/doubles and the explicit real-Abelian point-group filter. The bounded
exact audit compares the initial 2x2 screening cache and the complete candidate
bank; it measures no finite-shot saving and does not infer FCIDUMP irrep codes.

```bash
python -m pytest tests/test_symmetry_pools.py -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m benchmarks.benchmark_symmetry_pools \
    --orbital-irreps 0 1 0 1 --output work/symmetry-pools-h4.json
```

The default input is the committed four-spatial-orbital H4 FCIDUMP. Pass
`--fcidump` for another bounded input and omit `--orbital-irreps` to compare
spin adaptation alone; `--hamiltonian-atol` admits declared integral noise in
the Hamiltonian symmetry check. Both arms excite the model's own reference in
its recorded spin ordering. Every output binds the input, named implementation
sources (hashed before the package is imported) and fixed solver controls,
records Git/dirty-tree provenance, and refuses overwrite. `work/` is
gitignored, so earlier outputs there leave a later run's tree clean. Neither the audit nor the new pool rewrites a frozen record.

### Symmetry-shift control variates

`docs/restart/SYMMETRY_SHIFTS.md` documents certified sector-annihilating
shifts, their use as control variates on existing caches, and the
`control_variates` option of `acquire_ritz`. Its numbers are exploratory, not
a declared study.

```bash
python -m pytest tests/test_symmetry_shifts.py tests/test_acquisition.py -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python benchmarks/explore_control_variates.py --system tri --mode exact \
    --output work/control-variates/tri-exact.json
```

The document lists the command behind every table. `--mode caches` and
`--mode acquisition` take a seed root and a replica count; the eight-qubit
systems take about ten minutes to compile their per-setting outcome
distributions before the first shot. Outputs record named source digests, the
Git head and whether the tree was clean when the run started, and refuse to
overwrite.

### Declared interval-coverage study

`docs/restart/INTERVAL_COVERAGE.md` declared, before any evaluation seed was
drawn, how delta-method and grouped-bootstrap intervals on measured Ritz values
are tested against the exact subspace energy, and now reports the result. The
record is `docs/restart/interval_coverage_results.json.gz`. The producer
executed the declaration once, under the record environment; it refuses to
overwrite that record, so run it only with a different `--output`:

```bash
python benchmarks/run_interval_coverage.py --jobs 4 --output reproductions/interval_coverage.json.gz
python benchmarks/check_interval_coverage.py --verify-history
python benchmarks/check_interval_coverage.py --report
```

The checker verifies the record against the declaration and regenerates the
first declared replicas of every cell; `--full-replay` regenerates every row
and `--report` prints the tables the study document embeds.
`--verify-history` needs the published commit ancestry. The constrained-ratio
rows of the held-out bank are compared by seeds and shots only: its budget is
unattainable there, and how the search then ends differs between machines.

Both study checkers replay only while every bound source matches the record or
has its execution-time bytes packaged under
`benchmarks/provenance/execution_sources/<declaration commit>/`. To edit a bound
source, package its old bytes there in the same change; the tests fail otherwise.

### Bootstrap interval at the acquisition stop

`docs/restart/BOOTSTRAP_STOP.md` reports a fresh-seed check of a
grouped-bootstrap interval at the declared stopping look, under the criteria in
`docs/restart/bootstrap_stop_criteria.md`, and the development screen that
chose it. The records are `docs/restart/bootstrap_stop_results.json.gz` and
`docs/restart/bootstrap_stop_screen.json.gz`; the scripts that produced them
are packaged byte for byte under `benchmarks/provenance/bootstrap_stop/`.

```bash
python -m pytest tests/test_acquisition.py tests/test_bootstrap_stop.py -q
python benchmarks/check_bootstrap_stop.py --replay 1
python benchmarks/check_bootstrap_stop.py --report
```

The checker verifies both records, recomputes the arm-A verdict and the
tables the document embeds, and runs as the `check_bootstrap_stop` CI gate.
`--replay N` regenerates the first `N` replicas of every bank with the
committed producer and with `acquire_ritz(bootstrap_replicates=...)`; it is
skipped with a note under a NumPy or SciPy other than the record's, and
`--require-replay` makes that a failure. `--reported-intervals` reruns every
arm-A stop to compare the interval `acquire_ritz` itself reports:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python benchmarks/check_bootstrap_stop.py --reported-intervals --jobs 4
```

The producer refuses to overwrite a record; a full fresh run took 2 h 10 min on
four workers:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python benchmarks/run_bootstrap_stop.py --mode fresh --jobs 4 \
    --output reproductions/bootstrap_stop.json.gz
python benchmarks/check_bootstrap_stop.py --results reproductions/bootstrap_stop.json.gz
```

### Declared target-aware acquisition study

`docs/restart/TARGET_ACQUISITION.md` declared, before any evaluation seed was
drawn, how Ritz-targeted shot allocation is compared with uniform allocation at
matched error and how the interval reported by a predeclared stopping rule is
tested against the exact subspace energy, and now reports the result. The
record is `docs/restart/target_acquisition_results.json.gz`. The producer
executed the declaration once, under the record environment; it refuses to
overwrite that record, so run it only with a different `--output`:

```bash
python benchmarks/run_target_acquisition.py --jobs 4 --output reproductions/target_acquisition.json.gz
python benchmarks/check_target_acquisition.py --verify-history
python benchmarks/check_target_acquisition.py --report
```

The checker verifies the record against the declaration and the schedule, and
regenerates the first declared replicas of every system; `--full-replay`
regenerates every row and `--report` prints the tables the study document
embeds. `--verify-history` needs the published commit ancestry.

## Finite-shot nonlinear response uncertainty

```bash
python examples/acase_finite_shot_response.py
python paper_dacase/check_response_records.py
```

The example uses 25 shared QWC groups and 8,000 shots per group. A grouped
bootstrap resamples their joint histograms and reruns the entire response
pipeline. With the committed seeds it reports one staggered-spin line near
`0.829 eV`, weight near `0.854`, and `chi(0)` near `2.060 1/eV`.

The intervals are percentile diagnostics labelled `heuristic`:

- they are not finite-sample certificates;
- root-resolved output requires isolated ordered Ritz roots;
- thresholded-rank changes and root collisions are counted as failed replicas;
- at least 80% of replicas must remain usable by default;
- broadened-response bands are pointwise, not simultaneous.

`check_response_records.py` compares a fresh run against the committed records
in four tiers -- `contract` (seeds, budget, basis), `point` (exact spectrum,
conditioning, every point estimate), `census` (how many replicas survived), and
`intervals` (the percentile bands) -- and names the earliest failing tier. The
tiers exist because the bands are all conditional on the census: two fewer
surviving replicas move eight hundred band values, and a flat diff cannot
distinguish that from a changed pipeline.

Both records carry a per-replica fingerprint under
`bootstrap.replica_census`: one row per replica in draw order, holding its
outcome (`accepted`, `rank`, `root_collision`, `solver`), its effective rank,
the smallest eigenvalue of the normalized overlap, and — the field that
actually decides the gate — `rank_decision_margin` with the
`overlap_threshold` and `controlling_mode` it belongs to.

The margin is recorded rather than inferred from the eigenvalue because the
solver retains a mode when it clears *its own* cutoff,
`value > max(tau_s, rel_tau * lambda_max, lambda_max / max_condition,
noise_floor)`. With a calibrated per-mode floor that cutoff varies by mode, so
a positive smallest eigenvalue can still be dropped and no sign test on it is
correct in general. `rank_decision_margin` is the signed distance from its
cutoff of the mode sitting nearest one — the mode that flips the retained
count first — and `controlling_mode` indexes it in descending-eigenvalue
order. On these two fixed records the cutoff is the `tau_s` default `1e-10`,
so the margin and the eigenvalue nearly coincide; the record states the
cutoff so the reader does not have to assume that.

When two environments disagree on the census, the checker diffs every
fingerprint field — not just the outcome label — and names the replicas that
moved, including any index present on only one side:

```
census    FAIL  136/200 replicas accepted here against 137/200 committed (-1)
   replica 0: outcome accepted -> rank, rank_decision_margin +5.679515e-04 -> -5.679516e-06
```

A marginal flip and a pipeline that moved the margin wholesale are then
distinguishable at a glance, rather than appearing as a pair of totals.

The records were regenerated to add the fingerprint, which also closed a
standing environment gap: the ill-conditioned record had been committed at
`139/200` accepted replicas and reproduced at `137/200`, shifting every
percentile band by up to `5.2e-4` relative. That gap was environmental rather
than code drift — it reproduced identically at the records' own authoring
commit — and it was not last-bit numerical noise, since on the normalized
pencil the record thresholds, `float64` and `float128` agree to `2.0e-16`
across all 200 replicas while the replica nearest the boundary sits
`-9.03e-6` from it, some ten orders of magnitude clear. The committed records
now carry the `137/200` census, which is what the manuscript quotes, and each
record is stamped with the revision, dependency set, and BLAS/LAPACK build
that produced it, so a future recurrence names its own cause.

## DA-CASE validation ladder (Phase 7, `chemistry` extra)

```bash
python benchmarks/run_acase_ladder.py \
    --config benchmarks/configs/acase_ladder.json \
    --out benchmarks/reference_results/acase_ladder.jsonl
python benchmarks/summarize_ladder.py \
    benchmarks/reference_results/acase_ladder.jsonl \
    --csv benchmarks/reference_results/acase_ladder_summary.csv \
    > benchmarks/reference_results/acase_ladder_summary.md
```

One row per (rung, method) — not per seed — so this record has its own
summarizer. `summarize.py` understands the per-seed ADAPT schema and would
reject the ladder's rows; `check_summaries.py` maps the `acase_ladder` stem
to `summarize_ladder.py` explicitly rather than sniffing the schema.

`--rungs h2,lih_2e2o` restricts the run to named rungs, which is how to
regenerate one row of the record without rebuilding all of it. Rerunning a
subset writes a *partial* record, so the committed file must come from a full
run.

Four conventions in the record are choices, not defaults, and each is
recorded in the row that made it:

- **The error column is measured against the reference's own symmetry
  sector**, not against the global ground state. DA-CASE never leaves the
  sector its reference lives in, and a grand-canonical Hubbard cluster's
  global minimum sits at a different filling. Each row carries the `sector`
  it was scored in.
- **Both fixed arms take an even stride through their family**
  (`selection: stride`, shared by `qse` and `generator_coordinate` through
  `fixed_slice`), because the natural prefix is all singles and every single is
  Brillouin-dead on a Hartree–Fock reference: a prefix of eight reproduces the
  reference energy to machine precision and would report a non-adaptive
  subspace as worthless for a reason that is about the ordering.
  `selection: prefix` reproduces that degenerate arm. `krylov` records
  `selection: null` and keeps its consecutive powers — striding `H^k` builds a
  different, worse-conditioned space rather than a fairer sample of the same
  one.
- **The fermionic sector filter is dropped on models with no fermionic
  sector.** `sector_leakage` measures `||[A,N]||/||A||` and the same for
  `S_z`, and it sees a generator alone, so on the Kitaev cluster — one qubit
  per site, no Jordan–Wigner transformation, no particle number — it rejects
  every candidate and DA-CASE reports a basis of size one at the reference
  energy. That reads as a method failure and is a configuration error. Rows
  carry `leakage_filter` saying whether the tolerance was applied or dropped.
  On the fermionic rungs the excitation candidates conserve both symmetries
  exactly (leakage `0.0`), so the filter is a no-op there.
- **Wide generators fall back to the cyclic contraction.** The
  element-operator route is what makes `W` and `S_H` observable and it costs
  `O(|A_i| |H| |A_j|)` per pair; deep Krylov generators on eight qubits carry
  thousands of words each. Above `max_tracked_support` (512) the row is solved
  through the cheap route and sets `support_tracked: false` rather than
  reporting guessed support columns.

Certified DA-CASE runs on the eight-qubit rungs as `acase_certified_n8`, at
32 000 shots per group against the four-qubit rungs' 4 000. It needs the larger
budget: at 4 000 it abstains immediately on H₄, which is a correct certified
outcome rather than a failure, and the extra shots are nearly free because the
per-group sampling plan is built once and reused.

Getting there needed a fix in the measurement layer, and the first diagnosis of
it was wrong. The QWC partition *is* greedy and quadratic, but it is memoized on
the word set, and the certified loop's universe is the same index set at every
growth step — so it was computed once, not per step, and it was never the
binding cost. The binding cost was `computational_probabilities` at 11.4 s per
eight-qubit readout, called once per group per batch, which made a single batch
over H₄'s 1 689 groups take hours. A Z-basis readout only sees the diagonal
Pauli content of the state, and the outcome vector is the Walsh–Hadamard
transform of those coefficients, so it is `O(2^n n)` rather than `O(4^n)`. With
that plus a cached per-group sampling plan, a warm batch is 0.19 s.

`adapt_shot` still appears only on the four-qubit rungs; its cost is the ADAPT
pool sweep, not the sampler.

The Hubbard rungs carry a §4.2 **level-4** arm (`acase_level4`) beside a
matched levels-0-3 arm at the same budget (`acase_exact_m25`), so the
comparison is like-for-like. Level 4 adds the cluster's competing-order
configurations and their products with the excitation family; it is opt-in per
method (`"level4": true`) because it is the only quadratic family in the
hierarchy. Both arms set `leakage_tol` to null: the operator-level sector
filter rejects every configuration generator by construction (an `X`-string
does not commute with `N`), and the right test for a configuration is the
sector of the state it names, which `subspace.state_sector` reports.

Costs on one laptop-class core: the four-qubit rungs are seconds each, the
`h4_*` rungs a few minutes apiece, and `h2o_cas8e6o` (12 qubits) dominates the
total. The certified eight-qubit rows add roughly three minutes each.

## Phase 10--12 paper-level drivers

Four orchestration/replication runners sit above the primitive benchmarks
documented in the sections above:

- `benchmarks/run_phase10_hybrid.py` runs the Phase 10 QSCI x DA-CASE
  primary-system capability comparison.
- `benchmarks/run_packet_seed_ensemble.py` runs the Phase 11 coarse-to-fine
  packet seed ensemble; inference resamples whole seeds.
- `benchmarks/run_m7_seed_replication.py` replicates the sampling-dependent
  Phase 12 matched-budget `M=7` arms across seeds and packet orderings.
- `benchmarks/run_phase12_paper_b.py` assembles the integrated Paper B
  resource ledger and computes Pareto frontiers only within one evidence
  category.

Their QSCI defaults use the exact sector ground state as a validation oracle,
not an implementable state-preparation claim.  The Phase 10 and 12 H$_4$
systems built through PySCF require the `chemistry` extra; dependency-light
FCIDUMP rungs remain available for the matching checks.

## Preconditioned residual expansion

```bash
python benchmarks/run_preconditioned_expansion.py \
    --systems hubbard_2x2,hubbard_2x3,h4_equilibrium,h4_stretched,fcidump_h4_equilibrium \
    --total-directions 7 --seed 0 \
    --output benchmarks/results/preconditioned_expansion.json
```

`benchmarks/run_preconditioned_expansion.py` measures the corrected accuracy
hierarchy on the Phase 12 primary systems at a matched direction budget. It
writes `benchmarks/results/preconditioned_expansion.json` and refuses to write
at all if its invariants fail.

The determinant span certificate accumulates each generator's Pauli action,
orthonormalizes the resulting amplitude columns by SVD, and measures their
outside-sector weight. It uses the existing overlap-rank cutoff and leakage
tolerance. Subtracting an independently computed projected Gram matrix from a
sparse-product overlap matrix previously amplified discarded small terms into
false leakage for the H$_4$ equilibrium packet at `K=16` (issue #105).
`tests/test_preconditioned_expansion.py` runs the full default packet ladder
through the FCIDUMP producer and its write gate, without chemistry extras.

The arms answer different questions and must not be read as a single ranking:

- `orthogonal_residual` is a **regression arm, not a result**. Normalised Ritz
  residual expansion spans the Krylov space by construction — with
  `|Psi_m> = p_{m-1}(H)|psi>`, the residual `(H - E_m)|Psi_m>` lies in
  `K_{m+1}` and Galerkin orthogonality puts it perpendicular to `K_m` — so this
  arm exists only to confirm the span while holding `S = I`.
- `orthonormalized_power_krylov` is what that regression is gated against: the
  same monomial basis, SVD-orthonormalized before the solve. The gate is a
  fixed absolute energy tolerance (`REGRESSION_ENERGY_TOLERANCE = 1e-9`) plus a
  principal-angle span comparison (`REGRESSION_SPAN_TOLERANCE = 1e-7`), and it
  fires only when the two retained ranks match; the residual arm spanning
  *fewer* directions is a defect, spanning more just means the monomial basis
  went numerically rank-deficient first. A tolerance sized by the raw arm's
  `kappa(S)` would not be a test — on hubbard_2x3 that arm reaches
  `kappa(S) ~ 7e15`, which would admit an energy error of tens of hartree — so
  raw `power_krylov` is kept only as an ill-conditioned contrast and gates
  nothing.
- `davidson` is the principal method. The shift `mu` is swept over a declared
  grid, the whole curve is retained, and the selected value is the minimiser of
  the **projected** Ritz energy. That criterion is variational, so it never
  consults the exact ground energy, and the selection can be re-derived from
  the stored curve without rerunning the benchmark. The sweep's cost is
  reported as `selection_work` and folded into the arm's matvec count.
- `packet_davidson` is gated behind the word-cost preflight below and is only
  run for the `K` values that survive it.
- `matched_selected_ci` is a mandatory classical control at the same budget.
  Every accuracy statement is reported against it, because its repeated ties
  with A-CASE in the Phase 12 ledger mean the operator construction has not yet
  demonstrated greater energy compactness than classical determinant selection.
- `random` is the floor of that same family: the same number of determinants
  drawn uniformly from the arm's **own symmetry sector**, consulting the
  sampled set's size and nothing else. It does no selection work and answers
  the weaker question — does the arm beat *chance* at this budget — that has to
  be settled before beating `matched_selected_ci` means anything. Drawing from
  the whole Fock space instead would put most of the row's determinants in
  particle-number sectors the Hamiltonian never couples to the arm's subspace,
  and the margin over it would then report symmetry conservation rather than
  which configurations were found; over a `PauliLinearOperator` the arm
  therefore requires `n`. Its record reports `overlap_with_sample`, since a
  draw that happens to land on much of the sample explains a small advantage
  without any claim about the sampling, and `draw_sha256`, because
  `numpy.random.Generator` carries no cross-version bit-stream guarantee and a
  seed alone does not pin the draw.

The reference-policy audit runs `model.reference`, the lowest-diagonal
determinant, a fixed physics-informed determinant where the lattice admits one,
and a fixed-seed control. Budget-matched `L`-determinant reference blocks come
from the sample-independent classical selected-CI ranking and hold
`reference_block_size + M - 1` fixed across `L`. Best/worst-determinant and
ground-state-distilled references are reported **only** under
`oracle_diagnostics` with `evidence_category = "oracle_diagnostic"`.

The packet program prices **the basis each run actually retains**. The
expansion appends a different top-`K` correction at every iteration, so each
`K` is run first (matvecs only, which is the cheap part), and then every
realized packet direction is compiled as `A_new = sum_k c_k A_k` and priced
together, cross elements included. Pricing one probe packet and reusing its
number for a seven-step trajectory would describe a one-step benchmark that
this driver does not run.

Word counts live in explicitly scoped fields, never in a bare `W`:

- `determinant_baseline_W` — the matched determinant bank at the same `M`.
- `W_total` — the full universe of the retained packet bank. This is the only
  count that is like-for-like with an A-CASE row's `W`, and it is what the gate
  compares, against `benchmarks/results/phase12_paper_b_five_system.json`.
- `W_incremental` — what the packet directions add on top of the matched
  determinant bank. Never comparable to an A-CASE total.
- `pair_support_bound` — the no-cancellation union over the products, reported
  beside `cancellation_factor`.

`grouping_contexts` carries its own `scope` and covers the same whole packet
bank, so a group count and a word count in adjacent fields describe one
experiment rather than two. Pricing runs under an abort budget, so a `K`
headed for rejection is abandoned rather than completed, and QWC grouping is
paid for survivors only.

Two costs are gated rather than paid unconditionally, and both report the
reason instead of the number when they are skipped. The packet's sector
certificate is *structural* — every part carries the reference onto one sector
basis determinant, so the packet cannot leave the sector, which is a proof
costing `O(K)` — and that is what the invariant gate reads;
`subspace_sector_certificate` runs as a numeric cross-check only up to
`numeric_certificate_max_qubits = 8`, because it builds the explicit sector
projector and that is a small-`n` object by construction. QWC grouping is
skipped above `DEFAULT_GROUPING_WORD_LIMIT = 20000` words, since the greedy
partition is quadratic in the universe size.

Two claim boundaries travel with every record this driver writes. The Davidson
preconditioner is cheap **in the classical sector backend only**: it is not yet
a bounded-support measurable packet, so its rows are stamped `exact_simulation`
with `preconditioner_category = "classical_preconditioner"` and
`implementable = false`. And the committed H$_4$ warm-start rows establish
reference *sensitivity*, not a general reference-optimisation advantage — the
2/4/6-operator ordering there is a single system and remains unexplained, and
that record's sector-projected row leaves its QND projection circuit unpriced.

Costs on one laptop-class core: the four-qubit and eight-qubit sectors are
seconds to a few minutes; the 12-qubit `hubbard_2x3` word pricing dominates
the total.

## Warm-start replication

```bash
python benchmarks/run_warm_start_replication.py \
    --systems hubbard_2x2,hubbard_2x3,h4_equilibrium,h4_stretched \
    --additions 8 --operator-ladder 1,2,3,4,5,6,8 \
    --output benchmarks/results/warm_start_replication.json
```

`benchmarks/run_warm_start_replication.py` asks whether the warm-start anomaly
in `reference_results/warm_start_h4.json` — downstream A-CASE error getting
*worse* as the ADAPT reference gets *better* — is a property of A-CASE or a
property of one system. That committed trend is a single system, a single
budget, and three points, and it is the whole evidential basis for treating
reference optimisation as an accuracy lever, so it is worth replicating before
it is built on.

The driver runs cold and warm A-CASE across the five Phase 12 primary systems
over a denser operator ladder that contains the committed `(2, 4, 6)` rungs as
a subset. Three things make it a replication rather than another run:

- **A positive control.** The `fcidump_h4_equilibrium` rows must reproduce
  `reference_results/warm_start_h4.json` to 1e-6 mHa, cold row included. A
  failure blocks the record, because a replication whose control has drifted is
  measuring a different experiment. The committed rungs are also scored
  separately from the full ladder, so a denser sweep cannot dilute what the
  original three points said.
- **A rank statistic, not three numbers.** The claim is ordinal, so it is
  tested as one: Kendall's tau-b between the ADAPT reference error and the
  downstream A-CASE error. `tau < 0` is the anomaly. The tie correction
  matters — a flat downstream error must report *no* trend rather than a
  spurious ±1.
- **A mechanism diagnostic.** `subspace_capture` is
  `||P_span |psi_exact>||^2` over the retained span, which is what actually
  bounds the achievable Ritz error; `reference_capture` is the same quantity
  for the reference alone. If capture falls as the reference improves, the
  anomaly is a span problem rather than a conditioning or optimiser artifact —
  and conditioning is ruled out independently, since the committed rows all
  carry full effective rank at `kappa(S) ~ 1.02–1.06`.

Both capture diagnostics are computed matrix-free through `apply_pauli_sum`,
with purity *verified* rather than assumed; the dense
`subspace.reference.pure_statevector` route is a small-`n` oracle that costs
more than the benchmark it diagnoses by 12 qubits.

Warm references here are sector-mixed and unprojected. The committed record's
sector-projected row leaves its QND projection circuit unpriced, and nothing in
this driver removes that caveat; the ADAPT prelude is priced in rotors,
gradient evaluations, and optimizer evaluations, never in shots.

## PRD-CASE paper suite

The suite is preregistered: a frozen manifest fixes the systems, M grid, and
per-stage scope *before* execution, and each producer stamps the resolved
config hash into every record it writes. Dry-run is the default throughout;
nothing expensive runs without `--execute`.

```bash
python benchmarks/run_prd_case_paper_suite.py --execute --results-dir RESULTS
python benchmarks/run_prd_case_matched_acase.py --execute --results-dir RESULTS
python benchmarks/run_prd_case_large_sector_packets.py --execute --results-dir RESULTS
python benchmarks/run_prd_case_finite_shot.py --execute --results-dir RESULTS
```

Records are written outside the source tree by default and are **not**
committed here; the manifests and producers are.

The manifests form a chain, each overlaying the last:

- `configs/prd_case_paper_suite.json` — the frozen v1 grid.
- `configs/prd_case_paper_suite_v2.json` — the post-pilot validity revision.
  It narrows only budgets that crossed exact effective-rank ceilings, using the
  producer invariant and never an energy or method ranking, and it carries the
  v1 config and result-archive digests so the revision is auditable against
  what it revised. v1 records stay labelled pilot/descriptive rather than being
  relabelled confirmatory. Its `system_m_budgets` contains 52 listed pairs:
  the declared 48 primary and one validation pair plus three opt-in
  `hubbard_2x4_u4` exploratory-scaling pairs. The exploratory family is not
  included in the default 49-task analysis.
- `configs/prd_case_paper_suite_v3.json` — the finite-shot extension, with
  `configs/prd_case_finite_shot_bases.json` holding the frozen packet supports
  and coefficients.

Stage scopes are deliberately unequal, and each producer enforces its own:

- `run_prd_case_paper_suite.py` orchestrates the exact tier only. It does not
  dispatch finite-shot work, and the absence of the matched A-CASE baseline is
  explicit in every record rather than passing silently as a favourable
  comparison.
- `run_prd_case_matched_acase.py` runs matched-M A-CASE at determinant and
  odd-Y word resolution, snapshotting every preregistered prefix from one
  nested trajectory. It prices the retained measurement bank *and* the larger
  selection cache, because a rejected candidate still cost a measured row.
- `run_prd_case_large_sector_packets.py` is accuracy-only. The manifest
  authorizes K=64/128 as exact accuracy probes and not as priced packets, so
  every row carries `W_total = null` and a `grouping_contexts` scope of
  `forbidden_for_accuracy_only_extension`; the producer refuses to emit a row
  that carries a word count.
- `run_prd_case_finite_shot.py` samples frozen packet Davidson under the v3
  protocol. `--prepare-only` compiles the QWC group plans without drawing
  shots, and `--summary-only` reduces completed seed records.

Verifying the freeze is a two-line check — resolve the committed manifest and
compare its digest against the one quoted in the record:

```bash
python -c "from benchmarks import run_prd_case_paper_suite as s, run_prd_case_finite_shot as f; print(s.config_sha256(s.load_manifest(f.DEFAULT_CONFIG)))"
```

Claim boundary: exact rows are exact statevector simulation with exact
algorithmic counts; finite-shot rows report sampled estimator behaviour under
one declared allocation rule. Neither tier carries a hardware-runtime,
implementability, or quantum-advantage claim.

## Demos (not committed as artifacts)

```bash
python benchmarks/demo_shared_word_selection.py --seeds 5
```

## Predeclared experiment parameters

Seeds are `range(n_seeds)` per (model, method); model disorder seeds equal
the run seed. Strict certification calibration uses a fixed candidate family,
Bonferroni allocation across its predeclared decision schedule, and an
additional group-wise split for empirical-Bernstein bounds. Published
normal-bound trajectory sweeps retain explicit Sidak intervals as an
asymptotic heuristic and are never labelled finite-sample certified.
The **trajectory sweeps** (`run_benchmark.py`, `run_baselines.py`) use
delta = 0.05, near-optimality tolerance 0.05, ADAPT gradient threshold 1e-6
(1e-5/1e-6 chemistry), shot escalation base 256 doubling to 64x,
variance-proportional round budget 4096 (growth 2, 7 rounds), operator budgets
8 (n=4/6 spin) and 12 (chemistry and seeding), optimizer L-BFGS-B (gtol 1e-8;
maxiter 150 for the n=6 matrix and 200 for chemistry, unlimited-default
elsewhere). Chemical accuracy is 1.6e-3 Ha against the active-space FCI energy.
Resource metrics follow [PLAN.md section 9.5](docs/plan/09-paper-a.md#95-resource-accounting-and-statistical-protocol) (shots, circuits, unique
words, operators, optimizer evaluations, peak Pauli support).

The **certification experiments do not share those values** — each predeclares
its own, and the constants live at the top of its script:

| experiment | delta | eps | base x ceiling |
|---|---|---|---|
| `run_calibration.py` | grid 0.01 / 0.05 / 0.10 / 0.20 | — (exact-best) | 256 x 64 |
| `run_calibration_eps_best.py` | grid 0.05 / 0.10 / 0.20 | grid 0.15 / 0.30 | 512 x 64 |
| `run_certified_trajectories.py` | 0.10 trajectory-wide, split delta/K | 0.30 | per system |
| `run_ceiling_sweep.py` | 0.10 | 0.30 | 256 x {64 … 16384} |
| `run_hard_instances.py` | 0.10 | 0.30 | 256 x 64, and 4096/word fixed |

Quoting the trajectory-sweep delta for a certification result, or vice versa,
is a reporting error: the manuscript states the applicable value with each.

Empirical-Bernstein certification also requires fixed cumulative sample
endpoints: use `UniformFixed` or `UniformDoubling`. Variance-proportional
allocation chooses future endpoints from observed variances and is therefore
paired only with the asymptotic normal bound unless a confidence sequence is
added.

The configured `delta` is a per-selection-call budget. For a strict trajectory
with at most `K` selections and desired trajectory-wide budget `delta_total`,
use `delta=delta_total/K` (or a sharper predeclared stepwise allocation).

## Certification revision experiments (PRA revision)

```bash
# Calibration of the certification guarantee (headline): wrong-selection vs
# delta, coverage, regret, abstention, cost.
python benchmarks/run_calibration.py --seeds 200 \
    --out benchmarks/reference_results/calibration.jsonl

# Strengthened baseline ladder (exact / random / fixed-shot / shared-only /
# shared-grouped / variance-reuse / strict / fallback) + reuse accounting.
python benchmarks/run_baselines.py --seeds 15 \
    --out benchmarks/reference_results/baselines.jsonl

# Repaired chemistry: infinite-shot (N->inf) proxy ranking and H4 geometry
# sweep. Requires the chemistry extra.
python benchmarks/run_chemistry_repair.py \
    --out benchmarks/reference_results/chemistry_repair.jsonl

# Complete certified eps-best trajectories (spin + molecules): every appended
# operator is finite-sample certified (empirical-Bernstein), with per-step
# status, resolution kind, gradient, confidence radius, shots, and energy.
# The eps-best rule resolves the exact symmetry ties that stall a strict
# exact-best trajectory. Requires the chemistry extra for H2/LiH.
python benchmarks/run_certified_trajectories.py \
    --out benchmarks/reference_results/certified_trajectories.jsonl

# Recalibration of wrong-selection under the eps-best definition
# (|g_selected| >= gmax - eps): broad instance set (symmetric/tie references,
# displaced generic, and exact-ADAPT trajectory states), pooled and stratified
# by the eps-boundary gap, with a one-sided 95% Clopper-Pearson upper bound on
# the conditional error. Also reports the exact-argmax wrong rate for contrast.
python benchmarks/run_calibration_eps_best.py --seeds 60 \
    --out benchmarks/reference_results/calibration_eps_best.jsonl

# Shot-ceiling sweep: separates structural abstention (exact ties, which the
# exact-best rule can never resolve) from budget-limited abstention (small but
# nonzero gaps) and from bound conservatism. Sweeps the cumulative ceiling over
# 64x..16384x on three explicit strata under both resolution rules, and reports
# resolution rate, wrong rate, median shots at resolution, terminal radius, and
# the multiplicative tolerance eta_required.
python benchmarks/run_ceiling_sweep.py --seeds 60 \
    --out benchmarks/reference_results/ceiling_sweep.jsonl

# Gap-stratified hard instances: where an uncertified fixed-shot selector
# silently fails. Bins instances by normalized top-two gap and compares
# fixed-shot / fallback / strict exact-best / strict eps-best on commit rate,
# wrong rate among committed decisions, eps-violation rate, relative regret,
# and cost; plus shot-matched ADAPT trajectories.
python benchmarks/run_hard_instances.py --seeds 60 --traj-seeds 15 \
    --out benchmarks/reference_results/hard_instances.jsonl

# Optional strict finite-sample H4: empirical-Bernstein, fixed endpoints,
# trajectory-wide delta split, and abstention on every unresolved outcome.
python benchmarks/run_chemistry_repair.py --strict-h4 \
    --trajectory-delta 0.05 --h4-operators 10 \
    --out reproductions/chemistry_repair_with_strict_h4.jsonl
```

The strict finite-shot H4 arm (n=8, 160 candidates) is opt-in because it is
beyond the practical single-core simulation budget of this reference
implementation. It may legitimately stop at the first ambiguous selection;
that abstention is the certified result. The default command emits only the
infinite-shot ranking and geometry sweep and never labels fallback output as
certified.

## Published A-CASE source snapshot (arXiv:2608.00560)

The first A-CASE preprint and the later DA-CASE preprint originally occupied
`paper_acase/` in sequence. Each now has a directory named after it: the P1
source state at commit `67ea0dd` is restored under `paper_acase/`, and the
P2/DA-CASE tree is `paper_dacase/`. The historical README and checker remain
byte-identical, and because P1 is back under its original directory name the
`paper_acase/` paths they print are correct as written. Changing those
historical files would break the source boundary.

Before 14 November 2026 `paper_acase/` held P2 and the P1 snapshot lived in
`paper_a_case_subspaces/`. A commit, record or review from before that date
that says `paper_acase/` means the DA-CASE tree.

```bash
python paper_acase/check_snapshot.py
python paper_acase/check_manuscript.py

cd paper_acase
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

`SOURCE_SNAPSHOT.json` pins the source commit and the Git blob id of every
historical file. The sixteen text/data/table sources must remain byte-identical.
The four PDF figures are generated outputs: `make_figures.py` may regenerate
different PDF metadata under a newer Matplotlib, while `check_manuscript.py`
still checks their existence, scientific inputs, and staleness.

The retained P2/DA-CASE table values have their own content snapshot in
`paper_dacase/SOURCE_SNAPSHOT.json`, now at revision 2. The four inputs whose
benchmark records were regenerated after the preprint are packaged under
`paper_dacase/data/source_snapshot/` as the committed records stood on
14 November 2026; the remaining inputs retain their original paths and are
digest-bound. Revision 2 moved the dyadic-hierarchy and finite-shot tables, and
the prose that quotes them, to those records. Revision 1 is the tag
`dacase-arxiv-v1.0.0`; the manifest's `previous_revision` block names the
revision-1 inputs and table bodies that revision 2 replaced, and
`paper_dacase/README.md` lists every changed value. The revision-1 table
generator is inert provenance data. The
current generator reads the bound inputs, and the checker verifies all ten
table bodies. This identifies the retained repository sources without
asserting an independently verified arXiv upload identity. Moving benchmark
records do not silently replace these values.

```bash
python paper_dacase/source_snapshot.py
python paper_dacase/make_tables.py
python paper_dacase/check_manuscript.py
```

## R3 protocol axis (`mapping x k`)

```bash
python benchmarks/run_protocol_axis.py       # writes reference_results/protocol_axis.json
python benchmarks/check_protocol_axis.py     # rebuilds and compares, then re-derives the contracts
```

Sweeps the dyadic block-commuting rung `k in {1, 2, 4, 8}` inside each of R2b's
five mapping arms on H4, H4-converged and BeH2, discharging the two quantities
the R2b record listed under `deferred_to_r3`: `G(k)` and coverage across
protocol rungs. `k` is clamped to the arm's measured register, so a `+2q` arm
records `k = 6`.

The `k = 1` column reproduces the setting count R2b froze on every arm --
H4 `913/533/351/615/403`, H4-converged `913/533/351/615/405`,
BeH2 `353/41/27/41/27` -- and the producer raises rather than writing a record
if it does not. That agreement is what makes the grid an extension of the
frozen record instead of a separate experiment: one grouping rule spans it,
`block_commuting_partition` at `k = 1` being exactly qubit-wise commutation.

Labelled `structural`. It reports group counts, coverage, and the synthesis
resources a declared card prices at uniform shots; it does **not** price an
accuracy-matched `C(epsilon)`, which needs R1's exact-tier shot search. That
layer is the separate producer below.

**Fixed here: this record's exact reference is now bit-reproducible.**
`SectorStatevectorBackend.ground_state` defaults to `method='auto'`, which
selects ARPACK for `k = 1` below the sector dimension, and ARPACK returns a
different last bit in every process -- three calls on the same BeH2 Hamiltonian
gave `-15.566211795095189`, `...217` and `...239`, against
`-15.566211795095168` from `method='dense'` every time. Against energies of
order `1e4` mHa that `5e-14` Ha spread lands as a `1e-10` mHa shift on the
`error_millihartree` residue, which is part of what the loosened `(1e-10, 1e-8)`
tolerance was absorbing under the heading of cancellation.

`run_protocol_axis.py` and `run_mapping_axis.py` now both take the dense path,
which `run_protocol_cost.py` already did. Regenerating both records moved
exactly the two energy-difference fields and nothing else -- setting counts,
coverage, weights, synthesis resources, device costs and every digest are bit
identical to the previous record -- and the two records' `exact_sector_energy`
now agree with each other exactly, where before each carried its own ARPACK
draw.

The `(1e-10, 1e-8)` tolerance stays. ARPACK was one cause of the drift, not the
only one: `check_mapping_axis.py` documents a measured `1.5e-10` mHa spread
between `OMP_NUM_THREADS=1` and `=8` on the same code path, which the default
`atol=1e-10` sits directly on top of and which this change does not touch.
Tightening the gate on the strength of the ARPACK fix alone would trade a
reproducible record for a flaky one.

## R3 accuracy-matched `C(epsilon)` and `k*` regions

```bash
python benchmarks/run_protocol_cost.py --workers 4   # writes reference_results/protocol_cost.json
python benchmarks/check_protocol_cost.py             # rebuilds and compares, then re-derives the contracts
```

The cost half of the same `mapping x k` grid. It runs R1's exact-oracle
nonlinear shot search -- joint bitstrings from each synthesized Clifford
setting, the full measured `(S, H)` reconstruction, the `E + 2 sigma`
selected-rank sweep, replica RMSE against the exact sector ground energy -- once
per `(mapping arm, k)` cell, then turns each confirmed crossing into
`C_time(epsilon)` and the `k*` of §6.7. Same 1.6 mHa target, same
`64…65536` endpoint grid, same 30 exploratory and 100 confirmatory paired
replicas, same pass rule. Each arm draws a disjoint `SeedSequence` namespace
prefixed by its arm index, and the roots are disjoint from R1's, so the `jw`
column is an independent stream over the same bank rather than a rerun of it.

Twenty cells is the expensive gate in this repository: about two and a half
core-hours, and the BeH2 `jw k=1` cell alone -- 353 settings times 130 replicas
times the nested grid -- is half an hour of it. The `records` CI job's timeout
is sized for it.

**Two gates, and the structural grid's three banks fail them in two different
places.** `cost_layer_scope` partitions that grid into what this record prices
and what it defers, with a reason on each deferral, and
`check_protocol_cost.py` fails a record where a system is merely absent from
both.

*`h4` fails the accuracy gate.* Its budget-8 bank's 3.019 mHa exact subspace
bias exceeds the target on all five arms, so no shot count reaches 1.6 mHa and
no arm may be given a runtime. It is recorded with status
`bias_floor_exceeds_target` and empty cost ledgers rather than omitted:
unattainable at this target is the measurement.

*`h4_converged` passes that gate and is right-censored by the resolution one.* At 0.766 mHa it
clears the floor with a factor of two to spare, and that is what makes QR3
eligible at the asymptotic tier in `mapping_axis.json`. But a crossing is
resolvable only inside the `64…65536` endpoint grid, and this bank's crossings
are not. Its word universe is 7926 against BeH2's 1814 on the full-width arms
and 2047 against 511 on the `+2q` arms; four times the words reconstructed from
the same shots is four times the pencil variance, which moves the confirmed
crossings from BeH2's 4096-16384 up to 16384-65536, against a grid whose last
point is 65536. A reduced-replica scoping probe -- 2 exploratory and 2
confirmatory, recorded in the config and labelled `is_a_record: false` because
no number in it may be quoted as a cost -- left 12 of 20 single-assignment
cells unresolved and put three of the eight that did confirm on the final grid
point. It also took 49 minutes against the BeH2-only probe's 2, which
extrapolates to roughly a day of four-core time at the headline replica counts,
for a record that would still be mostly unpriced.

So the evidence status is `right_censored` at a ceiling of `65536`, while
`further_search: deferred` records the separate decision not to extend the
frozen grid. The censoring is on resolution, not accuracy, and the distinction
is the finding: **clearing the bias floor is necessary for a price and is not
sufficient.** What would lift it is endpoints above 65536, which
`SEARCH_ENDPOINTS` pins and `exact_shot_search.json` shares -- a change to R1
and R3 together, not a scope change to R3.

**A crossing is a bracket, so a cost is an interval.** The search resolves a
shot count only to the geometric grid -- the true count lies in
`(confirmed_fail, confirmed_pass]` -- so the rung's cost lies in
`(C(confirmed_fail), C(confirmed_pass)]`. R1 additionally flags a crossing
environment-marginal when either deciding endpoint sits within +-10% of the
target, and §6.7 named this layer as that flag's consumer, so a flagged side
widens the interval by one grid step on the side that could move: a marginal
pass could fail elsewhere and push the count up, a marginal failure could pass
elsewhere and pull it down. A crossing with no confirmed failure below it is
recorded as unbounded below rather than pinned to the smallest endpoint tested.
`k*` is then every rung whose interval reaches the smallest upper bound.

**Every `k*` in this record is a region.** Across three cards, two estimators,
and five arms -- thirty determinations -- not one separates to a single rung.
Under `logical-alltoall` the region is the whole ladder on the full-width arms;
under `ion-like` it narrows to `k in {1, 2}` on every arm but three; under
`superconducting-like` it is `{1, 2, 4}` on nine of the ten arm/estimator pairs
and `{1, 2}` on pooled `jw`, with `k = 8` inadmissible on the three full-width
arms -- their deepest settings reach minimum fidelity `0.299`-`0.357` against
that card's `0.5` floor, while the two `+2q` arms clear it at `k = 6` with
`0.513`. The point argmins move
around inside those regions -- `k = 4` under `logical-alltoall` single
assignment, `k = 1` or `k = 2` elsewhere -- which is exactly the reading §6.7
forbids publishing as an integer.

**QR1 is answered, and its falsifier does not fire.** Accuracy-matched cost
reorders the protocol rungs relative to setting count in 28 of the 30
arm/card/estimator combinations. The two exceptions are
`superconducting-like` single assignment on `parity` and `bk`, where the
inadmissible `k = 8` rung leaves only three rungs to order. So setting count is
*not* an adequate proxy for cost on this instance, and the accounting layer is
not overhead. The mechanism is visible in the ordering itself: `jw` at `k = 1`
buys 353 cheap settings against 41 at `k = 2`, and the shot-to-target crossing
moves the other way.

**QR4's falsifier does fire.** Pooling never moves `k*`: on all fifteen
arm/card pairs the single-assignment and pooled regions overlap. It does move
the *point* argmin on five of them, which is precisely why the question is
answered on regions -- a relocated point inside a shared region is not evidence
that coverage relocated `k*`.

**QR3 still abstains at this tier, deliberately.** The mapping spread in
`C(epsilon)` is recorded -- among the three full-width arms it reaches `3.87x`
(`logical-alltoall`, single assignment, `k = 4`, `bk` against `jw`), while the
two `+2q` arms are priced identically at every rung under single assignment and
differ only at `k = 6` under pooling, where one grid step of shot count separates
them by `4.00x`, the largest equal-width spread in the record -- but the
question asks whether the mapping effect exceeds the *instance* spread, and an
instance spread needs two priced instances. A second bank that clears the bias
floor now exists -- `h4_converged` -- and it is deferred here on resolution
rather than accuracy, per `cost_layer_scope` above. So the record still carries
`qr3_accuracy_matched: abstains`; the checker re-derives that verdict from the
record's own priced cells rather than reading it, and fails any record that
upgrades it or that drops a structural system without deferring it.

**The `jw` column reprices R1's BeH2 search under an independent stream**, and
the result is the sharpest corroboration in this record of R1's own marginal
flag. Six of the eight crossings agree exactly. The two that disagree -- `k = 4`
under both estimators, where this record confirms 16384 against R1's 4096 -- are
two of the three R1 itself flagged as environment-marginal. So the two records
agree on every crossing R1 called resolved and differ on the ones it called
unresolved, which is what "the flag is stable exactly where the count is not"
predicts. The gate is written to match: a disagreement is tolerated where either
record flags the crossing and is a failure where neither does.

Labelled `exact` on the oracle comparator with `heuristic` Monte Carlo search
uncertainty, as R1 is. These are logical runtimes under declared illustrative
cards -- not a finite-sample energy certificate, a device-noise simulation, a
hardware result, or an instance-independent preference for any mapping or block
size.

## QR3b independent-instance preflight (LiH)

PR #67's H4-converged result remains right-censored at the frozen
`64…65536` endpoint grid. The separately labelled QR3b extension therefore
tests a chemically independent candidate instead of extending that grid or
silently replacing the original H4-versus-BeH2 estimand:

```bash
# Optional chemistry-extra regeneration of the immutable input.
python benchmarks/make_lih_fcidump.py

# The only authorized stochastic run: 2 exploratory + 2 confirmatory replicas.
python benchmarks/run_qr3b_instance_preflight.py --workers 4
python benchmarks/check_qr3b_instance_preflight.py --workers 4
```

The committed input is equilibrium LiH at 1.5949 Å in STO-3G, reduced to the
lowest four RHF canonical spatial orbitals with four active electrons and no
frozen electron pair. Its PySCF CASCI/FCI energy is `-7.863222550891 Ha`.
Ordinary reproduction consumes the FCIDUMP and does not require PySCF; the
builder emits a provenance record binding the geometry, orbital choice,
independent energy and FCIDUMP digest.

Selection is fixed before mapping costs are inspected. ACASE starts from the
Hartree–Fock determinant, receives the complete symmetry-preserving rank-at-most-two
pool under a nonbinding implementation budget, and stops only on its intrinsic
predicted-lowering threshold. It reproducibly selects 13 basis vectors with
energy `-7.863222354968 Ha`, an exact-sector bias of `0.000196 mHa`, so all
five mapping arms clear the `1.6 mHa` bias gate.

The producer then reuses the exact R1/R3 nonlinear search on the five mappings,
`k in {1,2,4,8}`, and both estimators, but freezes the probe at `2+2`
replicas. Its record is labelled `scope_decision_only`; inherited fixed-shot
prices and every accuracy-matched cost bracket or `k*` derivative are stripped,
so it cannot answer QR3b and always records `full_run_authorized: false`. A
later `30+100` run would require a separate preregistration even if every
probe cell resolves strictly before `65536`.

**Result: rejected on resolution, not accuracy.** The bias gate passes on all
five arms, but only 19 of 40 mapping/rung/estimator cells confirm a crossing
inside the frozen grid. Twenty-one remain unresolved; of the 19 that resolve,
9 land exactly on `65536`, 9 on `16384`, and 1 on `4096`. Thus only 10 of
40 cells have the endpoint headroom the preregistration requires. The record
therefore reports `rejected_unresolved_at_frozen_grid`,
`eligible_for_full_run: false`, and `full_run_authorized: false`. This is a
negative candidate-screening result, not an accuracy-matched cost or QR3b
verdict, and it does not alter H4-converged's independently frozen
right-censoring.

## R3S priceability screen

The QR3b preflight spent forty sampled cells to reach a verdict its own
acceptance gates could have reached in seconds: its record carries
`screen_would_have_rejected_before_probe: true`, meaning the word-universe
ceiling was evaluated *after* the probe rather than before it. This phase runs
that gate first, across every declared candidate:

```bash
python benchmarks/run_priceability_screen.py
python benchmarks/check_priceability_screen.py
```

Nothing here is sampled and no chemistry extra is needed. Every quantity is a
bias or a word count in deterministic double-precision arithmetic — dense
eigensolves, reproducible run to run on fixed BLAS threading, but floating-point
and compared to tolerance by the checker rather than exact. Each candidate is
walked along the greedy ordering its own preregistration already froze — the
four R2b banks keep their `mapping_axis` labels, LiH keeps the QR3b ones, and no
ordering is re-derived — and two structural quantities are recorded at every
prefix: the exact subspace bias against the `1.6 mHa` target, and the word
universe. A candidate is admissible when some prefix clears the target with the
declared margin at a binding word universe within the ceiling.

**The screen counts words as `protocol_axis` and the QR3b probe do, excluding
the identity.** Two conventions are in the tree and they differ by one:
`mapping_axis` includes the identity word (BeH₂ full-width `1815`), the other
two records do not (`1814`). The `2048` ceiling was calibrated in the second, and
the identity is the one word a shot budget never buys — its expectation is fixed
by normalization — so it contributes nothing to the reconstruction variance the
ceiling stands in for. `check_priceability_screen.py` calibrates against
`protocol_axis.json` for the same reason; comparing across the two conventions
would fail by exactly one on every arm and say nothing about the gate.

**The stopping rule is the phase's one methodological change, and it is declared
rather than fitted.** The frozen rule runs A-CASE to its own predicted-lowering
threshold. That is accuracy-maximizing, while the exact-tier price is
resolution-limited, so the two pull apart: on LiH the greedy spends four orders
of magnitude of bias headroom to buy `5.4×` the word universe. The screen stops
instead at the smallest prefix whose bias is at or below
`accuracy_target / margin_factor`, a function of the accuracy target alone. The
margin is `3` because the shot search's pass rule bounds replica RMSE and RMSE
combines bank bias with sampling scatter in quadrature: at margin `3` the bias
takes `0.533 mHa`, which is `(1/3)² = 11.1%` of the *MSE* budget, and the
statistical *RMSE* allowance falls from `1.600` to `1.5085 mHa`, a `5.7%`
reduction. Those are two different fractions, and the smaller is not a share of a
shot budget consumed. A one-generator prefix is excluded by declaration — it is
the identity alone, so its Ritz value is the Hartree–Fock energy and its span is
not a subspace.

**The margin factor is `declared_here_not_preregistered`.** The quadrature
argument motivates having a margin; it does not pick `3` out of `2` or `5`, and
this config arrives in the same commit as the first result it produces, so the
LiH admission is exploratory evidence for the rule rather than a test of it. The
record says so rather than claiming a preregistration the history does not
support, and every candidate carries a `margin_sensitivity` range re-derived from
its own walked rows so a reader can see whether a verdict turns on the number:
LiH is admitted for every margin from `1` to about `4.33`, and the three rejected
candidates stay rejected at every margin at or above `1`. None does. The rule is
frozen from this commit; the preregistered use is the next candidate screened
under it.

Selecting a prefix on measurement cost is exactly what QR3b's
`selection_may_not_use_mapping_cost_direction` gate forbids, so the rule may not
see a mapping, an arm, or a word count. It is evaluated on the source-side bias,
which the linear encoding family leaves invariant, and the record carries the
per-arm bias at the chosen prefix so the checker can confirm the arms agree to
rounding rather than take the declaration on trust.

**Result.**

| candidate | margin stop | binding `W` | intrinsic stop | intrinsic `W` | verdict |
|---|---|---|---|---|---|
| `lih_cas4e4o` | `M = 2`, `0.370 mHa` | `1439` | `M = 13`, `0.0002 mHa` | `7740` | **admissible** |
| `beh2` | `M = 3`, `0.0695 mHa` | `1223` | `M = 5`, `0.0033 mHa` | `1814` | **admissible** |
| `h4_converged` | none | — | `M = 15`, `0.766 mHa` | `7926` | rejected on the ceiling |
| `hubbard_2x2` | none | — | `M = 9`, `863 mHa` | `5536` | rejected on the ceiling |
| `h2o_cas8e6o` | none | — | `M = 9`, `14.2 mHa` | `143116` | rejected on the ceiling |

LiH is admissible at a binding word universe *below* BeH₂'s `1814` — the one
bank this repository has ever priced inside the frozen `64…65536` grid — while
the same instance at the greedy's own stopping point sits four times above the
ceiling. So the QR3b rejection was of a stopping rule, not of an instance, and a
second priceable candidate is reachable with `SEARCH_ENDPOINTS` untouched.
`h4_converged` is rejected under both rules and its deferral stands: its bias
never reaches the margin anywhere in the frozen ordering. The binding-arm rule is
what carries it — its two `+2q` arms sit at `2047`, one word under the gate, so a
screen reading any single reduced arm would have admitted a bank the frozen grid
has already failed to resolve.

**Why the walk may stop early.** Two monotonicities, both re-derived per
candidate by the checker rather than assumed: bias is non-increasing along the
greedy prefix, since a Ritz value cannot rise as the span grows, so the first
clearing prefix is the unique smallest one; and the word universe is
non-decreasing, since a longer prefix adds matrix-element pairs and removes none,
so once `W` passes the ceiling with the bias gate unmet, no longer prefix can
pass either. `h4` is not screened separately for the same reason: its frozen
labels are the first nine of `h4_converged`'s, so over a shared prefix the two
banks are the same object, and the shared walk leaves the ceiling at `M = 3`,
inside `h4`'s own ordering and without having cleared the margin. The checker
re-derives that from the two frozen label lists and the walked rows.

Labelled `structural`. The screen may authorize or withhold a sampling probe; it
may not price `C(epsilon)`, answer QR3 or QR3b, or reclassify any frozen
censoring decision. Candidates are admitted or rejected **under this declared
screen**: the `2048` ceiling is an operational admission threshold calibrated on
one priced bank, not a demonstrated necessary condition for priceability —
coefficient magnitudes, grouping, estimator variance and pencil conditioning all
bear on whether a bank resolves, and a rank-2 pencil may condition differently
from BeH₂'s rank-5. So an admission is not a demonstration that a bank will
resolve, and a rejection is not a demonstration that it cannot. Deciding that is
what a probe is for, and `check_priceability_screen.py` fails any record that
grows a cost field.

## R3b margin-stop probe — preregistration

R3S admitted the LiH margin-stop bank; this is the preregistration for the probe
that tests it, and it is deliberately a separate commit from the run:

```bash
python benchmarks/check_r3b_preregistration.py
```

No sampling happens here and none has happened under this config. The commit
carries `benchmarks/configs/r3b_margin_stop_probe.json` and its checker, nothing
else, because **preregistration is a property of commit order** ([`PLAN.md` §13](docs/plan/13-execution-order.md)):
a rule is preregistered with respect to a result only if the commit declaring it
precedes the commit reporting that result. R3S could not meet that for its margin
factor and says so in its own record. This config is that rule's first
preregistered *use* — the rule is frozen upstream, and here the bank, gates and
seeds are fixed before any shot is spent.

**What is frozen.** LiH CAS(4e,4o) at `M = 2`, labels `I` and `E(6,7<-2,3)`,
exact subspace bias `0.3698 mHa`, binding `W = 1439` against BeH₂'s `1814` — the
one bank this repository has priced inside the grid. QR3b's protocol is inherited
endpoint for endpoint: the `64…65536` grid, `k ∈ {1,2,4,8}`, both estimators,
`2+2` replicas, and the scope-decision-not-cost-record contract. Seed roots are
fresh (`130813000` / `130913000` / `131013000`, the `13` naming execution step
13b) so the two probes' replica and bootstrap streams cannot alias.

**The one substantive difference from QR3b**, declared rather than silent:
`selection_must_stop_intrinsically` is `false`. QR3b required the A-CASE greedy's
own predicted-lowering threshold; this bank comes from the R3S margin rule
instead, because the intrinsic rule is accuracy-maximizing while the exact-tier
price is resolution-limited, and on this instance the two conflict — the greedy
spends four orders of magnitude of bias headroom to buy `5.4×` the word universe.
The gate carries its reason in `selection_must_stop_intrinsically_basis`.

**What the checker proves, in deterministic double-precision with nothing
sampled.** The committed FCIDUMP and provenance still hash to the declared
digests and the provenance still binds the FCIDUMP; the lineage digests still
bind the R3S record and config and the QR3b config; the declared labels really
are a prefix of QR3b's frozen ordering, so this is a shorter draw from a decided
ordering rather than a fresh selection; the protocol is QR3b's field by field
with non-aliasing seeds; and no result, verdict, or cost field is present — a
`provenance` *object* would make this a record, though the `provenance` *path*
it legitimately carries would not.

The load-bearing one is the last: the checker re-runs the R3S margin rule over
the frozen ordering and requires that it select exactly the declared prefix, then
rebuilds the bank through all five arms and compares bias, per-arm `W`, per-arm
settings, and the binding `W` against both the declared values and the R3S
record. A prefix chosen because it is cheap to measure rather than because the
accuracy target selects it fails there. `tests/test_r3b_preregistration.py` pins
that with a hand-picked `M = 3`, which is *more* accurate and still rejected.

**What it does not do.** It authorizes no run — `full_30_plus_100_run_authorized_by_this_config`
is `false`, as in QR3b. When the probe runs it will be scope-decision evidence
only: it may accept or reject this bank for a later preregistered `30+100` run,
and it may not price `C(epsilon)`, answer QR3 or QR3b, or alter any frozen
censoring decision. A pass buys eligibility; a failure is a result about the
`2048` ceiling, which would then be recalibrated on two points rather than one.

## R3b margin-stop probe — the run

The preregistration's other half. The bank it froze has now been probed:

```bash
python benchmarks/run_r3b_margin_stop_probe.py --workers 4
python benchmarks/check_r3b_margin_stop_probe.py --workers 4
```

Everything the probe could vary is QR3b's, unchanged — the `64…65536` grid,
`k ∈ {1,2,4,8}`, both estimators, `2+2` replicas, the same
scope-decision-not-cost-record contract — so the two records differ in the bank
and nothing else, and comparing them is like for like. About three minutes on
four workers, against QR3b's 150 CI-minutes.

**Result: the bank is rejected, and the gate is not relaxed.**
`rejected_unresolved_at_frozen_grid`, `eligible_for_full_run: false`,
`full_run_authorized: false`. In the target-environment redraw, 29 of
40 cells resolved and 11 did not,
and the preregistration requires every cell to resolve strictly before `65536`.
So no `30+100` run is authorized on this bank, and the earlier expectation that
the margin-stop bank would deliver the exact tier's second priced instance is
**not** borne out.

**But the failure mode changed completely, and that is the finding.**

| | QR3b — intrinsic stop, `W = 7740` | R3b — margin stop, `W = 1439` |
|---|---|---|
| resolved | 18 / 40 | **29 / 40** (30 / 40 historical) |
| `not_bracketed_within_search_grid` | **15** | **0** |
| confirmation failures | 7 | 11 (10 historical) |
| cells at/over the `65536` ceiling | 9 | 1 |
| modal passing endpoint | `65536` | `16384`, then `4096` |

`not_bracketed_within_search_grid` means no crossing was found anywhere inside
the grid — the failure the word-universe ceiling is a proxy for, since `W` sets
the reconstruction variance the search has to overcome. It accounted for 15 of
QR3b's 22 unresolved cells and **none** of R3b's. Every crossing this bank has
lies inside the grid, and the passing endpoints fell by roughly two grid steps.

What remains is a different mechanism. In the target-environment redraw,
eleven cells found an exploratory crossing the two confirmatory replicas did
not reproduce, and one cell bracketed only at the last grid point. The
historical 3.11 draw had nine unconfirmed exploratory crossings and one
nonmonotone confirmation, with the same one ceiling cell. These are the `2+2`
probe's replica count and its headroom, not statements about `W`.

**So the record's verdict is
`corroborated_on_grid_fit_headroom_marginal`**, and the split behind it is
labelled `post_hoc_diagnostic_not_preregistered`: the preregistration declared a
corroborate/falsify binary, and the drawn cells showed that binary conflates two
mechanisms with different remedies. Refining it after the draw is legitimate
only because it is labelled and because it leaves the preregistered decision
untouched — the gate, its inputs and its rejection are exactly as frozen, and
the new field only says which mechanism produced the rejection.

**What this does not license.** Not a relaxed gate. A `2+2` probe was sized
against grid-fit failures, and whether it is the right instrument for
confirmation failures is a real question — but answering it by widening the
probe *after* seeing which cells failed is precisely the move the preregistration
discipline exists to prevent. That question needs its own preregistration. Nor
does it license widening `SEARCH_ENDPOINTS`: the grid was never the binding
constraint here.

`check_r3b_margin_stop_probe.py` rebuilds the record, re-derives the decision
from the probe's own cells, re-derives `screen_prediction` from the resolution
gate and the failure-mode counts, and separately asserts that QR3b's record
still carries its own rejection unchanged — this phase extends that record and
may not reopen it.

It also refuses a record that inherits the preregistration's claim boundary. The
config's boundary opens *"No sampling has been performed under this config"* —
true of the commit that landed it, false of a record reporting forty sampled
cells — so the record states its own boundary and quotes the config's under
`preregistration.config_claim_boundary_at_landing`, where it remains a true
statement about what it describes. Editing the preregistration instead would
undo the thing landing it first exists to establish.

## R3c LiH full-cost run — preregistration

R3c was preregistered against the historical rejected 2+2 scope probe: 30 of
40 cells resolved, zero failed to bracket anywhere in the grid, ten failed
confirmation, and one resolved only at the `65536` ceiling. The later genuine
target-environment redraw reports 29 resolved and eleven confirmation failures,
while preserving zero grid-fit failures, one ceiling cell, and rejection. In
both records `eligible_for_full_run: false` and `full_run_authorized: false` are
immutable. R3c does not rewrite either finding. It is a new declaration,
motivated by the probe's explicitly labelled post-hoc failure-mode split, for
one execution of the target instrument:

```bash
python benchmarks/check_r3c_preregistration.py
```

That command is deterministic and samples nothing. The result-free
`benchmarks/configs/r3c_lih_full_cost.json` freezes the exact bank R3b piloted
(`M = 2`, binding `W = 1439`), all five mapping arms,
`k ∈ {1,2,4,8}`, both estimators, the unchanged `64…65536` endpoint grid,
30 exploratory and 100 confirmatory replicas, nested endpoints, 10,000
bootstrap replicates, one-sided `delta = 0.05`, the exact-tier execution
environment (Python 3.12 / NumPy 2.5.2 / SciPy 1.18.0 / Stim 1.16.0), and fresh roots
`132813000 / 132913000 / 133013000`. Those roots are disjoint from QR3b,
R3b, the R1 exact search, and the existing R3 cost record.

The crossing rule is unchanged: every confirmatory solve must succeed and the
one-sided 95% bootstrap upper bound on replica RMSE must be at most `1.6 mHa`.
A finite interval requires a confirmed failing predecessor and confirmed
passing endpoint. A cell without one at `65536` is right-censored; it is not
assigned infinite cost and does not license a wider grid. Logical time may be
reported only under the three existing device cards, pinned by name and SHA-256.

The checker binds the current R3b config by canonical SHA-256 and its historical
sampled record by Git blob SHA-1, then follows the declared migration manifest
to the live rebuilt successor. It preserves both 2+2 rejections and their
respective diagnostic counts, reuses R3b's deterministic bank reconstruction,
rejects any candidate or protocol drift, checks every random root against the
prior streams, and refuses any result, verdict, execution stamp, or cost field.
Its claim boundary is deliberately tenseless: this config carries no sampled
result; a later record may report only the frozen run.

No producer or sampled record lands with this preregistration. The future
`run_r3c_lih_full_cost.py`, its record, and
`check_r3c_lih_full_cost.py` must land in a separate commit. Only that record
can show whether LiH becomes the second priced instance; otherwise QR3 remains
undetermined.

## R3c LiH full-cost run — the producer

`benchmarks/run_r3c_lih_full_cost.py` draws the authorized run. It landed
without a record, ahead of the run; the sampled `r3c_lih_full_cost.json`, its
checker and the `sampled-records` matrix entry that gates them followed, and
*the result* below reports what the run found. This section is about the
producer and the gates it applies before it spends a shot.

```bash
python benchmarks/run_r3c_lih_full_cost.py --skip-run   # structural half, no replicas
python benchmarks/run_r3c_lih_full_cost.py --workers 4
```

Replica counts are not command-line arguments. They come from the config, as do
the arms, the block sizes, the estimators, the endpoint grid, the bootstrap
replicates, the pass rule and the three seed roots — a producer that accepted
`--confirmatory-replicas` would accept a record drawn at a count the
preregistration did not freeze. `--skip-run` builds the structural half and
writes a record whose `full_cost_run.executed` is `false`; it is a preview, and
the committed evidence is the run.

**Every gate that can fail runs before a shot is drawn**, in this order, because
the run costs hours and a lineage failure found at the stamp costs all of them:

1. the whole result-free checker, re-run on the config the producer is about to
   consume, plus the config file's SHA-256 against the digest the migration
   manifest froze when it landed — `static_problems` validates whatever config
   it is handed, so only the digest says the preregistration was not edited
   after the fact;
2. the execution stack against the frozen Python 3.12 / NumPy 2.5.2 /
   SciPy 1.18.0 / Stim 1.16.0. This is stricter than `stamp_record`'s guard and
   asks a different question: not whether the run belongs to the repository's
   record set, but whether it is the stack these seed roots name a stream under.
   Under another NumPy the same roots draw different shots;
3. the three device cards by name and SHA-256;
4. R3b's record, which must still carry `full_run_authorized: false`. R3c's
   authorization is its own config's `full_30_plus_100_run_authorized_by_this_config`,
   and the two only stay distinguishable while the pilot keeps saying what it
   said;
5. `protocol_cost.json` as the other half of a QR3 comparison — same replica
   counts, endpoint grid, estimators, cards and stack, disjoint seed roots, and
   BeH2 still `searched`. Two prices are comparable only if one instrument
   measured both;
6. the bank: the R3S margin rule re-derived over the frozen QR3b ordering
   through R3b's own implementation, then each arm's word universe and qwc
   setting count against the preregistered per-arm values, and every arm's bias
   against the 1.6 mHa floor.

**The readout is the config's own.** Each of the forty `(arm, k, estimator)`
cells is classified by the frozen crossing rule: a finite interval needs a
confirmed failing predecessor and a confirmed passing endpoint. Three distinct
things fall short and the record names them separately rather than pooling
them — no confirmed crossing anywhere in the grid, which is censoring by the
grid; a passing endpoint R1 flagged environment-marginal at `65536`, which has
no finite upper bound; and a crossing at the first endpoint tested, which has no
confirmed failing predecessor. `pricing.status` is then
`priced_second_instance` when finite intervals survive on a declared card and
`right_censored_at_frozen_grid` when none does. Censoring is not infinite cost
and licenses no wider grid, and the record says so in the field
`wider_grid_licensed_by_this_record`.

The censored cells are also tabulated by their search status. That table is
data and no gate reads it. R3b's split of grid fit from confirmation power was
labelled `post_hoc_diagnostic_not_preregistered`, and reporting the same counts
here does not promote it into a test.

**QR3 is re-derived only on a second priced instance**, which is the
preregistration's gate. When the LiH bank prices, the producer puts its cells
beside the frozen BeH2 cells under one instrument and reports the three-valued
mapping-versus-instance verdict; when it does not, the record says
`not_re_derived` with the reason and QR3 stays undetermined. Either way
`protocol_cost.json` is read and not rewritten: its own
`qr3_accuracy_matched: abstains` remains a true statement about the record that
carries it, and the combination lives in the new record.

**The claim boundary is inherited from the config**, which is what R3c's
tenseless wording was for. R3b's record could not inherit its config's — that
one opens *"No sampling has been performed under this config"* and would have a
forty-cell record deny its own contents — so it had to state its own and quote
the config's beside it. R3c's config says what the *config* carries and what a
record may report, and both stay true once the run exists.

The structural half takes about a minute. The run has one measured anchor:
`jw` `k = 1` — 349 settings, the widest of the twenty rungs — took **977 s on
one core** at the full 30+100 replicas, drawn as a timing measurement.

Extrapolating from it needs the two phases separately. Exploration tests all
six endpoints on every cell whatever its crossing, so it costs a fixed
`30 x 87364` shot-units per setting and scales with the setting count alone;
the twenty cells total 2506 settings against that one cell's 349. Confirmation
adds 100 replicas at two endpoints and scales with *where* the crossing lands,
which is what the run is measuring, so it is bounded rather than known: at most
`100 x (16384 + 65536)` per setting, roughly two and a half times what this cell
paid. That puts the whole run near two core-hours and under four — well inside
one session on four workers, and not a `--workers 1` job.

The setting counts are worth stating on their own, because they are the reason
the two banks do not scale together: this bank's binding `W = 1439` is *below*
BeH2's `1814`, but shots are spent per setting and LiH needs 2506 of them
against BeH2's 864, concentrated where BeH2 collapses to a few dozen and LiH
does not (`bk` k=2: 202 against 41). `check_protocol_cost`'s 210-minute
timeout is a CI ceiling for that sweep, not a measurement of it, so it is not
the number to scale from in either direction.

## R3c LiH full-cost run — the result

The run has been executed once, under the frozen stack, and its record and
checker land with it:

```bash
python benchmarks/run_r3c_lih_full_cost.py --workers 4
python benchmarks/check_r3c_lih_full_cost.py --workers 4
```

About 26 minutes on four workers — close to the two core-hours the single-cell
anchor projected.

**Result: the bank prices, and LiH is the exact tier's second priced instance.**
`pricing.status: priced_second_instance`. Thirty-eight of the forty
`(arm, k, estimator)` cells supply a confirmed finite interval; two are
right-censored. All 19,300 confirmatory solves succeeded, so the zero-failure
gate never bit. No cell is open above at the `65536` ceiling and none is open
below the first endpoint, so every one of the thirty-eight intervals has both a
confirmed failing predecessor and a confirmed passing endpoint, which is what
the preregistration requires of a finite one.

| | R3b — the `2+2` probe | R3c — the `30+100` protocol |
|---|---|---|
| cells with a confirmed crossing | 29 / 40 | **38 / 40** |
| `not_bracketed_within_search_grid` | 0 | **0** |
| `exploratory_crossing_not_confirmed` | 11 | **2** |
| modal passing endpoint | `16384`, then `4096` | `16384` (19), then `4096` (16) |

The two records draw the same forty cells on the same bank over the same grid
and differ in the replica counts and the seed roots. **This is an observation,
not a preregistered test.** R3c's gate was the pricing, and its estimand named
the 30+100 protocol as the target instrument rather than as an experiment on
R3b's failure-mode split. What the table shows is that the split R3b labelled
`post_hoc_diagnostic_not_preregistered` pointed the right way: the failures that
survived a fourfold-plus increase in confirmation power are two, not eleven, and
grid fit was never the binding constraint on this bank in either record.

The two survivors are `parity` k=4 and `bk` k=2, both single-assignment, both
`exploratory_crossing_not_confirmed`. They stay right-censored. Censoring is not
infinite cost, and `wider_grid_licensed_by_this_record` is `false`: three cells
crossed at `65536` and confirmed there against a failing predecessor at `16384`,
so the grid held for them too.

Pricing is per card, because admissibility is: `ion-like` 38, `logical-alltoall`
38, `superconducting-like` 23. The fifteen cells the superconducting card drops
carry no runtime on it and are reported as inadmissible rather than folded into
a minimum they cannot attain.

**QR3, re-derived and indeterminate.** The preregistration ties the
re-derivation to a second priced instance, and it now has one, so the record
puts LiH's cells beside the frozen BeH2 cells under one instrument — 88 mapping
cells and 99 instance cells that both banks have admissible and priced. The
result is three-valued and lands in the middle:

- widest mapping spread — `ion-like`, pooled, `k = 4`, the three full-width
  arms — point `17.52×`, bracket `[1.36, 70.08]`;
- narrowest instance spread — `superconducting-like`, single-assignment,
  `k = 2`, `parity` — point `1.02×`, bracket `[1.00, 4.08]`;
- verdict `indeterminate_at_this_shot_grid`.

The point estimates order emphatically — a seventeen-fold mapping effect against
a two-percent instance effect — and the record declines to report that as the
answer, because the brackets overlap and a cost here is never a number but the
interval `(C(confirmed_fail), C(confirmed_pass)]` the geometric grid licenses.
[PLAN §6.7](docs/plan/06-resource-accounting.md#67-k-defined)'s rule is that an overlap is a finding about resolution rather than a
mapping result. So QR3's reason for not answering has moved once more: from
accuracy, to grid resolution, to the `2+2` probe's confirmation power, and now
to the width of the brackets the two effects are compared across. What has
changed is that it is no longer *abstaining* — it is compared, on two priced
instances, and unresolved.

`protocol_cost.json` is read and not rewritten. Its own
`qr3_accuracy_matched: abstains` over `[beh2]` stays a true statement about the
record that carries it; the comparison that needed two instances lives here, and
`check_r3c_lih_full_cost.py` fails a run that reaches back and relabels either
that record or R3b's rejection.

**What the checker gates.** Most of the pricing contract is imported from
`check_protocol_cost` rather than restated, so these cells face the rules BeH2's
faced: smallest confirmed pass with a confirmed failure below it, monotone
confirmation, one retained rank across both deciding endpoints, margins agreeing
with the marginal flag, an interval widened exactly on the sides R1 flagged, and
a `k*` region accounting for every rung once. The rank-stability rule was the
one genuinely at risk — `M = 2` makes the pencil `2x2`, so a deciding panel
could split its retained rank where BeH2's never did — and it holds on all
thirty-eight priced cells.

On top of that the checker requires what is specific to this phase: the record
inherits the preregistration's claim boundary verbatim, which is the one place
in this tree where inheritance is required rather than refused; the config is
still the file that landed, by frozen digest, and still passes the whole
result-free checker; the pricing table and the QR3 statement re-derive from the
drawn cells; the stamped stack is the frozen one; and no probe-only field —
`full_run_authorized`, `screen_prediction`, `eligible_for_full_run` — appears in
a record that prices the run those probes were deciding about.

## R3d QR3 within-grid refinement — preregistration and result

R3d declares the resolution experiment motivated by R3c's overlapping QR3
brackets. Run its structural checker with:

```bash
python benchmarks/check_r3d_preregistration.py
```

The command reads committed files and samples nothing. The result-free config
cryptographically binds both parent cost records, the R3c config and producer,
the shared shot-search and cost implementations, all three device-card files,
and the post-R4a `main` head from which the declaration descends. It freezes the
Python 3.12 / NumPy 2.5.2 / SciPy 1.18.0 / Stim 1.16.0 execution stack, target
30 exploratory plus 100 confirmatory replica blocks, 10,000 bootstrap
replicates, one-sided 95% RMSE upper bound, zero-failure gate, and three fresh
seed roots.

The target coordinates come directly from R3c's two point-estimate supports.
They are a post-R3c choice, which the config labels; every coordinate and
endpoint is nevertheless fixed before any R3d draw:

| support | parent cell | inherited endpoint interval | new endpoints |
| --- | --- | --- | --- |
| mapping | LiH / `jw` / `k=4` / pooled / ion-like | `(16384, 65536]` | `32768` |
| mapping | LiH / `parity` / `k=4` / pooled / ion-like | `(1024, 16384]` | `2048, 8192` |
| mapping | LiH / `bk` / `k=4` / pooled / ion-like | `(1024, 16384]` | `2048, 8192` |
| instance | BeH2 / `parity` / `k=2` / single-assignment / superconducting-like | `(4096, 16384]` | `8192` |
| instance | LiH / `parity` / `k=2` / single-assignment / superconducting-like | `(1024, 4096]` | `2048` |

Those are seven endpoint cells. They are geometric midpoints inside the
already-conservative parent intervals; no endpoint above the existing `65536`
ceiling is declared. Every endpoint is sampled rather than selected by its
exploratory block. Only the confirmatory block can tighten a parent interval:
a non-marginal failure raises its lower endpoint and a non-marginal pass lowers
its upper endpoint. An endpoint whose RMSE upper bound lies within 10% of the
1.6 mHa target is environment-marginal and therefore non-informative for
tightening. The parent rows are never redrawn, pooled with R3d, or reinterpreted.
Any missing endpoint, non-finite statistic, nonmonotone combined sequence, or
invalid interval makes the refinement indeterminate.

The future readout is deliberately one-directional. From the three mapping
intervals, form the conservative mapping-spread lower bound
`max(lower costs) / min(upper costs)`, clamped at one. From the two instance
intervals, form the conservative instance-spread upper bound
`max(upper costs) / min(lower costs)`. Only a strict first-greater-than-second
inequality permits `qr3_mapping_spread_larger_on_preregistered_support`.
Equality, overlap, or a failed refinement reports
`indeterminate_after_refinement`. The targeted point-support design cannot
establish a negative QR3 direction, cannot reselect global extrema after the
draw, and cannot support a mapping-wide claim.

The declaration landed result-free in merge commit `c9fe494`. The producer was
then frozen separately before the one authorized execution. Reproduce the
sampled record and its independent contract audit with:

```bash
python benchmarks/run_r3d_qr3_refinement.py --workers 4
python benchmarks/check_r3d_qr3_refinement.py --workers 4
```

The run reports all seven cells under the frozen stack and leaves both parent
records immutable:

| parent cell | confirmatory midpoint result | refined interval |
| --- | --- | --- |
| LiH / `jw` / `k=4` / pooled | `32768`: UCB `0.819173` mHa, pass | `(16384, 32768]` |
| LiH / `parity` / `k=4` / pooled | `2048`: `2.194747`, fail; `8192`: `0.876929`, pass | `(2048, 8192]` |
| LiH / `bk` / `k=4` / pooled | `2048`: `2.044669`, fail; `8192`: `1.044007`, pass | `(2048, 8192]` |
| BeH2 / `parity` / `k=2` / single-assignment | `8192`: `1.702140`, environment-marginal | unchanged `(4096, 16384]` |
| LiH / `parity` / `k=2` / single-assignment | `2048`: `2.936853`, fail | `(2048, 4096]` |

The mapping-support minimum is `2.1906417x`; the instance-support maximum is
`3.9997993x`. Because the former is not strictly greater than the latter, the
preregistered result is `indeterminate_after_refinement`. That overlap does not
license the negative direction: R3d did not refine all 187 global-extremum
cells and cannot reselect supports after observing the draw.

## Phase 16B third preregistration — grouping-aware (result-free)

The v2 experiment returned GO, and its own description names the largest
exclusion in its cost model: measurement grouping. That exclusion is symmetric
in the rules and asymmetric in effect — the incumbent's Pauli words collapse
into far fewer settings, while each real-time component needs its own circuit —
and the merged v2 description reports a post-hoc sensitivity in which
`h4_chain_100` falls to 0.87 and the verdict would become CONDITIONAL.

Post-hoc arithmetic on a frozen record is not an experiment.
`benchmarks/PHASE16B_V3_PREREGISTRATION.md` is the third, independent
declaration that asks the question properly. The v1 and v2 configs and records
stay exactly as committed.

```bash
python benchmarks/check_phase16b_v3_preregistration.py
```

Two things this gate checks that no earlier one needed.

**The covariance precondition.** Grouping makes within-group correlation
material: words sharing a setting are read from the same shots, and every pencil
entry is a linear combination of word expectations. This design carries that
covariance exactly rather than assuming it away — per setting it draws the
shot budget of bitstrings from the reference's exact product distribution in
that setting's shared basis, and estimates every word in the group as a parity
mean of the same draws. The argument works only because the reference is a
computational basis state, whose distribution in any product basis factorises
over qubits. The gate verifies that precondition on every required instance
(purity and amplitude support, `|11110000>` on all three) and refuses the
declaration otherwise, because for a superposition the honest treatment needs
the full joint distribution and this design does not supply one.

**The declared group counts.** What one setting costs is the exchange rate
between the two cost models, so the gate re-derives every number in
`measured_before_freezing` from the instance rather than reading it back: the
A-CASE word universe under no grouping, QWC, block-commuting at `k = 2` and
`k = 4`, and fully commuting (7 927 → 913 → 596 → 223 → 65), and the
Hamiltonian's traceless terms under the same partitions (184 → 68 → 9). The
`rt_hermitian` setting model charges `d` at `m * G_H`, so `G_H` is a priced
quantity and not background.

Everything the v2 gate checked still applies, the admission criterion included:
for every required instance the incumbent *and* at least one exact-propagation
real-time arm must reach the target in exact arithmetic within their declared
caps, read from zero-noise reachability alone.

The producer and result checker follow in the next section; the record is
written by the run documented there.

## Phase 16B third experiment — the run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase16b_v3_feasibility.py
python benchmarks/check_phase16b_v3_feasibility.py
```

The producer runs the budget sweep of v2 three times, once per grouping scheme,
and changes two things.

**Settings, not components.** A total budget is split across an arm's
*settings* under the active scheme rather than across its independent real
components, from the per-arm model in Section 3 of the design. The incumbent's
7 926 words become 913 QWC settings or 65 fully commuting ones; `rt_unitary`
still pays `2m`, because each `(lag, part)` is a distinct controlled-evolution
circuit with its own ancilla basis and two lags cannot share one setting.

**Covariance carried, not bounded.** Words sharing a setting are read from the
same shots, so v2's per-word variance bound is an unlabelled approximation once
grouping is on. Here the readouts are simulated, and the simulation is exact
rather than asymptotic because the reference is a computational basis state.
For a jointly measured commuting group, take the words' symplectic x-parts; a
maximal GF(2)-independent subset of them gives `k` words whose per-shot signs
are independent fair coins, since every nonempty product of them still has a
nonzero x-part and so has expectation zero on a basis state. Every other word's
sign is then `c_P` times a product of those coins, with `c_P = <b|P Q|b> = ±1`
for the Z-type operator `Q` that completes it. That identity holds per shot, so
the `n`-shot sample means of a whole group follow from Walsh-transforming one
`Multinomial(n, uniform on 2^k)` draw — `k ≤ n_qubits`, so a budget of `1e20`
shots is drawn as honestly as one of `1e4`, and a multinomial split keeps the
transform inside `int64` at the top of the grid. Two words correlate perfectly
when their x-parts agree and not at all otherwise; that is the true within-group
covariance of this reference, in closed form.

Nothing about that is asserted. Before any sampling, `verify_group_construction`
checks the closed-form pairwise identity — within an x-class, `c_P c_Q` must
equal the exact `<PQ>` — on every group of every partition. On QWC and ungrouped
settings, where a setting really is a per-qubit product basis, it additionally
draws literal bitstrings and requires the construction's predicted sign to match
the drawn one *shot for shot*, not on average.

Two readings the frozen text admits are recorded rather than resolved silently.
`rt_trotter`'s "full Hermitian pencil priced as `d`" is taken as `m(m+1)/2`
entries at `G_H` settings each; `rt_trotter` is a diagnostic and cannot promote,
so the reading does not reach a verdict. And under the `ungrouped` scheme the
per-arm setting model still applies, so `rt_hermitian` pays `m * |H|` settings
for `d` where v2 charged `d(k)` as a single estimand, which reprices the
candidate and not only the incumbent.

### This run did not satisfy its own continuity rule

The config freezes, before the experiment ran, that under the `ungrouped` scheme
this producer **must** reproduce v2's qualifying ordering. It does not: v2
qualifies `rt_hermitian` and `rt_unitary`, this run qualifies `rt_unitary`
alone, on all three required instances. The committed record therefore carries
`protocol_conformance.status = "deviating"`, and
`check_phase16b_v3_feasibility.py` withholds its conforming stamp, printing
`OK BUT DEVIATING` instead. **The evidence from this run is not that of a
protocol-conforming run**, and nothing below converts it into one.

The cause is that the declaration is internally inconsistent, and was so before
any of it ran. Section 3's per-arm setting model applies under every scheme, so
under `ungrouped` it prices `rt_hermitian`'s `d` at `m * G_H` — `m * 184` with no
grouping — where v2 charged `d(k)` as a single estimand. No run of this design
could have satisfied the continuity rule for `rt_hermitian`. That should have
been caught when the config was frozen and was not; a later declaration must not
freeze a cross-check its own cost model makes unreachable, and its
preregistration gate should test the frozen clauses against each other.

An explanation of why a preregistered check failed is not that check passing.
The rule is recorded as failed rather than reread into agreement, and the gate
derives that from the comparisons in the record rather than from the record's
own summary flag, so a record cannot exempt itself by asserting conformance. The
decision rule reads only the primary schemes, `qwc` and `fully_commuting`, and
never reads `ungrouped`, so the verdict itself is unaffected — but it is still
labelled by this deviation.

The config's continuity clause calls any `ungrouped` disagreement with v2 a
defect in this producer. It has already earned that reading once: the first run
of this module returned NO-GO under every scheme, `ungrouped` included, because
`whiten` and `solve_unitary` had been rewritten from memory rather than carried
over from v2. `whiten` intersected an eigenvector mask with a basis mask, and
`solve_unitary` dropped the rotation of the correlators by the energy shift and
built an `(m-1)` pencil instead of an `m` one — together putting `rt_unitary`'s
*zero-noise* error at 0.67 Hartree against v2's 6e-10, so the candidate never
reached the target at any budget. Nothing in the noise model or the grouping was
involved. All three solvers are now v2's unchanged, and
`tests/test_phase16b_v3_readouts.py` requires `whiten`, `solve_hermitian` and
`solve_unitary` to agree with the v2 producer's bit for bit, with a planted
spectrum as a correctness anchor so the two cannot be wrong together. The record
carries both readings of a residual disagreement; which one it supports is read
from it rather than predicted.

`check_phase16b_v3_feasibility.py` re-derives every per-scheme status, every
per-scheme verdict, and the overall verdict from the record's own medians under
the frozen rule. It first checks that the record carries the **whole declared
sweep** — the Cartesian product of priceable arms, their basis sizes, the three
regularizers and the seventeen budget decades — because a gate that audits only
the cells a record happens to carry establishes nothing about the ones it does
not, and deleting a single budget cell once left a record passing as complete.
It then holds the record to the frozen continuity rule as described above.
Beyond the v2 gate it requires that the incumbent's recorded
setting count actually falls under each primary scheme (a record that prices
grouping and then charges one setting per word is the v2 experiment relabelled),
that every arm's setting count recomputes from the declared model against the
`G_H` the record carries, that every readout arm carries a verification with
zero mismatches and a shot-for-shot literal check wherever a product basis
exists, and that the overall verdict is the least favourable primary scheme with
`ungrouped` excluded from that set.

## Phase 16B second preregistration — stronger incumbent (result-free)

The first decision experiment returned CONDITIONAL, and its own evidence says
the verdict was not about real-time Krylov: on every TFIM instance the incumbent
never reached the target in exact arithmetic, so the cost comparison was
censored. `benchmarks/PHASE16B_V2_PREREGISTRATION.md` records why, and this is
the second, independent declaration that answers it. The v1 config and record
stay exactly as committed.

```bash
python benchmarks/check_phase16b_v2_preregistration.py
```

The cause was structural rather than a tuning miss. For a computational-basis
reference `|b>` and a Pauli word `P`, `P|b> = (phase) |b XOR x(P)>`, so a
weight-≤`k` Pauli pool spans exactly the Hamming ball of radius `k` around `b`
and nothing else. On `tfim(4,J=1,h=1)` with `|0000>` the measured basis sizes
are 11, 15 and 16 at `k = 2, 3, 4` against predicted ball sizes 11, 15 and 16,
and the target is reached only at `k = 4` where the ball is the whole space.

The v2 declaration therefore runs the incumbent in its design regime: molecular
instances with an RHF reference and a singles-and-doubles excitation pool. The
required set is the `h4_chain` geometries that admit — 0.75, 0.9 and 1.0 Å,
each 8 qubits with reference support on 11 or 12 distinct energies.

Beyond the v1 checks the gate enforces an **admission criterion**: for every
required instance it recomputes, in exact arithmetic, that the incumbent *and*
at least one exact-propagation real-time arm reach the target within their
declared caps. It reads zero-noise reachability only — never a noisy
comparison, a shot count, or a ratio. Promoting an inadmissible instance to
required is refused, which is precisely what v1 could not detect. Where the
chemistry extra is absent the check reports a loud SKIP and fails any required
instance it could not verify, because an unenforced admission criterion is the
hole the gate exists to close.

The producer, record, and result checker for this declaration are future work.

## Phase 16B second experiment — the run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase16b_v2_feasibility.py
python benchmarks/check_phase16b_v2_feasibility.py
```

The producer runs the same two sweeps as v1 against the v2 declaration, with
three implementation differences the record documents:

* **Estimands are arrays, and the incumbent's pencil is one matrix-vector
  product** against coefficient matrices built once per basis. A-CASE on
  `h4_chain` carries a 7 927-word universe, and a per-replica Python loop over
  its terms would put the budget sweep out of reach.
* **The Trotter step is built densely**, not in the `MV` basis. It is the same
  object: the same `rotor` factors in the same order. The `MV` construction
  costs about five minutes per 8-qubit instance because a Trotterized
  propagator's Pauli support fills in. `verify_trotter_step` measures the two
  against each other and records the residual beside both unitarity defects;
  the tolerance is scaled to the reference's own defect, because the two cannot
  be required to agree more tightly than the reference agrees with itself. On
  `h4_chain` the `MV` path's defect is about 9e-10 and the dense path's about
  6e-14, so the dense construction is the more accurate of the two. The
  identity is a property of the construction, so it is checked once per
  (qubit count, microstep count) and reused.
* **Per-arm basis grids**, so arms are compared at matched accuracy rather than
  matched basis size.

`check_phase16b_v2_feasibility.py` re-derives every status and the verdict from
the record's per-cell medians under the frozen rule. It additionally requires
that admission still held at execution on every required instance, and that the
recorded Trotter verification is inside its tolerance with the dense path the
more accurate one.

## Phase 16B real-time Krylov feasibility — preregistration (result-free)

Phase 16B begins with a declaration, not an experiment:

```bash
python benchmarks/check_phase16b_preregistration.py
```

The checker validates `benchmarks/configs/phase16b_feasibility.json`: schema and
completeness, the absence of any result-shaped value, resolution of every named
builder, pool rule, arm and regularizer, and the strict phase-branch condition
`(U-L)*dt < 2*pi` on each instance under that instance's declared enclosure rule
(exact extremal eigenvalues at `n = 4`, the Pauli one-norm about the identity
shift beyond it), including that the enclosure actually contains the spectrum.

Two structural properties matter more than completeness and are re-derived
rather than trusted: the instance-status ladder is exhaustive and mutually
exclusive over its reachable predicate cube, and the combination table assigns
exactly one verdict to all sixteen ordered status pairs. The config also pins
`acase_pool.growth.exact_ground_energy` and `target_error` to null, so the
incumbent control cannot stop on the answer it is being compared against.

This command is static: it hashes and validates a declaration, draws no sample,
and computes no verdict. Its commit-order check is asked of git rather than of
the working tree — once the record exists, the declaring commit must be a strict
ancestor of the commit that introduced it. A shallow or absent checkout skips
that one check with a note instead of failing on it.

## Phase 16B real-time Krylov feasibility — the run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase16b_feasibility.py
python benchmarks/check_phase16b_feasibility.py
```

The producer runs six arms on four instances under two separate sweeps: an
absolute-error stress sweep over the `eps` grid, and a budget sweep mapping each
total-shot decade to per-component `eps` through the config's declared variance
bounds. `shots_to_target` is read only off tested budgets, never interpolated.
Real-time arms share standard-normal variates so their comparison is paired.
The run needs the `chemistry` extra for `h2_sto3g`; without it that instance is
skipped and the verdict is reported incomplete rather than guessed.

The committed record is `benchmarks/reference_results/phase16b_feasibility.json`
(schema `clifford_qc.phase16b_feasibility.v1`, 200 replicas per noisy cell,
`quantum_advantage_claim: false`, evidence `heuristic` throughout).

`check_phase16b_feasibility.py` does not resample. It re-derives every instance
status and the overall verdict from the record's own per-cell medians under the
frozen rule and fails if the recorded verdict is not the one that rule produces.
It also checks that no cell dropped a replica, that a censored incumbent cost
produced `UNDETERMINED` rather than standing in for a promotion, and that the
record claims no advantage, phase completion, or status-ledger update.

**Reading the result.** The verdict is `CONDITIONAL`: `h2_sto3g` is `PASS` and
`tfim4_crit` is `UNDETERMINED`. Both readings are limited, and the limits are
the finding rather than a caveat on it. The `h2_sto3g` reference carries weight
on only **two** distinct energies, a risk the config declared in writing before
execution, so a pass there is weak chemistry evidence. On every TFIM instance
the preregistered A-CASE pool never reaches the target even in exact arithmetic,
so its cost is censored and there is no matched incumbent to price against — the
real-time arms reach the target there, but against nothing. Changing that pool
now would be a new preregistration, not a rerun of this one; the prespecified
follow-up in the design document permits one estimator-variance refinement and
nothing else.

## Phase 16A time-evolved QSCI input

Like Phase 18, this ships an input rather than a result, so there is no
producer or record. Its correctness is the test module:

```bash
python -m pytest tests/test_time_evolution.py -q
```

Exact propagation (`expm_multiply` with the trace supplied, and the numpy-only
Lanczos route) is held to dense `scipy.linalg.expm` in the sector and the full
space. The test fails if the trace is left for SciPy to estimate. The Trotter
circuit is held to the `gates` product-formula unitaries exactly, and to its
declared error order. Pooled multi-time sampling must account for every shot,
and pooling a single state must reproduce `sample_state_input` draw for draw.
No test asserts that a time-evolved input helps QSCI; that comparison needs its
own preregistration.

## Phase 16A preregistration: time-evolved QSCI against matched selection (result-free)

The 16A input answers no question by itself. `benchmarks/PHASE16A_PREREGISTRATION.md`
declares the one comparison that decides whether it earns a place. Pooled
Trotter-circuit time-evolved QSCI must reach `1.6e-3` Ha within `2^6 … 2^16`
shots, and at that budget its determinant set must beat sample-independent
iterated selected CI of the same size (`run_control(kind="iterated_selected_ci")`).
H₂O CAS(8e,6o) and BeH₂ are required and H₄ is a diagnostic, all committed
FCIDUMPs.

```bash
python benchmarks/check_phase16a_preregistration.py
```

The gate draws nothing. It checks completeness and the absence of results.
It binds the FCIDUMPs and their provenance by SHA-256 for good, and
`time_evolution.py` and `selected_ci.py` only until the record exists. After
that, the record's provenance names the code that ran, and a later edit to
either file does not fail this gate.
It enforces a total status ladder in which a censored instance never yields
GO. It also tests the declaration's clauses against each other, the Phase 16B
v3 lesson: the budgets split evenly over the time grid, admission is read at
the grid's top, and the tie tolerance sits far below the target. It then
recomputes every number in `measured_before_freezing` from the committed
inputs: the time grid, the Trotter step counts the fidelity rule selects, and
the three admission clauses. It refuses any threshold a platform could flip.
It also checks the revision log, and once a record exists it requires the
config's *last* change to precede it.
This takes about forty seconds, mostly H₂O's Trotter circuits, and runs in the
structural CI matrix. `tests/test_phase16a_preregistration.py` holds each
clause against a deliberate mutation of the config. The producer below must
pass this gate before it draws.

## Phase 16A time-evolved QSCI comparison (executed once, `NO_GO`)

The producer and checker were committed before the record, so the code that
ran the declared experiment was fixed before any shot was drawn. The record
`benchmarks/reference_results/phase16a_te_qsci.json` comes from the one
declared run.

```bash
python benchmarks/check_phase16a_te_qsci.py        # replays replica 0 of every cell
python benchmarks/check_phase16a_te_qsci.py --replay-all   # every replica
python benchmarks/check_phase16a_te_qsci.py --no-replay    # rules and controls only
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase16a_te_qsci.py --out /tmp/phase16a.json   # a rerun elsewhere
```

**Verdict `NO_GO`.** Both required instances are FAIL.

| instance | shots to `1.6e-3` Ha | median M | candidate | iterated selected CI | paired median | candidate lower |
|---|---|---|---|---|---|---|
| H₂O CAS(8e,6o) | 2,048 | 28 | `1.06e-3` | `3.1e-4` | `+7.0e-4` | 0 of 100 |
| BeH₂ | 512 | 4 | `3.5e-5` | `3.5e-5` | `-1.8e-15` (tie) | 0 of 100 (85 ties) |
| H₄ (diagnostic) | 1,024 | 16 | `1.2e-3` | `4.2e-5` | `+1.2e-3` | 0 of 100 |

Errors are medians over 100 replicas, in Ha above the sector ground state, at
the candidate's first on-target budget. Exact propagation reaches the target at
the same budget as the Trotter circuit on every instance. Exact ground-state
sampling reaches it later on H₂O and H₄, and at the same budget on BeH₂. The
run took about a minute of sampling after the gate's forty seconds, and the
checker replays every replica in under two minutes. It sits in the manual
sampled matrix because it draws, like the other result checkers.

`check_phase16a_preregistration.py` now finds a record, so it also checks that
the config's last change precedes it. A clone whose history is cut off at
either commit (CI's depth-1 checkout) cannot answer that, so the check is
skipped with a note rather than failed.

The producer refuses before its first shot unless:

* the preregistration gate passes, including its admission recomputation;
* the run is the declared one: `--replicas` and `--instances` are for reduced
  runs to another `--out` path, never the committed one;
* no record exists yet, since the experiment runs once (`--overwrite` exists
  for a deliberate regeneration);
* the working tree is clean;
* the environment is one the committed records declare.

It then derives the time grid and Trotter step counts again and compares them
with `measured_before_freezing`; a mismatch makes that instance INVALID rather
than stopping the run. Every (instance, arm, budget, replica) cell is drawn
from its declared `SeedSequence` stream, which makes 9,900 QSCI solves: three
instances, three sampled arms, eleven budgets and 100 replicas. Both
sample-blind controls are evaluated at each candidate replica's configuration
count.

The checker trusts no summary field. It re-derives every median, p90,
shots-to-target, paired difference, status and the verdict from the
per-replica arrays, with a separate implementation of the frozen rule, and
recomputes both controls from the committed FCIDUMPs. It checks every seed
against the declared stream and every frozen number against the freeze. It
replays sampled cells from their seeds, and for the committed record path it
requires the config's last change to precede the record's commit.
`tests/test_phase16a_te_qsci.py` runs the whole pipeline on the Hubbard dimer,
which is outside the experiment. It holds producer and checker to the same
decision on random synthetic cells, and catches each tampered field with the
check written for it. It also re-derives the committed record's statistics
and verdict, which costs no draw, so the automatic test job guards the record
between the legacy track's explicitly dispatched sampled checks.

## Phase 15 preregistration: the H² support/cost preflight (count-free)

Phase 15's `SecondMomentBank` would hold the rows `K_ij = A_i† H² A_j` that
residual norms and energy variances need. Before any such row is formed,
`benchmarks/PHASE15_PREFLIGHT_PREREGISTRATION.md` (Q16) declares the preflight
that decides where the bank may be built.

```bash
python benchmarks/check_phase15_preregistration.py
```

The five banks are the frozen mapping-axis banks at their committed labels, the
same ones both Phase 2M records price. A bank is eligible when two clauses
hold:

* adding the second-moment rows keeps its word universe within ten times the
  `(S, H)` universe;
* its first- and second-moment coefficients together stay within 96,107,619,
  the largest count a committed run has held.

Both clauses are read again after pruning coefficients at `1e-9`, and a bank
whose status moves under that is not eligible.

The gate forms no `H²` and no second-moment row. It rebuilds each `(S, H)`
bank and requires the word universe, coefficient count and block to equal the
committed Phase 2M-A ledger. It checks that the storage anchor is the ledger's
largest committed count. It checks the premise of the symmetry ceiling word by
word: `H`, every generator and the whole `(S, H)` universe commute with both
spin-block parities, so no second-moment word can leave a sector of `4ⁿ/4`
words. From that ceiling it derives that no 8-qubit bank can fail either
clause, that H₂O CAS(8e,6o) is the one decisive bank, and that the reachable
verdicts are FULL and RESTRICTED. The config must say the same. The FCIDUMPs,
the mapping-axis config and the ledger are bound by SHA-256. The multivector
product and the Pauli kernel, which define what a row's support is, are bound
until a record exists.

This takes about twelve seconds and runs in the structural CI matrix.
`tests/test_phase15_preregistration.py` holds each clause against a deliberate
mutation of the config. It checks the sector predicate against an independent
Pauli product over every word on two and four qubits, and its closure under
products on the Hubbard dimer, which is not declared. The producer below must
pass this gate before it forms `H²`.

## Phase 15 H² support/cost preflight (executed once, `FULL`)

The producer and checker were committed before the record, so the code that
counted the declared rows was fixed before any row was formed. The record
`benchmarks/reference_results/phase15_h2_preflight.json` comes from the one
declared run.

```bash
python benchmarks/check_phase15_h2_preflight.py      # recounts every row of every bank
python benchmarks/check_phase15_h2_preflight.py --banks h4 beh2   # recount a subset
python benchmarks/check_phase15_h2_preflight.py --no-recount      # rules, arithmetic, dense check
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase15_h2_preflight.py --out /tmp/phase15.json   # a rerun elsewhere
```

**Verdict `FULL`.** Every bank is ELIGIBLE.

| bank | `\|U_SH\|` | `\|U_SH ∪ U_K\|` | word ratio | `T_SH + T_K` | share of anchor |
|---|---|---|---|---|---|
| h4 | 7,371 | 8,192 | 1.11 | 218,921 | 0.2% |
| h4_converged | 7,927 | 8,192 | 1.03 | 612,601 | 0.6% |
| beh2 | 1,815 | 2,048 | 1.13 | 25,765 | 0.03% |
| h2o_cas8e6o | 143,117 | 868,150 | 6.07 | 7,719,726 | 8.0% |
| hubbard_2x2 | 5,537 | 13,940 | 2.52 | 45,561 | 0.05% |

H₂O CAS(8e,6o) was the one bank either clause could bind. Its `H²` has 24,902
words against `H`'s 551, and its largest row has 438,976 terms. No coefficient
anywhere lies in `(1e-12, 1e-9]`, so every status reads the same at both
thresholds. Every row reproduces the dense second moments to `1.1e-14`. The
run took about two minutes, 114 seconds of it on H₂O, at a process peak of
765 MiB. The checker's full recount costs the same and runs in the structural
CI matrix; `--no-recount` takes under two seconds.

The producer refuses before it forms `H²` unless:

* the preregistration gate passes, including its recomputation of every frozen
  number;
* the run is the declared one: `--banks` is for runs to another `--out` path,
  never the committed one;
* no record exists yet, since the preflight runs once (`--overwrite` exists for
  a deliberate regeneration);
* the working tree is clean;
* the environment is one the committed records declare.

For each bank it forms `H2 = H * H` once. Then, one column at a time, it forms
each row `A_i.dagger() * (H2 * A_j)`, counts it and discards it, so memory
holds one column and the word sets rather than the second-moment bank. The
strict counts drop, from those same objects, every coefficient at or below
`1e-9`. Each row, paired with the reference, must reproduce
`⟨ψ|A_i†H²A_j|ψ⟩`. The check value comes from dense statevectors as the Gram
matrix of `H A_j|ψ⟩`, with no multivector product. The block must be positive
semidefinite, and every word must lie in the spin-parity sector.

The checker trusts no summary field. It re-derives every total from the
per-row counts and checks each union against the bounds of its two sets. It
re-derives both clauses at both thresholds, each status, the eligible banks,
the verdict and its quoted consequence, with its own implementation of the
rule. It recompares every pairing against the dense second moments. By
default it also recounts every row through the declared products, and each
count and word-set digest must match exactly. For the committed record, it
requires the config's last change to precede the record's commit.

`tests/test_phase15_h2_preflight.py` runs the pipeline on two banks built on
the Hubbard dimer, which is outside the declaration. It holds the support
counts to an independent dense Pauli decomposition, and drives one bank over a
lowered anchor to exercise RESTRICTED end to end. The producer, gate and
checker must agree on every clause outcome, and each tampered field must be
caught by the check written for it. No test forms `H²` on a declared bank.
It also re-derives the committed record's sums, statuses and verdict without a
recount, and checks that the producer will not overwrite the record.

## Phase 15 SecondMomentBank and its validation

The preflight's FULL verdict licenses `SecondMomentBank`
(`clifford_qc/subspace/second_moment.py`) on the five banks. It registers
`H2 = H * H` as one projected observable of a `MatrixElementBank`, so each row
is the bank's own `A_i.dagger() * (H2 * A_j)`: the row the preflight priced.
From the block it gives every Ritz root's true residual
`||(H − E)|Ψ⟩||² / ⟨Ψ|Ψ⟩`, the quantity [PLAN.md §4.4](docs/plan/04-method.md#44-residual-norms-need-a-second-moment-bank) reserves the name
"residual norm" for, and the energy variance of any state in the span. The
variance is reported signed. A root is `resolved` only when its variance
exceeds `1e-12` times the magnitude it cancels. The values are exact
pairings; no finite-shot estimator of the block is offered.

```bash
python -m pytest tests/test_second_moment.py tests/test_second_moment_validation.py -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_second_moment_validation.py      # writes benchmarks/reference_results/second_moment_validation.json
python benchmarks/check_second_moment_validation.py      # re-derives every check and recomputes every bank
python benchmarks/check_second_moment_validation.py --no-recompute   # checks and summary only
python benchmarks/check_second_moment_validation.py --banks h4 beh2  # recompute a subset
```

The producer refuses any bank the preflight record does not list as eligible.
On each licensed bank it checks three routes against one another:

* the block against the Gram matrix of `H A_j|ψ⟩`, computed from dense
  statevectors through `PauliLinearOperator` with no multivector product;
* every root's variance against the residual of the reconstructed state,
  computed the same way;
* the rows' word universe, coefficient counts and word-set digest against the
  preflight record.

| bank | roots (resolved) | worst variance disagreement / scale | ground residual |
|---|---|---|---|
| h4 | 9 (9) | 3.0e-15 | 7.56e-2 Ha |
| h4_converged | 15 (14) | 2.8e-15 | 4.98e-2 Ha |
| beh2 | 5 (3) | 2.8e-15 | 2.34e-3 Ha |
| h2o_cas8e6o | 9 (9) | 7.3e-15 | 0.152 Ha |
| hubbard_2x2 | 9 (9) | 9.4e-16 | 1.52 t |

The worst disagreement is at least 137 times inside the resolution, and each
block matches its dense Gram matrix to `1.1e-14`. The run takes about three
minutes, 180 seconds of it on H₂O, and the checker's recomputation costs the
same. It runs in the structural CI matrix.

`tests/test_second_moment.py` holds the block to a dense `B†H²B` and every
residual to `reference.dense_residual_norm` on the Hubbard dimer. It checks
that a complete basis has no resolved residual. On the declared H₄, BeH₂ and
Hubbard 2×2 banks, the counts and word-set digest must equal the committed
preflight record. `tests/test_second_moment_validation.py` runs the producer
and checker on the dimer, and catches each tampered field.

## Phase 15 runtime storage gate

`clifford_qc/subspace/second_moment_storage.py` implements the Phase 2M
coefficient-storage gate for blocks beyond the five historical banks.
`SecondMomentBank(bank, indices=None, *, storage_policy=None)` runs
`second_moment_storage_preflight(bank, indices, policy=...)` before forming
`H²` or registering its observable. Omitted indices fix the block to the
generators present at construction. The default
`SecondMomentStoragePolicy(max_coefficient_occurrences=96_107_619)` uses
Q16's coefficient anchor as a finite budget.

The preflight forms no operator products or new rows. It combines support
products with affine GF(2) XOR ceilings to bound retained `(S, H, K)` rows,
`H²`, its action caches, existing inputs and other cached objects, and one
output-row temporary. Every bank uses the same analytic bound; a bank name,
historical result or qubit count grants no exception. The five historical
banks retain their exact-validation evidence within its original scope.
Packed coefficients and streaming `(S, H)` rows do not reduce the bound for
`K`: projected-observable rows remain retained object multivectors.

An accepted instance exposes `.storage_preflight` and its fixed `.indices`.
Later calls may use subsets, but cannot widen the block or use a mutated
Hamiltonian, reference, approved generator or derived `H²`. Construct a new instance to
preflight a different block; rebuild the matrix-element bank after changing
its inputs. Unrelated caches added later are reassessed before further work;
the approved block's own rows and actions stay within its reserved bound.
Rejection raises `SecondMomentStorageError`, whose `.report` exposes the
bound and budget; dense or matrix-free residual oracles remain available.

Automatic convergence reporting and `refined_ritz_root` preflight
`result.indices`, excluding unretained candidate directions from the new
second-moment block. Pass a `SecondMomentStoragePolicy` through
`ConvergenceConfig(storage_policy=...)`, directly to `SecondMomentBank`, or
via `refined_ritz_root(..., storage_policy=...)` to declare another finite
budget.

```bash
python -m pytest tests/test_second_moment_storage.py tests/test_second_moment_storage_gate.py -q
```

This is a sparse coefficient-occurrence bound. It does not bound Python
container overhead, multiplication accumulators, transient bytes or peak
RSS, and supplies no finite-shot measurement licence. It adds no molecular
experiment, changes no frozen outcome and establishes no overall Phase 2M
pass. Phase 15 remains partial at 50%.

## Phase 15 preregistration: variance extrapolation (fit-free)

`benchmarks/PHASE15_EXTRAPOLATION_PREREGISTRATION.md` (Q17) declares whether
energy-variance extrapolation earns a place beside the Ritz energy. Each
frozen basis is grown in a fixed order, so its prefixes form a trajectory
`(σ²_M, E_M)`. A straight line through the last three points is read at
`σ² = 0`, and a bank IMPROVES when that at least halves the final Ritz error
against the exact sector ground energy. The rule is required only in its
domain, the frozen filter `σ_f ≤ gap/2`: H₄, converged H₄, BeH₂ and H₂O.
Hubbard 2×2 is a diagnostic.

```bash
python benchmarks/check_phase15_extrapolation_preregistration.py
```

The gate computes no prefix variance and fits nothing. It recomputes each
bank's exact sector ground and first excited energies, and requires the
ground energy to equal the FCIDUMP's provenance FCI. It recomputes the final
Ritz energy from `(S, H)` and requires it to equal the SecondMomentBank
validation record's, reads the final variance from that record, and
re-derives the domain and so the required banks. It also checks the
declaration's clauses against each other: the window fits every required
basis, every required bank has an error to improve, and the claimed
reachable verdicts are the reachable ones. The inputs are bound by SHA-256,
and `second_moment.py` and `linalg.py` only until a record exists.

The config's rationale read the cutoff as ground-state dominance, and that
does not follow: a two-level state with 99% excited weight passes it. The
config cannot change after the record, so
`benchmarks/configs/phase15_variance_extrapolation_clarification.json`
corrects the reading with its provenance. It quotes the rationale verbatim,
binds the config by SHA-256, and changes no rule. It carries each bank's
energy bound `p₀ ≥ 1 − (E_f − E₀)/gap`. The gate requires that bound above one
half on every required bank, and each final Ritz state inside its
`(N, S_z)` sector. The bounds are 0.990, 0.997, 1.000 and 0.964.

This takes about nine seconds and runs in the structural CI matrix.
`tests/test_phase15_extrapolation_preregistration.py` holds each clause
against a mutation of the config or the clarification. It checks the fit on
synthetic lines, on the two-level contamination picture its rationale rests
on, and on a real trajectory on the undeclared Hubbard dimer. The next section
gives the executed test.

## Phase 15 variance extrapolation (executed once, `CONDITIONAL`)

`benchmarks/run_phase15_variance_extrapolation.py` ran the declared test once
and wrote `benchmarks/reference_results/phase15_variance_extrapolation.json`.
The record reads **`CONDITIONAL`**. Errors are against the exact sector ground
energy, and the gain is the final Ritz error over the extrapolated one:

| bank | role | final Ritz error | extrapolated error | gain | status |
|---|---|---|---|---|---|
| `h4` | required | 3.0e-3 Ha | −1.5e-3 Ha | 2.01 | IMPROVES |
| `h4_converged` | required | 7.7e-4 Ha | −1.6e-3 Ha | 0.48 | WORSENS |
| `beh2` | required | 3.3e-6 Ha | −3.9e-6 Ha | 0.84 | WORSENS |
| `h2o_cas8e6o` | required | 1.4e-2 Ha | 2.8e-3 Ha | 5.03 | IMPROVES |
| `hubbard_2x2` | diagnostic | 0.86 t | −2.1 t | 0.41 | WORSENS |

Every deterministic check holds on every bank. Under the frozen consequence,
the rule may ship as a diagnostic named for H₄ and H₂O, never as an
estimator. H₄ clears the bar of 2 by 0.3%, and it is a prefix of converged H₄.
On three required banks the extrapolated energy lies below the exact ground
energy. [`PLAN.md` §5, Phase 15](docs/plan/05b-phases-15-19-g-r.md#phase-15--second-moment-bank-track-c-complete-on-declared-scope) gives the bounded reading.

The checker re-derives the committed record and rebuilds every bank in about
three minutes, most of it H₂O. It runs in the structural CI matrix:

```bash
python benchmarks/check_phase15_variance_extrapolation.py
python benchmarks/check_phase15_variance_extrapolation.py --no-recompute   # seconds
```

Regenerating the record is deliberate, and the producer refuses it without
`--overwrite`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase15_variance_extrapolation.py --overwrite
```

The producer re-runs the preregistration gate, recomputation included, and
refuses before any prefix variance if it fails. It also refuses a dirty tree,
an environment no committed record declares, an existing record without
`--overwrite`, and a `--banks` subset aimed at the committed path; `--out`
writes elsewhere. Per bank it builds one `SecondMomentBank` over the full
frozen basis and solves each prefix as a top-left corner. The record holds
`E_M`, `σ²_M` and the resolved flag for every prefix, the window fit read off
the gate's own rule and ladder, and the declared deterministic checks. A
failed check makes the bank INVALID, and the verdict reads the required banks
only. Fits over two- and four-prefix windows and over every resolved prefix,
and the oracle Temple bound, are diagnostics.

The checker trusts none of the record's summary fields. It requires the config
unchanged since the run and each bank's frozen numbers equal to the config's.
Every fit is refitted from the recorded trajectory with its own closed-form
regression, and every fitted field must agree, the residual RMS included. The
errors, gains, statuses, verdict and quoted consequence follow under its own
statement of the rule. Each deterministic check, and each row's residual norm,
resolved flag, nearest-eigenvalue distance and Weinstein flag, is re-derived
from the values it rests on. It then rebuilds every bank and requires every
field of every row, the dense window residuals, the units, the checks and the
status to reproduce. Every rebuild tolerance comes from the rebuilt
cancellation scale, so a record cannot widen its own; without the rebuild the
scale is bounded only below. `--no-recompute` skips the rebuild and
`--banks` restricts it. `--record` names another record. On the committed
path it also requires, through the gate, that the config's last change
strictly precede the record's commit.

`tests/test_phase15_variance_extrapolation.py` runs both on two undeclared
toys. LiH CAS(4e,4o) with five generators falls inside the domain, and its
singles leave the Hartree–Fock Ritz state unchanged, so its window variances
differ only by rounding. That is the case revision 1 exists for, and the
window must not extrapolate. The Hubbard dimer with three generators falls
outside the domain and does fit. The tests check that the two statements of
the fit, the ladder and the verdict agree, and that each tampered record
field is caught. They also re-derive the committed record without a rebuild,
and check that the producer refuses to overwrite it.

## Phase 15 exact convergence reporting

`clifford_qc/subspace/convergence.py` ships a reporting interface over the
already validated exact second moments. It introduces no new experiment or
benchmark outcome. Its executable validation is:

```bash
python examples/acase_convergence.py
python -m pytest tests/test_convergence.py -q
```

The example is a bounded two-qubit toy. `run_acase` accepts
`convergence=ConvergenceConfig(residual_tolerance=...)`, also available as
`ACASEConfig.convergence`. At termination it shares one `SecondMomentBank`
across the tracked roots and reports only their retained block. Selection,
growth and the stopping reason are unchanged. Reporting is off by default,
its runtime is separate from `growth_seconds`, and its observable rows and
coefficients are included in the final resource ledger. It does not construct
the candidate frontier's second moments. The runtime storage gate above
automatically preflights `result.indices` before constructing its block;
`ConvergenceConfig(storage_policy=...)` can declare an explicit finite budget.

`convergence_report(result, ConvergenceConfig(...))` also works on a fixed
bank solve. The versioned `ConvergenceReport.as_dict()` carries the root's
Ritz and Rayleigh energies, signed variance, true residual norm, cancellation
scale, variance-resolution floor, basis size, effective rank, conditioning,
last energy change when supplied, and stopping reason. `residual_status`
reads `within_tolerance`, `above_tolerance`, `unresolved`, or `invalid`.
Variances at or below their numerical floor are unresolved; a variance below
minus that floor is invalid. Clipping the norm of a negative or rounded-zero
variance does not produce a successful residual assessment. The floor is a
numerical convention, not a confidence bound, and the tolerance is in the
Hamiltonian's units rather than a universal ground-energy target.

Ground-state dominance is a separate assessment. Without a
`GroundStateReference(E0, E1, source)` it reads `not_assessed`, even for an
exact excited eigenstate. When an independently established spectrum is
supplied, the ground-weight lower bound is
`max(0, 1 - (E_Rayleigh - E0)/(E1 - E0))`, capped at one for rounding.
A bound strictly above one half reads `ground_dominated`; otherwise dominance
is `not_established`. A Rayleigh energy significantly below `E0` reads
`inconsistent_reference`. The caller must establish that the spectrum belongs
to this Hamiltonian and contains the state; a sector spectrum needs a sector
check, and projected Ritz roots do not qualify. The interface performs no FCI
solve, establishes no sector membership, and is not a measured certificate.

`variance_extrapolation_diagnostic(prefix_residuals)` exposes Q17's frozen
last-three-prefix straight line, with positive-slope and resolved,
distinguishable-variance requirements. It consumes existing ground-root
`RitzResidual` values and builds no rows. Its output names the frozen `h4`
and `h2o_cas8e6o` banks as the scope of the committed improvement evidence;
other bases inherit no improvement claim. It is labelled nonvariational and
not an estimator, and never enters a stopping decision. Tests reproduce all
five committed fits without recomputing a prefix variance, and independently
check dense residuals, stalled growth, excited eigenstates, numerical
cancellation, multiple roots, and retained-block storage under object,
packed and streaming backends.

## Phase 15 folded-spectrum roots and their validation

`clifford_qc/subspace/folded.py` projects the folded operator `(H − ω)²` onto a
span as `F(ω) = K − 2ωH + ω²S`, from the three blocks `SecondMomentBank`
already pairs. The roots of `F(ω)c = μSc` are the span's stationary values of
`‖(H − ω)Ψ‖²/⟨Ψ|Ψ⟩`. Each root's state carries two inclusion intervals with no
spectral reference: `ω ± √μ` and the Weinstein interval `E ± σ`, both widened by
their resolution floors. They hold for interior roots as well as the ground
root. `refined_ritz_root(result, k)` takes the lowest root at a Ritz value, the
refined Ritz vector, whose residual never exceeds the Ritz vector's own.
Its automatic second-moment construction preflights `result.indices` and
accepts an explicit finite policy via `storage_policy=...`.
`FoldedSpectrum.minimize_variance(start)` iterates `ω ← E` without ever raising
`μ`, and stops at a variance stationary point of the span. The values are exact
pairings under `SecondMomentBank`'s storage licence; nothing here estimates the
block from samples.

```bash
python -m pytest tests/test_folded_spectrum.py tests/test_folded_spectrum_validation.py -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_folded_spectrum_validation.py      # writes benchmarks/reference_results/folded_spectrum_validation.json
python benchmarks/check_folded_spectrum_validation.py      # restates every check and rebuilds every bank
python benchmarks/check_folded_spectrum_validation.py --no-recompute   # restatement only
```

The producer refuses any bank the H² preflight record does not license. On each
licensed bank it refines every Ritz root and runs the minimization from the
ground Ritz value. Each folded value, energy and variance is checked against
the state rebuilt from dense statevectors. Every interval must hold an exact
eigenvalue of the reference's `(N, S_z)` sector, once the basis vectors are
checked to stay in that sector. The checker holds every root and every
minimization step to `μ = σ² + (E − ω)²` within the resolution floor. Its
rebuild re-solves each recorded step at that step's own target, so only the
step count may drift across platforms. `tests/test_folded_spectrum.py` holds the block
to `B†(H − ω)²B` and the roots to the dense generalized eigenproblem on the
Hubbard 1×3 chain. It also checks both intervals against the full spectrum,
shift invariance, the refinement inequality, and the monotone iteration and
its variance-stationary fixed point. `FoldedSpectrum` accepts the truncation
options of `solve_projected` but refuses a nonzero `overlap_ridge`, which would
solve the pencil in a different metric.

The committed record validates all five banks. Every refined root matches its
dense state within the floors. Every target and Weinstein interval holds an
exact sector level. The minimization is monotone and converges on every bank.
Ground-root residuals `‖(H − ω)Ψ‖`, in each bank's energy units, at the ground
Ritz value `θ₀` for the first two columns and at the fixed point `ω = E` for the
third:

| Bank | Ritz vector | Refined vector at `θ₀` | Minimized (iterations) | Levels isolated by one Weinstein interval |
|---|---|---|---|---|
| `h4` | 0.07555 | 0.07396 | 0.07396 (4) | 0 |
| `h4_converged` | 0.04977 | 0.04901 | 0.04901 (3) | 0, 7, 10, 15 |
| `beh2` | 0.002344 | 0.002335 | 0.002335 (2) | 0, 8, 16 |
| `h2o_cas8e6o` | 0.1519 | 0.1512 | 0.1512 (3) | 0 |
| `hubbard_2x2` | 1.520 | 0.9517 | 0.8679 (20) | none |

Refinement tightens the ground residual by 0.4–2.1% on the four molecular
banks. Minimizing from there changes it by less than four parts in a million.
Interior levels are bracketed alone only on the `h4_converged` and `beh2`
bases. On Hubbard 2×2, refinement cuts the ground residual by 37%, but the
refined vector's energy is already `−8.898 t` against `θ₀ = −9.239 t`. The
minimization ends at `E = −8.788 t`, next to the fourth distinct sector level
`−8.828 t`. So a smaller residual there tracks a nearer excited level, not the
ground state. This is the exact layer only; the measured block, and the folded
roots built on it, remain.

## Phase 15 preregistration: the measured-residual cost (ratio-free)

`benchmarks/PHASE15_MEASURED_RESIDUAL_PREREGISTRATION.md` (Q18) declares
whether a finite-shot second-moment estimator is worth building on the five
licensed banks. The H² preflight priced its words and coefficients and
excluded grouping and shots. This declaration prices those. Its statistic is
the residual norm's asymptotic shots over the energy's, at one matched
standard error:

```text
R = (G_U · V_σ²) / (4 σ² · G_SH · V_E)
```

`G` counts single-assignment QWC settings, and `V` is a linearized
estimator's variance at one uniform shot per setting, from exact reference
variances. A bank is AFFORDABLE when `R ≤ 10`, under the mapping-axis
protocol and, on the 8-qubit banks, under the scalable cover as well.

```bash
python benchmarks/check_phase15_measured_residual_preregistration.py
```

The gate forms no second-moment row and no residual functional, groups no
combined universe and computes no group variance. It recomputes each bank's
basis, rank, Ritz gap and ground energy from `(S, H)`, and requires the
energy to equal the SecondMomentBank validation record's. It requires each
raw `(S, H)` universe, identity included, to match the Phase 2M-A ledger and
the H² preflight record. It regroups the measured universe, the raw one
without the identity, under its declared protocol. The setting count must
equal the mapping-axis JW arm's: 913, 913, 353, 24,334 and 1,406. It reads
`σ²`, the cancellation scale and the raw combined universe's size and
SHA-256 from their committed records. It checks the clauses against each
other and the claimed reachable verdicts, and refuses any result-shaped key
in the config. The inputs are bound by SHA-256. The product, bank,
second-moment, solver, grouping, energy-functional and mapping-axis code, the
Phase 15 gate that builds the banks, and this gate itself stay bound only
until a record exists.

The gate also holds the declared estimator, which the producer imports:
`residual_functional`, the first-order weights of `σ²` including the Ritz
vector's own movement, and the frozen finite-difference rule.
`tests/test_phase15_measured_residual_preregistration.py` exercises it on
the undeclared Hubbard dimer. There it matches finite differences, has zero
reference mean, and is unchanged by a constant shift of `H`. Dropping the
Ritz-vector term fails the rule. The tests also hold each clause of the gate
against a mutation of the config. The gate takes about half a minute, most of
it regrouping H₂O, and runs in the structural CI matrix. The producer below
must pass this gate before it forms a second-moment row.

## Phase 15 measured-residual producer and result checker

The producer and checker ship before the record, so the code that prices the
declared banks is committed before any ratio exists.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase15_measured_residual_preflight.py   # writes benchmarks/reference_results/phase15_measured_residual_preflight.json
python benchmarks/check_phase15_measured_residual_preflight.py   # re-derives and rebuilds every bank
python benchmarks/check_phase15_measured_residual_preflight.py --banks h4 beh2   # rebuild a subset
python benchmarks/check_phase15_measured_residual_preflight.py --no-recompute    # rules and arithmetic only
```

The producer refuses before it forms a second-moment row unless:

- the preregistration gate passes, including every frozen number and the
  lineage of every bound file;
- the run is the declared one: no bank subset writes the committed path;
- no record exists yet, since the preflight runs once;
- the working tree is clean;
- the environment is one the committed records declare.

For each bank it rebuilds the `S`, `H` and `K` rows over the retained block,
and requires the raw combined universe to reproduce the H² preflight's size
and SHA-256. It forms the energy functional (`ritz_functional`) and the
residual functional (the gate's `residual_functional`) at the exact
reference means, and checks the latter against finite differences along the
two frozen directions. Under each declared protocol it partitions both
measured universes, sums the exact per-setting variances, and reads `R`, the
status and the verdict with the gate's own rule.

The checker trusts no summary field. Under its own statement of the rule it
re-derives every ratio and Neyman ratio from the recorded settings and
variances, checks each Neyman sum against its Cauchy–Schwarz bound, and
re-derives each finite-difference outcome, deterministic check, status, the
verdict and its quoted consequence. It reads the variance, the cancellation
scale and the energy-variance reference from the committed validation and
mapping-axis records rather than from the record. By default it then rebuilds
every bank, and every field must reproduce to 1e-9 relative. The exceptions
are each finite-difference `numeric` value, which may move by its own
rounding floor, and the Neyman diagnostics, which may move by 1e-3 relative.
A Neyman sum adds the roots of per-setting variances. A setting whose
variance is exactly zero computes as rounding, and its root is not small:
bounded at 10³ ulps per such setting, this reaches 3.3e-4 of H₂O's energy
sum, so these sums are not reproducible to 1e-9 across platforms.

`tests/test_phase15_measured_residual_preflight.py` runs both on two banks
built on the undeclared Hubbard dimer, which reach PROHIBITIVE and AFFORDABLE
and so the RESTRICTED verdict. It holds the per-setting variances to a dense
computation with no multivector product. It also draws word means with each
setting's exact covariance at 10⁶ shots and re-solves the measured pencil:
the spread of the nonlinear `σ̂²` matches the linearized `V/N` to within its
sampling error. Each of 27 tampered fields is caught by the check written for
it. A forgery whose numbers agree with each other, and a finite-difference
value moved by half its tolerance, are caught only by the rebuild. The next section gives the declared run.

## Phase 15 measured-residual cost preflight (executed once, `INVALID`)

`benchmarks/run_phase15_measured_residual_preflight.py` ran the declared
preflight once. It ran from clean tree `4916944`, which already carried the
declaration, its revision 1, the producer and the checker. The environment
was the one `check_record_environment.py --constraints` derives: Python
3.12.3, NumPy 2.5.2, SciPy 1.18.0 and Stim 1.16.0, with single-threaded BLAS.
The run took 405 s at 1.98 GiB peak RSS, 379 s of it on H₂O. The record,
`benchmarks/reference_results/phase15_measured_residual_preflight.json`, was
committed alone.

```bash
python benchmarks/check_phase15_measured_residual_preflight.py                 # re-derive and rebuild every bank
python benchmarks/check_phase15_measured_residual_preflight.py --no-recompute  # re-derive only
```

**Verdict: `INVALID`.** Hubbard 2×2 fails
`linearization_matches_finite_differences`. Along the `functional` direction
the central difference of the nonlinear pipeline gives `20.63030458`; the
analytic derivative is `20.63033985`. The difference, `3.53e-5`, exceeds the
frozen tolerance `2.07e-5`. Along `sh_gaussian` the two agree to `7.8e-11`.
One INVALID bank makes the verdict INVALID, and no status is read from the
run.

The other four banks pass every check, including the reproduction of the
mapping-axis energy settings and, on converged H₄ and BeH₂, its committed
energy variances. Their recorded ratios, which no clause reads now:

| bank | `G_SH` | `V_E` | `G_U` | `V_σ²` | `R` | `R` (alternative) |
|---|---|---|---|---|---|---|
| H₄ | 913 | 0.0625 | 881 | 0.838 | 567 | 563 |
| converged H₄ | 913 | 0.0608 | 881 | 0.818 | 1,311 | 1,322 |
| BeH₂ | 353 | 0.00755 | 353 | 0.0306 | 184,358 | 184,358 |
| H₂O CAS(8e,6o) | 24,334 | 0.110 | 41,774 | 9.37 | 1,579 | none declared |
| Hubbard 2×2 (INVALID) | 1,406 | 1.21 | 1,709 | 194 | 21.0 | 17.2 |

The settings and variances are under the mapping-axis protocol. `V` is in
Ha² (`V_E`) and Ha⁴ (`V_σ²`) at one shot per setting, and in *t* units for
Hubbard.

A post-hoc sweep, not preregistered and not in the record, repeats the failed
Hubbard check at six steps:

| step | `\|difference − g·d\|` | tolerance | ratio to the previous step |
|---|---|---|---|
| `2e-3` | `1.41e-4` | `2.07e-5` | |
| `1e-3` (frozen) | `3.53e-5` | `2.07e-5` | 4.00 |
| `5e-4` | `8.82e-6` | `2.08e-5` | 4.00 |
| `2.5e-4` | `2.20e-6` | `2.10e-5` | 4.00 |
| `1.25e-4` | `5.51e-7` | `2.13e-5` | 4.00 |
| `6.25e-5` | `1.37e-7` | `2.20e-5` | 4.02 |

The discrepancy is the step's own `O(h²)` truncation error, and the analytic
linearization is correct. The frozen step was calibrated on the dimer alone,
and it is too coarse for the frozen tolerance on the bank whose residual is
largest against its gap. `tests/test_phase15_measured_residual_preflight.py`
reproduces all six steps of the sweep, their outcomes and their ratios. It
also re-derives the committed record
without a rebuild, and checks that the producer refuses to overwrite it.

The preregistration permits no follow-up. The finite-shot second-moment
estimator is therefore neither licensed nor closed by this run. A new
declaration would be needed to decide it, and it would be written after
every ratio was seen. The checker rebuilds every bank in about seven minutes
and runs in the structural CI matrix.

## Phase 18 fragment-solver callback

The embedding boundary ships as an interface, not as a record: there is no
producer, and nothing here is a benchmark result. Its correctness is the test
module:

```bash
python -m pytest tests/test_fragment_solver.py -q
```

It needs no optional extra; the molecular fragments are the committed H₄ and
LiH CAS(4e,4o) FCIDUMPs. The density matrices are checked entry by entry
against `⟨a†a⟩` built from the package's own fermion operators, on a random
complex state that conserves nothing. Each solver's spin-summed RDMs,
contracted with the FCIDUMP integrals, must recover that solver's own energy to
`1e-10`. The hybrid's reconstructed-state RDMs must agree with the projected
route, which never forms the state. The RDM index and ordering conventions are
in `CONVENTIONS.md` under *Density matrices*.

## R2b raw-pool fermion-mapping axis

The five predeclared mapping arms are constructed in
`clifford_qc/fermion_mapping.py`:

- `jw`, `parity`, and `bk` are invertible CNOT-only changes of occupation-bit
  basis; parity uses prefix parities and BK uses Fenwick-tree intervals;
- `parity+2q` and `bk+2q` expose spin-up and total occupation parity on two
  encoded qubits, derive their signs from declared `(N,S_z)`, and use the
  shared `Restriction` to rotate, fix, and delete them.

The committed experiment holds the physical generator labels fixed across
representations and evaluates H₄, BeH₂ CAS(4e,4o), equilibrium H₂O CAS(8e,6o),
and the open 2×2 Hubbard model. Run the implementation tests, rebuild the stamped
record, and run its independent checker with:

```bash
python -m pytest tests/test_fermion_mapping.py -q
python -m pytest tests/test_mapping_axis.py tests/test_grouping_packed.py -q
python benchmarks/run_mapping_axis.py
python benchmarks/check_mapping_axis.py
```

The gate compares the transported and JW projected `(S,H)` matrices, basis
size, retained rank, condition number, Ritz values, and reference energy. Pure
encoding arms additionally require a Pauli-word-universe bijection. At small
qubit count, every arm is checked against an independently materialized full or
fixed-parity dense spectrum. H₂O exceeds the declared ten-qubit dense-oracle limit;
the record states that exclusion explicitly while retaining the projected-matrix,
operator-transport, Ritz, reference-energy, leakage, and encoding gates. Every
numerical error is stored with its comparison scale and tolerance, and the checker
recomputes each gate. A sector-changing generator or incorrectly declared reference
sector aborts.

Two record fields are compared on an absolute rather than a relative scale.
`error_millihartree` and `exact_subspace_bias_millihartree` are both
`subspace energy - exact energy`: a residue of order `1e-3` mHa left by energies of
order `1e4` mHa, so seven significant digits are lost to cancellation before any
comparison happens, and the residue's own magnitude is not the scale its arithmetic
can reproduce. Measured across `OMP_NUM_THREADS=1` and `=8` on one machine, the
BeH₂ values move by `1.5e-10` mHa — enough to fail a `1e-10` gate and leave the
checker's verdict depending on the thread count. They are therefore gated at
`1e-8` mHa absolute, which clears the observed spread by ~70× while staying five
orders below the smallest bias the record reports and eight below the 1.6 mHa
target. This is the same discipline as the tie-break above: where reduction order
can be made irrelevant it is, and where it cannot — a cancellation residue is not
bit-reproducible across BLAS reduction orders — the tolerance is set by the
physical scale and stated rather than tuned until the gate passes.

`benchmarks/configs/mapping_axis.json` pins the five-arm order, selected raw-pool
labels and source-row hashes, the grouping protocol for each system, 8000 raw shots
per setting, the single-assignment estimator, the 1.6 mHa target, and all four
inputs. H₄ (both banks), BeH₂, and Hubbard use the established largest-degree
greedy. H₂O alone uses the scalable full-basis-seeded first-fit cover; its setting counts are
constructive upper bounds and are excluded from the cross-instance QWC verdict.
Neither protocol claims a minimum coloring.

The committed `JW/parity/parity+2q/BK/BK+2q` setting counts are
`913/533/351/615/403` for H₄, `913/533/351/615/405` for H₄-converged,
`353/41/27/41/27` for BeH₂,
`24334/17118/9908/18108/8759` for H₂O, and `1406/798/457/907/478` for Hubbard.
QR2 passes for every arm. Structural QR3 excludes `h4_converged` from the
cross-instance denominator because it is the same physical H4 instance as `h4`
at a second subspace budget; it remains in the record as subspace-robustness
evidence for P5. The corrected ratio-versus-ratio QR3 comparison is negative: mapping spread is not smaller than instance spread for matched-greedy
QWC settings (`13.074×` versus `3.983×`) or mean word weight (`1.571×` versus
`1.489×`). Fixed-shot card rows are derived projections, not independent evidence,
because QWC uses no two-qubit measurement gates. **Accuracy-matched QR3 no longer
abstains at this tier.** `h4_converged` clears the exact subspace-bias floor at
`0.766 mHa` on all five arms, so `qr3.accuracy_matched` reads
`eligible_for_cross_instance_comparison` over `[h4_converged, beh2]` where it read
`insufficient_eligible_instances`. Its prices remain `asymptotic`; this producer
does not replace R1's nonlinear exact-oracle shot search, and at *that* tier the
second instance is deferred for a different reason (see the cost-layer section
above).

The original plan also named `G(k)` and coverage across protocol rungs. They are
explicitly recorded as a post-registration deferral to R3; this fixed-QWC record
does not claim to test that protocol interaction.

Ordinary reproduction consumes the committed H₂O FCIDUMP and does not require a
live chemistry build. To regenerate that immutable input with the chemistry extra:

```bash
python benchmarks/make_h2o_fcidump.py
```

The emitted provenance pins the geometry, active space, PySCF version, independent
CASCI energy, and FCIDUMP SHA-256. A changed orbital gauge changes the digest and
must be reviewed as a new benchmark input, not accepted as harmless record drift.

## R4a contextual-interaction preregistration (result-free)

R4a begins with a declaration, not an experiment:

```bash
python benchmarks/check_r4a_preregistration.py
```

The checker binds the reviewed BeH₂/JW input and R3S margin-stop bank to four
ordered arms (`C0`, `C_CS`, `C_ACASE`, `C_CS+ACASE`). It also freezes the
reference-conditioned contextual-stabilizer selection rule, canonical
coefficient/code tie-break, signs, independence and commutation gates,
fixed-qubit ladder, structural admission thresholds, measurement grid, future
seed namespaces, accuracy/censoring rules, and three device cards.

This command is static. It hashes already-reviewed inputs and validates the API
and declaration; it does not select stabilizers for BeH₂, solve a projected
bank, draw samples, report a cost ratio, or classify QR5. The declaration
authorizes exactly one later structural screen, whose record must land in a
separate commit. It authorizes no sampled execution: every arm must first pass
the frozen `0.533333…` mHa bias-margin and `2048` nonidentity-word gates.

The selection API itself is covered independently:

```bash
python -m pytest tests/test_contextual_restriction.py \
    tests/test_r4a_preregistration.py -q
```

`select_contextual_stabilizers` is NumPy-only. The compilation and projection
tests require the `stim` extra because `compile_contextual_restriction` builds
and verifies the stabilizer tableau. Exact symmetry use continues through the
strict `Restriction.transport`; only the explicitly named contextual projection
may remove Hamiltonian terms, and it reports their fraction of the non-identity
Hamiltonian Hilbert–Schmidt norm so a scalar energy shift cannot dilute the diagnostic.

## R4a contextual structural screen (completed; no sampling)

The one structural execution authorized above is reproduced and gated by:

```bash
python benchmarks/run_r4a_contextual_screen.py
python benchmarks/check_r4a_contextual_screen.py
python -m pytest tests/test_r4a_contextual_screen.py -q
```

The producer walks all seven frozen contextual rungs and reports each of the
four arms in the preregistered order. Every row includes the basis size before
and after scalar-free projected deduplication, annihilated and duplicate source
indices, active qubits, absolute bias against the common dense sector energy,
the non-identity-normalized Hamiltonian removal fraction, non-identity word
universe, and constructive block-commuting setting counts for `k = 1, 2, 4, 8`.
The checker regenerates every value and derives every gate flag and the
largest-passing-rung decision rather than trusting the stored summary.

The screen is negative: no contextual rung admits all four arms. The complete
27-vector full-QSE control has `0.0033015` mHa bias but `14,350` non-identity
words, above the frozen `2,048` operational ceiling. A-CASE alone passes both
gates (`0.0695037` mHa, `1,223` words). The contextual QSE arm compresses to
`997` words at rung 2 and fewer thereafter, but its best bias is `5.3452775`
mHa; the contextual A-CASE arm annihilates both nonidentity bank directions
already at rung 1 and has `5.8994523` mHa bias. Both contextual biases exceed
the preregistered `0.5333333` mHa margin.

Accordingly `selected_contextual_rung` is null and R4a stops without sampling.
The full-QSE ceiling failure is an operational screen rejection, not infinite
cost or proof that the bank cannot be priced. The contextual bias floors are
above the `1.6` mHa accuracy target as well as the stricter margin, but this
structural record still reports no `C(epsilon)`, ratio, `Delta`, or QR5
classification.

## G1 pre-encoding structural preconditioner (numpy only)

[`PLAN.md` §3.5](docs/plan/03-algebra.md#35-the-ga-structural-preconditioner-contract-g1-measured-g2g3-retired) declares five filters that restrict a candidate pool *before* a
fermion-to-qubit encoding is chosen, and §14 records that the section has "no
quantitative content whatsoever" until this record exists. QG1 is the question
that decides whether Track G exists: does pre-encoding algebraic restriction
remove candidates the package's existing post-encoding filters keep?

```bash
python benchmarks/run_g1_structural_preconditioner.py
python benchmarks/check_g1_structural_preconditioner.py
```

Nothing is sampled, no energy is computed, and no chemistry extra is needed. The
whole record is candidate counts and exact actions on a computational
determinant: a Pauli word maps a basis state to one other basis state times a
unit-modulus phase, so the action layer is exact up to the candidates' own
coefficients, with no eigensolve, no projector, and no `2^n` intermediate.
Roughly 70 seconds on one core.

**The deliverable is the marginal in the order applied, per pool — never an
aggregate.** Filters A–D have post-encoding analogues in
`clifford_qc.subspace.symmetry` that the package has applied since Phase 4, so
counting their removals as new content double-counts shipped machinery. The
chain runs `A, B → D → C → E` and each stage records what entered, what
survived, and which labels it removed.

**Two pools, because a marginal is a property of a pool.** The Majorana monomial
pool (Hermitian monomials of degree `0..4` over the `2n` generators) is §3.5's
own, and it is wide enough that A and B have something to remove. The
determinant-excitation pool is the one the mapping and cost records are built
on. Reporting a marginal from the wide pool as though it applied to the narrow
one is the central error available here, so both are measured and every
statement names its pool. The config refuses an excitation pool built with
`conserve_sz` already applied: that would report a vacuous filter as a measured
zero marginal.

**Gate 1 — filters A–D reproduce the existing post-encoding filters.** On every
pool and instance, the survivors of A, B, D and C are exactly the set
`reference_sector_leakage` accepts, with the annihilated-reference exception
counted as a rejection. The checker requires an *empty symmetric difference* in
both directions, not equal counts. On the excitation pool a second, independent
form of the same gate holds: A–D land on exactly the set
`determinant_excitations(conserve_sz=True)` keeps — the pool every mapping and
cost record uses. Disagreement is a bug in one of the two paths and blocks the
phase; it is not a finding.

**Gate 2 — filter E's marginal is reported separately**, because it is the only
filter with no post-encoding analogue. The record carries the number of distinct
Pauli words entering E under the package's own `scalar_free_key` identity, so a
removal cannot be explained as deduplication.

**Filter C runs through the shipped `Restriction`**, not a second implementation
of `P_s A P_s`. `Restriction.transport` moves the Hamiltonian, the reference and
the candidates together, so §3.5's congruence rule holds by construction, and R4's
contextual-subspace comparator shares the one implementation. The declared arm is
`parity+2q`, which fixes two stabilizer qubits; an identity restriction would make
C vacuous by construction rather than by measurement.

**Filter B is reference-conditioned, and the record measures why that matters.**
Global commutation `[A,Q] = 0` is sufficient for sector preservation and not
necessary; the condition A-CASE needs is `(Q − q_target) A ψ_ref = 0`. On the
Majorana pool the global commutant admits `37` candidates against the
reference-conditioned `549`, so a filter B written as the global test would
reject `512` candidates the shipped reference-aware path accepts — failing gate 1
outright — and would foreclose §7.4's excited-state track on the way past. The
`(γ_2p γ_2p+1)² = −1` witnesses are computed per register for the same reason:
§3.5's argument that the real `Cl(2n,0)` branch is vacuous for these stabilizers
rests on that square, so the record carries it as a number rather than a claim.

**The result, on BeH₂, H₄ and Hubbard 2×2 at 8 qubits.** Filters A–D reproduce
the existing accept set exactly on both pools and all three instances — that is
the required agreement, not a finding. Filter E's marginal splits by pool: it
removes `522` of the `549` candidates reaching it on the Majorana pool, over
entrants that are all distinct Pauli words, and it removes **nothing** on the
excitation pool. At the matched degree cap the `27` surviving Majorana classes
reach exactly the determinants `{identity} ∪` the `26` rank-≤2 excitations reach —
same set, no candidate on either side the other misses. So the chain
*reconstructs* the pool the package already builds rather than producing a
different or smaller one.

QG1's falsifier is the conjunction "A–D agree **and** E removes nothing", and it
does not fire: E has content on the pool §3.5 specifies. But the content is
pool-dependent, and the checker re-derives the verdict from the measured fields
so it cannot be written by hand.

**What the record does not license.** No resource claim of any kind, and no
statement that either pool is cheaper to measure. E's marginal on the Majorana
pool removes redundancy the excitation builder never creates, so it may not be
reported as a reduction of the pool the mapping records use. The filters are
pre-encoding in the sense that none of them consults the encoding — each is a
function of the Majorana index data, the declared conserved quantities and the
reference. They are *not* computed in an encoding-free representation: this
package's only arithmetic substrate is the Jordan–Wigner Pauli image, as
`CONVENTIONS.md` states.

**The degree sweep bounds the correspondence.** On BeH₂ the Majorana pool's
action-equivalence class count runs `9 → 27 → 35 → 36` at degree caps
`2, 4, 6, 8`, against the `36`-dimensional `(N=4, S_z=0)` sector. The excitation
reach is matched at degree `4` and nowhere else, and the checker requires exactly
that: a match above the cap would mean the cap is not what makes the comparison
valid, and a mismatch at it would invalidate the comparison. A wider pool reaching
more determinants is the pool being wider, not a filter finding more.

**The character probe records an interaction worth knowing before §7.4.** §3.5B
requires the target character to be a parameter from the first commit. Run under
a declared `(N=4, S_z=1)` character, filter B admits `240` candidates instead of
`549` — the parameter is live at the filter that owns it. But the declared
restriction arm fixes its stabilizer signs from the *reference* sector, so filter
C then annihilates all `240` and the chain returns an empty admissible pool
rather than an error; without a restriction, `12` survive. The character and the
restriction arm are therefore not independent declarations: §7.4's track needs
both moved together, and a G1 that let them drift would close that track at
filter C while §3.5B's requirement at filter B still looked satisfied.

## Phase 2M-A bank storage ledger (numpy only)

Phase 2 made repeated adaptive solves credible by retaining every built pair,
and the larger molecular records then exposed the other side of that decision:
two OOM failures whose cause [`PLAN.md` §5, Phase 2M](docs/plan/05a-phases-0-14.md#phase-2m--memory-bounded-matrix-element-bank-adjunct-ad-done-disk-backed-storage-deferred) records as a calibrated extrapolation
rather than a measurement. 2M-B proposes packed CSR/SoA storage and 2M-C
proposes frontier eviction. Neither can be gated without the baseline it is
supposed to beat, and the number the plan carries — the byte ratio between the
packed representation and the `dict[int, complex]` in front of it — is written
there as a hypothesis to measure.

```bash
python benchmarks/run_bank_storage_ledger.py
python benchmarks/check_bank_storage_ledger.py
python -m pytest tests/test_bank_storage_ledger.py -q
```

Nothing is sampled, no energy is reported as a result, and no chemistry extra is
needed. Under ten seconds on one core.

**Three populations, because they answer different questions.** The five frozen
mapping-axis banks, at their committed `selected_labels`, give the
bytes-per-coefficient rate across 8 and 12 qubits and two decades of coefficient
count; the checker rebuilds every one. Two small exact-A-CASE arms give the
retained-against-frontier ratio, which a fixed label list cannot produce because
it never rejects a candidate. The seven committed molecular records supply the
scale that actually failed, and they are **read, not rerun**: `T_coeff` comes
back from `cached_operator_bytes / 24` exactly as §5 specifies, and the checker
re-reads every quoted field from `molecular/results/` rather than trusting it as
transcribed.

**The packing hypothesis measures 3.75×, not the plan's working 4.8×.** Pooled,
one resident nonzero coefficient costs `89.92` bytes against the packed model's
`24`; per bank the rate runs `85.24`–`96.19` bytes, so the headroom available to
2M-B is `3.552`–`4.008×`. That clears 2M's `3×` go/no-go with less margin than
the plan's `116`-to-`24` figure implied, and the difference is not noise: the
rate is measured on live objects and the `116` was an estimate.

**The rate is deduplicated by object identity, and that correction is 4.7%.**
The word product is memoized, so every row carrying a word holds the *same*
word-code integer object. A per-row sum counts that one allocation once per row
and overstates what packing could recover — in the direction that flatters the
phase. The record carries `shared_boxed_slots` beside `distinct_boxed_objects`
so the size of the correction is visible, and the checker requires the two to
account for exactly two boxes per coefficient.

**Reuse uses one population.** `coefficient_occurrences` counts every resident
row, including rejected/frontier rows held by `retain_all`, while `word_universe`
is the selected-subspace measurement cost. The record therefore adds
`resident_word_universe` and defines `coefficient_reuse` as
`T_coeff/resident_word_universe`; the mixed `T_coeff/word_universe` quotient is
named `coefficient_occurrences_per_selected_element_word`. The old molecular records do
not preserve rejected-row word unions, so their true reuse multiplicity is left
unavailable rather than inferred from mismatched populations.

**A measurement-calibrated attribution, not a direct large-bank measurement.**
Applying the minimum observed small-bank rate to each committed row's recovered
`T_coeff` attributes `63.4%`–`72.4%` of recorded peak RSS to resident coefficient
payload on the four large banks (both BeH₂ rows and both H₂O rows). That rate is a
low-rate sensitivity point, not a proven lower bound: CPython dictionary capacity
is discontinuous. Together with the two independent OOM witnesses in §5, the
stable majority attribution supports the diagnosis that the bank dominated the
failed runs. The three small rows are reported separately rather than averaged in:
`hf` carries a `2.94` GiB peak against `0.06` GiB of attributed payload, which is a
per-run baseline unrelated to the bank.

Peak is the denominator that carries the claim and delta is reported beside it.
`adaptive_peak_rss_delta_bytes` subtracts the resident size at the *start* of the
adaptive block, so a process that had already allocated and freed memory hands
the bank pages the allocator still holds; the bank grows into them and the delta
understates it. That is not hypothetical — §5 records a sequential run that
carried BeH₂'s bank into H₂O's baseline — so the delta fraction is a lower bound
whose denominator depends on run history, while the peak fraction is not.

**Eviction headroom, which is not an achieved reduction.** The committed rows
retain `3.0%`–`8.8%` of the pairs they built, so `91.2%`–`97.0%` is frontier or
rejected-candidate storage; the adaptive arms here reproduce the effect at
`16.7%` and `10.2%` on a live frontier. A policy that discards those rows pays
recomputation or I/O for them, and 2M-C is required to report that cost rather
than present the freed bytes alone.

**One allocation neither lever reaches.** `_word_mul_unchecked` is memoized at
`maxsize=1_000_000`. Counting only each entry's key and value tuple containers
gives a `120,000,000`-byte = `0.112` GiB floor; boxed referents are excluded
because they may be shared, as are the cache hash table and LRU nodes. 2M-B's
packing and 2M-C's eviction leave that cache in place — a packed bank meeting its
`3×` target still carries it. The record prices the *ceiling* rather than the current fill,
because hits, misses and live entries are cumulative over the process: measured
here at `1.50M` against `1.54M` hits for the same banks with and without an
unrelated warm-up. On the small banks the floor exceeds the resident payload;
on the committed molecular banks it is a constant beside rows one to three
decades bigger, so it is not a competing explanation for the OOM failures.

**The record carries no go/no-go outcome.** 2M's gate asks for a measured
reduction from an implementation that does not exist yet, a streaming policy
that bounds live rows, and the stretched-H₂O `M = 31` configuration completing
below 15 GiB. None of the three is evaluable here. `verdict` is
`baseline_only_no_go_no_go_evaluated` and the checker fails any other value: a
baseline that quietly graded itself is the failure this phase exists to prevent.
Nothing here licenses a combined packing-and-eviction figure, and no
multiplicative composition of the two levers follows from it.

**Measured bytes are interpreter-dependent and are compared as such.** Dict
capacity, integer boxing and object headers are CPython implementation details,
not portable constants, and the environment contract pins the interpreter's
minor version but not its patch release. The checker therefore compares the
measured-byte fields under a declared `2%` relative tolerance — wide enough for
an object-layout drift, far tighter than the tens of percent a change in the
retained representation would move them — while every count, pair and packed
byte stays exact.

## Phase 2M-B packed CSR/SoA row store (numpy only)

Phase 2M-A measured the baseline: `85.24`–`96.19` bytes per retained coefficient
as a `dict[int, complex]` entry against a packed model of `24`. That established
headroom. This record measures the reduction an implementation delivers.

`clifford_qc/subspace/packed.py` holds one canonical global word table and CSR
rows over it; `MatrixElementBank` selects it with `storage="packed"` plus
`layout="interleaved"` or `"soa"`.

```bash
python benchmarks/run_packed_bank_storage.py
python benchmarks/check_packed_bank_storage.py
python -m pytest tests/test_packed_bank.py tests/test_packed_bank_storage.py -q
```

Nothing is sampled, no energy is reported as a result, and no chemistry extra is
needed. About two minutes on one core — ten banks under three backends.

**The object backend stays the package default, deliberately.** 2M-A's committed
record prices it and 2M-D's equivalence matrix has to rebuild it, so a phase that
changed the default before its own gate was graded would invalidate the baseline
it is graded against. `check_bank_storage_ledger` passes beside this record.

**Generation order is part of the contract.** `MV.trace_pairing` iterates the
*smaller* operand's dict in insertion order, and 54–84% of resident rows are
smaller than the reference, so the row drives the summation for most entries.
Storing a row's words ascending — the natural CSR choice — moves 4–17% of `S` and
`H` entries by up to `3.1e-13`, breaking `_build_pair`'s promise that the bank
reproduces `solver.projected_matrices` "to the last bit". Each row therefore
carries ascending `indices` for binary-search probes *and* a `generation`
permutation replaying emission order: `4 + 4 + 16` is the same `24` bytes
`MV.memory_estimate` has always modelled.

**Equivalence is checked before any byte is believed.** Every priced bank is
built under both backends and compared — `S` and `H` bitwise via `array_equal`,
identical labels, and eight structural fields — and the producer *refuses to emit
a row that fails*. A byte reduction quoted from a bank whose answers moved is
worth nothing.

**The word table holds no Python objects.** The obvious implementation — a `list`
of codes beside a `dict` mapping code to index — measured at `101.4` bytes per
word: `8.5` of list pointers, `36.9` of dict slots, `28.0` of boxed code
integers and `28.0` of boxed *index* integers, since every assigned index above
CPython's small-integer cache is its own object. What replaces them is an int64
array of codes in assignment order and an open-addressed int32 slot array at half
load — `16.3`–`22.7` bytes per word as measured across the priced banks.

**Retained bytes decompose into three terms, not two.** Packed rows and the word
table are pure numpy; the third term is the distinct word-code integers. The
numpy table does not reference them, but they stay resident through the bank's
own `_universe` under *either* backend, and the object backend's walk charges
them once — so the packed side charges them once too. Omitting them would credit
packing with an allocation it never removed, and the checker fails a record that
reports zero for them.

**The reduction is a function of coefficient reuse, not a constant.** Packed rows
cost exactly `24.00` bytes per coefficient on every bank; the shared table and
word-code terms are paid per distinct *word*. So the total is
`24 + (table + shared)/reuse`, where reuse is `T_coeff/W`:

| bank | n | M | reuse | object B/coef | packed B/coef | reduction |
|---|---|---|---|---|---|---|
| `hubbard_2x2` | 8 | 9 | 1.51 | 96.19 | 55.78 | 1.72× |
| `h2o_cas8e6o` | 12 | 9 | 2.45 | 91.99 | 44.65 | 2.06× |
| `beh2` | 8 | 5 | 3.77 | 95.41 | 35.94 | 2.65× |
| `h4` | 8 | 9 | 7.16 | 85.24 | 30.27 | 2.82× |
| `beh2_M27_sz` | 8 | 27 | 9.60 | 93.73 | 28.70 | **3.27×** |
| `h4_converged` | 8 | 15 | 16.39 | 87.43 | 26.70 | **3.27×** |
| `beh2_M53_full` | 8 | 53 | 17.49 | 95.00 | 26.57 | **3.57×** |
| `h4_M27_sz` | 8 | 27 | 27.99 | 86.66 | 25.58 | **3.39×** |
| `lih_M27_sz` | 8 | 27 | 28.90 | 86.17 | 25.53 | **3.37×** |
| `h4_M53_full` | 8 | 53 | 50.88 | 92.85 | 24.87 | **3.73×** |

Two readings matter and they are different numbers. Row-only, the representation
reaches `3.55`–`4.01×` on every bank — that is a property of the packing. The
*total*, which is what the process holds, is graded instead, because grading on
rows alone would be the flattering reading of a gate that exists to be failed.

**No bank is a net loss, and that changed.** Before the word table moved off
Python objects, `hubbard_2x2` at reuse `1.51` measured `0.94×` — packing cost
*more* than the dictionaries it replaced. It now measures `1.72×`, and the
lowest reuse clearing the `3×` gate fell from `17.49` to `9.60`. The record still
carries a `banks_where_packing_costs_more` list, now empty, and the checker fails
a record whose list disagrees with its own measurements in either direction.

**Where the gate crosses, and why the bank set had to span reuse.** The five
frozen mapping-axis banks sit at reuse `1.5`–`16.4`; the committed molecular banks
carry selected-word ratios `35.1`–`154.9`, whose resident reuse is unknown. The extended banks are pool
prefixes at a declared basis size, built only to raise reuse — the `conserve_sz:
false` rows carry `S_z`-violating excitations and are storage instances, not
physics, so no energy of theirs is reported. Together they span `33.8×` in reuse,
and the threshold they locate is *separated*: the lowest reuse clearing `3×` is
`9.60`, the highest failing is `7.16`. Historical molecular ratios are upper
bounds on resident reuse and cannot establish that those banks exceed `9.60`. The
ladder is not strictly monotone in reuse — the object backend's own bytes per
coefficient vary across banks too — so the record reports the largest violation's
magnitude rather than only the boolean.

**What is graded, and what is not.** Phase 2M's go/no-go has three clauses. This
record grades the first — at least a `3×` reduction in retained coefficient
storage at unchanged `T_coeff` — and returns
`reached_on_measured_banks_historical_banks_ungraded`. Streaming and process
feasibility are assessed separately. **Nothing here licenses a claim that
Phase 2M passes.** The historical measurements remain unchanged. Their ratio
is resident coefficients per selected-subspace word, an upper bound on true
resident reuse that cannot establish a 3x saving.

**The intern probe is vectorised over a whole row.** A numpy open-addressing probe
is a Python loop where a `dict` lookup was C, and it runs once per coefficient
occurrence — `859` ns a word against a dict's `94`. Most of those calls are hits:
a bank at reuse fifty sees each word about fifty times and assigns it once. So
`intern_many` computes the first probe for an entire row in numpy and falls back
to the scalar path only for entries it does not settle — an empty slot, or a
collision landing on some other word. That measures `289` ns a word, `3.0×` faster
than the scalar probe and `3.1×` slower than a dict that costs six times the
memory. End to end a packed bank build is `1.48×` the object backend, down from
`1.58×`.

Resolving hits against the slot array as it stands when the batch starts is safe
even though the fallback may grow the table underneath: assigned indices never
move, so an index read before a rehash is still that word's index after one.
`tests/test_packed_bank.py` walks the same code sequence through both paths
across several growths and requires them to agree batch by batch — a bulk path
that disagreed anywhere would hand a row the index of some *other* word, which no
later check would catch.

**Costs still recorded rather than smoothed over.** The read path remains slower —
an uncached re-solve costs ~20× the object backend — because every coefficient
crosses a numpy-to-Python boundary to keep the arithmetic bit-identical. Pricing
that time against the memory is 2M-D's job. `interleaved` and `soa` hold identical
bytes on every bank — checked, not assumed — and `soa` measured marginally slower,
so `interleaved` is the default.

## Phase 2M-D stretched-H₂O `M = 31` under a 15 GiB ceiling (numpy only)

Phase 2M's go/no-go names one end-to-end test: the previously failing
stretched-H₂O `M = 31` configuration completing below 15 GiB without shrinking its
candidate pool, word universe, or basis budget. This is that configuration, run.

```bash
python benchmarks/run_packed_h2o_feasibility.py
```

Roughly three hours on one core and needs ~10 GiB of RAM, so it is a manual run
rather than a CI gate. No chemistry extra is needed: the integrals come from the
FCIDUMP the failing run itself wrote, checked by digest.

**Nothing is shrunk.** The candidate pool is the pipeline's own
`determinant_excitations` at rank 2 with no cap — 140 candidates against a
1,086-word Hamiltonian at 14 qubits. The budget is `max_size = 30`, which is
`M = 31` once the identity is counted. The exact ground energy feeding the oracle
stop is read from the committed record rather than recomputed, because it is an
input to the stopping rule and not a result this test produces.

**The ceiling is enforced, not observed.** A sampling thread watches
`/proc/self/statm` and interrupts the main thread the moment resident memory
crosses 15 GiB. A run the kernel kills reports neither the peak it reached nor how
far it got, and cannot say whether it died at the ceiling or at whatever the host
happened to have.

**Result — both backends complete.**

| arm | M | peak RSS | adaptive delta | pairs | `T_coeff` | wall |
|---|---|---|---|---|---|---|
| object | 31 | 9.69 GiB | 9.54 GiB | 3,906 | 91,969,227 | 31.6 min |
| packed | 31 | 5.56 GiB | 1.76 GiB | 3,906 | 91,969,227 | 140.9 min |

Both return **bitwise identical** ground energies (`-74.717183835061`) and identical
basis labels, on the same pairs and the same `T_coeff` — the strongest equivalence
evidence in the phase, and at production scale rather than on a test bank.

**The clause passes, and it does not discriminate.** Its premise was that this
configuration fails on a 15 GiB machine. On a clean single-molecule process it does
not: the object backend — the representation the failure was attributed to — fits
with 5.3 GiB to spare. A gate both arms pass cannot measure what packing
contributed.

**The ~18 GiB figure that premise rested on was wrong.** It scaled BeH₂'s `M = 31`
peak by the Hamiltonian word ratio, `(1086/666) × 10.75 = 17.5` GiB. But H₂O's own
committed `M = 21` run already carries its larger word count, so multiplying by the
ratio counts it twice. Scaling that run's own 6.53 GiB linearly in `M` predicts
9.64 GiB against the 9.69 measured — agreement to 0.5%. [`PLAN.md` §5, Phase 2M](docs/plan/05a-phases-0-14.md#phase-2m--memory-bounded-matrix-element-bank-adjunct-ad-done-disk-backed-storage-deferred) and the
comment in `molecular/run.py` are both corrected.

**So what did kill it?** [`PLAN.md` §5, Phase 2M](docs/plan/05a-phases-0-14.md#phase-2m--memory-bounded-matrix-element-bank-adjunct-ad-done-disk-backed-storage-deferred) already records the candidate and it is not
the bank's representation: a sequential run held BeH₂'s 11.2 GiB bank as H₂O's
starting point, and `11.2 + 9.7` does not fit in 15. That is the defect the
producer's explicit inter-molecule delete and `gc.collect()` already repaired, and
this measurement is what turns that from the more likely of two explanations into
the only one left standing.

**Two caveats, stated rather than smoothed.** The two arms share one process and
the packed arm runs second, so its *peak* carries allocator pages the object arm
freed but did not return, while its *delta* does not — which makes `1.74×` an
understatement of the peak reduction and `5.4×` on delta the cleaner figure.
Running each arm in a fresh process is the fix, and it has not been done. And the
packed arm is **4.46× slower** here against `1.48×` at `n = 8` — a scaling
regression this phase has measured but not diagnosed.

**What this does not establish.** Not that Phase 2M passes. Its go/no-go has three
clauses: 2M-B graded the storage reduction, this is the end-to-end one, and the
streaming-policy clause belongs to 2M-C and is tested separately. This historical
run is entirely `retain_all` and does not measure the new eviction policy.

## Reusable preparation and streaming selection

See [molecular/PIPELINE.md](molecular/PIPELINE.md) for the independent `prepare`, `solve`, and optional
`validate` commands, cache identity, coefficient lifetime boundary, and numerical
regressions. `benchmarks/profile_pipeline.py` runs a small TFIM profile in one
process; run separate processes for each storage/policy arm. It is diagnostic
performance evidence and does not replace the molecular acceptance matrix.


## Q18-S1: separate post-hoc residual-cost successor

The original Q18 INVALID record and config are immutable. The separately declared
successor keeps the five banks, uniform QWC protocols, matched-standard-error
ratio and tenfold bar; its derivative check uses all four fixed steps and requires
both final Richardson estimates and their stability. It is post-hoc on these
banks because the original ratios and Hubbard sweep were already inspected.

```bash
python benchmarks/check_phase15_residual_successor_declaration.py
# After committing the declaration and code, from a clean pinned environment:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase15_residual_successor.py
# After a successor record exists:
python benchmarks/check_phase15_residual_successor.py
python benchmarks/check_phase15_residual_successor.py --no-recompute
```

The producer writes only its own declared path and refuses an existing record;
the checker supplies regeneration without replacing it. The record is committed
alone after the declaration and code. The independent checker restates the
Richardson rule, cost arithmetic, allocation counts and decision, and rebuilds
every endpoint, function and per-setting variance. Integer allocation uses exact
variances, charges 64 unperformed pilot shots per setting and a positive production
floor, and reads at sigma/100 precision on both sides. It is an oracle diagnostic
with no estimator licence, sampled pilot, coverage claim or device-time claim.

`tests/test_phase15_residual_successor.py` validates an undeclared dimer against
an independent dense density perturbation and SciPy generalized eigensolve,
rejects a dropped Ritz-vector response, checks floors and overhead, and catches
forged summaries and a self-consistent endpoint forgery on rebuild.

The one declared successor execution took 383.7 s under Python 3.12.14,
NumPy 2.5.2, SciPy 1.18.0 and Stim 1.16.0, from clean published commit
`ebf44ff`. Its record was committed alone after that declaration.
Revision 1 corrects the copied artifact paths in `record_requirements` after
execution. Its corrected declaration precedes the record metadata update. The
record carries the executed config digest and original record hash; the gates
reconstruct both hashes, permitting only those three paths and the config digest
to change. All measured values, timing and execution provenance remain intact. Every bank
passes every deterministic check; all are PROHIBITIVE under both declared QWC
heuristics where feasible, giving **post-hoc NONE under uniform QWC only**.
The recorded ratios are 567.190/562.638 (H4), 1310.921/1322.412 (converged H4),
184357.873/184357.873 (BeH2), 1579.460 (H2O, no alternative) and
20.991/17.177 (Hubbard 2x2). The original INVALID record rebuilds unchanged.

Integer oracle allocation reports Hubbard ratios 8.425/8.121 after charging
unperformed pilot overhead; every molecular ratio exceeds 700. These are
exact-variance diagnostics, not a sampled pilot protocol or estimator licence.
A practical allocation study needs a separate declaration specifying how pilots
estimate both functional weights and setting variances, seeds, budgets and
coverage validation. Phase 15 remains partial at 50%.


## Q18-S2: oracle allocation screen on certifying Hubbard 2×2 bases

Q18-S1's oracle allocation left Hubbard 2×2 as the one bank under the tenfold
bar. Its frozen Ritz root, though, is `0.86 t` above the sector ground state with
`σ = 1.52 t`, so its Weinstein interval certifies nothing. Before any pilot
experiment, Q18-S2 asks whether a committed Hubbard 2×2 basis that *does*
certify the ground state could pass under any allocation. It reads every prefix
`M ≥ 9` of the two committed ladder trajectories that extend the frozen bank
(`acase_exact_m25`, `acase_level4`). The decision reads the Neyman ratio, both
sides at their exact-variance optimum, on prefixes with `E + σ < E₁`. The
estimator, groupings, Richardson validator, integer diagnostic and threshold are
Q18-S1's. The system is selected post hoc; the declaration precedes its run.

```bash
python benchmarks/check_phase15_certifying_screen_declaration.py
# After committing the declaration and code, from a clean pinned environment:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase15_certifying_screen.py
# After the record exists:
python benchmarks/check_phase15_certifying_screen.py
python benchmarks/check_phase15_certifying_screen.py --no-recompute
```

The gate recomputes the exact sector spectrum and premises and both trajectories'
`(S, H)` energies, and forms no second-moment row. The producer writes only its
declared path, refuses an existing record, and requires its `M = 9` prefixes to
reproduce Q18-S1's committed Hubbard entry. The checker restates the certifying
predicate, the Richardson rule, every ratio and allocation total, each prefix
status and the verdict, then rebuilds every prefix.
`tests/test_phase15_certifying_screen.py` runs the whole path on the undeclared
Hubbard dimer, holds the vectorized pencil to Q18's evaluation and the lineage to
Q18-S1's own producer, and catches forged fields and a self-consistent variance
forgery on rebuild.

The one declared execution took 456.7 s under Python 3.12.3, NumPy 2.5.2,
SciPy 1.18.0 and Stim 1.16.0, from clean pushed commit `63efd69`. Its record
was committed alone in `45e8ec3`, and the full rebuild takes about eight minutes
locally. Both `M = 9` prefixes reproduce Q18-S1's Hubbard entry, and every
priced prefix passes every deterministic check. **No prefix with a resolved
variance certifies the ground state, so the verdict is `UNREACHED`.** The closest
is `acase_level4` at `M = 25`: energy error `0.0247 t`, but `σ = 0.484 t`, so
`E + σ` stands `0.212 t` above `E₁`. `M = 26` reaches the exact energy, and its
interval does certify, but its variance is rounding. The declaration therefore
leaves it unpriced and outside the domain. The diagnostics no clause reads:
every prefix with both Neyman ratios at or under ten has `σ ≥ 1.11 t` and an
energy-only ground-weight bound of at most 0.18. The three priced
ground-dominated prefixes (`acase_level4`, `M = 23, 24, 25`) have Neyman ratios
13.3/15.2, 23.6/26.0 and 47.5/51.7. As declared, no pilot allocation experiment
is authorized on these prefixes. The screen covers only these two trajectories.
After the record, a check found that the ladder's fixed Krylov basis
(`{H^k|ψ⟩, k ≤ 8}`) certifies: `σ = 0.086 t` and `E + σ − E₁ = −0.21 t`.
`test_post_record_krylov_basis_certifies_outside_the_screen` reproduces it.
Pricing `σ` on such a basis needs a new declaration.

The checker closes every key set in the record, provenance included down to its
dependency and platform blocks, and the numerical-library dump may hold only
scalar leaves with no outcome-shaped key. It requires timings to be non-negative
numbers and refuses duplicated JSON keys and non-finite constants. Every
comparison, rederived or rebuilt, keeps types exact: a shot count stays an
integer and a flag a boolean, and only floats get tolerances. It restates the
frozen-prefix lineage from the config's tolerances without calling the producer.
Two sanity rules are the checker's and are stricter than the declaration: an
unresolved prefix with an energy below `E₀`, and any variance below minus its
resolution floor, fail the record. The frozen rule would have left these unpriced
or UNRESOLVED. A priced prefix below `E₀` still goes INVALID through its declared
check. The rebuild compares the unresolved prefix's variance-derived fields to the
resolution floor, not to the last bit, so it does not depend on the BLAS kernel's
rounding sign. `energy_functional_words` gets the same treatment. It counts the
words `ritz_functional` reaches with a nonzero contribution. Hundreds of them on
the larger prefixes carry rounding-level weights, and whether those are exactly
zero is platform-dependent. The rebuild therefore requires the recorded count to
lie between the rebuilt count of words above `1e-12` of the functional's norm and
the measured `(S, H)` universe. The functional itself is pinned by its norm. It does not compare the integer-allocation totals: the
rederivation restates them from the recorded setting variances, which the rebuild
pins to `1e-9` relative, so each total is defined only to within its setting
count. The gate and checker require the record's provenance to name a full commit
SHA. That commit must contain the declaration and strictly precede the record's
first commit. A squash or rebase merge loses this history, so merge with a merge
commit. The structural CI job checks out full history (`fetch-depth: 0`), so these
ancestry checks run in CI instead of skipping at a shallow boundary, and a merge
that erased the order fails there.

## Q18-S3: certify on the ladder's Krylov basis, then allocate

Q18-S2 left its screened A-CASE prefixes `UNREACHED`. After that record, a check
found that the ladder's fixed Krylov basis certifies the Hubbard 2×2 ground state.
Q18-S3 takes every prefix `M = 1 … 9` of that committed sequence. It establishes
`σ²` three ways: `SecondMomentBank`, an eighty-digit pencil and a statevector
Ritz state. It admits only prefixes whose overlap keeps the whole block with a
decade to spare, and validates both functionals at eighty digits and with
Q18-S1's fixed ladder. It then decides on Q18-S2's Neyman ratio. Only if that
oracle verdict is `OPEN` does a seeded pilot-allocation experiment run on the
`AFFORDABLE` certifying prefixes. The basis is selected post hoc; the
declaration (`PHASE15_CERTIFYING_KRYLOV_DECLARATION.md`) precedes its run.

```bash
python benchmarks/check_phase15_certifying_krylov_declaration.py
# After committing the declaration and code, from a clean pinned environment:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase15_certifying_krylov.py
# After the record exists:
python benchmarks/check_phase15_certifying_krylov.py
python benchmarks/check_phase15_certifying_krylov.py --no-recompute
```

The gate recomputes the sector spectrum and premises, the exactness of the power
table, and every prefix's first-moment `(S, H)` solve. It never constructs a
`SecondMomentBank`. The producer writes only its declared path and refuses an
existing record. It ties itself to three committed records:

- Q18-S2's spectral reference;
- Q18-S1's frozen bank, priced again through Q18-S2's path;
- the ladder's Krylov row.

The checker restates every prefix status, both linearizations, the Richardson
rule, every ratio and allocation total, the practical summary and both verdicts
from recorded inputs. Its rebuild compares pencil-determined floats to a relative
tolerance of `max(1e-9, 1000 ε κ)`, with `κ` the prefix's retained condition
number, and the eighty-digit values to `1e-12`. The residual's reference mean is
zero, and its recorded value is rounding whose size and sign depend on the BLAS
kernel, so the rebuild compares it to the declared bound `1e-9 (1 + scale)`. `tests/test_phase15_certifying_krylov.py`
runs the whole path, practical stage included, on the undeclared Hubbard dimer. It
also holds `KrylovBank`'s rows to the base bank's products to the bit, and
catches forged fields.

The one declared execution took 30.1 s under Python 3.12.3, NumPy 2.5.2, SciPy
1.18.0 and Stim 1.16.0, from clean pushed commit `886afa7`. Its record was
committed alone in `7e26f70`, and the full rebuild takes about half a minute
locally. All three lineage ties hold, and every priced prefix passes every
deterministic check. **Exactly one prefix certifies with a rank-stable block,
`M = 7` (`σ = 0.114 t`, `E + σ − E₁ = −0.175 t`), and its Neyman ratios are
1,699.7 (`qwc_groups`) and 1,699.5 (`qwc_basis_cover`), so the verdict is
`CLOSED`.** As declared, the pilot-allocation stage did not run. `M = 8` and `9`
certify too (`σ = 0.085`, `0.086 t`) but fail the rank margin and are unpriced.
The only prefixes under the bar, `M = 4` (6.46/5.94) and `M = 5` (4.41/4.40), have
`σ ≥ 0.91 t` and certify nothing. On `M = 7` the eighty-digit and statevector
routes reproduce `σ²` to `9.6e-8` and `4.9e-9` relative, and Q18-S1's fixed
ladder also passes. The closure covers this system, these prefixes,
single-assignment QWC and matched standard error only. Phase 15 stays partial
at 50%.

## Q18-S4: the measured residual under fully commuting grouping

Q18-S1 read `NONE` on the five licensed banks under single-assignment QWC. Q18-S4
asks the same uniform question at the grouping endpoint Q18 and Q18-S1 excluded
from cost: fully commuting settings, read through a Clifford diagonalizer, on
both sides of the ratio. The estimator, its linearization, Q18-S1's Richardson
validator, the statistic `R`, the tenfold bar and the combination rule are
Q18-S1's, unchanged. The declared partition is the shipped greedy colouring at
block size `n`, and the alternative is the isotropic cover. The banks are the
four 8-qubit ones: both partitioners build a `W × W` conflict-mask table, which
H₂O's 868,149 measured words put out of reach. The design is post hoc; the
declaration (`PHASE15_FC_RESIDUAL_DECLARATION.md`) precedes its run.

```bash
python benchmarks/check_phase15_fc_residual_declaration.py
# After committing the declaration and code, from a clean pinned environment:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_phase15_fc_residual.py
# After the record exists:
python benchmarks/check_phase15_fc_residual.py
python benchmarks/check_phase15_fc_residual.py --no-recompute
```

The gate holds every part Q18-S4 keeps to Q18-S1's config, word for word. It
recomputes each bank's first-moment `(S, H)` solve and both fully commuting
partitions of its `(S, H)` universe, and never builds a `SecondMomentBank`. The
producer writes only its declared path and refuses an existing record. Each bank's
functionals must reproduce Q18-S1's record, and every setting variance must equal
`⟨O²⟩ − ⟨O⟩²` from matrix-free action on the reference statevector. The checker
restates every count, variance sum, Neyman sum, ratio, check, status and the
verdict from recorded values. Its rebuild compares each partition by SHA-256,
holds every recorded setting variance to its rebuilt value, and recomputes each one
a third way, from its own Pauli action. A variance that cancels to zero keeps
platform-dependent rounding, so each setting also carries a floor of
`1e-12 (Σ_g |f_w|)²`, the scale of the largest term its operator square forms.
`tests/test_phase15_fc_residual.py` runs the whole path on the undeclared Hubbard
dimer, where the two protocols put `R` on opposite sides of ten. It also holds
every setting variance to dense matrices, and catches forged fields.

The one declared execution took 39 s under Python 3.12.3, NumPy 2.5.2, SciPy
1.18.0 and Stim 1.16.0, from clean pushed commit `c1b0289`. Its record was
committed alone in `ab66c72`, and the full rebuild takes about a minute locally.
Every deterministic check passes on every bank. **All four banks are
`PROHIBITIVE` under both protocols, so the verdict is `NONE`, and no finite-shot
second-moment estimator is built:**

| bank | `R`, QWC (Q18-S1) | `R`, greedy | `R`, isotropic cover |
|---|---|---|---|
| H₄ | 567 | 15.31 | 722.3 |
| converged H₄ | 1,311 | 24.30 | 1,561 |
| BeH₂ | 184,358 | 26.68 | 117,681 |
| Hubbard 2×2 | 21.0 | 12.30 | 14.56 |

On the molecular banks the greedy lowers the residual's one-shot variance 43 to
3,993 times. The energy's variance moves by at most a factor of 1.9, and the
setting counts stay within 7% of each other. The cover's residual variance on the
same universes is 48 to 4,573 times the greedy's. On Hubbard 2×2 the residual
variance rises 1.25 times under the greedy, and `R` falls because the energy's
rises 2.2 times. With Q18-S1, the uniform single-assignment measured block closes
negative at both grouping endpoints on these banks.

The executed producer did not write the v1 evidence declaration
`check_evidence.py` requires of a new record. Commit `e1653ac` adds it as a
disclosed metadata-only correction. The record's `metadata_correction` block
keeps the executed evidence and pins the executed record's SHA-256. The checker
undoes the correction, requires those exact bytes, and restates everything from
them.

## Phase 2M-C/D: process-isolated storage-policy matrix

The outcome-free declaration is `benchmarks/PHASE2M_POLICY_DECLARATION.md`, with
fixed input and full-pool fingerprints in `benchmarks/configs/bank_policy_matrix.json`.
Validate it and exercise isolated undeclared toys:

```bash
python benchmarks/run_bank_policy_matrix.py
python benchmarks/check_bank_policy_matrix.py
python -m pytest tests/test_bank_policy_matrix.py tests/test_pipeline_refactoring.py
```

The producer's default command evaluates no new molecular energies or costs;
the checker validates the committed observations once the record exists. The
five-system/four-arm campaign is complete: all twenty cells ran from clean
execution source `e00d64a` on a 32 GiB container, and its VALID record was
committed alone in `337ae73`. Both checker gates pass. The earlier 8 GiB host
refused before consuming a claim; the frozen design was not reduced.

For the original execution, the launcher required the pinned record environment,
a clean full-history tree, 15 GiB plus 512 MiB currently available host/cgroup
headroom, and an absent record and campaign claim. Its explicit command was:

```bash
python benchmarks/run_bank_policy_matrix.py --execute
```

Each arm receives a fresh interpreter and fixed numerical-thread environment;
no preceding arm's allocator survives. All twenty cells retain their full
candidate pools, common 30-addition budget, oracle stop and 32-pair frontier.
Parent supervision and worker self-RSS telemetry expose timeout, memory-limit
and worker failures. Completed cells remain checkpointed in the exclusive
common-Git-directory claim. Failed runs consume their claim; there is no retry,
scope-shrinking or overwrite switch. Records are serialized before atomic,
exclusive publication, so a serialization failure cannot leave a partial record.

Commit `benchmarks/reference_results/bank_policy_matrix.json` alone after its
execution-source commit, then validate its observations and independent pencils:

```bash
python benchmarks/check_bank_policy_matrix.py
python benchmarks/check_bank_policy_matrix.py --rebuild
```

The first mode validates schema, exact scientific and logical equivalence,
every observed row bound, process/environment identities, costs and commit order.
The second additionally constructs final pencils by direct products in isolated
reference processes, without importing the worker or using a row-store backend.
Wall/RSS costs include instrumentation. Packed live/reserved bytes, intrinsic
payload estimates and process RSS density remain distinct. This matrix does not
sample, price hardware time or change historical records or the object default.
Missing or failed cells cannot establish completion. The independent rebuild
follows the frozen generator registration order, rather than adaptive basis
position, and compares the original IEEE matrix encodings including signed zeros.
Recorded producer Python must match the reference's minor release; all completed
workers must match the producer's full interpreter version. Python patch changes
relative to the reference are permitted by the record-environment contract.

### Recorded policy costs and interpretation

All four arms have identical projected pencils, selected labels, energy and
candidate/rejection histories, logical coefficient occurrences, pair ownership,
and cumulative/selected word ledgers. Every observed streaming row bound passes.
Independent direct products reproduce all five final pencils, energies, labels
and selected word counts/digests. The full pools have 26, 204, 204, 140 and 140
candidates; no pool was capped. Common 30-addition budgets and oracle stopping
rules remain unchanged. H4 and BeH2 stop at `M = 11`, H2O at `M = 21`, and both
stretched systems reach the full `M = 31` budget. Completion of this storage
comparison does not certify the full-space ground energy.

Peak process RSS, including preparation and instrumentation, in GiB:

| System | Basis size | Object retain | Packed retain | Object stream | Packed stream |
|---|---:|---:|---:|---:|---:|
| H4 | 11 | 0.213 | 0.211 | 0.205 | 0.202 |
| BeH2 | 11 | 4.538 | 2.325 | 1.664 | 1.715 |
| Stretched BeH2 | 31 | 11.122 | 4.260 | 3.549 | 3.211 |
| H2O | 21 | 7.900 | 3.638 | 2.556 | 2.312 |
| Stretched H2O | 31 | 9.873 | 3.666 | 3.201 | 2.626 |

Parent wall time per fresh worker, including preparation and postprocessing, in minutes:

| System | Object retain | Packed retain | Object stream | Packed stream |
|---|---:|---:|---:|---:|
| H4 | 0.04 | 0.05 | 0.05 | 0.05 |
| BeH2 | 3.31 | 5.04 | 4.81 | 5.99 |
| Stretched BeH2 | 12.74 | 21.92 | 18.61 | 22.74 |
| H2O | 9.19 | 15.89 | 13.53 | 17.72 |
| Stretched H2O | 14.39 | 25.31 | 20.89 | 26.15 |

On the four larger systems, packing alone reduces observed peak process RSS by
about 49--63%, streaming object rows by about 63--68%, and their combination by
about 62--73%. These are separate measured outcomes, not multiplicative savings
or an attribution to row payload alone. All arms fit below 15 GiB; packing is
not required for feasibility on these cases. Tiny H4 runs are dominated by the
interpreter and preparation rather than row storage. Packed streaming is not
uniformly the lowest-RSS arm: BeH2's object stream peaks slightly lower.

Object retain is the fastest arm on every declared system. Packing remains
slower despite eliminating the earlier scoring materializations; streaming pays
recomputation costs. The row bounds cover persistent S/H coefficient rows, not
global word/support history, actions or the reference. Wall time and RSS are
single instrumented observations on this host. Historical shared-allocator
timings are retained, and no before/after speedup against those runs is inferred.
Disk-backed storage remains an unimplemented conditional extension; this exact
matrix supplies no finite-shot workload that licenses it.

## Phase 19: fixed-functional anticommuting clique compilation

The first implementation gate is deterministic library code and invariant tests,
not a sampled benchmark. Run it without optional chemistry or Clifford-synthesis
dependencies:

```bash
python -m pytest tests/test_anticommuting_cliques.py
```

```python
from clifford_qc.ir import PauliSum
from clifford_qc.measurement import compile_clique_measurement_plan

H = PauliSum.from_labels({"II": -0.4, "XI": -0.6, "YI": 0.8, "IZ": 0.2})
plan = compile_clique_measurement_plan(H)
for setting in plan.settings:
    # Apply setting.ops in circuit order; measure Z on setting.readout_qubits.
    # The product of those +/-1 outcomes has coefficient setting.weight.
    print(setting.words, setting.rotations, setting.resources)
# Energy mean = plan.identity_offset + sum(setting.weight * parity_mean).
```

The cover rule `commuting-degree-desc/code-asc/first-compatible-v1` orders words
by descending commuting degree and ascending packed code, then inserts each into
the first compatible clique. Members within a clique are sorted by code, fixing
its pivot and Givens order. This rule is independent of input permutation and
claims no minimum cover. Only exact-zero coefficients are omitted, with no
coefficient cutoff; nonfinite or nonreal coefficients are rejected. Identity-only
and zero functionals require no measured settings. Plans are immutable snapshots
of the fixed coefficients, and cannot supply per-word means to the reusable
matrix-element bank.

For a multiword clique, signed generators `i A_1 A_k` lower through the existing
Pauli-rotor decomposition, with their sign folded into the IR angle. The Givens
sequence sends the unit coefficient combination to `+A_1`, including a negative
pivot with a zero tail; a singleton instead keeps its sign in `weight` and has
no rotor. The emitted `ops` includes the pivot's local readout basis changes.
Its Z-support outcomes are multiplied directly, without a readout CX ladder.
`SettingResources` is counted from those operations. Depths use one shared
per-qubit clock with homogeneous 1q/2q layers, preserving interleaved dependencies
and allowing disjoint gates to share layers. Device cards add their existing
preparation, readout, reset and routing assumptions; this accounting is logical
and does not establish a hardware cost advantage.

The tests reconstruct the functional using explicit tensor matrices and a
separate gate interpreter, pin all three-word sign/zero patterns, construct
`2n+1` anticommuting involutions at `n = 1, 2, 3`, and exhaust two-qubit
maximality. Rational pure-state and mixed-state fixtures check the exact ball
bound and intrinsic variance floor. Odd-grade tests apply to parity-conserving
Hubbard models and explicitly exclude the spin builders with odd field terms.
No finite-shot data is gated against the exact ball bound.

Phase 19 is now complete (all four ledger deliverables). The result-free
preregistration below froze the bank, clique and QWC ordering, allocator,
confidence family, all three device cards and depth accounting before the one
sampled comparison, whose record closes this section. Lever 2 remains unbuilt
and is not a ledger deliverable.

### Determinant-reference eligibility fixtures (GA-3)

[PLAN §3.6(iv)](docs/plan/03-algebra.md#36-anticommuting-cliques-are-spin-factors-contract-phase-19)'s obstruction to exact reference-preserving clique projection
ships as executable tests, not as a transport or projection primitive:

```bash
python -m pytest tests/test_clique_reference_obstruction.py
```

Dense oracles enumerate every stabilizer state at `n = 1, 2, 3` (6, 60 and
1080 states) and every two-qubit anticommuting clique (176), with declared
rational unit coefficient vectors. Determinant moments are exact rationals.
The tests check that each stabilizer state's nonzero Pauli expectations are
`±1` and pairwise commute, so at most one clique member contributes. They check `<S> = sign_d c_d` and
`Var(S) = sum_(i != d) c_i**2` in the no-member and one-member branches,
including a Clifford-transformed seven-member `n = 3` frame. The unchanged
`select_contextual_stabilizers` then runs on the rotated reference. A
near-singleton clique with gap `5e-13` or `8e-10` passes its `1e-9` reference
tolerance, while gap `1.8e-9` fails. Every such reference has exact positive
variance and loses `gap/2` of its trace to projection, so a pass is an
unpriced approximation rather than exact preservation. Singletons and
one-nonzero cliques retain the ordinary stabilizer case; a negative pivot then
fails the separate sign condition.

`(2|00> + |11>)/sqrt(5)` is an exact eigenstate of `3/5 ZI + 4/5 XX` but not a
stabilizer state. It marks the theorem's scope boundary; such references still
need a separate declaration and transport. Two transport caveats are pinned as
well. In the clique's own `Cl(m,0)` frame, the Givens product is a
`Spin(m)` rotor that is not simple at `m = 4` (`rank(R - I) = 4`). Sparse exact
conjugation of one word through the six rotations of the `n = 3` frame reaches
21 Pauli words, matching a dense oracle.

## Phase 19: result-free energy preregistration

`benchmarks/PHASE19_ENERGY_PREREGISTRATION.md` explains the binding
`benchmarks/configs/phase19_energy_comparison.json` and its three structural
manifests in `benchmarks/configs/phase19_banks/`. Run the gate and its tests:

```bash
python benchmarks/check_phase19_preregistration.py
python -m pytest tests/test_phase19_preregistration.py
```

These commands evaluate no state means or variances, draw no Phase 19 outcomes
and price no device schedule. The gate pins the complete configuration digest,
rejects duplicate keys/nonfinite numbers/nested outcomes, and checks source,
FCIDUMP, provenance, device-card and manifest hashes. It independently rebuilds
the manifest quantities from the inputs through the reviewed compiler, and
checks the outcome-independent allocation on all declared budgets. A future
record also needs full-history commit checks. Its declaration merge must precede
the clean execution source, which must precede the record's first commit; a
squash/rebase that loses that order fails.

The three Hamiltonians use their fixed eight-qubit Hartree–Fock determinants,
with occupations `[0,1,2,3]`. This is a measurement comparison on those reference
energies, not molecular ground-state accuracy or general VQE evidence. Both arms
retain every nonzero term after the explicitly frozen `1e-12` FCIDUMP assembly
tolerance, assign each word once, and keep identity exact. QWC receives ascending
codes; the clique arm uses the reviewed v1 rule. The regenerated counts are
H4 `68/45`, LiH `42/54` and BeH2 `9/36` (QWC/clique). They supersede the old
uncommitted probe and do not establish shot or runtime savings.

Allocation has a two-shot floor followed by exact binary-rational
largest-remainder apportionment using each setting's coefficient range.
Effective budgets are `2^16` through `2^32`, on independent fixed schedules.
The empirical-Bernstein family spans three systems, two protocols and all
seventeen looks at total `delta=0.05`. The `1.6e-3` Hartree target includes a
`1e-10` numerical allowance. The declaration freezes probability correction,
six 1000-replica covariance audits at `2^18` shots each, disjoint seed namespaces,
censoring/materiality rules and failure reporting.

All emitted rotors and readout basis changes are counted and scheduled through
both gate kinds. The three existing device cards report prices separately,
with their routing/fidelity policies and inadmissibility retained. Generic 1q
pricing of arbitrary `rz` is a logical model, not fault-tolerant synthesis;
fidelity inflation does not certify hardware-noisy intervals. Reference
availability is assumed with the card's preparation charge, and audit shots
and classical simulation work are reported separately from endpoint price.

The producer and independent sampled-result checker were validated on
undeclared toy fixtures before the one molecular campaign ran; its record is
reported at the end of this section.

## Phase 19: producer and independent result checker

Validate the implementation:

```bash
python -m pytest tests/test_phase19_energy_comparison.py tests/test_anticommuting_cliques.py tests/test_phase19_preregistration.py
python benchmarks/check_phase19_energy_comparison.py
```

The tests touch no declared molecular state law. The checker's default command
replays the committed record (see the result below). The producer's default
`python benchmarks/run_phase19_energy_comparison.py` performs a strict outcome-free
preflight against live frozen sources. Kernel maintenance changes those bytes,
so this command now refuses with `frozen file digest drifted` on the maintained
tree. It remains usable on the pristine execution tree; refusal consumes no
claim and evaluates no molecular outcome. The producer has no historical-source
bypass and its one-execution guard is preserved. The toy tests cover
signed rotations, qubit ordering, complete operator and law reconstruction,
joint QWC covariance, exact zero variance, numerical allowance,
fixed schedules, all censoring clauses, invalid campaigns, device inadmissibility,
record corruption, source/commit identity and failed/duplicate execution claims.
The large-budget test draws a two-outcome toy multinomial with `2^32` shots; it
allocates a histogram rather than billions of per-shot samples.

The one campaign was launched from the clean, committed execution source, under
Python 3.12 and the NumPy/SciPy sampling environment pinned by
`reference_results/protocol_cost.json`:

```bash
python benchmarks/run_phase19_energy_comparison.py --execute
```

With the record committed, this command now refuses.

There is no dirty-tree, alternate-seed, shortened-grid or overwrite switch. The
producer checks full history, the declaration merge's ancestry, source blob
identities, input/manifests and the pinned environment before sampling. It also
runs the outcome-free operator gate (gate decode, unitarity and full functional
reconstruction, touching no reference state) on every declared bank, so those
failures refuse execution rather than spending it. It then creates an exclusive
claim in the repository's common Git directory, shared by all local worktrees. This claim survives failure; a failed run cannot release it
or replace its seeds. Separate clones remain governed by the published record
and history checks. A fatal exception retains provenance and completed cells in
the claim (or the serialization error, when they cannot be written), while
numerical/operator failures and audit failures produce visible `INVALID`
cells/records and suppress all shot decisions. The record is renamed into place
only after it serializes completely, so a failed run leaves no partial record.

The emitted record retains all structural ledgers, raw/corrected circuit laws,
correction diagnostics, exact rational HF reference, every endpoint's sparse joint
histograms and statistics, all audit estimates and their histogram digests, and
each card's effective/raw-shot distinction, admission and price. Audit shots and
classical compilation/sampling times are separate accounting fields. No endpoint
is skipped after certification, and exact variances never choose allocations.

The record was committed alone, after the execution-source commit, with merge
ancestry preserved. Verify it with:

```bash
python benchmarks/check_phase19_preregistration.py
python benchmarks/check_phase19_energy_comparison.py
```

The checker imports no producer calculation functions. It independently applies
tensor gates to a dense basis, reconstructs the Hamiltonian, checks the stored
laws, replays each declared NumPy stream, and derives the statistics and decisions.
It checks discrete fields and schemas exactly, recomputed floats with tight
tolerances, source hashes at the execution commit, environment identity, strict
declaration/merge/execution/record ancestry and the record-only first commit.
Sampled replay is in the manual CI matrix with full Git history. Ordinary PR
tests run undeclared toys and the structural preregistration gate only.

## Phase 19 fixed-reference energy comparison (executed once, `VALID`)

The producer and record checker were merged before the run, so the code that
executed the declaration was fixed before any shot was drawn. The record
`benchmarks/reference_results/phase19_energy_comparison.json` comes from the one
authorized execution:

* declaration SHA-256 `01e8b91fff879ed228c7264cabec3d7e49adf6e9e6da200a4132872b5ef0a9c7`;
* declaration merge `5f0df477dbcccc5102256a6f1e85ebce923f522a`, clean execution
  commit `acf6bc0e86e3c2c03faf56e8b9ff0e9253fb01f6`, record-only commit `c204367`;
* Python 3.12.3, NumPy 2.5.2, SciPy 1.18.0 and stim 1.16.0, matching
  `reference_results/protocol_cost.json`.

```bash
python benchmarks/check_phase19_energy_comparison.py   # full replay, about a minute
```

**Verdict `VALID`.** No blocking gate failed. Operator reconstruction is within
`2e-14` Ha and unitarity within `2e-14`, and every corrected law mean reproduces
the exact rational Hartree–Fock reference within the `1e-10` Ha allowance.

| system | QWC certified endpoint | clique certified endpoint | fixed-grid shot decision |
|---|---|---|---|
| H₄ | censored above `2^32` | `2^31` | `MATERIAL_REDUCTION_CENSORED_BASELINE` |
| LiH | `2^29` | `2^30` | `NO_MATERIAL_REDUCTION` |
| BeH₂ | `2^26` | `2^25` | `MATERIAL_REDUCTION` |

An endpoint is the first frozen grid point whose total radius is at most the
`1.6e-3` Ha target. Each decision applies to its own instance, and there is no
pooled result. The certified endpoints are:

| system | arm | settings | certified endpoint | estimate (Ha) | error vs exact HF (mHa) | total radius (mHa) |
|---|---|---:|---|---:|---:|---:|
| H₄ | QWC | 68 | censored above `2^32` | — | — | `2.011` at `2^32` |
| H₄ | clique | 45 | `2^31` | `-2.124305` | `0.046` | `1.424` |
| LiH | QWC | 42 | `2^29` | `-7.862013` | `0.014` | `1.280` |
| LiH | clique | 54 | `2^30` | `-7.861934` | `0.093` | `1.229` |
| BeH₂ | QWC | 9 | `2^26` | `-15.560398` | `0.085` | `1.247` |
| BeH₂ | clique | 36 | `2^25` | `-15.560193` | `0.119` | `1.551` |

All six covariance audits pass the frozen `[0.8, 1.2]` window; no prediction is
zero:

| system | arm | predicted variance (Ha²) | empirical variance (Ha²) | ratio |
|---|---|---:|---:|---:|
| H₄ | QWC | `4.294e-05` | `4.069e-05` | `0.948` |
| H₄ | clique | `1.729e-05` | `1.701e-05` | `0.984` |
| LiH | QWC | `3.871e-06` | `4.011e-06` | `1.036` |
| LiH | clique | `7.890e-06` | `8.540e-06` | `1.082` |
| BeH₂ | QWC | `2.369e-06` | `2.285e-06` | `0.965` |
| BeH₂ | clique | `8.279e-07` | `8.155e-07` | `0.985` |

Each card prices the certified endpoint's shot vector after fidelity inflation.
Prices are reported per instance and card, and there is no cross-card winner. A
censored arm has no price, and an inadmissible arm keeps its modelled raw shots
but has no `C_time(ε)`:

| system | card | QWC raw shots | QWC `C_time(ε)` | clique raw shots | clique `C_time(ε)` |
|---|---|---:|---:|---:|---:|
| H₄ | ion-like | — | censored | 3,578,917,664 | `2.37e7` s |
| H₄ | logical-alltoall | — | censored | 2,147,483,648 | `2.54e4` s |
| H₄ | superconducting-like | — | censored | 24,517,719,816 | inadmissible |
| LiH | ion-like | 632,981,165 | `1.36e5` s | 1,604,547,531 | `7.52e6` s |
| LiH | logical-alltoall | 536,870,912 | `1.11e3` s | 1,073,741,824 | `9.50e3` s |
| LiH | superconducting-like | 747,521,945 | `2.30e3` s | 6,806,479,926 | inadmissible |
| BeH₂ | ion-like | 78,891,356 | `1.59e4` s | 41,850,463 | `5.35e4` s |
| BeH₂ | logical-alltoall | 67,108,864 | `135` s | 33,554,432 | `121` s |
| BeH₂ | superconducting-like | 92,895,008 | `279` s | 68,340,545 | `521` s |

The campaign drew 51,539,214,336 headline and 1,572,864,000 audit effective shots.
Compilation took 4.1 s and sampling 22.2 s on one thread; neither is part of any
endpoint price. These are oracle-sampled measurements of three fixed Hartree–Fock
energies under illustrative logical cards. They are not evidence of ground-state
accuracy, matrix-bank reuse, contextual restriction, hardware performance or
end-to-end advantage.

The record binds the content hashes of `run_phase19_energy_comparison.py`,
`check_phase19_energy_comparison.py` and `check_phase19_preregistration.py`. The
checker compares the working files against those hashes, so the three files are
now frozen: editing any of them fails the record check. Any new outcome needs a
separately disclosed declaration.

## Phase 17: exact QE and CEO pool comparison

The active post-review design is `benchmarks/configs/phase17_ceo_review.json`,
described in [PHASE17_CEO_DECLARATION.md](benchmarks/PHASE17_CEO_DECLARATION.md).
Original outcomes were already known and informed the corrections; this is a
post-review diagnostic, not blind preregistration or an independent statistical
replica. The default producer validates inputs without solving. Explicit
execution requires the record environment, clean committed sources, one BLAS
thread, a source commit after declaration, no existing record and an unused claim.

```bash
python benchmarks/check_phase17_ceo_declaration.py
python benchmarks/run_phase17_ceo.py
# Execute only the separately declared campaign's single unused slot:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/run_phase17_ceo.py --execute
python benchmarks/check_phase17_ceo.py
```

The post-review record is `benchmarks/reference_results/phase17_ceo_review.json`.
Declaration `58a7911` precedes clean actual execution `5752cd1`; result-only
commit `b41d008` follows it. Both gates audit the original and revised designs
and records. The checker shares FCIDUMP text parsing, independently builds
fermionic occupation H and pool coefficients, and spectrally replays each
computation, selection, parent promotion and final screen. It does not reoptimize
or establish global optimality. The persistent claim retains diagnostic results
if validation fails. Git lineage uses the config's last change and record's first
add. Empty history in a complete repository fails; shallow clones and exported
trees explicitly report provenance as unverified. Preserve source ancestry on
merge. Static unit tests require neither history nor frozen current core bytes;
source bindings after execution are checked at the recorded historical commit.

Selection takes the first member within absolute `1e-10` of the maximum.
Mixed promotion requires at least two QE parents above `1e-7`, ten times the
optimizer `gtol`; otherwise retain OVP. This cutoff is a numerical policy, not a
finite-shot or optimizer-residual uncertainty certificate. Exact duplicate
parameter tuples within each round are cached. The following counts charge
actual computed energy/gradient calls; callback requests, cache hits and final
computation indices are retained separately. Resolution uses max absolute
gradient; L2 remains diagnostic and no SciPy termination message is inferred.

| system | arm | first target round | parameters | screened gradient forms | computed calls | parameter derivatives | generic CNOT upper bound |
|---|---|---:|---:|---:|---:|---:|---:|
| h4 | qe | 9 | 9 | 810 | 91 | 500 | 432 |
| h4 | ovp_ceo | 9 | 9 | 864 | 91 | 496 | 216 |
| h4 | mixed_ceo | 8 | 10 | 768 | 123 | 852 | 336 |
| beh2 | qe | 2 | 2 | 180 | 11 | 17 | 96 |
| beh2 | ovp_ceo | 2 | 2 | 192 | 11 | 17 | 48 |
| beh2 | mixed_ceo | 2 | 2 | 192 | 11 | 17 | 48 |
| lih | qe | 0 | 0 | 0 | 0 | 0 | 0 |
| lih | ovp_ceo | 0 | 0 | 0 | 0 | 0 | 0 |
| lih | mixed_ceo | 0 | 0 | 0 | 0 | 0 | 0 |

LiH is the reference-floor diagnostic: round zero is not a solver gain.
Target-prefix costs are retrospective oracle-indexed diagnostics, not a shipped
stopping rule. Full trajectories have their own ledgers. H4 mixed CEO trades
fewer growth rounds for more parameters and computed calls. Generic ladder
bounds exclude optimized CEO compilation and measured device cost. Screening,
words, computed calls, derivatives and dense bytes are separate currencies;
no aggregate advantage follows. Dense bytes count the H and generator matrices
required by each arm, not process RSS; case preparation and its cache are shared.
At termination, H4's logical dense-byte counts are 1,886,976 (QE), 2,011,392
(OVP) and 2,239,488 (mixed). Cross-platform bitwise equality is not claimed.

The original `benchmarks/reference_results/phase17_ceo.json` and
`benchmarks/configs/phase17_ceo.json` remain byte-for-byte unchanged. Local
history is archived in the Git bundle. The publication replay ran from `a15611b`
after declaration `6f573cb`, and was committed alone in `0a9b706`, with its
scientific/resource case digest matching the original local execution.
That original policy used a raw floating-point maximum and a `1e-12` parent
cutoff. Its H4 QE/OVP target count of 100 calls includes 91 distinct parameter
evaluations plus 9 repeated final evaluations; mixed's 125 includes 117 plus 8,
with 11 parameters. Its L2 resolution flags remain preserved and do not identify
SciPy's termination criterion. These original numbers do not describe the
corrected policy. Both records pass the stronger convergence, coefficient,
trajectory and historical-source checks under their explicitly separate policies.

The dedicated MORE-ADAPT multi-root breadth comparison is complete; its separate
declaration, record and validation are described next.

### Phase 17 MORE-ADAPT breadth: frozen exact comparison

`benchmarks/PHASE17_MORE_DECLARATION.md` and
`benchmarks/configs/phase17_more.json` define a separate twelve-cell comparison:
H4, BeH2 and LiH's eight-qubit fixtures, two/three roots, and uniform-weight
shared-QE-unitary MORE-ADAPT versus native `run_acase(roots=r, aggregation='mean')`.
Declaration `5977767` strictly precedes clean execution source `4b3ca49`;
record-only commit `eb183c1` publishes all twelve VALID cells. Both the independent
scientific replay and declaration/history gates pass. This is the explicitly
defined variant in the declaration, not a claim to reproduce the published
MORE-ADAPT pools, references or enhanced circuits.

Both arms use the same HF/frontier-single reference span (`[240, 216]` for two
roots, `[240, 216, 228]` for three) and 90-member QE family, with 32 additions
and a 32-angle cap. All fixtures have four active electrons and a 36-dimensional
N/Sz sector; total spin is not restricted. A-CASE has zero nonlinear angles and
records tracked-root coefficient entries `M*r`, its full native eigenframe
`M*rank`, and both overlap/H eigendecompositions instead.
The static determinant-response family dimension is distinct from the full
sector; neither matching caps nor this benchmark establish equal manifolds,
generic compactness or global optimizer convergence.

The producer defaults to outcome-free design validation; it does not rerun the
molecular campaign. These commands check the design, replay the committed record
and exercise undeclared small-system tests:

```bash
python benchmarks/check_phase17_more_declaration.py
python benchmarks/run_phase17_more.py
python benchmarks/check_phase17_more.py
python -m pytest tests/test_more_adapt.py
```

The following is the historical execution command, already consumed once. It
required a clean full-history source commit strictly after declaration, the
pinned record environment, one BLAS thread, hash seed zero, no existing record
and an unused persistent claim. Fresh workers enforced 15 GiB and six hours per
cell; environment/tree/capacity refusals preceded consuming the claim. Never
reset this consumed claim or retry/shrink a frozen arm.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python benchmarks/run_phase17_more.py --execute
```

`benchmarks/reference_results/phase17_more.json` was first published alone in
`eb183c1`, then passed independent replay and history checks before the Phase 17
ledger was updated. Preserve declaration/execution/record ancestry with a merge
commit. INVALID/INCOMPLETE observations would remain visible and could not close
the deliverable. The consumed claim in the common Git directory retains
checkpoints and the diagnostic record; no second execution is licensed.

The checker rebuilds occupation H/QEs, spectrally replays each optimizer call,
verifies A-CASE pencils/eigenvalues and recorded eigenframes, re-evaluates every
candidate and derives the full bank/support/callback/circuit accounting. FCIDUMP
text parsing and previously tested independent occupation/letter helpers are
shared. Degenerate eigenframes are validated, without claiming to reproduce the
native canonical gauge across platforms. Root/pencil tolerance is `1e-9` Ha,
overlap `1e-10`, gradients/scores/frames `1e-8`; counters are exact.

Target readout uses the first retained prefix whose maximum absolute ordered
root error is at most `1.6e-3` Ha. Reference-floor and right-censored outcomes are
separate, and the oracle never drives stopping. Screening, per-reference forms,
optimizer computations, callbacks/cache hits and parameter derivatives are
separate currencies. MORE also charges its complex projected-H transition
readout: two quadrature reference fanouts per off-diagonal pair, followed by the
common ansatz and local Pauli readout. A-CASE counts its cumulative bank words
on one HF reference with independent local readouts and zero readout CX gates.
These generic circuit bounds are logical sweeps, not executed shots; no optimized
circuits, finite-shot precision, total device price or aggregate winner is claimed.
Parent wall time/RSS include preparation and instrumentation and remain single-
host observations, distinct from dense operator or coefficient payload bytes.

The accuracy target is a retrospective prefix diagnostic, separate from whole-run
cost. A-CASE has no nonlinear optimizer calls but pays full screens, pair/support
work, overlap/H decompositions and coefficient storage.

| fixture | roots | MORE additions at target | MORE computed calls at target | A-CASE additions at target | A-CASE basis size at target |
|---|---:|---:|---:|---:|---:|
| H4 | 2 | 23 | 409 | right-censored | — |
| H4 | 3 | right-censored | — | 32 | 35 |
| BeH2 | 2 | 3 | 23 | 4 | 6 |
| BeH2 | 3 | right-censored | — | 6 | 9 |
| LiH | 2 | 11 | 130 | 1 | 3 |
| LiH | 3 | 2 | 11 | 1 | 4 |

The following costs and errors are for the **entire retained trajectory**;
they are not costs to the first target. `size` means nonlinear angle count for
MORE and basis dimension for A-CASE. `calls` counts computed energy/gradient
requests, with callbacks and cache hits separately retained in the record.

| fixture | roots | arm | additions / size | calls | final max root error (mHa) | stop |
|---|---:|---|---:|---:|---:|---|
| H4 | 2 | MORE | 32 / 32 | 724 | 0.004941 | addition budget |
| H4 | 2 | A-CASE | 30 / 32 | 0 | 3.325423 | every candidate rejected |
| H4 | 3 | MORE | 32 / 32 | 692 | 44.045517 | addition budget |
| H4 | 3 | A-CASE | 32 / 35 | 0 | 0.733127 | basis budget |
| BeH2 | 2 | MORE | 7 / 7 | 87 | < 1e-9 | averaged-gradient threshold |
| BeH2 | 2 | A-CASE | 6 / 8 | 0 | 1.374548 | predicted lowering threshold |
| BeH2 | 3 | MORE | 6 / 6 | 72 | 29.401282 | averaged-gradient threshold |
| BeH2 | 3 | A-CASE | 10 / 13 | 0 | 0.003301 | predicted lowering threshold |
| LiH | 2 | MORE | 32 / 32 | 834 | 0.000000522 | addition budget |
| LiH | 2 | A-CASE | 13 / 15 | 0 | 0.021923 | predicted lowering threshold |
| LiH | 3 | MORE | 32 / 32 | 1053 | 0.004353 | addition budget |
| LiH | 3 | A-CASE | 14 / 17 | 0 | 0.000501 | predicted lowering threshold |

There is no uniform winner. H4's two-root A-CASE exhausts the frozen static
32-dimensional determinant-response family and misses the target. Three-root
MORE misses the target on H4 at the addition budget and on BeH2 at an
averaged-gradient stop. BeH2 demonstrates that cancellation/stationarity of the
mean gradient does not certify every root. The family dimensions (32/35) differ
from the complete sector dimension (36); this is a selected-determinant A-CASE
special case, without a generic compactness or globally converged MORE claim.

Parent-supervised whole-worker times below include imports, preparation and
instrumentation. The campaign's twelve worker times sum to 74.95 s; maximum
observed RSS is 0.6275 GiB, below the frozen 15 GiB ceiling. These single-host
measurements compare a dense-sector MORE implementation with an instrumented
Pauli-bank A-CASE implementation. MORE's common RSS floor includes startup;
these figures do not measure intrinsic algorithm memory or device cost.

| fixture | roots | MORE wall (s) / peak RSS (GiB) | A-CASE wall (s) / peak RSS (GiB) |
|---|---:|---:|---:|
| H4 | 2 | 1.773 / 0.1573 | 16.322 / 0.4621 |
| H4 | 3 | 1.713 / 0.1573 | 23.725 / 0.6275 |
| BeH2 | 2 | 1.108 / 0.1573 | 1.965 / 0.1881 |
| BeH2 | 3 | 1.108 / 0.1573 | 3.576 / 0.3032 |
| LiH | 2 | 1.813 / 0.1573 | 7.553 / 0.4552 |
| LiH | 3 | 2.164 / 0.1573 | 12.135 / 0.4934 |

MORE's complex root readout requires `r**2` reference families per independent
Hamiltonian-word sweep, including both quadratures of every off-diagonal pair.
Its generic commuting-QE parity-ladder bounds and the reference fanouts are
charged separately. A-CASE uses independent local Pauli readouts (no readout
CX), with Clifford basis changes counted. Neither ledger prices finite-shot
precision, optimizer-gradient measurement circuits or a full hardware workflow;
no total-cost or quantum advantage follows. Phase 17 completion is scoped to
shipping and validating this comparison, including its right-censored cells.

## Orthogonal corrections around a classical active space

The original v1 declaration, configuration, observations and execution bundle
remain unchanged. `benchmarks/results/orthogonal_active_space.md` now reports
retrospective spin and Gram diagnostics and all noisy variational violations.
The original spin-orbital partition splits spin partners on H4/H2O, and its
absolute 1e-12 cutoff can normalize numerical-noise-only groups. The original
permuted-spectrum scalar is redundant, not independent partition evidence.
Do not treat v1 as a spin-adapted or numerically robust selector.

`benchmarks/ORTHOGONAL_ACTIVE_SPACE_V2_DECLARATION.md` and
`configs/orthogonal_active_space_v2.json` separately freeze a post-review
revision before `subspace/spin_packets.py` and revised outcomes. The original
outcomes and review findings were already known; this remains exploratory.

```bash
python benchmarks/run_orthogonal_active_space.py
python -m pytest tests/test_orthogonal_active_space.py tests/test_more_adapt.py -q
python benchmarks/run_orthogonal_active_space.py --execute --output /tmp/orthogonal-v2-replay.json
python benchmarks/check_orthogonal_active_space.py --science-only --record /tmp/orthogonal-v2-replay.json
python benchmarks/check_orthogonal_active_space.py
python benchmarks/summarize_orthogonal_active_space.py --check
```

The producer defaults to result-free validation of the v2 design. Execution
requires full Git history and a clean committed worktree, **including untracked
files**. The same environment/stamp checks run before science and again before
returning a result. Use Python 3.12 / NumPy 2.5.2 / SciPy 1.18.0 / Stim 1.16.0
and one BLAS thread. Outputs are never overwritten. The declaration must be an
earlier ancestor with the new revision implementation absent; a later empty
commit cannot manufacture this chronology. Paths reject parent traversal and
resolved symlink escapes through the shared provenance helpers.

V2 retains the four inputs, complete four-determinant CAS(2e,2o), preconditioner,
budgets, controls and noise grid. It groups corrections by external **spatial**
occupations and projects each group onto S²=0. Raw and projected group norms
must exceed max(1e-9, 1e-8 times the full external preconditioned residual norm).
Measured overlap matrices, Gram defects, S² expectations and S² action norms
are recorded for every arm. Every packet prefix must be a singlet. Individual
determinant controls remain unconstrained in spin, and their spin is reported;
column-matched energy comparisons do not establish spin-matched superiority.
S² construction payload/work is counted separately. A direct disjointness and
coverage check replaces the second full-spectrum permutation eigensolve.

The independent checker imports neither producer nor native sector action,
packet builder or solver. It rebuilds occupation Hamiltonians, S², packet
selection, pencils, full residuals, controls and all noise replicas. After
accepting a packet vector at the fixed numerical tolerance, it uses that
packet's **recorded** support for support-count and containment controls, and
separately enforces canonical phase. Both original and revised observation
bytes are bound to their first observation commits, including timings,
operator payloads and provenance. Historical sources are bound at execution;
the explicitly revised producer/solver and maintained verifier may evolve
without relabeling the v1 execution. V2 retains live scientific-source bindings.

`benchmarks/provenance/orthogonal_active_space.bundle` preserves the original
three Git commits; `orthogonal_active_space_v2.bundle` preserves the actual
revised declaration, execution and sole-file observation commits. Both retain
their identities even across a squash merge. Keep both bundles when merging.
Their pinned digests and full history are checked before installing missing inert objects; no refs/worktree are changed.
Shallow/archive checkouts fail with an explicit full-history message before
restoration. History-dependent tests skip there. `--science-only` explicitly
replays numeric evidence without certifying observation bytes or chronology;
it is appropriate for a new output path or a source archive. It never claims
historical validation. To rerun the original algorithm, restore the bundle via
the default checker, check out its original execution commit `6b3bee6` in a
separate clean worktree, execute to a new path, and use the maintained checker's
`--science-only --record` option.

Reports for both versions are generated directly from their records, including
per-input determinant gains, capped requests, monotonicity, spin, every noise
scale, failures, unconditional target fractions and full-sector variational
violations. The centered Gaussian matrix perturbations have no conversion to
Pauli shots or hardware costs. Explicit sector vectors/diagonals and known
symmetry projections are bounded classical reference work; no quantum selector,
state-preparation circuit, scalable sparse solver, SHCI/DMRG superiority or
total-cost advantage follows.

The Phase 17 process supervisor now returns `rss_unavailable` and stops a live
worker when `/proc` RSS cannot be observed; unknown RSS never counts as zero.
Reader and unavailable-/proc worker tests complement the controlled decision
fixtures. Existing frozen Phase 17 observations and campaign claims are unchanged.


## Residual packet action reuse and shortlisting

`benchmarks/PACKET_WORK_REUSE_DECLARATION.md` and
`benchmarks/configs/packet_work_reuse.json` freeze the exploratory follow-up
before implementation or new outcomes. `benchmarks/reference_results/packet_work_reuse.json`
contains all fifteen fresh-process outcomes (three per arm), including failures
if present. The earlier H2O observations remain unchanged.

```bash
python benchmarks/run_packet_work_reuse.py
python -m pytest tests/test_packet_selection.py tests/test_packet_work_reuse.py -q
python benchmarks/check_packet_work_reuse.py
python benchmarks/summarize_packet_work_reuse.py --check
```

The default producer validates the frozen design without computing molecular
outcomes. To reproduce new observations from the clean execution checkout,
set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1, use Python
3.12 / NumPy 2.5.2 / SciPy 1.18.0 / Stim 1.16.0, and run:

```bash
python benchmarks/run_packet_work_reuse.py --execute --output /tmp/packet-work-replay.json
python benchmarks/check_packet_work_reuse.py --science-only --record /tmp/packet-work-replay.json
```

Outputs are never overwritten. Execution requires clean committed sources,
including untracked files, unchanged declaration/configuration bytes, input
digests and declaration ancestry with the new implementation absent. The
committed observations bind declaration and execution identities to complete
source digests. `benchmarks/provenance/packet_work_reuse.json` binds their full
bytes, including timings/RSS, to a distinct observation commit. Its digest-bound
`packet_work_reuse.bundle` preserves the original Git objects across merging;
keep it in the PR. Strict replay requires full history; `--science-only`
explicitly leaves chronology and observation bindings unverified.

The five arms are original packets, action reuse, shortlisting, their
combination, and the prior spin-adapted selected-CI control. All use the same
initial singlet CAS and exact two-dimensional lowering score. Reuse seeds
initial HF actions from HV and lazily retains each requested fixed-frame
column once, propagating orthogonalization/normalization/phase through both
vector and action. The complete frame has 105 columns, bounding H calls but
not runtime. The cache owns an additional frame snapshot and all populated
actions; these payloads and OS process high-water RSS are reported separately.
It is not an eviction/streaming policy or a sparse-state scaling result.

Shortlisting retains the smallest descending prefix covering 80% of admissible
groups' unpreconditioned residual mass. Every fifth decision evaluates all
candidates and selects the full-screen winner; negligible shortlisted exact
gain triggers full fallback. Audit losses, omitted winners and every action
are charged. The independent occupation-H replay rebuilds directions, spectra,
spin, indicator values, score values, cache population and counts. Exact
shortlist ordering is independently replayed from the validated recorded
indicators because separate BLAS sums can swap symmetric last-bit ties.
Adversarial tests cover scientific values, counters, policies, costs and
publication bytes; a fresh-baseline test restores the bundle without refs.

All arms reached 1.6 mHa with no failed process. Reuse preserves the full
original trajectory and reduces target H calls 213 to 57 (12 columns).
Shortlisting reduces exact candidate scores 210 to 63; combined uses 57 H
calls. No audit missed a winner on this fixture. The report discloses full-run
costs, extra storage, and modest time differences. This is classical evidence
on one small fixed Hamiltonian, with no quantum shots, preparation, hardware,
optimized SHCI/DMRG superiority or general scaling claim.


## Larger-sector packet work stress test

`benchmarks/PACKET_WORK_LARGE_DECLARATION.md` and
`benchmarks/configs/packet_work_large.json` separately freeze the larger case
before its implementation/outcomes. `benchmarks/reference_results/packet_work_large.json`
retains all 15 fresh-process runs on open 2x4 Hubbard (t=1,U=4,mu=0,N=8,Sz=0).
The 16-qubit sector has 4,900 determinants (21.8x H2O) and 1,764 singlet columns.
The inherited closed-shell CAS(2e,2o) seed on sites [3,4] is explicit and differs
from the lattice builder's Neel reference. Energies are in t, not Hartree.

```bash
python benchmarks/run_packet_work_large.py
python -m pytest tests/test_packet_work_large.py tests/test_packet_work_reuse.py tests/test_packet_selection.py -q
python benchmarks/check_packet_work_large.py
python benchmarks/summarize_packet_work_large.py --check
```

Use the pinned record environment and one OMP/OPENBLAS/MKL thread. Default
invocation is result-free. On its clean execution checkout, a new complete
campaign writes only to a new path:

```bash
python benchmarks/run_packet_work_large.py --execute --output /tmp/packet-large-replay.json
python benchmarks/check_packet_work_large.py --science-only --record /tmp/packet-large-replay.json
```

The five arms and selection settings are unchanged from H2O. Every worker
compiles a full sector H temporarily into CSR in measured setup, retains dense
S2/the singlet frame and uses the same CSR matvec. This prices a cheap classical
Hamiltonian kernel, not matrix-free molecular preparation. Workers have a
300-second timeout, run sequentially in rotated order, three per arm. The
fixed budget is 64 total columns (61 additions); missed targets and failures
are retained. Candidate-cache payload in the inherited schema includes shared
frame views plus owned H arrays; the larger report counts only the owned H
arrays separately. Logical view payload is not additional owned memory.

Independent occupation signs construct sparse H without native Pauli algebra.
Two fixed-vector largest-magnitude solves after a Gershgorin upper shift agree
within 1e-9 t and meet residual/spin tolerances. Native-H probe digests agree
with this construction. The independent frame is constructed once and reused
across replay. Exact repeated scientific trajectories may reuse verification;
every repeat's setup, cumulative costs and full-process/RSS denominators are
still checked. This is a replay optimization, not a solver shortcut.
Projector comparisons omit only rows that are exactly zero in both inputs;
all remaining entries retain the original absolute tolerance, including
cross terms involving arbitrarily small nonzero amplitudes.
After independent frame construction, repeated spin diagnostics use a sparse
copy of the independently constructed spin operator with all nonzero entries
preserved. Dense and sparse verification paths share regression coverage.

`benchmarks/provenance/packet_work_large.json` binds all published observation
bytes to their observation commit and digest-bound `packet_work_large.bundle`.
A gzip/base64 JSON publication envelope losslessly packages the observations.
The receipt binds its archive bytes separately from the original uncompressed
observation blob at the observation commit. Re-expanding with the native
producer JSON settings also reconstructs its original bytes exactly; that
separate digest is verified. No scientific values or cost metadata are dropped. The bundle preserves the actual local declaration,
execution and observation histories across publication. Strict replay requires
full history; science-only mode explicitly leaves chronology/bytes unverified.

All runs complete, and none reaches 0.0016 t. At 64 columns, original/reuse
error is 1.935913 t; shortlist/combined 1.945775 t; selected CI 2.077673 t.
Reuse cuts H calls 10,841 to 1,301 but raises setup-plus-solver time 27.9 to
43.4 s and peak RSS 684 to 897 MiB. Combined uses 1,288 calls/4,466 scores and
35.8 s. Selected CI takes 6.86 s at this budget. Counts and timing therefore
answer different resource questions. No general scaling, molecular accuracy,
physical shots or quantum advantage claim follows; defaults are unchanged.

## Restart Step 5 sampled ratio experiment

The [declaration](docs/restart/sampled_ratio_declaration.json) fixes three spin
inputs, independent pilot/evaluation streams, budgets, failure rules and cost
scope. [The contract](docs/restart/SAMPLED_RATIO.md) explains the finite-sample
joint rectangle and the matched frozen-direction complete-bank comparator.
The observed record is `docs/restart/sampled_ratio_results.json`. It preserves
all attempts, including unresolved denominators, in unconditional success rates.

```bash
python benchmarks/run_sampled_ratio.py --validate
python benchmarks/check_sampled_ratio.py
python benchmarks/run_sampled_ratio.py --check docs/restart/sampled_ratio_results.json
```

The first command builds/admits inputs without drawing outcomes. The short
checker validates chronology, every replica and aggregate, shot/device/classical
costs and the frozen verdict. Full replay explicitly redraws all seeds and
compares scientific outputs; timings, RSS and execution provenance are advisory.
For a new authorized execution into a nonexistent output path after committing
the declaration, use `python benchmarks/run_sampled_ratio.py --execute --output PATH`.
Existing results are never overwritten by the runner. This is ideal joint-shot
simulation and illustrative device pricing, with exact assessment separated
from inference; it makes no hardware or general quantum advantage claim.


## Restart cross-domain measurement validation (28 October 2026)

The separately frozen design in `docs/restart/cross_domain_ratio_declaration.json`
adds H4 and LiH molecular cases to a TFIM control. See
`docs/restart/CROSS_DOMAIN_RATIO.md` for physical sectors, preparation/generator
conventions, case-specific accuracy targets, coverage, resource limits and costs.
The prior spin-only record and negative result remain unchanged.

```bash
python benchmarks/run_cross_domain_ratio.py --validate
python benchmarks/check_cross_domain_ratio.py
```

The short checker rebuilds molecular occupation/sign/spin assessment and checks
all recorded attempts, metadata, confidence calculations, costs and chronology.
It never draws experiment outcomes or applies the experiment's RSS cap to the
current validation process. Execution uses fresh per-case workers, an exclusive
shared-Git claim and immutable case checkpoints. The declaration/scientific
sources must be committed before `--execute`; outcomes are committed separately.
A published result is never overwritten. Full explicit seed replay requires the
recorded Python/NumPy/SciPy environment and one BLAS/OpenMP thread.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python benchmarks/run_cross_domain_ratio.py --check docs/restart/cross_domain_ratio_results.json.gz
```

CI runs the short cross-domain evidence gate on every PR/main update. Its
scientific values, limits, intervals and decisions are checked; timings, process
RSS and execution stamps retain their disclosed environment dependence. The
archived declaration, result, blueprint, v1 snapshot, digests and ancestry stay
mandatory. Shared-pytest high-water RSS is not historical execution evidence.


## Exploratory observable-noise stability

`docs/restart/OBSERVABLE_NOISE.md` interprets the 224 exact-channel outcomes
in `docs/restart/observable_noise_results.json.gz`, with design in
`docs/restart/observable_noise_design.json`. The study compares fidelity,
fixed observables, Heisenberg-span geometry/attenuation and projected S/H
conditioning and Ritz drift; it makes no hardware or cost-benefit claim.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/run_observable_noise.py --check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/check_observable_noise.py
python benchmarks/plot_observable_noise.py
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_observable_noise.py -v
```

`run_observable_noise.py` publishes immutable output; use `--output` with a
fresh scratch path to regenerate. `--check` is the producer replay: it enforces
the on-disk design, the complete grid, named source digests, all scientific
fields, complex Kraus/Heisenberg duality, and observable and pencil-entry bias
bounds. `check_observable_noise.py` is the independent checker. It never
imports the producer or the sparse Heisenberg map, and it rebuilds every
recorded field with dense Kronecker/tensor-axis Kraus channels, its own
Pauli/Jordan-Wigner operators, Ritz solve and span geometry. Only sparse
support counts are range-checked instead. It pins the 224-outcome grid and
requires the numbers quoted in `OBSERVABLE_NOISE.md` to match the record. CI runs both
under the record's declared Python 3.12.14/NumPy 2.5.2 runtime. The 21 unittest
cases also cover rank loss, coherent span rotation and rotation sense, nonunital
identity mixing, zero-mean false positives, signed same-arm drift, and tampered
records for both checkers. Optional Matplotlib is needed only for the plot.
Exact dense assessment is limited to eight qubits and enforced by the case
table; the sparse diagnostics have no density allocation.


## Bounded Phase 15/16 completion

The result-free contract `docs/restart/PHASE15_16_COMPLETION_CONTRACT.md` and
`docs/restart/phase15_16_completion_design.json` precede implementation. The
record `docs/restart/phase15_16_completion_results.json.gz` retains 288 sampled
S/H/K outcomes, three budgeted Taylor-family validations and three sampled
integrations. All historical Phase 15 and 16 decision records remain unchanged.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/run_phase15_16_completion.py --check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/check_phase15_16_completion.py
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_phase15_16_completion.py -v
```

`run_phase15_16_completion.py --preflight-only` checks structural admission.
Use `--output` with a fresh path to regenerate. The independent checker rebuilds
circuit action, histogram decoding, moments, confidence radii, retained solves,
intervals, time propagation and the analytic Taylor tail. Published
draw-probability tables are checked against independent dense circuits before
exact seed replay; conservative extra word/function counts caused by sparse
rounding remain charged. The default
checker validates source and declaration/execution/publication ancestry;
`--no-history` is local development only. The registered CI gate invokes both
numerical checks, pinned to Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0.

The 35 focused controls include complex entries, no exact-capability fallback,
negative variance, cancellation, unresolved normalization, excited roots,
resource admission, time reversal, conditioning admission before downstream
use, per-time validation bounds, MV-reference storage accounting, immutable
resource snapshots and tampered observations or Taylor bounds.
Implementation completion is bounded; it does not promote a historical failed
cost hypothesis or supply a circuit-native controlled-evolution backend.

## Noise-aware selection and independent H4 audit

The preregistered, result-free selection and accounting contract and the
retained equal-shot observations are described in
[docs/restart/NOISE_AWARE_SELECTION.md](docs/restart/NOISE_AWARE_SELECTION.md).
`benchmarks/run_noise_aware_selection.py` generated the frozen outcome and
refuses to overwrite it. Its independent replay and the paper's H4 occupation
and Pauli-support audit run through the registered CI gates. Numerical replay
is not a new campaign or a hardware measurement.

## Adaptive geometric commutator subspaces and resource-aware information acquisition (numpy only)

`clifford_qc/subspace/commutators.py` adds nested Lie-algebraic commutator
hierarchies (`commutator_mv`, `commutator_apply`,
`nested_commutator_hierarchy`, `hierarchy_span_diagnostics`) and demand-driven
expansion (`CommutatorFrontier`, `run_dynamic_commutator_acase`) with relative
zero thresholding prior to `MV` truncation and optional symmetry-aware support
diagnostics. `clifford_qc/subspace/information.py` adds incremental QWC,
`DeviceCard`, and classical product pricing (`IncrementalCostModel`,
`estimate_incremental_cost`), 7D delta-method uncertainty propagation
(`expected_lowering_estimate`, `score_information_candidate`,
`run_resource_aware_acase`), and oracle-free closed-loop shot/basis
acquisition (`acquire_to_accuracy`). Both modules use pure Python and NumPy and
leave default A-CASE behavior and all frozen reference records unchanged.

[benchmarks/GEOMETRIC_INFORMATION_STUDY.md](benchmarks/GEOMETRIC_INFORMATION_STUDY.md)
summarizes the comparative evaluation against Krylov subspaces, excitation and
Pauli pools, classical selected CI (`run_control`), and matched-shot open-loop
uniform baselines across spin chains, Hubbard lattices, `H4`/`LiH`, and
declared hardware device cards, backed by `benchmarks/geometric_information_study.json`:

```bash
python benchmarks/run_geometric_information_study.py --out benchmarks/geometric_information_study.json
python -m unittest tests/test_commutator_hierarchy.py tests/test_information_selection.py
```

## Finite-shot commutator subspaces against Krylov at matched shot budgets (PySCF)

`benchmarks/run_matched_shot_commutator_krylov.py` compares real-time and
power Krylov with three A-CASE pools (excitations, commutators of the
Hamiltonian with them, and both) on stretched water, hydrogen chains and N2
at 6, 8, 12 and 16 qubits. All subspaces are exact. Shots enter through a
declared element-level model, and every arm splits the same total budget.
The study is exploratory; a stricter overlap floor is its post hoc
sensitivity variant. The results, the shot model and what it credits are in
[benchmarks/MATCHED_SHOT_COMMUTATOR_KRYLOV.md](benchmarks/MATCHED_SHOT_COMMUTATOR_KRYLOV.md).
Running it needs the `molecular` extra; printing the report does not:

```bash
python benchmarks/run_matched_shot_commutator_krylov.py --out benchmarks/matched_shot_commutator_krylov.json
python benchmarks/run_matched_shot_commutator_krylov.py --floor-multiplier 20 --out benchmarks/matched_shot_commutator_krylov_floor20.json
python benchmarks/run_matched_shot_commutator_krylov.py --report --out benchmarks/matched_shot_commutator_krylov.json --sensitivity benchmarks/matched_shot_commutator_krylov_floor20.json
python -m pytest tests/test_matched_shot_commutator_krylov.py tests/test_matched_shot_commutator_krylov_report.py
```
