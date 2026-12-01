# Finite-shot framework development receipts

These are exploratory integration checks on scientific source commit
`651520f03aa0c54514096b748ee83115b03d1730`, not a confirmatory campaign.
Each of the three fresh PRD cells uses 100,000 physical simulated shots,
seed index 0 and the new master seed 20261129. All five point-estimator
arms share the same histogram; each bootstrap has a separate declared seed.

| Frozen packet bank | Settings | Exact overlap condition | Absolute ground-energy error (raw, repair, rotation, combined), mHa | Below exact ground? | Ratio solve |
|---|---:|---:|---:|---|---|
| [Stretched H4](h4_stretched__shots100000__seed00.json.gz) | 607 | 1.113 | 5.364 | No | Failed |
| [2x2 Hubbard U=4](hubbard_2x2_u4__shots100000__seed00.json.gz) | 200 | 1.125 | 78.922 | Yes | Failed |
| [Stretched H2O](h2o_qsci_stretched__shots100000__seed00.json.gz) | 2424 | 1.227 | 1217.004 | Yes | Failed |

The four successful point estimates agree within numerical precision on
each cell. The constrained ratio (10 mHa error budget) returned no accepted
solution in any of the three. This does not prove mathematical infeasibility.
Both the principal-block and approximate Gaussian posterior diagnostic ran
on every cell without additional shots (64 accepted posterior draws per cell).
All four nominal 95% bootstrap intervals missed the exact span root on H2O;
single-cell inclusion on other systems is not evidence of coverage.
These observations reinforce the distinction between overlap repair, random
error and systematic estimator error. None achieves 1.6 mHa ground accuracy.

Reproduce on the recorded scientific commit with the command in
[`REPRODUCING.md`](../../../REPRODUCING.md#finite-shot-estimator-framework-and-paired-prd-regeneration)
and `--systems h4_stretched,hubbard_2x2_u4,h2o_qsci_stretched --shot-budgets
100000 --seeds 0 --execute`, using a separate output directory. The compressed
receipts include settings, counts, seeds, arm outcomes, bootstrap draws,
diagnostic comparators and the distinct exact assessment. Do not treat these
three cells as completion of the 180-cell grid.

## Naturally near-dependent H2O integration stress

An additional development-only simulation uses the same stretched H2O
Hamiltonian with its exact in-sector ground-state preparation *only* at the
simulator boundary. It uses unscaled operators `I, Z0, Z2` (Pauli-string
positions 0 and 2); the near-dependence comes from the correlated state, not
manual rescaling. The normalized exact overlap eigenvalues are approximately
0.000842871, 0.659804, 2.339353 (condition number 2775.46).

| Look | Cumulative shots | Retained rank | Bootstrap SE (Ha) | Rank guard passed? | Anytime interval |
|---|---:|---:|---:|---|---|
| 0 | 22,700 | 2 | 0.01449 | No | Unresolved |
| 1 | 45,400 | 3 | 3.74797 | No | Unresolved |
| 2 | 113,500 | 3 | 0.47862 | No | Unresolved |

The terminal status is `schedule_exhausted`, not `target_met`; all 18
bootstrap solves completed, with four readable conditional sector control
variates per look. The 1.6 mHa anytime-width constraint is never met. This
is a stress check of abstention, not an operational FCI preparation or a
prospectively selected molecular validation bank.

Reproduce on the recorded source commit using one BLAS thread. Later code
restricts sector control variates to the `raw` estimator and refuses the
`repair` policy below before any shot; this record documents the earlier
combination and is not rerun on current sources.

```python
import numpy as np
from benchmarks import run_prd_case_finite_shot as prd
from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.ir import PauliSum
from clifford_qc.multivector import MV
from clifford_qc.dense_reference import to_matrix
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import FiniteShotPolicy, SectorAssumption, PrecisionAcquisitionConfig
from clifford_qc.subspace.sampled import SampledProjectedProvider

m = prd.suite.load_manifest(prd.DEFAULT_CONFIG)
d = prd.load_frozen_bases(prd.DEFAULT_CONFIG, m)['systems']['h2o_qsci_stretched']
n = d['n_qubits']
h = PauliSum(n, {int(c): complex(float(r), float(i))
                 for c, r, i in d['hamiltonian_terms']})
sector = SectorStatevectorBackend(n, d['n_electrons'], d['sz'],
                                  spin_ordering=d['spin_ordering'])
_, vs = sector.ground_state(h)
state = sector.to_dense(vs[:, 0])
gs = [('I', MV.scalar(n, 1)),
      ('Z0', MV.from_terms(n, {'Z' + 'I'*(n-1): 1})),
      ('Z2', MV.from_terms(n, {'IIZ' + 'I'*(n-3): 1}))]
# Exact diagnostic outside the sampled inference path.
cols = np.column_stack([to_matrix(g) @ state for _, g in gs])
print(np.linalg.eigvalsh(cols.conj().T @ cols))
ref = PreparedSampledReference(n, 'development-fci-h2o',
                               JointShotSimulator(state, n).draw)
p = SampledProjectedProvider(ref, h, gs, block_size=2, grouping='sorted_insertion')
w = len(p.plan.settings)
policy = FiniteShotPolicy('repair', sector=SectorAssumption(
    d['n_electrons'], sz=d['sz'], spin_ordering=d['spin_ordering'],
    one_body=False), confidence_delta=.05, confidence_half_width=.0016)
config = PrecisionAcquisitionConfig(100, (100*w, 300*w), .0016,
                                    bootstrap_replicates=6, estimation=policy)
run = p.acquire_precision(config, seed=20261129, solve_options={'tau_s': 1e-4})
print(run.status, run.confirmed_shots, run.looks)
```

The earlier source-commit regression tests also exercised full sampled-only
inference with exact oracle calls forbidden. Additional LiH/H4 correlated
reference integration checks reached an intentionally loose 0.1 Ha bootstrap
target (59,600 and 79,800 shots respectively), with four readable sector
shifts; the anytime intervals remained unresolved. No calibration inference
follows from these development checks.
