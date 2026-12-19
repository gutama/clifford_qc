# RP-01: off-list reader audit

This is a structural census, not an estimator or an endpoint replay. It
uses the [December bank definitions](run_mixed_channel.py), including the
original Clifford settings, and the [independent inverse-parity decoder](../paper_calibrated_subspace/readers.py).
For every nonempty output mask it obtains the signed Pauli word. It checks
the full intersection with the target list against stored indices, signs
and masks before keeping the complement. Repeated words in different
settings are distinct **slots**. No new circuits or shots are requested.

## Reproduce

From the repository root with the research extra installed, use one BLAS
thread for these many small decompositions. Run without Python's -O.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.audit_offlist_readers --check
python -m benchmarks.audit_offlist_readers --bank beh2 --check --export /tmp/rp01
python -m pytest -q tests/test_sccg_offlist_readers.py
```

Repeat `--bank` to select a subset. Optional `--cache /tmp/water.json`
uses the existing water circuit cache file, building it if absent.
`--output /tmp/census.json` writes a new summary instead of checking
the [committed results](sccg_offlist_readers.json). Without either flag
the audit prints JSON. The census was generated with Python 3.12.15,
NumPy 2.5.5 and SciPy 1.18.1. It uses the bank constructor directly,
not the version-pinned statistical study launcher.

Each optional bank NPZ contains aligned arrays: zero-based `setting`,
packed `word` (two low bits for qubit zero), `sign`, output `mask`
(high bit for qubit zero), and integer `sector` and `protected` labels
indexing `classes`. To read the ideal score multiply the output parity
by the sign once. The JSON signed-map digest covers **all** slots in
setting then mask order as little-endian int32 (setting, word, sign, mask).

## Results

All 123,964 stored target readers matched. For these four banks the slot
class counts are identical with and without the single-loss rows.

| Bank | Off-list slots | Distinct off-list words | Null | Representable | Block only | Protected rank, old to expanded | Added feasible dimensions |
|---|---:|---:|---:|---:|---:|---:|---:|
| BeH2 | 7,491 | 4,332 | 5,888 | 331 | 1,272 | 110 to 531 | 7,070 |
| LiH | 49,261 | 20,199 | 40,000 | 3,857 | 5,404 | 498 to 1,261 | 48,498 |
| Stretched H4 | 100,193 | 35,122 | 81,280 | 7,431 | 11,482 | 612 to 1,300 | 99,505 |
| Stretched H2O | 1,266,893 | 367,497 | 1,026,560 | 138,595 | 101,738 | 4,838 to 10,006 | 1,261,725 |

The three classes count slots, not distinct words. For the action matrix
B of the existing readers and a proposed column a:

- **Null:** a = 0. The slot can enter without compensating old coefficients.
- **Representable:** a is nonzero and in range(B). Existing weights can
  compensate its action.
- **Block only:** a lies outside range(B). It cannot enter alone. This
  label does not certify that any particular compensating block exists.

The expanded nullity minus the initial nullity equals added slots minus
rank increase, per operator. The 1,416,798 additional dimensions summed
over the four separate banks are coefficient freedoms, not independent
observations. In particular, equal words can add freedom without adding rank.

## Method and limits

Use the full spin-block action for real coefficients, adding the occupied
HF single-loss diagonals in protected mode as in the [protected fit](../paper_calibrated_subspace/cancellation.py).
Identity offsets do not change feasible directions. Compare old and added
words in common coordinates, not separately compressed SVD row bases.
Different XOR flips occupy disjoint entries. Real and imaginary actions
are separate; within each block the overall Pauli phase sign cannot
change the real span. Use an absolute singular-value and projection
residual tolerance of 1e-10. The tests compare all four-qubit words
against independent dense Pauli matrices and check a case where the
loss rows change membership.

This exhausts the nonempty output parities, **not** statistically usable
control variates. A zero spin block can have nonzero cross-sector action.
Before fitting any candidate, establish access to joint outcomes, corrected
score ranges, shared calibration derivatives and pilot covariance. Measure
held-out risk against the protected incumbent; no accuracy or shot savings
follow from these counts.
