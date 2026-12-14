# Prospective mixed-channel transfer study

Freeze this design and then the producer before drawing study families.
Use the existing water, H4 and LiH banks. For BeH2 use the eight-qubit
phase-19 Hamiltonian with HF and its four directly coupled determinants.
Report bank truncation separately. No hardware execution is implied.

## Stress and controls

Use the archived IBM Guadalupe single-site assignment probabilities
in [the extract](../../benchmarks/configs/guadalupe_marginals.json),
in listed order. Add synthetic correlations on a hidden uniform
permutation partitioned into two triples and remaining pairs. In each
triple edges 0–1 and 1–2 overlap. Add each edge's signed parity
perturbation to the product law, times the uninvolved site's marginal.
Excess double flips by input 00, 01, 10, 11 are respectively
0.0004, 0.0012, 0.0016, 0.002. Keep marginals fixed.

Replace the old spectator X with a coherent ZZ rotation of 0.08 radians
between the even active CZ site and the next spectator on the ring.
Independently randomize its sign per gate and shot. Use the exact
averaged Pauli law. No extra spectator correction. Retain heterogeneous
gate depolarization, random endpoint drift from 0.8, 1, 1.2 and
0.1% HF loss. Each calibration one has loss probability 0.001 divided
by the HF occupation. Run matched endpoint diagnostics at 16M with
ZZ disabled and with both synthetic readout correlations and ZZ
disabled. Freeze the shared noisy pilot and allocation for these
diagnostics. The latter isolates transfer to device-derived marginal
readout with simulated gate and preparation noise.

## Acquisition

Families 304–382 independently reacquire calibrations, the 3.92M
two-stage pilot, projected direction and forward fixed-spin plan for
each molecule. Use 320k assignment shots distributed over all computational
strings as evenly as possible (312 or 313 shots on water, 1250 on
eight qubits). Weight calibration strings equally for uniform masks. Estimate error
covariances on every pair. Join components in descending order above
0.00052, with maximum size three. Fit each component's unrestricted
conditional assignment columns from those same shots. No truth edges
enter fitting. Compare product inversion, learned components without
gate correction, and a TREX-style randomized-mask endpoint with its
320k uniform-mask reference estimated from the same assignment
shots. Use ideal random X masks at the TREX endpoint and include
preparation loss in its zero-reference calibration as for the other
arms. All methods share the pilot, early and refreshed active gate
probes and mixed calibration. Charge 80k early and 60k per site
for refresh. All methods pay the assignment cost once.

Hold the 16M planning fractions fixed and rescale endpoint counts
to total costs 6, 8, 12, 16, 24, 32 and 64 million. Report first
tested cost at or below 1.6 mHa held-out RMS error relative to the
bank root. Flag reversals and unresolved cells. No interpolation.
Report hits, bias and paired contrasts. No substitutions or tuning.

## Intervals

Use families 304–342 for split conformal calibration and 343–382 for
held-out evaluation. Within each molecule, method and budget, use
the 38th ordered absolute bank-root residual among 39 calibration
families as the symmetric 95% radius. Compare observed coverage and
width against 1.96 times the plug-in endpoint shot SE with calibrations
held fixed. Include binomial intervals on held-out coverage. The
rank guarantee is marginal for a fresh exchangeable simulated family
at a fixed budget with known-root training data. It does not transfer
to arbitrary noise, hardware, molecules or a data-selected budget.
Training is offline and must be disclosed separately from shot cost.
