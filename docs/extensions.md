# Extensions: Adaptive Orbital Selection, Operator-Space Tail Bound, and Joint Benchmark

This note documents three extensions to `clifford_qc`:

1. **Priority 1 — Adaptive orbital selection** (`clifford_qc.models.orbital_selection`)
2. **Priority 2 — Operator-space generalization of the tail bound** (`clifford_qc.subspace.tail_bound`)
3. **Priority 3 — Joint accuracy and measurement benchmark** (`benchmarks/joint_accuracy/`)

---

## 1. Adaptive orbital selection (Priority 1)

A real orthogonal spatial-orbital rotation $b_p^\dagger = \sum_i W_{pi} a_i^\dagger$ ($W W^T = I$) leaves the spectrum of a restricted electronic Hamiltonian exactly invariant while strongly altering Pauli word counts, 1-norms, ground-state compactness around the reference determinant, and A-CASE measurement variance.

`clifford_qc.models.orbital_selection` introduces an **oracle-free preprocessing stage** before A-CASE operator selection:

- **Candidates:**
  - `canonical` (`canonical_orbital_basis`): canonical Fock eigenbasis.
  - `boys` (`foster_boys_basis`): deterministic 2×2 Jacobi Foster–Boys localization maximizing $\sum_p \|\langle p|\mathbf{r}|p\rangle\|^2$, escaping exact symmetry saddles via `atan2`. Defaults to `mode="split"` (separate occupied and virtual blocks) to preserve the Hartree–Fock reference determinant and spin purity, with `mode="full"` available optionally and geometry-free `edmiston_ruedenberg_basis` as a fallback when no dipole integrals are supplied.
  - `natural` (`pilot_ci_natural_orbital_basis`, `mp2_natural_orbital_basis`, `natural_orbital_basis_from_rdm1`): eigenbasis of a correlated spatial 1-RDM ordered by descending occupation number. The default pure-NumPy variational pilot-CI 1-RDM guarantees physical occupations in $[0, 2]$ even on strongly stretched bonds where MP2 denominators become small.
- **Fast exact integral mapping:** `fast_model_from_fcidump` exploits the non-commutative pair eigendecomposition $\frac{1}{2}\sum_{\mu\nu} V_{\mu\nu}\hat{S}_\mu \hat{S}_\nu = \frac{1}{2}\sum_\alpha \lambda_\alpha \hat{L}_\alpha^2$, reducing Jordan–Wigner assembly from $O(N_{\mathrm{orb}}^4)$ four-operator products to $O(N_{\mathrm{orb}}^2)$ squarings while matching `model_from_fcidump` to floating-point precision.
- **Inexpensive variational pilot & predicted total cost:** `select_orbital_basis` runs a small variational pilot in each candidate basis, constructs its exact pilot `MatrixElementBank` and `ritz_functional`, estimates QWC (or $k$-commuting) settings and Crawford variance-optimal shots, and minimizes a composite MSE-aligned cost objective combining predicted shots with excess pilot energy $\delta E_{\mathrm{pilot}}^{(b)} = E_{\mathrm{pilot}}^{(b)} - \min_{b'} E_{\mathrm{pilot}}^{(b')}$ and the unselected Epstein–Nesbet tail $|\Delta E_{\mathrm{PT2,rem}}^{(b)}|$.

```python
from clifford_qc.models import (
    OrbitalCostModel,
    molecular_orbital_candidates,
    run_adaptive_orbital_acase,
)

base, candidates, _ = molecular_orbital_candidates(
    "H 0 0 0; H 0 0 1.40; H 0 0 5.40; H 0 0 6.80",
    name_prefix="h4_dimers",
)
selection, adaptive = run_adaptive_orbital_acase(
    base,
    candidates=candidates,
    cost_model=OrbitalCostModel(pilot_size=6, target_accuracy_ha=1.6e-3),
    max_size=8,
)
print(selection.selected_name, adaptive.energy)
```

---

## 2. Operator-space generalization of the tail bound (Priority 2)

For an A-CASE trial matrix $B = [O_1|\phi\rangle, \ldots, O_M|\phi\rangle]$ with Gram matrix $S = B^\dagger B$, let $|\psi_0\rangle$ be a unique normalized ground state of a Hermitian Hamiltonian $H$ with spectrum $E_0 < E_1 \le \cdots \le E_{\max}$, spectral gap $\Delta = E_1 - E_0 > 0$, and spectral width $\Lambda = E_{\max} - E_0$. With $g = B^\dagger |\psi_0\rangle$, the orthogonal projector onto $\mathcal{V}_M = \operatorname{range}(B)$ is $P_M = B S^+ B^\dagger$, and the residual ground-state weight outside $\mathcal{V}_M$ is

$$r_M = 1 - g^\dagger S^+ g = \|(I - P_M)|\psi_0\rangle\|_2^2 \in [0, 1].$$

The lowest Ritz eigenvalue $E_{\mathrm{Ritz}}$ over $\mathcal{V}_M$ then satisfies

$$\Delta r_M \le E_{\mathrm{Ritz}} - E_0 \le \Lambda r_M.$$

- **Lower bound:** Any normalized Ritz vector $|\psi_{\mathrm{Ritz}}\rangle \in \mathcal{V}_M$ has ground-state fidelity $F_{\mathrm{Ritz}} = |\langle \psi_0|\psi_{\mathrm{Ritz}}\rangle|^2 \le \|P_M|\psi_0\rangle\|^2 = 1 - r_M$, so $E_{\mathrm{Ritz}} - E_0 \ge \Delta (1 - F_{\mathrm{Ritz}}) \ge \Delta r_M$.
- **Upper bound:** For $r_M < 1$, the normalized projection $|u\rangle = P_M|\psi_0\rangle / \sqrt{1 - r_M} \in \mathcal{V}_M$ has orthogonal component weight $1 - |\langle \psi_0|u\rangle|^2 = r_M$, so $E_{\mathrm{Ritz}} - E_0 \le \langle u|(H - E_0)|u\rangle \le \Lambda r_M$ (and trivially holds when $r_M = 1$).
- **Conditioning truncation:** When `solve_projected` truncates overlap modes below `tau_s`, `rel_tau`, or `max_condition`, `clifford_qc.subspace.tail_bound` evaluates both the retained-subspace residual weight $r_M^{\mathrm{ret}}$ (satisfying the bracket against the solved $E_{\mathrm{Ritz}}$) and the full-span weight $r_M^{\mathrm{full}}$, isolating `truncation_weight_loss` $= r_M^{\mathrm{ret}} - r_M^{\mathrm{full}} \ge 0$.
- **Evidence scope:** Every diagnostic output explicitly marks `requires_ground_state_oracle: true` because $g$ and $(E_0, E_1, E_{\max})$ require exact ground-state information.

```python
from clifford_qc.subspace import bank_tail_bound, operator_tail_bound

tb = bank_tail_bound(adaptive.bank, adaptive.indices, sector=sector, target_spin=0.0)
print(tb.r_m, tb.lower_bound, tb.energy_error, tb.upper_bound, tb.bounds_satisfied)
```

---

## 3. Joint accuracy and measurement benchmark (Priority 3)

[Results by instance](../benchmarks/joint_accuracy/results.md) · [Archive](../benchmarks/joint_accuracy/results.json.gz) · [Runner](../benchmarks/joint_accuracy/run.py)

The joint benchmark evaluates eight equilibrium and stretched molecular active spaces (H₄ chains, weakly coupled H₂···H₂ dimers, LiH, BeH₂, and stretched H₂O) across five arms in a verified singlet ($S = 0$) spin sector:

1. `sci_canonical` (classical Epstein–Nesbet selected CI, zero quantum shots)
2. `acase_canonical` (orthogonal A-CASE in canonical MOs)
3. `acase_adaptive_orbital` (Priority-1 adaptive orbital selection + A-CASE)
4. `acase_nonorthogonal` (non-orthogonal spin-adapted operator-response A-CASE with nontrivial overlap conditioning $\kappa(\bar{S}) > 1$)
5. `adapt_gcim` (matched-size ADAPT-GCIM)

Every record is validated against `clifford_qc.evidence.v1` and reports energy errors and crossing sizes at 1.6 and 0.16 mHa, exact and empirical ground-state fidelity, retained rank and overlap condition number, unique Pauli words and QWC / 2-qubit block settings, total shots decomposed into selection + two-circuit readout calibration + final estimation (jointly allocated with signed asymmetric-readout calibration Jacobians so every reachable target satisfies its achieved RMSE bound after rounding), and end-to-end classical computational cost. The multi-seed finite-shot empirical trials explicitly resample asymmetric two-circuit readout calibration and noisy pencil entries **conditional on the fixed preselected subspace** (`selection_mode = "conditional_on_fixed_selection"`, `selection_shots = 0`); noisy subspace-selection variability is not resampled in those trials, while selection shots are priced separately in the asymptotic `Shots@1.6 mHa` and `Shots@0.16 mHa` budgets.

### Reproduction

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m benchmarks.joint_accuracy.run
python -m benchmarks.joint_accuracy.report > /tmp/joint_replay.md
diff -u benchmarks/joint_accuracy/results.md /tmp/joint_replay.md
```
