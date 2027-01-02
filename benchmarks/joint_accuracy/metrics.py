"""Joint accuracy, fidelity, conditioning, measurement, and classical-cost engine.

Evaluates five arms on each molecular instance in a common exact spin sector:

1. ``sci_canonical`` -- classical Epstein--Nesbet selected CI in canonical MOs
   (zero quantum shots, exact classical control).
2. ``acase_canonical`` -- orthogonal A-CASE in canonical MOs.
3. ``acase_adaptive_orbital`` -- Priority-1 adaptive orbital selection over
   canonical, Foster--Boys localized, and natural orbital candidates followed
   by A-CASE in the selected orbital basis.
4. ``acase_nonorthogonal`` -- non-orthogonal spin-adapted operator-response
   A-CASE (combining identity, Hamiltonian Krylov response, singlet
   excitations, and commutator-dressed excitations) exercising nontrivial
   overlap conditioning, retained rank, and Priority-2's non-orthogonal
   operator-space tail bound ``r_M = 1 - g^dagger S^+ g``.
5. ``adapt_gcim`` -- matched-size ADAPT-GCIM in the spin-projected sector.

Every arm reports:
- Energy errors and crossing sizes at 1.6 mHa and 0.16 mHa;
- Exact ground-state fidelity ``|<psi_0|psi_Ritz>|^2`` and Priority-2 operator
  tail bound ``Delta r_M <= E_Ritz - E_0 <= Lambda r_M``;
- Nominal basis size, numerical rank, retained subspace rank, and overlap
  condition number;
- Unique Pauli words (Hamiltonian and retained matrix-element bank) and
  measurement settings (QWC sorted insertion and optional 2-qubit block
  commuting via ``plan_measurement``);
- Total shots decomposed explicitly into selection, readout calibration
  (two-circuit asymmetric ``ReadoutCalibration``), and final estimation shots,
  paired with multi-seed finite-shot empirical verification;
- End-to-end classical computational cost (wall-clock stage breakdown, Pauli
  product count, stored bank coefficients, and RSS snapshot).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.fermion import c_op, cdag_op
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration
from clifford_qc.measurement.functionals import ritz_functional
from clifford_qc.measurement.weighted_planning import evaluate_plan_variance, plan_measurement
from clifford_qc.models.orbital_selection import (
    OrbitalCostModel,
    _fast_qwc_sorted_insertion,
    fast_model_from_fcidump,
    molecular_orbital_candidates,
    rotate_fcidump,
    select_orbital_basis,
)
from clifford_qc.multivector import MV
from clifford_qc.reference_states import DeterminantReference
from clifford_qc.selection import canonical_argmax
from clifford_qc.subspace.adaptive import ACASEConfig, run_acase
from clifford_qc.subspace.fermionic_generators import determinant_excitations
from clifford_qc.subspace.generator_core import Generator
from clifford_qc.subspace.generators import identity_generator
from clifford_qc.subspace.linalg import DEFAULT_MAX_CONDITION, DEFAULT_TAU_S, solve_projected
from clifford_qc.subspace.projection import MatrixElementBank
from clifford_qc.subspace.spin_packets import spin_squared_operator
from clifford_qc.subspace.tail_bound import (
    SpectralReference,
    bank_tail_bound,
    operator_tail_bound,
)

JOINT_BENCHMARK_SCHEMA = "clifford_qc.joint_accuracy_benchmark.v1"
TARGETS_MHA = (1.6, 0.16)
DEFAULT_READOUT_ALPHA = 0.012
DEFAULT_READOUT_BETA = 0.018
_BLOCK2_WORD_CAP = 1200


@dataclass(frozen=True)
class ReadoutNoiseSpec:
    """Declared asymmetric independent single-qubit readout error model."""

    alpha: float = DEFAULT_READOUT_ALPHA
    beta: float = DEFAULT_READOUT_BETA
    calibration_min_shots: int = 20_000
    empirical_seeds: int = 16
    empirical_budget: int = 2_000_000

    def __post_init__(self) -> None:
        if not (0.0 <= self.alpha < 0.4 and 0.0 <= self.beta < 0.4):
            raise ValueError("alpha and beta must lie in [0, 0.4)")
        if self.alpha + self.beta >= 0.8:
            raise ValueError("alpha + beta must stay below 0.8")
        if self.calibration_min_shots < 200 or self.empirical_seeds < 1 or self.empirical_budget < 2000:
            raise ValueError("invalid shot or seed count in ReadoutNoiseSpec")

    @property
    def determinant(self) -> float:
        return 1.0 - self.alpha - self.beta

    def as_dict(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "determinant": float(self.determinant),
            "calibration_min_shots": int(self.calibration_min_shots),
            "empirical_seeds": int(self.empirical_seeds),
            "empirical_budget": int(self.empirical_budget),
        }


@dataclass(frozen=True)
class JointInstance:
    """One molecular test case for the joint accuracy & measurement benchmark."""

    name: str
    label: str
    regime: str
    atom: str
    basis: str = "sto-3g"
    charge: int = 0
    spin: int = 0
    occupied_indices: tuple[int, ...] | None = None
    active_indices: tuple[int, ...] | None = None
    nominal_m: int = 12
    nonorthogonal_m: int = 8
    pilot_size: int = 6


def _current_rss_bytes() -> int | None:
    try:
        with open("/proc/self/statm", encoding="utf-8") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _pauli_weight(n: int, code: int) -> int:
    weight = 0
    for q in range(n):
        if (code >> (2 * q)) & 3:
            weight += 1
    return weight


def _spin_csf_space(model, target_spin: int = 0):
    """Build lexicographic spin-projected CSFs and spin-projected SD generators."""
    from scipy.linalg import expm
    from scipy.sparse import csr_matrix, vstack

    n = model.n
    n_electrons = int(model.metadata["n_electrons"])
    sector = SectorStatevectorBackend(n, n_electrons, float(target_spin))
    s2 = sector.operator(spin_squared_operator(n)).to_csr().toarray().real
    vals, vecs = np.linalg.eigh(s2)
    target = vecs[:, np.abs(vals - target_spin * (target_spin + 1)) < 1e-8]
    proj = target @ target.T
    occ = [
        q for q in range(n)
        if q // 2 < n_electrons // 2 + (1 - 2 * (q % 2)) * target_spin
    ]
    ref_bits = "".join("1" if q in occ else "0" for q in range(n))
    ref_idx = sector.index_of(ref_bits)
    cols: list[np.ndarray] = []
    for j in [ref_idx, *range(sector.dimension)]:
        v = proj[:, j].copy()
        for _ in range(2):
            for col in cols:
                v -= float(col @ v) * col
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-9:
            cols.append(v / nrm)
    csfs = np.column_stack(cols)
    if not np.allclose(csfs @ csfs.T, proj, atol=1e-8) or abs(csfs[ref_idx, 0] - 1.0) > 1e-8:
        raise ValueError(f"{model.name}: incomplete spin basis or impure reference")

    matrices = []
    rotations = []
    for gen in determinant_excitations(n, occ, max_rank=2):
        a = csfs.T @ (sector.operator(gen.mv).to_csr().real @ csfs)
        a[np.abs(a) < 1e-12] = 0.0
        if not np.any(a[:, 0]):
            continue
        matrices.append(csr_matrix(a))
        support = np.flatnonzero(np.any(a, axis=0))
        rotations.append((support, expm((math.pi / 4.0) * a[np.ix_(support, support)])))
    grad_stack = vstack(matrices, format="csr") if matrices else csr_matrix((0, csfs.shape[1]))
    return sector, csfs, grad_stack, rotations, occ


def _determinant_expectation(bits: str, code: int) -> float:
    """Exact ``<bits | P_code | bits>`` in {-1, 0, +1}."""
    n = len(bits)
    sign = 1.0
    for q in range(n):
        letter = (code >> (2 * q)) & 3
        if letter in (1, 2):  # X or Y has zero diagonal expectation on a computational basis state
            return 0.0
        if letter == 3 and bits[q] == "1":
            sign = -sign
    return sign


def _calibration_variance_coeff(
    n: int,
    word_coeffs: Mapping[int, float],
    word_expectations: Mapping[int, float] | Callable[[int], float],
    readout: ReadoutNoiseSpec,
    *,
    letter_signs: Mapping[int, float] | None = None,
) -> float:
    """First-order shared two-circuit asymmetric calibration variance coefficient ``C_cal``.

    For independent single-qubit asymmetric readout channels with flip rates
    ``alpha = P(1|0)``, ``beta = P(0|1)``, determinant ``d = 1 - alpha - beta``,
    and equal calibration batches ``N_cal / 2`` on ``|0...0>`` and ``|1...1>``,
    the exact single-qubit inverse score is
    ``s_q(z) = (z - (beta_q - alpha_q)) / (1 - alpha_q - beta_q)``.
    Differentiating the signed observable estimator ``sum_w c_w <P_w>_hat`` at
    ``(alpha, beta)`` yields per-qubit sensitivities
        ``J_{alpha,q} = (1 / d) * sum_{w: q in supp(w)} c_w * (sigma_q <P_{w\\q}> + <P_w>)``,
        ``J_{beta,q}  = (1 / d) * sum_{w: q in supp(w)} c_w * (<P_w> - sigma_q <P_{w\\q}>)``,
    where ``sigma_q in {+1, -1}`` is the single-qubit readout sign mapping
    Pauli letter ``letter in {1, 2, 3}`` to ``sigma_q Z`` (default ``+1`` for
    positive single-qubit QWC rotations ``H X H = +Z``, ``H S^dag Y S H = +Z``,
    ``I Z I = +Z``).  Summing signed contributions before squaring preserves
    cancellations across shared calibration parameters; the total calibration
    variance is ``C_cal / N_cal`` with
        ``C_cal = sum_q [J_{alpha,q}^2 * 2 alpha (1-alpha) + J_{beta,q}^2 * 2 beta (1-beta)]``.
    """
    if readout.alpha == 0.0 and readout.beta == 0.0:
        return 0.0

    det = readout.determinant
    var_alpha_unit = 2.0 * readout.alpha * (1.0 - readout.alpha)
    var_beta_unit = 2.0 * readout.beta * (1.0 - readout.beta)
    is_callable = callable(word_expectations)

    def _exp(code: int) -> float:
        if code == 0:
            return 1.0
        if is_callable:
            return float(word_expectations(code))  # type: ignore[operator]
        return float(word_expectations.get(code, 0.0))  # type: ignore[union-attr]

    c_cal = 0.0
    for q in range(n):
        j_alpha = 0.0
        j_beta = 0.0
        shift = 2 * q
        mask = ~(3 << shift)
        for code, coeff in word_coeffs.items():
            if code == 0 or coeff == 0.0:
                continue
            letter = (code >> shift) & 3
            if letter == 0:
                continue
            mu_w = _exp(code)
            mu_rest = _exp(code & mask)
            sigma_q = 1.0 if letter_signs is None else float(letter_signs.get(letter, 1.0))
            signed_rest = sigma_q * mu_rest
            j_alpha += coeff * (signed_rest + mu_w)
            j_beta += coeff * (mu_w - signed_rest)
        j_alpha /= det
        j_beta /= det
        c_cal += (j_alpha * j_alpha) * var_alpha_unit + (j_beta * j_beta) * var_beta_unit
    return float(c_cal)


def _calibrated_shot_breakdown(
    n: int,
    word_coeffs: Mapping[int, float],
    word_expectations: Mapping[int, float] | Callable[[int], float],
    *,
    target_mha: float,
    noiseless_error_mha: float,
    readout: ReadoutNoiseSpec,
    selection_entries: int,
    selection_scale: float,
    n_settings_qwc: int,
    qwc_grouped_var: float,
    final_variance_override: float | None = None,
) -> dict[str, Any]:
    """Compute explicit selection + calibration + final shot budgets for ``target_mha``.

    Uses exact readout-determinant variance inflation ``prod_{q in supp(w)} d_q^{-2}``
    (or ``final_variance_override`` for non-QWC protocols such as ADAPT-GCIM) for
    final estimation, full first-order asymmetric shared calibration propagation
    (attenuation + offset with signed coefficients) for two-circuit
    ``ReadoutCalibration``, and Hadamard-test / grouped-entry accounting for
    selection.  Jointly allocates ``calibration_shots`` and
    ``final_estimation_shots`` and verifies after integer rounding that the
    achieved RMSE (including noiseless truncation bias) does not exceed
    ``target_mha``.  If the noiseless truncation bias already exceeds
    ``target_mha``, marks ``reachable=False`` and returns ``None`` for shot counts.
    """
    target_ha = target_mha * 1e-3
    bias_ha = max(0.0, noiseless_error_mha * 1e-3)
    if bias_ha >= target_ha:
        return {
            "target_mha": float(target_mha),
            "reachable": False,
            "noiseless_error_mha": float(noiseless_error_mha),
            "achieved_rmse_mha": None,
            "selection_shots": None,
            "calibration_shots": None,
            "final_estimation_shots": None,
            "total_shots": None,
        }

    # Remaining statistical RMSE budget after accounting for noiseless truncation bias:
    stat_budget_sq = max(1e-18, target_ha * target_ha - bias_ha * bias_ha)
    det = readout.determinant

    # 1. Readout-inflated variance for final estimation (magnitudes only for QWC grouping).
    if final_variance_override is not None:
        v_final = float(final_variance_override)
    else:
        inflated_weights = {
            code: abs(coeff) / (det ** _pauli_weight(n, code))
            for code, coeff in word_coeffs.items()
            if code != 0 and abs(coeff) > 1e-14
        }
        if inflated_weights:
            _, v_final, _ = _fast_qwc_sorted_insertion(n, inflated_weights)
        else:
            v_final = float(qwc_grouped_var)

    # 2. Full asymmetric shared two-circuit calibration variance C_cal / N_cal
    #    preserving signed coefficients before squaring.
    c_cal = _calibration_variance_coeff(n, word_coeffs, word_expectations, readout)

    # Joint Cauchy-Schwarz allocation between final estimation and calibration shots,
    # respecting the even-batch calibration floor and checking achieved RMSE after rounding.
    noisy = readout.alpha > 0.0 or readout.beta > 0.0
    root_final = math.sqrt(max(0.0, v_final))
    root_cal = math.sqrt(max(0.0, c_cal))
    denom_sum = root_final + root_cal

    if not noisy:
        cal_shots = 0
        final_shots = int(math.ceil(v_final / stat_budget_sq)) if v_final > 0.0 else 0
    else:
        cal_floor = int(readout.calibration_min_shots)
        if cal_floor % 2:
            cal_floor += 1
        cal_opt = (
            int(math.ceil((root_cal * denom_sum) / stat_budget_sq))
            if (denom_sum > 0.0 and c_cal > 0.0)
            else 0
        )
        cal_shots = max(cal_floor, cal_opt)
        if cal_shots % 2:
            cal_shots += 1
        if v_final > 0.0:
            rem_var = stat_budget_sq - (c_cal / cal_shots if cal_shots > 0 else 0.0)
            if rem_var <= 0.0:
                cal_shots = max(cal_shots + 2, int(math.ceil(2.0 * c_cal / stat_budget_sq)))
                if cal_shots % 2:
                    cal_shots += 1
                rem_var = stat_budget_sq - c_cal / cal_shots
            final_shots = max(1, int(math.ceil(v_final / rem_var)))
        else:
            final_shots = 0
            if c_cal > 0.0 and (cal_shots == 0 or c_cal / cal_shots > stat_budget_sq):
                cal_shots = int(math.ceil(c_cal / stat_budget_sq))
                if cal_shots % 2:
                    cal_shots += 1

    def _achieved_rmse_ha(n_fin: int, n_cal: int) -> float:
        var = (v_final / n_fin if n_fin > 0 else 0.0) + (c_cal / n_cal if n_cal > 0 else 0.0)
        return math.sqrt(bias_ha * bias_ha + var)

    while _achieved_rmse_ha(final_shots, cal_shots) > target_ha:
        if v_final > 0.0:
            final_shots += 1
        elif noisy and c_cal > 0.0:
            cal_shots += 2
        else:
            break
    achieved_rmse_mha = _achieved_rmse_ha(final_shots, cal_shots) * 1e3

    # 3. Selection shots: require standard error per selection entry <= max(2 * target_ha, 2e-3 Ha).
    sel_tol = max(2.0 * target_ha, 2.0e-3)
    if selection_entries > 0 and selection_scale > 0.0:
        shots_per_entry = max(1, int(math.ceil((selection_scale / sel_tol) ** 2)))
        selection_shots = int(selection_entries * shots_per_entry)
    else:
        selection_shots = 0

    total = selection_shots + cal_shots + final_shots
    return {
        "target_mha": float(target_mha),
        "reachable": True,
        "noiseless_error_mha": float(noiseless_error_mha),
        "achieved_rmse_mha": float(achieved_rmse_mha),
        "selection_shots": int(selection_shots),
        "calibration_shots": int(cal_shots),
        "final_estimation_shots": int(final_shots),
        "total_shots": int(total),
        "qwc_settings": int(n_settings_qwc),
        "inflated_final_variance": float(v_final),
        "calibration_variance_coeff": float(c_cal),
    }


def _empirical_calibrated_pencil_trials(
    S_exact: np.ndarray,
    H_exact: np.ndarray,
    B_sector: np.ndarray,
    spectrum: SpectralReference,
    *,
    n_qubits: int,
    norm_h: float,
    orthogonal: bool,
    readout: ReadoutNoiseSpec,
    seed_offset: int = 0,
    tau_s: float = DEFAULT_TAU_S,
    max_condition: float = DEFAULT_MAX_CONDITION,
) -> dict[str, Any]:
    """Multi-seed empirical finite-shot trial conditional on the fixed preselected subspace.

    Draws real asymmetric readout calibration errors via ``ReadoutCalibration``,
    samples independent matrix-element estimates degraded by both the channel
    determinant and asymmetric offset ``beta - alpha``, inverts them with the
    fitted calibration, and solves the reconstructed pencil to measure empirical
    error, fidelity, retained rank, and conditioning.

    Scope note: every seed evaluates the **same fixed preselected subspace**
    (``selection_mode = "conditional_on_fixed_selection"``,
    ``selection_resampled = False``, ``selection_shots = 0``).  These trials do
    not include the variability of re-running noisy subspace selection;
    selection shots are priced separately in the asymptotic target budgets.
    """
    m = S_exact.shape[0]
    n_seeds = readout.empirical_seeds
    total_budget = readout.empirical_budget
    cal_shots = min(readout.calibration_min_shots, max(400, total_budget // 10))
    if cal_shots % 2:
        cal_shots += 1
    sel_shots = 0
    final_shots = total_budget - cal_shots

    n_h_entries = m * (m + 1) // 2
    n_s_entries = 0 if orthogonal else m * (m - 1) // 2
    n_final_entries = max(1, n_h_entries + n_s_entries)
    shots_per_entry = max(10, final_shots // n_final_entries)
    actual_final_shots = shots_per_entry * n_final_entries
    actual_total_shots = sel_shots + cal_shots + actual_final_shots

    e0 = spectrum.ground_energy
    psi0 = spectrum.ground_state
    diag_s = np.maximum(np.real(np.diag(S_exact)), 1e-14)
    norms = np.sqrt(diag_s)
    S_norm = (S_exact / norms[:, None]) / norms[None, :]
    H_norm = (H_exact / norms[:, None]) / norms[None, :]
    B_norm = B_sector / norms[None, :]

    shift = float(np.real(H_norm[0, 0]))
    H_shifted = H_norm - shift * S_norm
    scale_h = max(float(norm_h), float(np.max(np.abs(H_shifted))) + 1e-6)
    true_det = readout.determinant
    true_delta = readout.beta - readout.alpha

    errors_mha: list[float] = []
    fidelities: list[float] = []
    ranks: list[int] = []
    conds: list[float] = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(10_000 + seed_offset * 100 + seed)
        # Real two-circuit ReadoutCalibration draw:
        z_err = tuple(int(x) for x in rng.binomial(cal_shots // 2, readout.alpha, size=n_qubits))
        o_err = tuple(int(x) for x in rng.binomial(cal_shots // 2, readout.beta, size=n_qubits))
        cal = ReadoutCalibration(
            reference_identity=f"joint_trial_{seed_offset}_{seed}",
            seed=seed,
            zero_errors=z_err,
            one_errors=o_err,
            zero_shots=cal_shots // 2,
            one_shots=cal_shots // 2,
        )
        est_det = float(np.mean(cal.determinants))
        est_delta = float(np.mean(cal.beta - cal.alpha))

        # Sample upper-triangular normalized Hamiltonian entries under asymmetric readout & inversion
        H_hat = np.zeros_like(H_shifted, dtype=complex)
        for i in range(m):
            for j in range(i, m):
                mu = float(np.real(H_shifted[i, j]))
                obs_mu = true_det * (mu / scale_h) + true_delta
                p_plus = np.clip(0.5 * (1.0 + obs_mu), 0.0, 1.0)
                k_plus = int(rng.binomial(shots_per_entry, p_plus))
                raw_mean = 2.0 * (k_plus / shots_per_entry) - 1.0
                est = scale_h * ((raw_mean - est_delta) / est_det)
                H_hat[i, j] = est
                H_hat[j, i] = est

        if orthogonal:
            S_hat = S_norm.copy()
            noise_floor = 0.0
        else:
            S_hat = np.eye(m, dtype=complex)
            for i in range(m):
                for j in range(i + 1, m):
                    mu_s = float(np.real(S_norm[i, j]))
                    obs_s = true_det * mu_s + true_delta
                    p_s = np.clip(0.5 * (1.0 + obs_s), 0.0, 1.0)
                    k_s = int(rng.binomial(shots_per_entry, p_s))
                    raw_s = 2.0 * (k_s / shots_per_entry) - 1.0
                    est_s = (raw_s - est_delta) / est_det
                    S_hat[i, j] = est_s
                    S_hat[j, i] = est_s
            noise_floor = max(tau_s, 3.0 * math.sqrt(m / max(1.0, shots_per_entry)) / est_det)

        H_recon = H_hat + shift * S_hat
        try:
            solved = solve_projected(
                S_hat,
                H_recon,
                tau_s=tau_s,
                max_condition=max_condition,
                overlap_noise_floor=noise_floor,
            )
            e_est = float(solved.ground_energy)
            c0 = solved.ritz_vector(0)
            psi_est = B_norm @ c0
            nrm = float(np.linalg.norm(psi_est))
            fid = float(abs(np.vdot(psi0, psi_est / nrm)) ** 2) if nrm > 1e-14 else 0.0
            errors_mha.append(abs(e_est - e0) * 1e3)
            fidelities.append(fid)
            ranks.append(int(solved.effective_rank))
            conds.append(float(solved.condition_number))
        except (ValueError, np.linalg.LinAlgError):
            errors_mha.append(float("nan"))
            fidelities.append(0.0)
            ranks.append(0)
            conds.append(float("inf"))

    valid_err = [e for e in errors_mha if math.isfinite(e)]
    valid_cond = [c for c in conds if math.isfinite(c)]
    return {
        "selection_mode": "conditional_on_fixed_selection",
        "selection_resampled": False,
        "seeds": int(n_seeds),
        "valid_seeds": len(valid_err),
        "selection_shots": int(sel_shots),
        "calibration_shots": int(cal_shots),
        "final_estimation_shots": int(actual_final_shots),
        "total_shots": int(actual_total_shots),
        "median_error_mha": float(np.median(valid_err)) if valid_err else None,
        "p90_error_mha": (
            float(np.quantile(valid_err, 0.9, method="inverted_cdf")) if valid_err else None
        ),
        "median_fidelity": float(np.median(fidelities)),
        "min_fidelity": float(np.min(fidelities)),
        "median_retained_rank": float(np.median(ranks)),
        "median_condition_number": float(np.median(valid_cond)) if valid_cond else None,
    }


def singlet_operator_pool(model) -> list[Generator]:
    """Spin-pure singlet (S=0) non-orthogonal excitation & Krylov-commutator pool.

    Includes:
    - ``H`` (Hamiltonian Krylov direction ``H|phi>``),
    - spin-adapted singlet singles ``(a^dag_{a,up} a_{i,up} + a^dag_{a,dn} a_{i,dn}) - h.c.``,
    - closed-shell pair doubles ``a^dag_{a,up} a^dag_{a,dn} a_{i,dn} a_{i,up} - h.c.``,
    - symmetric off-diagonal singlet doubles
      ``(a^dag_{a,up} a^dag_{b,dn} + a^dag_{b,up} a^dag_{a,dn}) a_{j,dn} a_{i,up} - h.c.``,
    - and non-orthogonal commutator-dressed responses ``i [H, G_k]`` (Hermitian
      spin-preserving linear combinations that generate genuinely non-orthogonal
      Gram matrices ``S != I`` with nontrivial condition numbers ``kappa > 1``).
    """
    n = model.n
    n_orb = n // 2
    n_elec = int(model.metadata["n_electrons"])
    n_occ = n_elec // 2
    H_mv = model.hamiltonian.to_mv()

    cdag = [cdag_op(n, q) for q in range(n)]
    c = [c_op(n, q) for q in range(n)]

    base_ops: list[Generator] = [Generator("H", H_mv)]
    bare_excitations: list[Generator] = []

    # Singlet singles: E_{a,i} - E_{i,a}
    for i in range(n_occ):
        for a in range(n_occ, n_orb):
            op = (
                cdag[2 * a] * c[2 * i]
                + cdag[2 * a + 1] * c[2 * i + 1]
            )
            gen = op - op.dagger()
            if not gen.is_zero(1e-12):
                bare_excitations.append(Generator(f"S1({a}<-{i})", gen))

    # Singlet pair doubles: a^dag_{a,u} a^dag_{a,d} a_{i,d} a_{i,u} - h.c.
    for i in range(n_occ):
        for a in range(n_occ, n_orb):
            op = cdag[2 * a] * cdag[2 * a + 1] * c[2 * i + 1] * c[2 * i]
            gen = op - op.dagger()
            if not gen.is_zero(1e-12):
                bare_excitations.append(Generator(f"P2({a}<-{i})", gen))

    # Cross-orbital singlet-coupled doubles (paired a<b from i,i and a,a from i<j)
    for i in range(n_occ):
        for a in range(n_occ, n_orb):
            for b in range(a + 1, n_orb):
                op = (
                    cdag[2 * a] * cdag[2 * b + 1]
                    + cdag[2 * b] * cdag[2 * a + 1]
                ) * (c[2 * i + 1] * c[2 * i])
                gen = op - op.dagger()
                if not gen.is_zero(1e-12):
                    bare_excitations.append(Generator(f"D2({a},{b}<-{i},{i})", gen))
    for i in range(n_occ):
        for j in range(i + 1, n_occ):
            for a in range(n_occ, n_orb):
                op = (cdag[2 * a] * cdag[2 * a + 1]) * (
                    c[2 * j + 1] * c[2 * i] + c[2 * i + 1] * c[2 * j]
                )
                gen = op - op.dagger()
                if not gen.is_zero(1e-12):
                    bare_excitations.append(Generator(f"D2({a},{a}<-{i},{j})", gen))

    # Non-orthogonal dressed responses: bare_i + 0.5 * (H * bare_i - bare_i * H)
    # Keep a bounded set of commutator-dressed operators alongside bare excitations
    # so the subspace has genuine non-orthogonality without exploding word count.
    dressed: list[Generator] = []
    for g in bare_excitations[: min(6, len(bare_excitations))]:
        comm = H_mv * g.mv - g.mv * H_mv
        if not comm.is_zero(1e-12):
            dressed.append(Generator(f"[H,{g.label}]", comm))

    return base_ops + bare_excitations + dressed


def _crossing_size(errors_mha: Sequence[float], target_mha: float) -> int | None:
    for idx, err in enumerate(errors_mha, start=1):
        if abs(err) <= target_mha:
            return idx
    return None


def _measure_bank_and_plan(
    bank: MatrixElementBank,
    indices: Sequence[int],
    result,
    *,
    ref_bits: str,
    n_qubits: int,
) -> tuple[dict[str, Any], dict[int, float], Callable[[int], float], float]:
    """Compute exact unique Pauli words, QWC settings, optional block-2 settings, and timing."""
    t_plan = time.perf_counter()
    bank_res = bank.resources(indices)
    word_universe = int(bank_res["word_universe"])
    rf = ritz_functional(bank, indices, result.ritz_vector(0), result.ground_energy)
    # Keep signed coefficients for calibration Jacobian cancellation; use magnitudes only for grouping.
    word_coeffs = {
        int(code): float(np.real(coeff))
        for code, coeff in rf.coefficients.items()
        if int(code) != 0 and abs(coeff) > 1e-12
    }
    word_weights = {code: abs(val) for code, val in word_coeffs.items()}

    def _ref_expectation(code: int) -> float:
        return _determinant_expectation(ref_bits, code)

    qwc_settings, qwc_var, crawford_r = _fast_qwc_sorted_insertion(n_qubits, word_weights)

    block2_settings: int | None = None
    block2_var: float | None = None
    block2_max_2q: int | None = None
    if 0 < len(word_weights) <= _BLOCK2_WORD_CAP and n_qubits >= 2:
        codes = sorted(word_weights.keys())
        plan2 = plan_measurement(
            n_qubits, codes, block_size=2, strategy="sorted_insertion", weights=word_weights
        )
        m2 = evaluate_plan_variance(plan2, word_weights, strategy="sorted_insertion")
        block2_settings = int(m2.n_settings)
        block2_var = float(m2.grouped_variance)
        block2_max_2q = int(m2.two_qubit_gates_max)

    plan_seconds = time.perf_counter() - t_plan
    summary = {
        "bank_unique_pauli_words": word_universe,
        "ritz_active_pauli_words": len(word_weights),
        "max_hamiltonian_element_support": int(bank_res["max_hamiltonian_element_support"]),
        "qwc_settings": int(qwc_settings),
        "qwc_grouped_variance": float(qwc_var),
        "crawford_r_hat": float(crawford_r),
        "block2_settings": block2_settings,
        "block2_grouped_variance": block2_var,
        "block2_max_2q_gates": block2_max_2q,
        "pauli_products": int(bank_res.get("pauli_products", 0)),
        "stored_coefficients": int(bank_res.get("stored_coefficients", 0)),
    }
    return summary, word_coeffs, _ref_expectation, float(plan_seconds)


def _csf_generator(n: int, ref_mask: int, sector_basis: np.ndarray, csf_col: np.ndarray, label: str) -> Generator:
    """Exact operator ``O`` with ``O |ref> = |CSF>`` built from X-string bit flips."""
    terms: dict[int, complex] = {}
    for det_idx in np.flatnonzero(np.abs(csf_col) > 1e-12):
        coeff = float(csf_col[det_idx])
        diff = int(sector_basis[det_idx]) ^ ref_mask
        code = 0
        for q in range(n):
            if (diff >> (n - 1 - q)) & 1:
                code |= 1 << (2 * q)  # Pauli X on qubit q
        terms[code] = terms.get(code, 0j) + complex(coeff)
    return Generator(label, MV(n, terms))


def _evaluate_orthogonal_arm(
    arm_name: str,
    model,
    sector: SectorStatevectorBackend,
    csfs: np.ndarray,
    spectrum: SpectralReference,
    *,
    nominal_m: int,
    readout: ReadoutNoiseSpec,
    orbital_basis_name: str,
    orbital_preprocessing_seconds: float,
    sci: bool,
    seed_offset: int,
) -> dict[str, Any]:
    """Evaluate classical SCI or orthogonal A-CASE in the spin-projected CSF space."""
    t_sel = time.perf_counter()
    H_sec = sector.operator(model.hamiltonian).to_csr().toarray().real
    H_sec = 0.5 * (H_sec + H_sec.T)
    H_csf = csfs.T @ H_sec @ csfs
    H_csf = 0.5 * (H_csf + H_csf.T)
    ref = DeterminantReference.from_program(model.reference)
    ref_mask = int(ref.bits, 2)
    d = H_csf.shape[0]
    m_cap = min(int(nominal_m), d)

    diag = np.diag(H_csf)
    chosen = [0]
    live = np.ones(d, dtype=bool)
    live[0] = False
    path_errors_mha = [(float(diag[0]) - spectrum.ground_energy) * 1e3]

    for _ in range(1, d):
        sub_e, sub_v = np.linalg.eigh(H_csf[np.ix_(chosen, chosen)])
        gap = diag - sub_e[0]
        coupling = H_csf[:, chosen] @ sub_v[:, 0]
        if sci:
            score = (coupling ** 2) / np.maximum(np.abs(gap), 1e-10)
        else:
            score = np.hypot(0.5 * gap, coupling) - 0.5 * gap
        live_idx = np.flatnonzero(live)
        if live_idx.size == 0:
            break
        k_local = canonical_argmax(range(live_idx.size), lambda i: float(score[live_idx[i]]))
        k = int(live_idx[k_local])
        chosen.append(k)
        live[k] = False
        e_new = float(np.linalg.eigvalsh(H_csf[np.ix_(chosen, chosen)])[0])
        path_errors_mha.append((e_new - spectrum.ground_energy) * 1e3)
    selection_seconds = time.perf_counter() - t_sel

    t_eig = time.perf_counter()
    nominal_indices = chosen[:m_cap]
    B_nom = csfs[:, nominal_indices].astype(complex)
    tb = operator_tail_bound(B_nom, H_sec, spectrum=spectrum, source=spectrum.source)
    eig_seconds = time.perf_counter() - t_eig

    ham_words = sum(1 for code in model.hamiltonian.terms if code != 0)
    ham_l1 = float(sum(abs(val) for code, val in model.hamiltonian.terms.items() if code != 0))
    m_16 = _crossing_size(path_errors_mha, 1.6)
    m_016 = _crossing_size(path_errors_mha, 0.16)

    if sci:
        total_classical = orbital_preprocessing_seconds + selection_seconds + eig_seconds
        return {
            "arm": arm_name,
            "orbital_basis": orbital_basis_name,
            "nominal_basis_size": m_cap,
            "noiseless_energy_ha": tb.ritz_energy,
            "noiseless_error_mha": tb.energy_error * 1e3,
            "basis_size_for_1_6_mha": m_16,
            "basis_size_for_0_16_mha": m_016,
            "reached_1_6_mha_noiseless": tb.energy_error * 1e3 <= 1.6,
            "reached_0_16_mha_noiseless": tb.energy_error * 1e3 <= 0.16,
            "ground_state_fidelity": tb.ritz_ground_fidelity,
            "ground_state_infidelity": tb.ritz_infidelity,
            "numerical_rank": tb.numerical_rank,
            "retained_rank": tb.retained_rank,
            "condition_number": tb.condition_number,
            "tail_bound": tb.as_dict(),
            "hamiltonian_pauli_words": ham_words,
            "hamiltonian_l1_norm": ham_l1,
            "measurement": {
                "bank_unique_pauli_words": 0,
                "ritz_active_pauli_words": 0,
                "qwc_settings": 0,
                "block2_settings": 0,
                "crawford_r_hat": None,
                "pauli_products": 0,
                "stored_coefficients": 0,
            },
            "shots_1_6_mha": {
                "target_mha": 1.6,
                "reachable": tb.energy_error * 1e3 <= 1.6,
                "noiseless_error_mha": tb.energy_error * 1e3,
                "achieved_rmse_mha": tb.energy_error * 1e3 if tb.energy_error * 1e3 <= 1.6 else None,
                "selection_shots": 0,
                "calibration_shots": 0,
                "final_estimation_shots": 0,
                "total_shots": 0,
            },
            "shots_0_16_mha": {
                "target_mha": 0.16,
                "reachable": tb.energy_error * 1e3 <= 0.16,
                "noiseless_error_mha": tb.energy_error * 1e3,
                "achieved_rmse_mha": tb.energy_error * 1e3 if tb.energy_error * 1e3 <= 0.16 else None,
                "selection_shots": 0,
                "calibration_shots": 0,
                "final_estimation_shots": 0,
                "total_shots": 0,
            },
            "empirical_finite_shot": None,
            "classical_cost": {
                "orbital_preprocessing_seconds": float(orbital_preprocessing_seconds),
                "selection_seconds": float(selection_seconds),
                "bank_construction_seconds": 0.0,
                "measurement_planning_seconds": 0.0,
                "eigensolve_seconds": float(eig_seconds),
                "total_classical_seconds": float(total_classical),
                "rss_bytes": _current_rss_bytes(),
            },
        }

    # Build the exact A-CASE MatrixElementBank on the spin-pure CSF generators.
    t_bank = time.perf_counter()
    gens = [
        identity_generator(model.n)
        if csf_idx == 0
        else _csf_generator(model.n, ref_mask, sector.basis, csfs[:, csf_idx], f"CSF({csf_idx})")
        for csf_idx in nominal_indices
    ]
    bank = MatrixElementBank(ref, model.hamiltonian, gens, kernel="auto")
    bank_indices = tuple(range(len(bank)))
    bank_result = bank.solve(bank_indices)
    bank_seconds = time.perf_counter() - t_bank

    meas, word_coeffs, word_exps, plan_seconds = _measure_bank_and_plan(
        bank, bank_indices, bank_result, ref_bits=ref.bits, n_qubits=model.n
    )
    sel_entries = d + (m_cap - 1) * (2 * d - m_cap) // 2
    shots_16 = _calibrated_shot_breakdown(
        model.n,
        word_coeffs,
        word_exps,
        target_mha=1.6,
        noiseless_error_mha=tb.energy_error * 1e3,
        readout=readout,
        selection_entries=sel_entries,
        selection_scale=ham_l1,
        n_settings_qwc=meas["qwc_settings"],
        qwc_grouped_var=meas["qwc_grouped_variance"],
    )
    shots_016 = _calibrated_shot_breakdown(
        model.n,
        word_coeffs,
        word_exps,
        target_mha=0.16,
        noiseless_error_mha=tb.energy_error * 1e3,
        readout=readout,
        selection_entries=sel_entries,
        selection_scale=ham_l1,
        n_settings_qwc=meas["qwc_settings"],
        qwc_grouped_var=meas["qwc_grouped_variance"],
    )
    S_bank, H_bank = bank.matrices(bank_indices)
    emp = _empirical_calibrated_pencil_trials(
        S_bank,
        H_bank,
        B_nom,
        spectrum,
        n_qubits=model.n,
        norm_h=ham_l1,
        orthogonal=True,
        readout=readout,
        seed_offset=seed_offset,
    )
    total_classical = (
        orbital_preprocessing_seconds
        + selection_seconds
        + bank_seconds
        + plan_seconds
        + eig_seconds
    )
    return {
        "arm": arm_name,
        "orbital_basis": orbital_basis_name,
        "nominal_basis_size": m_cap,
        "noiseless_energy_ha": tb.ritz_energy,
        "noiseless_error_mha": tb.energy_error * 1e3,
        "basis_size_for_1_6_mha": m_16,
        "basis_size_for_0_16_mha": m_016,
        "reached_1_6_mha_noiseless": tb.energy_error * 1e3 <= 1.6,
        "reached_0_16_mha_noiseless": tb.energy_error * 1e3 <= 0.16,
        "ground_state_fidelity": tb.ritz_ground_fidelity,
        "ground_state_infidelity": tb.ritz_infidelity,
        "numerical_rank": tb.numerical_rank,
        "retained_rank": tb.retained_rank,
        "condition_number": tb.condition_number,
        "tail_bound": tb.as_dict(),
        "hamiltonian_pauli_words": ham_words,
        "hamiltonian_l1_norm": ham_l1,
        "measurement": meas,
        "shots_1_6_mha": shots_16,
        "shots_0_16_mha": shots_016,
        "empirical_finite_shot": emp,
        "classical_cost": {
            "orbital_preprocessing_seconds": float(orbital_preprocessing_seconds),
            "selection_seconds": float(selection_seconds),
            "bank_construction_seconds": float(bank_seconds),
            "measurement_planning_seconds": float(plan_seconds),
            "eigensolve_seconds": float(eig_seconds),
            "total_classical_seconds": float(total_classical),
            "rss_bytes": _current_rss_bytes(),
        },
    }


def _evaluate_nonorthogonal_acase_arm(
    model,
    sector: SectorStatevectorBackend,
    spectrum: SpectralReference,
    *,
    max_size: int,
    readout: ReadoutNoiseSpec,
    orbital_basis_name: str,
    orbital_preprocessing_seconds: float,
    seed_offset: int,
) -> dict[str, Any]:
    """Non-orthogonal operator-response A-CASE exercising S != I and kappa > 1."""
    t_sel = time.perf_counter()
    ref = DeterminantReference.from_program(model.reference)
    pool = singlet_operator_pool(model)
    adaptive = run_acase(
        ref,
        model.hamiltonian,
        pool,
        config=ACASEConfig(
            max_size=max(1, int(max_size) - 1),
            tau_s=DEFAULT_TAU_S,
            max_condition=DEFAULT_MAX_CONDITION,
        ),
        kernel="auto",
    )
    selection_and_bank_seconds = time.perf_counter() - t_sel

    t_eig = time.perf_counter()
    tb = bank_tail_bound(
        adaptive.bank,
        adaptive.indices,
        sector=sector,
        target_spin=0.0,
        spectrum=spectrum,
        tau_s=DEFAULT_TAU_S,
        max_condition=DEFAULT_MAX_CONDITION,
    )
    eig_seconds = time.perf_counter() - t_eig

    path_errors_mha = [(e - spectrum.ground_energy) * 1e3 for e in adaptive.energy_history]
    ham_words = sum(1 for code in model.hamiltonian.terms if code != 0)
    ham_l1 = float(sum(abs(val) for code, val in model.hamiltonian.terms.items() if code != 0))
    meas, word_coeffs, word_exps, plan_seconds = _measure_bank_and_plan(
        adaptive.bank,
        adaptive.indices,
        adaptive.result,
        ref_bits=ref.bits,
        n_qubits=model.n,
    )

    m_ret = len(adaptive.indices)
    pool_size = len(pool)
    sel_entries = pool_size + max(0, m_ret - 1) * max(1, pool_size)
    shots_16 = _calibrated_shot_breakdown(
        model.n,
        word_coeffs,
        word_exps,
        target_mha=1.6,
        noiseless_error_mha=tb.energy_error * 1e3,
        readout=readout,
        selection_entries=sel_entries,
        selection_scale=ham_l1,
        n_settings_qwc=meas["qwc_settings"],
        qwc_grouped_var=meas["qwc_grouped_variance"],
    )
    shots_016 = _calibrated_shot_breakdown(
        model.n,
        word_coeffs,
        word_exps,
        target_mha=0.16,
        noiseless_error_mha=tb.energy_error * 1e3,
        readout=readout,
        selection_entries=sel_entries,
        selection_scale=ham_l1,
        n_settings_qwc=meas["qwc_settings"],
        qwc_grouped_var=meas["qwc_grouped_variance"],
    )

    from clifford_qc.subspace.tail_bound import build_trial_matrix

    gens = [adaptive.bank.generator(i) for i in adaptive.indices]
    B_sec = build_trial_matrix(ref, gens, sector=sector)
    S_bank, H_bank = adaptive.bank.matrices(adaptive.indices)
    emp = _empirical_calibrated_pencil_trials(
        S_bank,
        H_bank,
        B_sec,
        spectrum,
        n_qubits=model.n,
        norm_h=ham_l1,
        orthogonal=False,
        readout=readout,
        seed_offset=seed_offset,
    )
    total_classical = (
        orbital_preprocessing_seconds
        + selection_and_bank_seconds
        + plan_seconds
        + eig_seconds
    )
    return {
        "arm": "acase_nonorthogonal",
        "orbital_basis": orbital_basis_name,
        "selected_labels": list(adaptive.labels),
        "nominal_basis_size": m_ret,
        "noiseless_energy_ha": tb.ritz_energy,
        "noiseless_error_mha": tb.energy_error * 1e3,
        "basis_size_for_1_6_mha": _crossing_size(path_errors_mha, 1.6),
        "basis_size_for_0_16_mha": _crossing_size(path_errors_mha, 0.16),
        "reached_1_6_mha_noiseless": tb.energy_error * 1e3 <= 1.6,
        "reached_0_16_mha_noiseless": tb.energy_error * 1e3 <= 0.16,
        "ground_state_fidelity": tb.ritz_ground_fidelity,
        "ground_state_infidelity": tb.ritz_infidelity,
        "numerical_rank": tb.numerical_rank,
        "retained_rank": tb.retained_rank,
        "condition_number": tb.condition_number,
        "tail_bound": tb.as_dict(),
        "hamiltonian_pauli_words": ham_words,
        "hamiltonian_l1_norm": ham_l1,
        "measurement": meas,
        "shots_1_6_mha": shots_16,
        "shots_0_16_mha": shots_016,
        "empirical_finite_shot": emp,
        "classical_cost": {
            "orbital_preprocessing_seconds": float(orbital_preprocessing_seconds),
            "selection_seconds": float(selection_and_bank_seconds),
            "bank_construction_seconds": 0.0,
            "measurement_planning_seconds": float(plan_seconds),
            "eigensolve_seconds": float(eig_seconds),
            "total_classical_seconds": float(total_classical),
            "rss_bytes": _current_rss_bytes(),
        },
    }


def _evaluate_adapt_gcim_arm(
    model,
    sector: SectorStatevectorBackend,
    csfs: np.ndarray,
    gradients: csr_matrix,
    rotations: list,
    spectrum: SpectralReference,
    *,
    nominal_m: int,
    readout: ReadoutNoiseSpec,
    orbital_basis_name: str,
    seed_offset: int,
) -> dict[str, Any]:
    """Matched-size ADAPT-GCIM arm in the spin-projected CSF space."""
    t_sel = time.perf_counter()
    H_sec = sector.operator(model.hamiltonian).to_csr().toarray().real
    H_sec = 0.5 * (H_sec + H_sec.T)
    H_csf = csfs.T @ H_sec @ csfs
    d_csf = H_csf.shape[0]
    m_even = min(nominal_m - (nominal_m % 2), 2 * len(rotations), d_csf)
    m_even = max(2, m_even) if len(rotations) >= 1 else 1
    k_steps = m_even // 2

    ref_csf = np.zeros(d_csf, dtype=float)
    ref_csf[0] = 1.0
    cols = [ref_csf]
    current = ref_csf.copy()
    unused = list(range(len(rotations)))
    for step in range(k_steps):
        if not unused:
            break
        action = (gradients @ current).reshape(-1, d_csf)
        grad = 2.0 * (action[unused] @ (H_csf @ current))
        picked_local = canonical_argmax(range(len(unused)), lambda i: float(abs(grad[i])))
        picked = unused.pop(picked_local)
        support, rot = rotations[picked]
        pair = np.column_stack((ref_csf, current))
        pair[support] = rot @ pair[support]
        current = pair[:, 1]
        if step:
            cols.append(pair[:, 0])
        cols.append(current)
    B_csf = np.column_stack(cols)
    B_sec = csfs @ B_csf
    selection_seconds = time.perf_counter() - t_sel

    t_eig = time.perf_counter()
    tb = operator_tail_bound(B_sec, H_sec, spectrum=spectrum, source=spectrum.source)
    path_errors_mha: list[float] = []
    for k in range(1, B_sec.shape[1] + 1):
        step_tb = operator_tail_bound(B_sec[:, :k], H_sec, spectrum=spectrum, source=spectrum.source)
        path_errors_mha.append(step_tb.energy_error * 1e3)
    eig_seconds = time.perf_counter() - t_eig

    ham_words = sum(1 for code in model.hamiltonian.terms if code != 0)
    ham_l1 = float(sum(abs(val) for code, val in model.hamiltonian.terms.items() if code != 0))
    m_actual = B_sec.shape[1]
    sel_entries = k_steps * len(rotations) - k_steps * (k_steps - 1) // 2
    final_entries = m_actual * m_actual

    det = readout.determinant
    v_final_approx = float(final_entries) * ((ham_l1 / det) ** 2)
    ref_bits = DeterminantReference.from_program(model.reference).bits
    ham_coeffs = {
        int(code): float(np.real(val))
        for code, val in model.hamiltonian.terms.items()
        if int(code) != 0 and abs(val) > 1e-12
    }
    ham_weights = {code: abs(val) for code, val in ham_coeffs.items()}

    def _ref_expectation(code: int) -> float:
        return _determinant_expectation(ref_bits, code)

    qwc_h, _, r_hat_h = _fast_qwc_sorted_insertion(model.n, ham_weights)

    shots_16 = _calibrated_shot_breakdown(
        model.n,
        ham_coeffs,
        _ref_expectation,
        target_mha=1.6,
        noiseless_error_mha=tb.energy_error * 1e3,
        readout=readout,
        selection_entries=sel_entries,
        selection_scale=2.0 * ham_l1,
        n_settings_qwc=final_entries,
        qwc_grouped_var=v_final_approx,
        final_variance_override=v_final_approx,
    )
    shots_016 = _calibrated_shot_breakdown(
        model.n,
        ham_coeffs,
        _ref_expectation,
        target_mha=0.16,
        noiseless_error_mha=tb.energy_error * 1e3,
        readout=readout,
        selection_entries=sel_entries,
        selection_scale=2.0 * ham_l1,
        n_settings_qwc=final_entries,
        qwc_grouped_var=v_final_approx,
        final_variance_override=v_final_approx,
    )

    S_gcim = B_sec.conj().T @ B_sec
    H_gcim = B_sec.conj().T @ (H_sec @ B_sec)
    emp = _empirical_calibrated_pencil_trials(
        S_gcim,
        H_gcim,
        B_sec,
        spectrum,
        n_qubits=model.n,
        norm_h=ham_l1,
        orthogonal=False,
        readout=readout,
        seed_offset=seed_offset,
    )
    total_classical = selection_seconds + eig_seconds
    return {
        "arm": "adapt_gcim",
        "orbital_basis": orbital_basis_name,
        "nominal_basis_size": m_actual,
        "noiseless_energy_ha": tb.ritz_energy,
        "noiseless_error_mha": tb.energy_error * 1e3,
        "basis_size_for_1_6_mha": _crossing_size(path_errors_mha, 1.6),
        "basis_size_for_0_16_mha": _crossing_size(path_errors_mha, 0.16),
        "reached_1_6_mha_noiseless": tb.energy_error * 1e3 <= 1.6,
        "reached_0_16_mha_noiseless": tb.energy_error * 1e3 <= 0.16,
        "ground_state_fidelity": tb.ritz_ground_fidelity,
        "ground_state_infidelity": tb.ritz_infidelity,
        "numerical_rank": tb.numerical_rank,
        "retained_rank": tb.retained_rank,
        "condition_number": tb.condition_number,
        "tail_bound": tb.as_dict(),
        "hamiltonian_pauli_words": ham_words,
        "hamiltonian_l1_norm": ham_l1,
        "measurement": {
            "bank_unique_pauli_words": ham_words,
            "ritz_active_pauli_words": ham_words,
            "qwc_settings": int(qwc_h),
            "hadamard_matrix_entries": int(final_entries),
            "block2_settings": None,
            "crawford_r_hat": float(r_hat_h),
            "pauli_products": 0,
            "stored_coefficients": 0,
        },
        "shots_1_6_mha": shots_16,
        "shots_0_16_mha": shots_016,
        "empirical_finite_shot": emp,
        "classical_cost": {
            "orbital_preprocessing_seconds": 0.0,
            "selection_seconds": float(selection_seconds),
            "bank_construction_seconds": 0.0,
            "measurement_planning_seconds": 0.0,
            "eigensolve_seconds": float(eig_seconds),
            "total_classical_seconds": float(total_classical),
            "rss_bytes": _current_rss_bytes(),
        },
    }


def evaluate_instance(
    instance: JointInstance,
    *,
    readout: ReadoutNoiseSpec | None = None,
    seed_base: int = 0,
) -> dict[str, Any]:
    """Run all five arms plus Priority-1 orbital selection and Priority-2 tail bounds."""
    cfg_readout = ReadoutNoiseSpec() if readout is None else readout

    # 1. Generate canonical, Boys-localized, and natural orbital candidates.
    t_prep = time.perf_counter()
    base_fcidump, candidates, _ = molecular_orbital_candidates(
        instance.atom,
        basis=instance.basis,
        charge=instance.charge,
        spin=instance.spin,
        occupied_indices=instance.occupied_indices,
        active_indices=instance.active_indices,
        name_prefix=instance.name,
    )
    cand_gen_seconds = time.perf_counter() - t_prep

    # 2. Priority 1: adaptive orbital selection preprocessing stage.
    cost_model = OrbitalCostModel(
        target_accuracy_ha=1.6e-3,
        pilot_size=instance.pilot_size,
        fixed_calibration_shots=cfg_readout.calibration_min_shots,
    )
    orbital_selection = select_orbital_basis(
        base_fcidump,
        candidates=candidates,
        cost_model=cost_model,
    )
    total_orbital_preproc_s = cand_gen_seconds + orbital_selection.total_preprocessing_seconds

    can_eval = orbital_selection.evaluation("canonical")
    sel_eval = orbital_selection.selected
    model_can = can_eval.model
    model_sel = sel_eval.model

    sector_can, csfs_can, grads_can, rots_can, _ = _spin_csf_space(model_can, instance.spin)
    spec_can = SpectralReference.from_sector(
        sector_can, model_can.hamiltonian, target_spin=float(instance.spin)
    )
    sector_sel, csfs_sel, _, _, _ = _spin_csf_space(model_sel, instance.spin)
    spec_sel = SpectralReference.from_sector(
        sector_sel, model_sel.hamiltonian, target_spin=float(instance.spin)
    )
    spectral_invariance_ha = abs(spec_can.ground_energy - spec_sel.ground_energy)
    if spectral_invariance_ha > 1e-8:
        raise ValueError(
            f"{instance.name}: orbital rotation changed exact singlet ground energy by "
            f"{spectral_invariance_ha:.3e} Ha"
        )

    arms = {
        "sci_canonical": _evaluate_orthogonal_arm(
            "sci_canonical",
            model_can,
            sector_can,
            csfs_can,
            spec_can,
            nominal_m=instance.nominal_m,
            readout=cfg_readout,
            orbital_basis_name="canonical",
            orbital_preprocessing_seconds=0.0,
            sci=True,
            seed_offset=seed_base + 1,
        ),
        "acase_canonical": _evaluate_orthogonal_arm(
            "acase_canonical",
            model_can,
            sector_can,
            csfs_can,
            spec_can,
            nominal_m=instance.nominal_m,
            readout=cfg_readout,
            orbital_basis_name="canonical",
            orbital_preprocessing_seconds=0.0,
            sci=False,
            seed_offset=seed_base + 2,
        ),
        "acase_adaptive_orbital": _evaluate_orthogonal_arm(
            "acase_adaptive_orbital",
            model_sel,
            sector_sel,
            csfs_sel,
            spec_sel,
            nominal_m=instance.nominal_m,
            readout=cfg_readout,
            orbital_basis_name=orbital_selection.selected_name,
            orbital_preprocessing_seconds=total_orbital_preproc_s,
            sci=False,
            seed_offset=seed_base + 3,
        ),
        "acase_nonorthogonal": _evaluate_nonorthogonal_acase_arm(
            model_sel,
            sector_sel,
            spec_sel,
            max_size=instance.nonorthogonal_m,
            readout=cfg_readout,
            orbital_basis_name=orbital_selection.selected_name,
            orbital_preprocessing_seconds=total_orbital_preproc_s,
            seed_offset=seed_base + 4,
        ),
        "adapt_gcim": _evaluate_adapt_gcim_arm(
            model_can,
            sector_can,
            csfs_can,
            grads_can,
            rots_can,
            spec_can,
            nominal_m=instance.nominal_m,
            readout=cfg_readout,
            orbital_basis_name="canonical",
            seed_offset=seed_base + 5,
        ),
    }

    return {
        "name": instance.name,
        "label": instance.label,
        "regime": instance.regime,
        "qubits": int(model_can.n),
        "n_spatial_orbitals": int(base_fcidump.n_orbitals),
        "electrons": int(base_fcidump.n_electrons),
        "target_spin": int(instance.spin),
        "sector_dimension": int(sector_can.dimension),
        "spin_sector_dimension": int(csfs_can.shape[1]),
        "exact_ground_energy_ha": float(spec_can.ground_energy),
        "exact_first_excited_energy_ha": float(spec_can.first_excited_energy),
        "exact_max_energy_ha": float(spec_can.max_energy),
        "spectral_gap_ha": float(spec_can.spectral_gap),
        "spectral_width_ha": float(spec_can.spectral_width),
        "orbital_invariance_error_ha": float(spectral_invariance_ha),
        "orbital_selection": orbital_selection.as_dict(),
        "orbital_candidate_generation_seconds": float(cand_gen_seconds),
        "arms": arms,
    }
