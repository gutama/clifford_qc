"""Combine the drift-aware planner, efficient pilot, and joint ZZ probe on correlated states.

Bridges three previously separate upgrades onto genuinely correlated multi-determinant states where
coherent spectator ZZ rotations and Z-biased gate faults act non-trivially AND readout rates drift
after calibration:

  1. Data-driven full-covariance efficient pilot (CorrelatedPilot):
     - No Hartree-Fock assumption! Estimates empirical per-setting covariances from Stage 1 and
       solves full-covariance constrained GLS on the spin sector (mu = A_sec^T theta), handling
       off-diagonal flip-mask covariance couplings present in correlated superpositions.
     - Half the archived pilot budget (1.96M vs 3.92M shots), freeing 1.96M shots for the endpoint
       and extra readout calibration.
     - In subspace mode, Stage 2 optimizes direction-error shares from Stage-1 empirical covariances;
       in direct-energy mode, Stage 2 optimizes Hamiltonian-variance shares.

  2. Joint 4-qubit ZZ probe (sccg_zz_stress.joint_probe / with_joint):
     - Resolves all 7 Z-type error generators per CZ edge with learned-block readout inversion
       (using 6-SE scaled_calibration) and full shared register/probe covariance.
     - Under readout drift, the epoch-2 Z-probe and joint ZZ probe physically see the drifted
       readout while inverting with the pre-drift calibration (no oracle leakage).

  3. Strictly causal correlated drift-aware planner (CorrelatedDriftPlanner):
     - Epoch 1 (pre-drift): using ONLY the initial 320k register, 80k early gate probe,
       state-agnostic uniform spin-sector centroid, and classical reference target (zero
       post-drift data and zero knowledge of the unknown state psi), sizes the pre-drift
       calibration budget (N_cal >= 320,000) and collects all N_cal shots on truth_cal
       immediately before drift occurs.
     - Epoch 2 (post-drift): with N_cal locked, runs the half-size pilot and joint ZZ probe
       on the drifted channel, then optimizes endpoint reader weights and Neyman counts on
       the remaining (pool - N_cal) shots over the pure-Z off-list reader pool with spin-sector
       constraints, penalizing readout-drift (prior 0.10) and state-following loss (prior 1e-3).

Correlated benchmarks (all 16M total shots, `combined` coherent ZZ + Z-biased gate noise):
  beh2_corr_q20_subspace   BeH2 80/20 correlated reference, M=5 subspace ground energy (Guadalupe)
  hubbard4_u2_subspace     Open 4-site Hubbard U=2 reference on open U=4 M=7 subspace (Guadalupe)
  beh2_corr_q50            BeH2 50/50 direct Hamiltonian energy (Guadalupe and Boston)
  hubbard4                 Open 4-site Hubbard U=4 Mott ground state direct energy (Guadalupe)

Arms (all strictly 16M total shots):
  archived/none    3.92M uniform pilot, 320k cal, uniform endpoint, no ZZ probe, no drift penalty
  archived/joint   3.92M uniform pilot, 320k cal, uniform endpoint, joint ZZ probe (sccg_zz_confirmatory arm)
  drift/none       1.96M efficient pilot + causal drift-aware planner, no ZZ probe
  drift/joint      ALL THREE COMBINED: 1.96M efficient pilot + causal drift-aware planner + joint ZZ probe
  drift/oracle     same as drift/joint with exact Z-type rates (simulation diagnostic)

Scenarios (all calibration strictly before drift; drift starts before epoch-2 probes and pilot):
  base, before/drift_random_10, before/drift_common_10, before/drift_jump.

Simulation only. Archived code and records are not changed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.sparse import csr_matrix
from scipy.stats import norm

from benchmarks import drift_aware_planner as drift
from benchmarks import efficient_pilot as ep
from benchmarks import mixed_channel as mc
from benchmarks import run_mixed_channel as t
from benchmarks import sccg_rp07_rp09 as rp09
from benchmarks import sccg_zz_stress as zzs
from benchmarks.check_h2o_naive_baseline import pauli_operator
from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_gate_transfer import solve_words
from benchmarks.h2o_pooled_design import draw, estimate, ridge, walsh
from benchmarks.loss_aware_planner import PRIOR as LOSS_PRIOR
from benchmarks.noisy_readout_product import ProductReadoutSimulator
from benchmarks.readout_shot_split import REGISTER
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_expanded_bank,
    build_reader_aggregation,
    device_profile,
    evaluate_general,
    interval_general,
    moments_for_readers,
    pad_target,
    score_tables_general,
    word_bitmasks,
)
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_readout_groups import scaled_calibration
from benchmarks.sccg_rp01_rp02 import select_pool_readers
from benchmarks.sccg_rp08_confirmatory import clopper_pearson_ci95
from benchmarks.sccg_state_loss import CASES, EPS, fit_populations, jump_probabilities, loss_transfer
from benchmarks.sccg_zz_calibration import SHOTS as ZZ_SHOTS
from benchmarks.sector_pilot import blocks
from clifford_qc.models.lattice import hubbard
from paper_calibrated_subspace.cancellation import features
from paper_calibrated_subspace.covariance import Analysis, spatial_fit
from paper_calibrated_subspace.oracle import law

TOTAL_SHOTS = 16_000_000
PILOT_ARCHIVED = t.PILOT
PILOT_EFFICIENT = t.PILOT // 2
PLANNER_STEPS = 12
SCHEMA_VERSION = "correlated_combined_v2"
CALIBRATION_TIMING = "pre_drift_locked"
Z95 = 1.96
SCENARIOS = ("base", "before/drift_random_10", "before/drift_common_10", "before/drift_jump")
ARMS = ("archived/none", "archived/joint", "drift/none", "drift/joint", "drift/oracle")
ALL_CASES = (
    ("beh2_corr_q20_subspace", "guadalupe"),
    ("hubbard4_u2_subspace", "guadalupe"),
    ("beh2_corr_q50", "guadalupe"),
    ("beh2_corr_q50", "boston"),
    ("hubbard4", "guadalupe"),
)
_CASE_CACHE: dict[str, dict[str, Any]] = {}


def make_scaled_analysis(
    reg_hist: np.ndarray,
    refresh: np.ndarray,
    eb: Any,
    const: np.ndarray,
    shift: float,
    refresh_shots: int = 20_000,
) -> Analysis:
    """Construct an Analysis instance using 6-SE scaled_calibration instead of fixed cutoff."""
    est = Analysis.__new__(Analysis)
    est.hist, est.refresh = reg_hist, refresh
    est.n = len(reg_hist).bit_length() - 1
    est.w = np.zeros((int(eb.bank.sizes.sum()), 2))
    est.loc = np.vstack(eb.target_loc)
    est.const, est.shift = const, shift
    est.size = len(eb.bank.sizes)
    est.g = np.repeat(np.arange(est.size), eb.bank.sizes)
    est.masks = np.concatenate(eb.bank.masks)
    est.sign = np.concatenate(eb.bank.sign)
    est.shape = (est.size, 1 << est.n)
    est.sites, est.learned, est.edges, _, est.alpha = scaled_calibration(reg_hist)
    cal = t.assignment(*np.array([[b[1, 0], b[0, 1]] for _, b in est.sites]).T)
    est.refresh_shots = refresh_shots
    est.fit = spatial_fit(cal.cal, refresh, refresh_shots)
    est.arm("learned")
    return est


def build_case_spec(case_name: str) -> dict[str, Any]:
    """Compile bank, correlated reference state psi, exact target root, and ambient structures."""
    if case_name in _CASE_CACHE:
        return _CASE_CACHE[case_name]

    if case_name == "beh2_corr_q20_subspace":
        bank, terms, psi, exact_psi = CASES["beh2_corr_q20"]()
        mode = "subspace"
        boundary_conditions = "molecular"
        units = "mHa"
    elif case_name == "hubbard4_u2_subspace":
        bank, terms, _, _ = CASES["hubbard4"]()
        # Match the open-chain boundary conditions of CASES["hubbard4"] (U=4, periodic=False).
        m2 = hubbard(4, t=1.0, U=2.0, periodic=False)
        terms2 = [(int(w), float(np.real(c))) for w, c in m2.hamiltonian.terms.items() if abs(c) > 1e-12]
        h2 = pauli_operator(8, terms2)
        basis8 = blocks(8)[0]
        _, evecs2 = np.linalg.eigh(h2[np.ix_(basis8, basis8)])
        psi = np.zeros(1 << 8, dtype=complex)
        psi[basis8] = evecs2[:, 0]
        h4 = pauli_operator(8, terms)
        exact_psi = float(np.real(psi.conj() @ (h4 @ psi)))
        mode = "subspace"
        boundary_conditions = "open"
        units = "mt"
    elif case_name in ("beh2_corr_q50", "hubbard4"):
        bank, terms, psi, exact_psi = CASES[case_name]()
        mode = "direct"
        boundary_conditions = "open" if case_name == "hubbard4" else "molecular"
        units = "mt" if case_name == "hubbard4" else "mHa"
    else:
        raise ValueError(f"unknown correlated case: {case_name}")

    eb = build_expanded_bank(case_name, bank)
    n = bank.n
    words = eb.all_words
    gates = [s.clifford.gates for s in bank.b["settings"]]
    clean_raw, prep_raw = rp09._state_probabilities(bank, psi, EPS)

    # Exact subspace matrices (S_psi, H_psi) on the correlated reference psi!
    entries = bank.entries(clean_raw)
    m_ent = len(entries) // 2
    s_psi = bank.layout.matrix(entries[:m_ent])
    h_psi = bank.layout.matrix(entries[m_ent:])
    if mode == "subspace":
        s_eigs = np.linalg.eigvalsh(s_psi)
        kappa_s: float | None = float(s_eigs[-1] / s_eigs[0])
        subspace_dim: int | None = int(len(s_psi))
        evals, _ = eigh(h_psi, s_psi)
        exact_root = float(evals[0])
    else:
        kappa_s = None
        subspace_dim = None
        exact_root = float(exact_psi)

    # Classical state-agnostic uniform spin-sector centroid (zero knowledge of psi, used only for Epoch-1 cal sizing)
    zero = np.zeros(n)
    p_sec_sum = np.zeros((len(gates), 1 << n))
    for x in eb.basis:
        e_vec = np.zeros(1 << n, dtype=complex)
        e_vec[int(x)] = 1.0
        sim = ProductReadoutSimulator(e_vec, n, zero, zero, p1=0.0, p2=0.0, routing=2.0)
        p_sec_sum += np.array([sim.probabilities(s) for s in bank.b["settings"]])
    p_sec_raw = p_sec_sum / len(eb.basis)
    entries_sec = bank.entries(p_sec_raw)
    s_sec = bank.layout.matrix(entries_sec[:m_ent])
    h_sec = bank.layout.matrix(entries_sec[m_ent:])
    e0_vec = np.zeros(len(s_sec))
    e0_vec[0] = 1.0
    sh0_sec = float(np.real(h_sec[0, 0]) / max(float(np.real(s_sec[0, 0])), 1e-12))
    if mode == "subspace":
        pre_target, pre_const = bank.target(e0_vec, sh0_sec)
    else:
        pre_target, pre_const = rp09._hamiltonian_target(bank.words, terms, 0.0)

    n_determinants = int(np.sum(np.abs(psi[eb.basis]) ** 2 > 1e-12))
    metadata = dict(
        case=case_name,
        mode=mode,
        n_qubits=n,
        n_determinants=n_determinants,
        subspace_dim=subspace_dim,
        kappa_s=kappa_s,
        exact_psi=float(exact_psi),
        exact_root=float(exact_root),
        boundary_conditions=boundary_conditions,
        units=units,
    )

    lost = np.concatenate([blocks(n)[1], blocks(n)[3]])
    transfer = loss_transfer(n, eb.basis, lost)
    lost_weight = transfer.sum(0) @ np.abs(psi[eb.basis]) ** 2
    lost_weight /= lost_weight.sum()
    used = np.flatnonzero(lost_weight > 1e-14)
    states = np.vstack([psi[None], np.eye(1 << n)[lost[used]]])

    # Orthonormal spin-sector basis on target words (for CorrelatedPilot) and full words (for planner)
    sector_target = t.restrictions(bank.words, n, blocks(n)[:1]).toarray()
    sector_amb, n_sec, _ = build_ambient_word_matrix(n, eb.basis, eb.hf, words, single_loss=False)
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    where = dict(
        none=pz_l,
        joint=[np.hstack([a, zzs.generator_hits(g, m, n)]) for a, g, m in zip(pz_l, gates, pz_m, strict=True)],
    )
    where["oracle"] = where["joint"]
    agg_pz = build_reader_aggregation(pz_idx, len(words))
    b_sec = (sector_amb @ agg_pz).tocsr()

    # Exact spin-sector word bitmasks on all words (for correlated state-following loss Jacobian)
    flip_all, phase_all, _ = word_bitmasks(words, n)
    parity_table = np.array([i.bit_count() % 2 for i in range(1 << n)], dtype=float)
    z_all = (words[:, None] >> (2 * np.arange(n))) & 3

    spec = dict(
        name=case_name,
        mode=mode,
        metadata=metadata,
        bank=bank,
        eb=eb,
        terms=terms,
        psi=psi,
        exact_psi=exact_psi,
        exact_root=exact_root,
        s_psi=s_psi,
        h_psi=h_psi,
        p_sec_raw=p_sec_raw,
        pre_target=pre_target,
        pre_const=pre_const,
        n=n,
        words=words,
        gates=gates,
        clean_raw=clean_raw,
        prep_raw=prep_raw,
        lost=lost,
        transfer=transfer,
        lost_weight=lost_weight,
        used=used,
        states=states,
        sector_target=sector_target,
        sector_amb=sector_amb,
        n_sec=n_sec,
        pz_idx=pz_idx,
        pz_m=pz_m,
        pz_s=pz_s,
        pz_l=pz_l,
        where=where,
        b_sec=b_sec,
        flip_all=flip_all,
        phase_all=phase_all,
        parity_table=parity_table,
        z_all=z_all,
        q_b_cache=None,
    )
    _CASE_CACHE[case_name] = spec
    return spec


def exact_quotient_on_psi(spec: dict[str, Any], v: np.ndarray) -> float:
    """Exact Rayleigh quotient v^H H_psi v / v^H S_psi v on the correlated reference psi."""
    num = float(np.real(v.conj() @ (spec["h_psi"] @ v)))
    den = float(np.real(v.conj() @ (spec["s_psi"] @ v)))
    return num / den


def apply_readout_drift(
    a0: np.ndarray,
    b0: np.ndarray,
    truth_cal: list[tuple[list[int], np.ndarray]],
    scenario: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[list[int], np.ndarray]]]:
    """Return drifted (alpha, beta, truth_blocks) for the declared drift scenario."""
    n = len(a0)
    if scenario == "base":
        return a0.copy(), b0.copy(), truth_cal
    if scenario == "drift_jump":
        factor = np.ones(n)
        factor[np.random.default_rng([20261230, seed]).integers(n)] = 2.0
        a1, b1 = a0 * factor, b0 * factor
    else:
        _, random, common = drift.DRIFTS[scenario]
        z = np.random.default_rng([20261229, seed]).normal(size=(2, n))
        a1 = a0 * (1.0 + common) * np.maximum(1.0 + random * z[0], 0.0)
        b1 = b0 * (1.0 + common) * np.maximum(1.0 + random * z[1], 0.0)
    a1 = np.clip(a1, 1e-6, 0.45)
    b1 = np.clip(b1, 1e-6, 0.45)
    truth_end = [(g, t.channel(a1[g], b1[g], True)) for g, _ in truth_cal]
    return a1, b1, truth_end


def correlated_drift_jacobian(
    n: int,
    p_obs: np.ndarray,
    dual: list[tuple[list[int], np.ndarray]],
    alpha: np.ndarray,
    beta: np.ndarray,
    masks_by_g: list[np.ndarray],
    signs_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
    log_inverse: np.ndarray,
) -> list[np.ndarray]:
    """Measurement-only readout-drift Jacobian for arbitrary correlated states and reader pools."""
    moments = walsh(mc.apply(p_obs, dual))
    bit = 1 << np.arange(n - 1, -1, -1)
    keep = 1.0 - alpha - beta
    out = []
    for g, (masks, signs, loc) in enumerate(zip(masks_by_g, signs_by_g, loc_by_g, strict=True)):
        gain = np.exp(loc @ log_inverse)
        inside = (masks[:, None] & bit) != 0
        full = moments[g][masks][:, None]
        rest = moments[g][masks[:, None] ^ bit]
        up = np.where(inside, -(rest + full) * alpha / keep, 0.0)
        down = np.where(inside, (rest - full) * beta / keep, 0.0)
        each = np.hstack([up, down])
        out.append(np.hstack([each, each.sum(1, keepdims=True)]) * (signs * gain)[:, None])
    return out


def correlated_loss_jacobian(
    spec: dict[str, Any],
    p_obs: np.ndarray,
    dual: list[tuple[list[int], np.ndarray]],
    p_fit: np.ndarray,
    idx_by_g: list[np.ndarray],
    masks_by_g: list[np.ndarray],
    signs_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
    log_inverse: np.ndarray,
) -> list[np.ndarray]:
    """Separate endpoint + calibration electron-loss Jacobian for correlated states (2n columns).

    Endpoint columns use fitted determinant populations p_fit:
      d<W_w>/d(eps_q) = sum_{x: x_q=1} p_fit(x) W_w(x ^ e_q) - occ_q <W_w>   (pure-Z words)
      d<W_w>/d(eps_q) = -occ_q <W_w>                                         (off-diagonal words)
    Calibration columns use empirical pre-readout parities (identical to loss_aware_planner.py).
    """
    n = spec["n"]
    basis = spec["eb"].basis
    flip = spec["flip_all"]
    phase = spec["phase_all"]
    parity = spec["parity_table"]
    moments = walsh(mc.apply(p_obs, dual))

    # Precompute pure-Z endpoint loss derivative per word and orbital q
    n_words = len(spec["words"])
    diag_mask = flip == 0
    z_ids = np.flatnonzero(diag_mask)
    w_on_basis = 1.0 - 2.0 * parity[basis[:, None] & phase[z_ids][None, :]]  # (n_basis, n_z)
    occ_bits = ((basis[:, None] >> (n - 1 - np.arange(n))) & 1).astype(float)  # (n_basis, n)
    occ_q = p_fit @ occ_bits  # (n,)
    z_has_q = (spec["z_all"][z_ids] == 3).astype(float)  # (n_z, n)
    # sum_{x: x_q=1} p(x) W_w(x ^ e_q) = sum_{x: x_q=1} p(x) * (-1)^{Z_q in W_w} * W_w(x)
    # Wait: W_w(x ^ e_q) = (1 - 2 * z_has_q) * W_w(x), so:
    # d<W_w>/d(eps_q) = sum_{x: x_q=1} p(x) (1 - 2 z_has_q) W_w(x) - occ_q * sum_x p(x) W_w(x)
    weighted_occ = (occ_bits * p_fit[:, None]).T @ w_on_basis  # (n, n_z)
    full_z_mean = p_fit @ w_on_basis  # (n_z,)
    end_z = weighted_occ * (1.0 - 2.0 * z_has_q.T) - occ_q[:, None] * full_z_mean[None, :]  # (n, n_z)
    end_word_z = np.zeros((n_words, n), dtype=float)
    end_word_z[z_ids] = end_z.T

    out = []
    for g, (idx, masks, signs, loc) in enumerate(zip(idx_by_g, masks_by_g, signs_by_g, loc_by_g, strict=True)):
        gain = np.exp(loc @ log_inverse)
        mean_est = moments[g][masks] * signs * gain  # estimated <W_w>
        is_diag = diag_mask[idx]
        # Endpoint loss columns (len(idx), n)
        end_g = np.where(is_diag[:, None], end_word_z[idx], -mean_est[:, None] * occ_q[None, :])
        # Calibration loss columns (len(idx), n)
        cal_cols = []
        for q in range(n):
            bit = 1 << (n - 1 - q)
            shift = np.where(masks & bit, moments[g][masks] - moments[g][masks ^ bit], 0.0)
            cal_cols.append(shift * signs * gain)
        cal_g = np.column_stack(cal_cols)
        out.append(np.hstack([end_g, cal_g]))
    return out


class CorrelatedPilot:
    """Data-driven full-covariance constrained-GLS pilot for arbitrary correlated states.

    Makes no Hartree-Fock assumption and handles arbitrary cross-flip-mask covariances.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        est: Analysis,
        loc_target: list[np.ndarray],
        steps: int = 60,
    ) -> None:
        self.spec = spec
        self.bank = spec["bank"]
        self.est = est
        self.loc = loc_target
        self.steps = steps
        self.n_g = len(self.bank.idx)
        self.n_w = len(self.bank.words)
        self.a = spec["sector_target"]  # (r_sec, n_w) orthonormal rows
        self.gain = [np.exp(loc @ est.fit.log_inverse) for loc in loc_target]
        self.tables_full = mc.apply(walsh(np.eye(1 << spec["n"])), est.blocks, inverse=True)

    def _group_stats(self, hist: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Empirical corrected word means and regularized inverse covariances per setting."""
        counts = hist.sum(1)
        prob = hist / counts[:, None]
        pen = ridge(self.bank.sizes, counts)
        z = walsh(mc.apply(prob, self.est.dual))
        means_list: list[np.ndarray] = []
        prec_list: list[np.ndarray] = []
        for g in range(self.n_g):
            masks = self.bank.masks[g]
            scale = self.bank.sign[g] * self.gain[g]
            y_g = z[g, masks] * scale
            table = self.tables_full[masks] * scale[:, None]
            centered = table - (table @ prob[g])[:, None]
            c_mat = (centered * prob[g]) @ centered.T * (counts[g] / max(counts[g] - 1.0, 1.0))
            widths = np.ptp(table, axis=1)
            q_mat = 0.5 * (c_mat + c_mat.T)
            q_mat.flat[:: len(masks) + 1] += float(pen[g]) * np.maximum(1.0, (widths / 2.0) ** 2)
            prec = cho_solve(cho_factor(q_mat, lower=True), np.eye(len(masks)))
            means_list.append(y_g)
            prec_list.append(prec)
        return means_list, prec_list

    def _normal(self, weights: np.ndarray, prec_list: list[np.ndarray]) -> np.ndarray:
        """Sector-projected Fisher information M(w) = A (sum_g w_g P_g^T Q_g^{-1} P_g) A^T."""
        r = self.a.shape[0]
        m_mat = np.zeros((r, r), dtype=float)
        for g, (idx, prec) in enumerate(zip(self.bank.idx, prec_list, strict=True)):
            ag = self.a[:, idx]
            m_mat += float(weights[g]) * ((ag @ prec) @ ag.T)
        return 0.5 * (m_mat + m_mat.T)

    def estimate_words(self, hist: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Full-covariance constrained GLS word means mu = A^T theta on the spin sector."""
        counts = hist.sum(1).astype(float)
        means_list, prec_list = self._group_stats(hist)
        m_mat = self._normal(counts, prec_list)
        rhs = np.zeros(self.a.shape[0], dtype=float)
        for g, (idx, y_g, prec) in enumerate(zip(self.bank.idx, means_list, prec_list, strict=True)):
            rhs += counts[g] * (self.a[:, idx] @ (prec @ y_g))
        theta = np.linalg.solve(m_mat + 1e-12 * np.eye(len(rhs)), rhs)
        return self.a.T @ theta, prec_list

    def optimal_shares(self, targets: np.ndarray, prec_list: list[np.ndarray]) -> np.ndarray:
        """Titterington / multiplicative-weights shares minimizing Tr(T A^T M(s)^{-1} A T^T)."""
        share = np.full(self.n_g, 1.0 / self.n_g)
        at = self.a @ targets.T  # (r_sec, k_targets)
        for _ in range(self.steps):
            m_mat = self._normal(share, prec_list)
            sol = np.linalg.solve(m_mat + 1e-12 * np.eye(len(m_mat)), at)
            dual = self.a.T @ sol  # (n_w, k_targets)
            price = np.empty(self.n_g, dtype=float)
            for g, (idx, prec) in enumerate(zip(self.bank.idx, prec_list, strict=True)):
                dg = dual[idx]
                price[g] = float(np.sum(dg * (prec @ dg)))
            share = np.maximum(share * np.sqrt(np.maximum(price, 0.0)), 1e-12)
            share = np.maximum(share / share.sum(), 1e-9)
            share /= share.sum()
        return share

    def run(
        self,
        probs: np.ndarray,
        shots: int,
        rng: np.random.Generator,
        *,
        direct_target: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run two-stage data-driven pilot. Returns combined hist, words, and optional (v, shift)."""
        first = shots // 2
        c1 = first // self.n_g + (np.arange(self.n_g) < first % self.n_g).astype(np.int64)
        h1 = draw(probs, c1, rng).astype(np.int64)
        mu1, prec1 = self.estimate_words(h1)
        fallback = False
        if direct_target is not None:
            targets = direct_target[None, :]
        else:
            point = solve_words(self.bank, mu1)[0]
            targets = ep.direction_targets(self.bank, point)
            if len(targets) == 0:
                fallback = True
        share = np.full(self.n_g, 1.0 / self.n_g) if fallback else self.optimal_shares(targets, prec1)
        c2 = proportional(share, shots - first)
        h2 = draw(probs, c2, rng).astype(np.int64)
        hist = h1 + h2
        assert int(hist.sum()) == shots
        mu, _ = self.estimate_words(hist)
        out: dict[str, Any] = dict(hist=hist, words=mu, fallback=fallback)
        if direct_target is None:
            _, v, shift = solve_words(self.bank, mu)
            out["v"] = v
            out["shift"] = float(shift)
        return out


def archived_subspace_direction(
    spec: dict[str, Any],
    est: Analysis,
    h_pilot: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Archived uniform-pilot direction estimator (simple shot-averaged words + sector projection)."""
    bank = spec["bank"]
    cal = t.assignment(*np.array([[b[1, 0], b[0, 1]] for _, b in est.sites]).T)
    return t.directions(bank, h_pilot, cal, csr_matrix(spec["sector_target"]))[-1]


class CorrelatedDriftPlanner:
    """Drift-aware + loss-aware + automatic calibration-split planner on correlated states."""

    def __init__(
        self,
        spec: dict[str, Any],
        est: Analysis,
        factor: np.ndarray,
        prob_pilot: np.ndarray,
        counts_pilot: np.ndarray,
        where_loc: list[np.ndarray],
        target: np.ndarray,
        const: np.ndarray,
        pool: int,
        *,
        reg_0: int = REGISTER,
        drift_prior: float = drift.DRIFT,
        loss_prior: float = LOSS_PRIOR,
    ) -> None:
        self.spec = spec
        self.est = est
        self.pool = pool
        self.reg_0 = reg_0
        self.n_g = len(spec["pz_m"])
        self.where_loc = where_loc

        cov, jac_base, widths = moments_for_readers(
            est, prob_pilot, factor, spec["pz_m"], spec["pz_s"], where_loc, counts_pilot
        )
        self.cov = cov
        self.widths = widths
        self.pen = ridge(np.array([len(m) for m in spec["pz_m"]]), counts_pilot)

        # Split jac_base into register part (scales as sqrt(reg_0 / cal_shots)) and refresh/probe part (fixed)
        k_reg = factor.shape[1]
        self.jac_reg = [j[:, :k_reg] for j in jac_base]
        self.jac_fixed_cal = [j[:, k_reg:] for j in jac_base]

        # Fit populations from pilot pure-Z parities for correlated state-following loss Jacobian
        p_fit, _ = fit_populations(
            spec["eb"], spec["pz_idx"], spec["pz_m"], spec["pz_s"], where_loc, est, prob_pilot, counts_pilot
        )
        alpha, beta = np.array([[b[1, 0], b[0, 1]] for _, b in est.sites]).T
        drift_jac = correlated_drift_jacobian(
            spec["n"], prob_pilot, est.dual, alpha, beta,
            spec["pz_m"], spec["pz_s"], where_loc, est.fit.log_inverse,
        )
        loss_jac = correlated_loss_jacobian(
            spec, prob_pilot, est.dual, p_fit,
            spec["pz_idx"], spec["pz_m"], spec["pz_s"], where_loc, est.fit.log_inverse,
        )
        self.jac_fixed = [
            np.hstack([jf, loss_prior * jl, drift_prior * jd])
            for jf, jl, jd in zip(self.jac_fixed_cal, loss_jac, drift_jac, strict=True)
        ]

        tpad = pad_target(target, len(spec["words"]))
        self.rhs = ambient_rhs(spec["sector_amb"], spec["n_sec"], 0, tpad, const)
        self.q_b = spec["q_b_cache"]
        self.p_fit = p_fit

    def plan(self, calibration: int | None = None) -> tuple[list[np.ndarray], np.ndarray, int]:
        shots = float(calibration if calibration is not None else min(4 * self.reg_0, self.pool / 2))
        share = np.full(self.n_g, 1.0 / self.n_g)
        st = None
        for step in range(PLANNER_STEPS):
            reg_scale = math.sqrt(self.reg_0 / shots)
            jac_step = [np.hstack([jr * reg_scale, jf]) for jr, jf in zip(self.jac_reg, self.jac_fixed, strict=True)]
            counts_f = np.maximum(share * (self.pool - shots), 2.0)
            st = build_qp_state(
                self.cov, self.widths, self.pen, counts_f, jac_step,
                self.spec["b_sec"], self.rhs, cal_weight=1.0, q_b=self.q_b,
            )
            if self.q_b is None:
                self.q_b = st.q_b
                self.spec["q_b_cache"] = st.q_b
            w_by_g = list(np.split(st.w0, st.cuts))
            sd = np.array([
                math.sqrt(max(float(w[:, 0] @ c @ w[:, 0]), 0.0))
                for w, c in zip(w_by_g, self.cov, strict=True)
            ])
            w0_all = st.w0[:, 0]
            reg_slope = w0_all @ np.vstack(self.jac_reg)
            # At cal_shots = reg_0, register variance is ||reg_slope||^2, so readout_times_shots = reg_0 * ||reg_slope||^2
            readout_times_shots = float(self.reg_0 * float(reg_slope @ reg_slope))
            if step < PLANNER_STEPS - 1:
                sd_sum = max(float(sd.sum()), 1e-18)
                share = np.maximum(0.95 * sd / sd_sum + 0.05 * share, 1e-9)
                share /= share.sum()
                if calibration is None:
                    r_sd = math.sqrt(max(readout_times_shots, 0.0))
                    split = r_sd / max(r_sd + sd_sum, 1e-18)
                    shots = float(np.clip(split * self.pool, self.reg_0, self.pool / 2))
        assert st is not None
        spend = int(round(shots))
        counts = 2 + proportional(share, self.pool - spend - 2 * self.n_g)
        # Final QP solve at exact integer counts and spend
        reg_scale = math.sqrt(self.reg_0 / float(spend))
        jac_final = [np.hstack([jr * reg_scale, jf]) for jr, jf in zip(self.jac_reg, self.jac_fixed, strict=True)]
        st_final = build_qp_state(
            self.cov, self.widths, self.pen, counts, jac_final,
            self.spec["b_sec"], self.rhs, cal_weight=1.0, q_b=self.q_b,
        )
        return list(np.split(st_final.w0, st_final.cuts)), counts, spend


def evaluate_correlated_arm(
    spec: dict[str, Any],
    est: Analysis,
    w_by_g: list[np.ndarray],
    where_loc: list[np.ndarray],
    const: np.ndarray,
    dirty: np.ndarray,
    clean: np.ndarray,
    counts: np.ndarray,
    shift: float,
    exact_root: float,
    exact_v: float,
    h_end: np.ndarray,
    *,
    drift_prior: float = drift.DRIFT,
) -> dict[str, Any]:
    """Evaluate population/sampled error and standard + drift-aware 95% confidence intervals."""
    ev = evaluate_general(
        est, w_by_g, spec["pz_m"], spec["pz_s"], where_loc, const,
        dirty, clean, counts, shift, exact_root, exact_v, h_end,
    )
    if ev["pop_failed"] or ev["draw_failed"]:
        return dict(failed=True, pop_error=ev["error"], mse=ev["mse"], draw=ev["draw"])

    # Compute measurement-only drift variance at observed endpoint histogram h_end
    tables, _ = score_tables_general(est, w_by_g, spec["pz_m"], spec["pz_s"], where_loc)
    (r_obs, d_obs), _ = estimate(h_end, tables, const)
    g_vec = np.array([1.0 / d_obs, -r_obs / (d_obs**2)])
    w_lin = np.vstack(w_by_g) @ g_vec
    p_obs = h_end / h_end.sum(1)[:, None]
    alpha, beta = np.array([[b[1, 0], b[0, 1]] for _, b in est.sites]).T
    dj = correlated_drift_jacobian(
        spec["n"], p_obs, est.dual, alpha, beta,
        spec["pz_m"], spec["pz_s"], where_loc, est.fit.log_inverse,
    )
    sens = w_lin @ np.vstack(dj)
    drift_var = float(1e6 * (drift_prior**2) * float(sens @ sens))

    std_var = float((ev["half_width"] / Z95) ** 2)
    drift_ci_var = std_var + drift_var
    hw_std = float(ev["half_width"])
    hw_drift = float(Z95 * math.sqrt(max(drift_ci_var, 0.0)))

    # Analytical conditional coverage over endpoint shot noise
    sd_shot = math.sqrt(max(ev["shot"], 1e-18))
    cov_mc_std = float(norm.cdf((hw_std - ev["error"]) / sd_shot) - norm.cdf((-hw_std - ev["error"]) / sd_shot))
    cov_mc_drift = float(norm.cdf((hw_drift - ev["error"]) / sd_shot) - norm.cdf((-hw_drift - ev["error"]) / sd_shot))

    return dict(
        failed=False,
        pop_error=float(ev["error"]),
        endpoint_error=float(ev["endpoint_error"]),
        selection_error=float(ev["selection_error"]),
        loss=float(ev["loss"]),
        shot=float(ev["shot"]),
        cal=float(ev["cal"]),
        drift_var=drift_var,
        mse=float(ev["mse"]),
        draw=float(ev["draw"]),
        draw_endpoint=float(ev["draw_endpoint"]),
        hw_std=hw_std,
        hw_drift=hw_drift,
        cov_root_std=bool(abs(ev["draw"]) <= hw_std),
        cov_root_drift=bool(abs(ev["draw"]) <= hw_drift),
        cov_sel_std=bool(abs(ev["draw_endpoint"]) <= hw_std),
        cov_sel_drift=bool(abs(ev["draw_endpoint"]) <= hw_drift),
        mc_cov_root_std=cov_mc_std,
        mc_cov_root_drift=cov_mc_drift,
        pull_root_std=float((ev["draw"] ** 2) / max(std_var, 1e-18)),
        pull_root_drift=float((ev["draw"] ** 2) / max(drift_ci_var, 1e-18)),
    )


def choose_pre_drift_calibration(
    spec: dict[str, Any],
    reg_hist0: np.ndarray,
    early_raw: np.ndarray,
    pools: dict[str, int],
) -> dict[str, int]:
    """Size pre-drift readout calibration budgets using ONLY Epoch-1 pre-drift data.

    Uses only the initial 320k register reg_hist0, the 80k pre-drift early gate probe early_raw,
    the classical state-agnostic uniform spin-sector centroid spec["p_sec_raw"], and the classical
    reference target spec["pre_target"]. Never sees any post-drift channel, pilot draw, or probe.
    """
    n = spec["n"]
    gates = spec["gates"]
    sites0, learned0, _, _, _ = scaled_calibration(reg_hist0)
    alpha_hat, beta_hat = np.array([[b[1, 0], b[0, 1]] for _, b in sites0]).T
    cal0 = t.assignment(alpha_hat, beta_hat)
    early_fit = t.fit_decay(cal0.cal, early_raw)
    p1_est = float(0.75 * (1.0 - np.exp(-max(float(early_fit.log_inverse[0]), 0.0))))
    p2_est = float(15.0 / 16.0 * (1.0 - np.exp(-max(float(early_fit.log_inverse[1]), 0.0) / 2.0)))
    rates_pre = np.r_[np.full(n, p1_est), np.full(n // 2, p2_est)]

    # Deterministic expected refresh counts at calibrated (alpha_hat, beta_hat) and early rates_pre
    depth = np.r_[np.full(n, 64), np.full(n // 2, 128)]
    decay = np.r_[
        np.exp(-depth[:n] * (4.0 / 3.0) * rates_pre[:n]),
        np.exp(-depth[n:] * (8.0 / 15.0) * rates_pre[n:]),
    ]
    flip = 0.5 * (1.0 - decay)
    sites_idx = np.r_[np.arange(n), 2 * np.arange(n // 2)]
    det = 1.0 - alpha_hat[sites_idx] - beta_hat[sites_idx]
    ref_pre = np.rint(
        20_000 * np.column_stack((alpha_hat[sites_idx] + flip * det, beta_hat[sites_idx] + flip * det))
    ).astype(np.int64)

    est_pre = make_scaled_analysis(reg_hist0, ref_pre, spec["eb"], spec["pre_const"], 0.0)
    factor_pre = features(est_pre)
    p_plan_pre = mc.apply(law(spec["p_sec_raw"], gates, rates_pre, n, 1.0), learned0)
    c_plan = np.full(len(gates), PILOT_EFFICIENT // len(gates), dtype=np.int64)

    cal_by_pool: dict[str, int] = {}
    for label, pool_use in pools.items():
        planner = CorrelatedDriftPlanner(
            spec, est_pre, factor_pre, p_plan_pre, c_plan,
            spec["where"]["none"], spec["pre_target"], spec["pre_const"], pool_use,
            reg_0=REGISTER,
        )
        cal_by_pool[label] = int(planner.plan(None)[2])
    return cal_by_pool


def draw_pre_drift_register(
    reg_hist0: np.ndarray,
    truth_cal: list[tuple[list[int], np.ndarray]],
    n: int,
    cal_shots: int,
    reg_rng: np.random.Generator,
) -> np.ndarray:
    """Collect (cal_shots - REGISTER) additional pre-drift register shots from truth_cal in Epoch 1."""
    if cal_shots <= REGISTER:
        return reg_hist0.copy()
    x_bits = mc.bits(n)
    states_cal = np.diag(1.0 - (EPS / 4.0) * x_bits.sum(1))
    ii, qq = np.nonzero(x_bits)
    states_cal[ii, ii ^ (1 << (n - 1 - qq))] = EPS / 4.0
    law_cal = mc.apply(states_cal, truth_cal)
    each, rem = divmod(cal_shots - REGISTER, len(x_bits))
    reg_extra = np.array([reg_rng.multinomial(each + int(k < rem), row) for k, row in enumerate(law_cal)])
    reg_final = reg_hist0 + reg_extra
    assert int(reg_final.sum()) == cal_shots
    return reg_final


def _hist_sha256(hist: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(hist, dtype=np.int64).tobytes()).hexdigest()


def run_family(
    case_name: str,
    profile: str,
    family: int,
    condition: str = "combined",
    *,
    post_drift_seed_offset: int = 0,
) -> dict[str, Any]:
    """Run all five arms with strictly causal Epoch-1 pre-drift calibration and Epoch-2 drift/probes/pilot."""
    spec = build_case_spec(case_name)
    n = spec["n"]
    bank = spec["bank"]
    gates = spec["gates"]
    n_g = len(bank.idx)

    def spread(total: int) -> np.ndarray:
        return total // n_g + (np.arange(n_g) < total % n_g).astype(np.int64)

    z_probe_total = 60_000 * n  # 20k * 2 * (n + n/2) = 480,000 for n=8
    zz_probe_total = n * ZZ_SHOTS  # 20k * 2 * (n/2) * 2 = 160,000 for n=8
    overhead_probes = 80_000 + z_probe_total  # 80k pre-drift early probe + 480k epoch-2 z_probe
    pool_arch_none = TOTAL_SHOTS - PILOT_ARCHIVED - overhead_probes  # includes reg_0=320k -> end = 11,200,000
    pool_arch_joint = pool_arch_none - zz_probe_total  # end = 11,040,000
    pool_drift_none = TOTAL_SHOTS - PILOT_EFFICIENT - overhead_probes  # 13,480,000
    pool_drift_joint = pool_drift_none - zz_probe_total  # 13,320,000

    with device_profile(profile):
        a0, b0 = t.device(n)
        key = family + 80000
        rng = np.random.default_rng([20261222, key])
        new_rng = np.random.default_rng([20261226, key])
        noise = zzs.make_noise(condition, n, new_rng)
        events = [zzs.pauli_events(g, n, noise) for g in gates]
        perm = rng.permutation(n).tolist()
        groups = [perm[:3], perm[3:6]] + [perm[q : q + 2] for q in range(6, n, 2)]
        truth_cal = [(g, t.channel(a0[g], b0[g], True)) for g in groups]
        rates = t.pattern(key, n)
        drift_gate = float(rng.choice([0.8, 1.0, 1.2]))
        logs = zzs.true_logs(noise)

        def sources(local_rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            if not noise["frames"]:
                return spec["clean_raw"], spec["prep_raw"]
            every = zzs.coherent_probabilities(spec["states"], gates, n, noise, local_rng)
            lw, used = spec["lost_weight"], spec["used"]
            return every[0], (1.0 - EPS) * every[0] + EPS * np.tensordot(lw[used], every[1:], 1)

        # Shared pre-readout coherent/gate distributions (pilot at gate drift 1.0, endpoint at drift_gate)
        pilot_pre = zzs.flip_channel(law(sources(new_rng)[1], gates, rates, n, 1.0), events)
        clean_src, prep_src = sources(new_rng)
        dirty_pre = zzs.flip_channel(law(prep_src, gates, rates, n, drift_gate), events)
        clean_pre = zzs.flip_channel(law(clean_src, gates, rates, n, drift_gate), events)

        # --- EPOCH 1 (STRICTLY PRE-DRIFT ON truth_cal) ---
        # 1a. Initial 320k readout register and 80k early gate probe on pre-drift device.
        reg_hist0 = mc.register(truth_cal, n, EPS / 4, rng)
        direct_shift = float(spec["exact_root"] + rng.normal(0.0, 1e-4))
        direct_target, direct_const = rp09._hamiltonian_target(bank.words, spec["terms"], direct_shift)
        early_rng = np.random.default_rng([20261228, key])
        early_raw = t.probe(a0, b0, rates, np.full(2, EPS / 4), early_rng, early=True)

        # 1b. Size pre-drift calibration budgets using ONLY Epoch-1 data (zero post-drift information).
        pre_cal_shots = choose_pre_drift_calibration(
            spec, reg_hist0, early_raw, {"none": pool_drift_none, "joint": pool_drift_joint}
        )
        # 1c. Immediately collect all extra pre-drift calibration shots from truth_cal BEFORE drift!
        pre_reg_hist = {
            "none": draw_pre_drift_register(
                reg_hist0, truth_cal, n, pre_cal_shots["none"], np.random.default_rng([20261227, key, 0])
            ),
            "joint": draw_pre_drift_register(
                reg_hist0, truth_cal, n, pre_cal_shots["joint"], np.random.default_rng([20261227, key, 1])
            ),
        }
        pre_drift_audit = {
            k: dict(shots=int(pre_cal_shots[k]), hist_sha256=_hist_sha256(pre_reg_hist[k]))
            for k in ("none", "joint")
        }

        # --- EPOCH 2 (POST-DRIFT ON truth_end; pre-drift calibration is locked!) ---
        scenarios_out: dict[str, Any] = {}
        for s_idx, sc_label in enumerate(SCENARIOS):
            sc_name = "base" if sc_label == "base" else sc_label.split("/", 1)[1]
            a_end, b_end, truth_end = apply_readout_drift(a0, b0, truth_cal, sc_name, key)
            pilot_law = mc.apply(pilot_pre, truth_end)
            dirty_law = mc.apply(dirty_pre, truth_end)
            clean_law = mc.apply(clean_pre, truth_end)

            # Epoch-2 probes see drifted readout truth_end (faithful physics, zero oracle leakage!)
            sc_rng = np.random.default_rng([20270201, key, s_idx, post_drift_seed_offset])
            refresh = zzs.z_probe(a_end, b_end, rates * drift_gate, noise, EPS / 4, sc_rng)
            shots4 = zzs.joint_probe(truth_end, rates * drift_gate, noise, n, EPS / 4, sc_rng)

            # Archived 320k-register Epoch-2 analyses
            est0 = make_scaled_analysis(reg_hist0, refresh, spec["eb"], direct_const, direct_shift)
            factor0 = features(est0)
            est0_joint = zzs.with_joint(est0, shots4, factor0)

            # Causal Epoch-1 enlarged-register Epoch-2 analyses (already collected before drift!)
            est_pre_none = make_scaled_analysis(pre_reg_hist["none"], refresh, spec["eb"], direct_const, direct_shift)
            factor_pre_none = features(est_pre_none)
            est_pre_oracle = zzs.with_oracle(est_pre_none, logs)

            est_pre_joint_base = make_scaled_analysis(pre_reg_hist["joint"], refresh, spec["eb"], direct_const, direct_shift)
            factor_pre_joint = features(est_pre_joint_base)
            est_pre_joint = zzs.with_joint(est_pre_joint_base, shots4, factor_pre_joint)

            # Probe calibration diagnostics (on drift/joint's actual Epoch-1 register + Epoch-2 probe)
            parts_p = est_pre_joint.joint_variances
            probe_err = est_pre_joint.fit.log_inverse[-logs.size :] - logs.ravel()
            probe_tot = parts_p["register"] + parts_p["z_probe"] + parts_p["probe"]
            probe_diag = dict(
                rms_error=float(np.sqrt(np.mean(probe_err**2))),
                mean_square_pull=float(np.mean((probe_err**2) / probe_tot)),
            )

            # 1. Archived uniform pilot (3.92M)
            c_pilot_arch = spread(PILOT_ARCHIVED)
            h_pilot_arch = draw(pilot_law, c_pilot_arch, sc_rng).astype(np.int64)
            prob_arch = h_pilot_arch / c_pilot_arch[:, None]
            if spec["mode"] == "subspace":
                v_arch, shift_arch = archived_subspace_direction(spec, est0, h_pilot_arch)
                target_arch, const_arch = bank.target(v_arch, shift_arch)
                exact_v_arch = exact_quotient_on_psi(spec, v_arch)
            else:
                v_arch, shift_arch = None, direct_shift
                target_arch, const_arch = direct_target, direct_const
                exact_v_arch = spec["exact_root"]

            # 2. Efficient correlated pilot (1.96M) using ALREADY-COLLECTED Epoch-1 register calibration
            eff_pilots: dict[str, dict[str, Any]] = {}
            target_loc_joint = [
                np.hstack([a, zzs.generator_hits(g, m, n)])
                for a, g, m in zip(spec["eb"].target_loc, gates, bank.masks, strict=True)
            ]
            for fix, e_p, loc_p in (
                ("none", est_pre_none, spec["eb"].target_loc),
                ("joint", est_pre_joint, target_loc_joint),
                ("oracle", est_pre_oracle, target_loc_joint),
            ):
                p_rng = np.random.default_rng(
                    [20270202, key, s_idx, ("none", "joint", "oracle").index(fix), post_drift_seed_offset]
                )
                cp = CorrelatedPilot(spec, e_p, loc_p)
                if spec["mode"] == "subspace":
                    res_p = cp.run(pilot_law, PILOT_EFFICIENT, p_rng)
                    t_p, c_p = bank.target(res_p["v"], res_p["shift"])
                    ex_p = exact_quotient_on_psi(spec, res_p["v"])
                    sh_p = res_p["shift"]
                else:
                    res_p = cp.run(pilot_law, PILOT_EFFICIENT, p_rng, direct_target=direct_target[:, 0])
                    t_p, c_p = direct_target, direct_const
                    ex_p = spec["exact_root"]
                    sh_p = direct_shift
                eff_pilots[fix] = dict(
                    hist=res_p["hist"],
                    counts=res_p["hist"].sum(1),
                    prob=res_p["hist"] / res_p["hist"].sum(1, keepdims=True),
                    target=t_p,
                    const=c_p,
                    shift=sh_p,
                    exact_v=ex_p,
                    fallback=res_p["fallback"],
                )

            arms_out: dict[str, Any] = {}

            # --- Archived arms (fixed 320k cal, uniform endpoint, no drift penalty) ---
            pen_arch = ridge(np.array([len(m) for m in spec["pz_m"]]), c_pilot_arch)
            tpad_arch = pad_target(target_arch, len(spec["words"]))
            rhs_arch = ambient_rhs(spec["sector_amb"], spec["n_sec"], 0, tpad_arch, const_arch)
            for arm_name, fix, e_use, pool_use in (
                ("archived/none", "none", est0, pool_arch_none),
                ("archived/joint", "joint", est0_joint, pool_arch_joint),
            ):
                c_end = spread(pool_use - REGISTER)
                assert int(c_end.sum()) + REGISTER + PILOT_ARCHIVED + overhead_probes + (zz_probe_total if fix == "joint" else 0) == TOTAL_SHOTS
                cov_u, jac_u, wid_u = moments_for_readers(
                    e_use, prob_arch, factor0, spec["pz_m"], spec["pz_s"], spec["where"][fix], c_pilot_arch
                )
                st_u = build_qp_state(
                    cov_u, wid_u, pen_arch, c_end, jac_u, spec["b_sec"], rhs_arch,
                    cal_weight=1.0, q_b=spec["q_b_cache"],
                )
                if spec["q_b_cache"] is None:
                    spec["q_b_cache"] = st_u.q_b
                w_g = list(np.split(st_u.w0, st_u.cuts))
                end_rng = np.random.default_rng([20270203, key, s_idx, ARMS.index(arm_name), post_drift_seed_offset])
                h_end = draw(dirty_law, c_end, end_rng).astype(np.int64)
                ev = evaluate_correlated_arm(
                    spec, e_use, w_g, spec["where"][fix], const_arch,
                    dirty_law, clean_law, c_end, shift_arch, spec["exact_root"], exact_v_arch, h_end,
                )
                ev["calibration"] = REGISTER
                ev["endpoint"] = int(c_end.sum())
                ev["pilot_shots"] = PILOT_ARCHIVED
                arms_out[arm_name] = ev

            # --- Causal drift-aware + efficient-pilot arms (pre-drift cal_shots LOCKED!) ---
            for arm_name, fix, pool_key, e_final, fac_final, pool_use in (
                ("drift/none", "none", "none", est_pre_none, factor_pre_none, pool_drift_none),
                ("drift/joint", "joint", "joint", est_pre_joint, factor_pre_joint, pool_drift_joint),
                ("drift/oracle", "oracle", "none", est_pre_oracle, factor_pre_none, pool_drift_none),
            ):
                ep_info = eff_pilots[fix]
                locked_cal = pre_cal_shots[pool_key]
                planner = CorrelatedDriftPlanner(
                    spec, e_final, fac_final, ep_info["prob"], ep_info["counts"],
                    spec["where"][fix], ep_info["target"], ep_info["const"], pool_use,
                    reg_0=locked_cal,
                )
                w_g, c_end, cal_shots = planner.plan(calibration=locked_cal)
                assert cal_shots == locked_cal
                extra_zz = zz_probe_total if fix == "joint" else 0
                assert int(c_end.sum()) + cal_shots + PILOT_EFFICIENT + overhead_probes + extra_zz == TOTAL_SHOTS

                end_rng = np.random.default_rng([20270203, key, s_idx, ARMS.index(arm_name), post_drift_seed_offset])
                h_end = draw(dirty_law, c_end, end_rng).astype(np.int64)
                ev = evaluate_correlated_arm(
                    spec, e_final, w_g, spec["where"][fix], ep_info["const"],
                    dirty_law, clean_law, c_end, ep_info["shift"], spec["exact_root"], ep_info["exact_v"], h_end,
                )
                ev["calibration"] = int(cal_shots)
                ev["endpoint"] = int(c_end.sum())
                ev["pilot_shots"] = PILOT_EFFICIENT
                ev["pilot_fallback"] = bool(ep_info["fallback"])
                arms_out[arm_name] = ev

            scenarios_out[sc_label] = dict(probe=probe_diag, arms=arms_out)

    return dict(
        case=case_name,
        profile=profile,
        condition=condition,
        family=family,
        pre_drift_calibration=pre_drift_audit,
        scenarios=scenarios_out,
    )


def summarize_case(rows: list[dict[str, Any]], resamples: int = 10000) -> dict[str, Any]:
    n = len(rows)
    pick = np.random.default_rng(20270205).integers(0, n, size=(resamples, n))
    out: dict[str, Any] = {}
    for sc in SCENARIOS:
        sc_arms: dict[str, Any] = {}
        sq_sampled: dict[str, np.ndarray] = {}
        sq_pred: dict[str, np.ndarray] = {}
        for arm in ARMS:
            recs = [r["scenarios"][sc]["arms"][arm] for r in rows]
            n_fail = sum(1 for r in recs if r["failed"])
            ok = [r for r in recs if not r["failed"]]
            dr = np.array([r["draw"] for r in ok])
            ms = np.array([r["mse"] for r in ok])
            sq_sampled[arm] = dr**2
            sq_pred[arm] = ms
            hits_std = sum(1 for r in ok if r["cov_root_std"])
            hits_drift = sum(1 for r in ok if r["cov_root_drift"])
            hits_sel_std = sum(1 for r in ok if r["cov_sel_std"])
            hits_sel_drift = sum(1 for r in ok if r["cov_sel_drift"])
            sc_arms[arm] = dict(
                n=n,
                den_failures=n_fail,
                sampled_rmse=float(np.sqrt(np.mean(dr**2))) if len(ok) else float("nan"),
                pred_rmse=float(np.sqrt(np.mean(ms))) if len(ok) else float("nan"),
                bias=float(np.mean([r["pop_error"] for r in ok])) if len(ok) else float("nan"),
                selection_rmse=float(np.sqrt(np.mean([r["selection_error"] ** 2 for r in ok]))) if len(ok) else float("nan"),
                loss_mean=float(np.mean([r["loss"] for r in ok])) if len(ok) else float("nan"),
                shot_var=float(np.mean([r["shot"] for r in ok])) if len(ok) else float("nan"),
                cal_var=float(np.mean([r["cal"] for r in ok])) if len(ok) else float("nan"),
                drift_var=float(np.mean([r["drift_var"] for r in ok])) if len(ok) else float("nan"),
                calibration=float(np.mean([r["calibration"] for r in ok])) if len(ok) else float("nan"),
                endpoint=float(np.mean([r["endpoint"] for r in ok])) if len(ok) else float("nan"),
                width_std=float(np.mean([2.0 * r["hw_std"] for r in ok])) if len(ok) else float("nan"),
                width_drift=float(np.mean([2.0 * r["hw_drift"] for r in ok])) if len(ok) else float("nan"),
                cov_root_std=hits_std / n,
                cov_root_std_ci95=clopper_pearson_ci95(hits_std, n),
                cov_root_drift=hits_drift / n,
                cov_root_drift_ci95=clopper_pearson_ci95(hits_drift, n),
                cov_sel_std=hits_sel_std / n,
                cov_sel_drift=hits_sel_drift / n,
                mc_cov_root_std=float(np.mean([r["mc_cov_root_std"] for r in ok])) if len(ok) else float("nan"),
                mc_cov_root_drift=float(np.mean([r["mc_cov_root_drift"] for r in ok])) if len(ok) else float("nan"),
                pull_root_std=float(np.mean([r["pull_root_std"] for r in ok])) if len(ok) else float("nan"),
                pull_root_drift=float(np.mean([r["pull_root_drift"] for r in ok])) if len(ok) else float("nan"),
            )
        paired: dict[str, Any] = {}
        for cand, comp in (
            ("drift/joint", "archived/none"),
            ("drift/joint", "archived/joint"),
            ("drift/joint", "drift/none"),
            ("drift/joint", "drift/oracle"),
        ):
            if len(sq_sampled[cand]) == n and len(sq_sampled[comp]) == n:
                a_s, b_s = sq_sampled[cand], sq_sampled[comp]
                a_p, b_p = sq_pred[cand], sq_pred[comp]
                lo_s, hi_s = np.quantile(a_s[pick].mean(1) / b_s[pick].mean(1), [0.025, 0.975])
                lo_p, hi_p = np.quantile(a_p[pick].mean(1) / b_p[pick].mean(1), [0.025, 0.975])
                paired[f"{cand} / {comp}"] = dict(
                    sampled_ratio=float(a_s.mean() / b_s.mean()),
                    sampled_ci95=[float(lo_s), float(hi_s)],
                    sampled_better=int((a_s < b_s).sum()),
                    pred_ratio=float(a_p.mean() / b_p.mean()),
                    pred_ci95=[float(lo_p), float(hi_p)],
                    pred_better=int((a_p < b_p).sum()),
                )
        probes = [r["scenarios"][sc]["probe"] for r in rows]
        out[sc] = dict(
            arms=sc_arms,
            paired=paired,
            probe=dict(
                rms_error=float(np.sqrt(np.mean([p["rms_error"] ** 2 for p in probes]))),
                mean_square_pull=float(np.mean([p["mean_square_pull"] for p in probes])),
            ),
        )
    return out


def read_cached_case(
    path: Path,
    case_name: str,
    profile: str,
    families: list[int],
    expected_meta: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Only reuse matching case checkpoints with verified schema, timing, metadata, and calibration audit."""
    try:
        part = json.loads(path.read_bytes())
        if part["schema_version"] != SCHEMA_VERSION or part["calibration_timing"] != CALIBRATION_TIMING:
            return None
        if part["case"] != case_name or part["profile"] != profile:
            return None
        meta = part["metadata"]
        if not isinstance(meta, dict) or set(meta) != set(expected_meta):
            return None
        for k, v in expected_meta.items():
            mv = meta[k]
            if isinstance(v, float):
                if not isinstance(mv, (int, float)) or not math.isclose(float(mv), v, rel_tol=0.0, abs_tol=1e-9):
                    return None
            elif mv != v:
                return None
        rows = part["rows"]
        if not isinstance(rows, list) or len(rows) != len(families):
            return None
        for family, row in zip(families, rows, strict=True):
            if row["case"] != case_name or row["profile"] != profile or row["family"] != family:
                return None
            scenarios = row["scenarios"]
            if not isinstance(scenarios, dict) or set(scenarios) != set(SCENARIOS):
                return None
            audit = row["pre_drift_calibration"]
            for key in ("none", "joint"):
                digest = audit[key]["hist_sha256"]
                shots = audit[key]["shots"]
                if not isinstance(digest, str) or len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
                    return None
                if type(shots) is not int or shots < REGISTER:
                    return None
            for sc_data in scenarios.values():
                arms = sc_data["arms"]
                if arms["archived/none"]["calibration"] != REGISTER or arms["archived/joint"]["calibration"] != REGISTER:
                    return None
                if (
                    arms["drift/none"]["calibration"] != audit["none"]["shots"]
                    or arms["drift/joint"]["calibration"] != audit["joint"]["shots"]
                    or arms["drift/oracle"]["calibration"] != audit["none"]["shots"]
                ):
                    return None
        return rows
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None


def write_cached_case(
    path: Path,
    case_name: str,
    profile: str,
    metadata: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    """Atomically persist a versioned, audited case checkpoint."""
    part = dict(
        schema_version=SCHEMA_VERSION,
        calibration_timing=CALIBRATION_TIMING,
        case=case_name,
        profile=profile,
        metadata=metadata,
        rows=rows,
    )
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        json.dump(part, tmp, sort_keys=True, separators=(",", ":"))
    Path(tmp.name).replace(path)


def _one(task: tuple[str, str, int]) -> dict[str, Any]:
    case_name, profile, fam = task
    return run_family(case_name, profile, fam)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=9920)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cases", nargs="+", help="subset of case:profile pairs (default: all 5)")
    ap.add_argument("--part-dir", type=Path, default=Path("/tmp/clifford_qc_correlated_parts_v2"))
    ap.add_argument("--output", type=Path, default=Path("benchmarks/correlated_combined.json"))
    args = ap.parse_args()

    args.part_dir.mkdir(parents=True, exist_ok=True)
    selected = (
        [tuple(item.split(":", 1)) for item in args.cases]
        if args.cases
        else list(ALL_CASES)
    )
    fams = list(range(args.start, args.start + args.count))
    t0 = time.monotonic()
    result: dict[str, Any] = dict(
        schema_version=SCHEMA_VERSION,
        calibration_timing=CALIBRATION_TIMING,
        total_shots=TOTAL_SHOTS,
        pilot_archived=PILOT_ARCHIVED,
        pilot_efficient=PILOT_EFFICIENT,
        drift_prior=drift.DRIFT,
        loss_prior=LOSS_PRIOR,
        condition="combined",
        families=fams,
        cases={},
    )
    for case_name, profile in selected:
        key_name = f"{case_name}__{profile}"
        pfile = args.part_dir / f"{key_name}.json"
        meta = build_case_spec(case_name)["metadata"]
        tc = time.monotonic()
        rows = read_cached_case(pfile, case_name, profile, fams, meta)
        cached = rows is not None
        if rows is None:
            tasks = [(case_name, profile, f) for f in fams]
            if args.jobs > 1:
                with ProcessPoolExecutor(args.jobs) as pool:
                    rows = list(pool.map(_one, tasks))
            else:
                rows = [_one(task) for task in tasks]
            write_cached_case(pfile, case_name, profile, meta, rows)
        summary = summarize_case(rows)
        c_rec = dict(
            case=case_name,
            profile=profile,
            metadata=meta,
            elapsed_s=round(time.monotonic() - tc, 1),
            summary=summary,
            rows=rows,
        )
        result["cases"][key_name] = c_rec
        tag = "cached" if cached else f"N={len(fams)}, {round(time.monotonic()-tc, 1)}s"
        print(f"=== {key_name} ({tag}) ===", flush=True)
        if cached:
            continue
        for sc in SCENARIOS:
            a = summary[sc]["arms"]
            p = summary[sc]["paired"]
            print(
                f"  {sc:24s} | arch/none={a['archived/none']['sampled_rmse']:.3f} "
                f"| arch/joint={a['archived/joint']['sampled_rmse']:.3f} "
                f"| drift/none={a['drift/none']['sampled_rmse']:.3f} "
                f"| drift/joint={a['drift/joint']['sampled_rmse']:.3f} "
                f"| oracle={a['drift/oracle']['sampled_rmse']:.3f} "
                f"| vs arch/j={p['drift/joint / archived/joint']['sampled_ratio']:.3f} "
                f"| vs drift/n={p['drift/joint / drift/none']['sampled_ratio']:.3f} "
                f"| cov(std/dr)={100*a['drift/joint']['cov_root_std']:4.1f}%/{100*a['drift/joint']['cov_root_drift']:4.1f}%",
                flush=True,
            )
    result["elapsed_s"] = round(time.monotonic() - t0, 1)
    args.output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"wrote {args.output} ({result['elapsed_s']}s)")


if __name__ == "__main__":
    main()
