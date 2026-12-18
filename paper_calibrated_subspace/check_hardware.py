"""Verify archived IBM Kingston BeH2 hardware epochs and generate manuscript tables.

Runs offline using only NumPy, SciPy, and repository modules (no Qiskit or
network dependency). Recomputes every calibration fit, 5-arm energy estimate,
calibration-propagated standard error, 2-depth probe ablation, drift diagnostic,
and 1Q-outlier sensitivity check directly from the archived q0-MSB bitstring
histograms in ``kingston_hardware.json.gz``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import build
from benchmarks.h2o_contrast_trials import Calibration, uniform
from benchmarks.h2o_gate_scores import GateFit, rescale
from benchmarks.h2o_pooled_design import digest as array_digest, estimate, walsh
from benchmarks.h2o_sector_split import restrictions
from benchmarks.h2o_spatial_refresh import locations
from benchmarks.mixed_channel import apply, bits
from benchmarks.run_mixed_channel import beryllium
from benchmarks.sector_pilot import blocks, directions
from clifford_qc.measurement.calibrated_readout import diagnose_product_calibration

ARCHIVE = HERE / "kingston_hardware.json.gz"
SUMMARY = HERE / "kingston_summary.csv"
MANIFEST = HERE / "beh2_settings.json"
N_QUBITS = 8
HF_BITSTRING = "11110000"
COV_THRESHOLD = 0.00052
Z95 = 1.959964


def _physical_location_hits(
    gates: list[tuple[str, tuple[int, ...]]],
    masks: np.ndarray,
    n: int = N_QUBITS,
) -> np.ndarray:
    """Count physical H and CZ exposures along backward-propagated Z parities."""
    z = np.array(masks, dtype=np.int64)
    x = np.zeros_like(z)
    sites = locations(n)
    out = np.zeros((len(z), len(sites)), dtype=np.int64)
    for name, qs in reversed(gates):
        loc = sites.index(tuple(sorted(qs)))
        a = 1 << (n - 1 - qs[0])
        if name == "CZ" and len(qs) == 2:
            b = 1 << (n - 1 - qs[1])
            out[:, loc] += ((x | z) & (a | b)) != 0
            z ^= ((x & a) != 0) * b ^ ((x & b) != 0) * a
        elif name in ("H", "S", "SDG") and len(qs) == 1:
            if name == "H":
                out[:, loc] += ((x | z) & a) != 0
                swap = (x ^ z) & a
                x ^= swap
                z ^= swap
            else:
                z ^= x & a
        else:
            raise ValueError(f"unsupported Clifford gate {name!r} on {qs}")
    return out


def pair_covariance_power(oa_patterns: np.ndarray, oa_hist: np.ndarray) -> dict[str, Any]:
    """How far the learner's covariance threshold sits from zero in sampling-error units.

    The statistic is the learner's own: the flip-bit covariance under the XOR law
    averaged over calibration inputs. Its standard error follows from the delta
    method with independent multinomial rows. Plug-in row frequencies cannot see
    unobserved double flips, so the error of a negative covariance can be
    understated. The learner only joins positive pairs, which are reported here.
    """
    m, n = oa_patterns.shape
    totals = oa_hist.sum(axis=1)
    labels = oa_patterns @ (1 << np.arange(n - 1, -1, -1))
    probs = oa_hist / totals[:, None]
    rows = np.take_along_axis(probs, np.arange(1 << n)[None, :] ^ labels[:, None], axis=1)
    xor_dist = rows.mean(axis=0)
    states = bits(n).astype(float)
    mu = xor_dist @ states
    cov = (states.T * xor_dist) @ states - np.outer(mu, mu)
    iu = np.triu_indices(n, 1)
    se = np.empty(len(iu[0]))
    for k, (i, j) in enumerate(zip(*iu)):
        grad = states[:, i] * states[:, j] - mu[i] * states[:, j] - mu[j] * states[:, i]
        mean = rows @ grad
        second = rows @ grad**2
        se[k] = np.sqrt(np.sum((second - mean**2) / totals) / m**2)
    c = cov[iu]
    z = c / se
    top = int(np.argmax(c))
    return {
        "calibration_shots": int(totals.sum()),
        "max_positive_cov": float(c[top]),
        "max_positive_cov_z": float(z[top]),
        "max_positive_z": float(z[c > 0].max()),
        "median_se": float(np.median(se)),
        "threshold_in_median_se": float(COV_THRESHOLD / np.median(se)),
    }


def _fit_oa(oa_patterns: np.ndarray, oa_hist: np.ndarray) -> dict[str, Any]:
    m, n = oa_patterns.shape
    totals = oa_hist.sum(axis=1)
    labels = oa_patterns @ (1 << np.arange(n - 1, -1, -1))
    probs = oa_hist / totals[:, None]
    xor_dist = np.take_along_axis(probs, np.arange(1 << n)[None, :] ^ labels[:, None], axis=1).mean(
        axis=0
    )
    states = bits(n)
    mu = xor_dist @ states
    cov = (states.T * xor_dist) @ states - np.outer(mu, mu)

    groups: list[set[int]] = [{q} for q in range(n)]
    edges: list[list[int]] = []
    for i, j in sorted(combinations(range(n), 2), key=lambda ij: -cov[ij]):
        if cov[i, j] <= COV_THRESHOLD:
            break
        u = next(g for g in groups if i in g)
        v = next(g for g in groups if j in g)
        if u != v and len(u | v) <= 3:
            u.update(v)
            groups.remove(v)
            edges.append([i, j])

    def fit_block(group: list[int]) -> tuple[list[int], np.ndarray]:
        w = 1 << np.arange(len(group) - 1, -1, -1)
        ix = oa_patterns[:, group] @ w
        iy = states[:, group] @ w
        basis = np.eye(1 << len(group))
        mat = (basis[ix].T @ (probs @ basis[iy])).T
        return group, mat / mat.sum(axis=0, keepdims=True)

    sites = [fit_block([q]) for q in range(n)]
    learned = [fit_block(sorted(g)) for g in sorted(groups, key=lambda s: min(s))]
    walsh_attenuation = walsh(xor_dist[None])[0]
    alpha = np.array([mat[1, 0] for _, mat in sites], dtype=float)
    beta = np.array([mat[0, 1] for _, mat in sites], dtype=float)
    det = 1.0 - alpha - beta
    n0 = np.array([int(totals[oa_patterns[:, q] == 0].sum()) for q in range(n)], dtype=float)
    n1 = np.array([int(totals[oa_patterns[:, q] == 1].sum()) for q in range(n)], dtype=float)
    pvar = np.r_[
        np.maximum(alpha * (1.0 - alpha), 0.25 / (n0 + 1.0)) / n0,
        np.maximum(beta * (1.0 - beta), 0.25 / (n1 + 1.0)) / n1,
    ]
    cal = Calibration(
        SimpleNamespace(n=n, alpha=alpha, beta=beta, determinants=det, parameter_variance=pvar)
    )
    return {
        "sites": sites,
        "learned": learned,
        "groups": [g for g, _ in learned],
        "edges": edges,
        "max_pair_covariance": float(np.max(np.abs(cov[np.triu_indices(n, 1)]))),
        "walsh_attenuation": walsh_attenuation,
        "cal": cal,
        "alpha": alpha,
        "beta": beta,
        "determinants": det,
    }


def fit_probes(
    cal_info: dict[str, Any],
    probe_hist: np.ndarray,
    depth_1q: int,
    depth_2q: int,
    *,
    depth_2q_short: int | None = None,
    extra_1q_long: float = 2.0,
    extra_1q_short: float | None = None,
    probe_2q_target: str = "even",
    probe_model: str = "auto",
    median_q1: bool = False,
) -> dict[str, Any]:
    """Fit 1-depth (4-row) or 2-depth (6-row) spatial probes with exact Jacobians."""
    n = N_QUBITS
    has_short = probe_hist.shape[0] == 6
    model = ("eff1" if has_short else "single") if probe_model == "auto" else probe_model
    totals = probe_hist.sum(axis=1)
    states = bits(n)
    p1 = (probe_hist / totals[:, None]) @ states
    det = cal_info["determinants"]
    pvar_ro = cal_info["cal"].cal.parameter_variance

    err_1q_0 = p1[0]
    err_1q_1 = 1.0 - p1[1]
    c_1q = 1.0 - err_1q_0 - err_1q_1

    tgt = np.arange(0 if probe_2q_target == "even" else 1, n, 2)
    err_2q_0 = p1[2, tgt]
    err_2q_1 = 1.0 - p1[3, tgt]
    c_2q = 1.0 - err_2q_0 - err_2q_1

    raw_log_1q = np.log(det / c_1q) / depth_1q
    log_1q = np.maximum(raw_log_1q, 0.0)
    if median_q1:
        # Local derivative of the order statistic on the observed, untied branch.
        donors = np.delete(np.arange(n), 1)
        donor = donors[np.argsort(log_1q[donors])[len(donors) // 2]]
        if np.count_nonzero(log_1q[donors] == log_1q[donor]) != 1:
            raise ValueError("ambiguous derivative at a tied median")
        log_1q[1] = log_1q[donor]
    L_long = np.log(det[tgt] / c_2q) - extra_1q_long * log_1q[tgt]
    single_log_2q = L_long / depth_2q

    c_2q_short: np.ndarray | None = None
    slope_log_2q: np.ndarray | None = None
    boundary_log_2q: np.ndarray | None = None
    eff1_log_2q: np.ndarray | None = None
    e_short = float(extra_1q_short if extra_1q_short is not None else 2.0)

    if has_short:
        assert depth_2q_short is not None
        err_s_0 = p1[4, tgt]
        err_s_1 = 1.0 - p1[5, tgt]
        c_2q_short = 1.0 - err_s_0 - err_s_1
        L_short = np.log(det[tgt] / c_2q_short) - e_short * log_1q[tgt]
        dd = float(depth_2q - depth_2q_short)
        slope_log_2q = (L_long - L_short) / dd
        boundary_log_2q = (depth_2q * L_short - depth_2q_short * L_long) / dd
        eff1_log_2q = boundary_log_2q + slope_log_2q

    if model == "single":
        w_short, w_long, raw_log_2q = 0.0, 1.0 / depth_2q, single_log_2q
    elif model == "slope":
        assert depth_2q_short is not None and slope_log_2q is not None
        dd = float(depth_2q - depth_2q_short)
        w_short, w_long, raw_log_2q = -1.0 / dd, 1.0 / dd, slope_log_2q
    else:
        assert depth_2q_short is not None and eff1_log_2q is not None
        dd = float(depth_2q - depth_2q_short)
        w_short = float(depth_2q - 1) / dd
        w_long = -float(depth_2q_short - 1) / dd
        raw_log_2q = eff1_log_2q

    log_2q = np.maximum(raw_log_2q, 0.0)
    log_inv = np.r_[log_1q, log_2q]

    n0_1q, n1_1q, n0_2q, n1_2q = [float(x) for x in totals[:4]]
    var_parts = [
        np.column_stack(
            (
                np.maximum(err_1q_0 * (1.0 - err_1q_0), 0.25 / (n0_1q + 1.0)) / n0_1q,
                np.maximum(err_1q_1 * (1.0 - err_1q_1), 0.25 / (n1_1q + 1.0)) / n1_1q,
            )
        ).ravel(),
        np.column_stack(
            (
                np.maximum(err_2q_0 * (1.0 - err_2q_0), 0.25 / (n0_2q + 1.0)) / n0_2q,
                np.maximum(err_2q_1 * (1.0 - err_2q_1), 0.25 / (n1_2q + 1.0)) / n1_2q,
            )
        ).ravel(),
    ]
    if has_short:
        n0_s, n1_s = float(totals[4]), float(totals[5])
        var_parts.append(
            np.column_stack(
                (
                    np.maximum(err_s_0 * (1.0 - err_s_0), 0.25 / (n0_s + 1.0)) / n0_s,
                    np.maximum(err_s_1 * (1.0 - err_s_1), 0.25 / (n1_s + 1.0)) / n1_s,
                )
            ).ravel()
        )
    probe_vars = np.concatenate(var_parts)
    all_vars = np.r_[pvar_ro, probe_vars]
    jac = np.zeros((n + n // 2, len(all_vars)))
    for q in range(n):
        if raw_log_1q[q] > 0.0:
            jac[q, [q, q + n]] = -1.0 / (depth_1q * det[q])
            jac[q, 2 * n + 2 * q : 2 * n + 2 * q + 2] = 1.0 / (depth_1q * c_1q[q])
    if median_q1:
        jac[1] = jac[donor]
    for k, q in enumerate(tgt):
        row_idx = n + k
        if raw_log_2q[k] > 0.0:
            jac[row_idx, [q, q + n]] = -(w_short + w_long) / det[q]
            jac[row_idx, 2 * n + 2 * n + 2 * k : 2 * n + 2 * n + 2 * k + 2] = w_long / c_2q[k]
            if has_short and c_2q_short is not None and w_short != 0.0:
                short_off = 2 * n + 2 * n + n + 2 * k
                jac[row_idx, short_off : short_off + 2] = w_short / c_2q_short[k]
            jac[row_idx] -= (w_short * e_short + w_long * extra_1q_long) * jac[q]

    early_log = np.array([float(np.mean(log_1q)), float(np.mean(log_2q))], dtype=float)
    if not has_short:
        early_var = np.r_[
            pvar_ro,
            np.array(
                [
                    float(np.mean(probe_vars[0 : 2 * n : 2])) / n,
                    float(np.mean(probe_vars[1 : 2 * n : 2])) / n,
                    float(np.mean(probe_vars[2 * n :: 2])) / (n // 2),
                    float(np.mean(probe_vars[2 * n + 1 :: 2])) / (n // 2),
                ]
            ),
        ]
        early_jac = np.zeros((2, 2 * n + 4))
        early_jac[0, : 2 * n] = jac[:n, : 2 * n].mean(axis=0)
        early_jac[0, 2 * n : 2 * n + 2] = float(np.mean(1.0 / (depth_1q * c_1q)))
        early_jac[1, : 2 * n] = jac[n:, : 2 * n].mean(axis=0)
        early_jac[1, 2 * n + 2 : 2 * n + 4] = float(np.mean(1.0 / (depth_2q * c_2q)))
    else:
        mean_j2_probe = jac[n:, 2 * n :].mean(axis=0)
        var_2q_probe = float(np.sum((mean_j2_probe**2) * probe_vars))
        early_var = np.r_[
            pvar_ro,
            np.array(
                [
                    float(np.mean(probe_vars[0 : 2 * n : 2])) / n,
                    float(np.mean(probe_vars[1 : 2 * n : 2])) / n,
                    0.5 * var_2q_probe,
                    0.5 * var_2q_probe,
                ]
            ),
        ]
        early_jac = np.zeros((2, 2 * n + 4))
        early_jac[0, : 2 * n] = jac[:n, : 2 * n].mean(axis=0)
        early_jac[0, 2 * n : 2 * n + 2] = float(np.mean(1.0 / (depth_1q * c_1q)))
        early_jac[1, : 2 * n] = jac[n:, : 2 * n].mean(axis=0)
        early_jac[1, 2 * n + 2 : 2 * n + 4] = 1.0

    return {
        "spatial_fit": GateFit(log_inv, jac, all_vars),
        "early_fit": GateFit(early_log, early_jac, early_var),
        "contrast_1q": c_1q,
        "contrast_2q": c_2q,
        "contrast_2q_short": c_2q_short,
        "single_log_2q": single_log_2q,
        "slope_log_2q": slope_log_2q,
        "boundary_log_2q": boundary_log_2q,
        "eff1_log_2q": eff1_log_2q,
        "clipped_log_inverse": log_inv,
    }


def _local_view(x: np.ndarray, group: list[int], n: int) -> np.ndarray:
    axes = [0] + [q + 1 for q in range(n) if q not in group] + [q + 1 for q in group]
    return x.reshape((len(x),) + (2,) * n).transpose(axes).reshape(-1, 1 << len(group))


def _lift_oa(partials: list[tuple[list[int], np.ndarray]], oa_patterns: np.ndarray) -> np.ndarray:
    m, n = oa_patterns.shape
    states = bits(n)
    grad = np.zeros((m, 1 << n), dtype=float)
    for group, deriv in partials:
        w = 1 << np.arange(len(group) - 1, -1, -1)
        ix = oa_patterns[:, group] @ w
        iy = states[:, group] @ w
        grad += deriv[iy[None, :], ix[:, None]] * (len(deriv) / m)
    return grad


def _register_var(oa_hist: np.ndarray, grad: np.ndarray) -> float:
    sizes = oa_hist.sum(axis=1)
    p = oa_hist / sizes[:, None]
    z = grad - np.einsum("ij,ij->i", p, grad)[:, None]
    return float((np.einsum("ij,ij,ij->i", z, z, p) / sizes).sum())


def score_arm(
    arm_name: str,
    bank: Any,
    endpoint_hist: np.ndarray,
    weights: list[np.ndarray],
    const: np.ndarray,
    shift: float,
    selected_energy: float,
    loc: list[np.ndarray],
    oa_patterns: np.ndarray,
    oa_hist: np.ndarray,
    cal_info: dict[str, Any],
    sfit: GateFit,
) -> dict[str, Any]:
    n = bank.n
    use_gates = arm_name not in ("raw", "no_gate")
    is_trex = arm_name == "trex"
    blocks_used = (
        cal_info["sites"]
        if arm_name == "product"
        else (cal_info["learned"] if arm_name in ("learned", "no_gate") else None)
    )
    scaled = rescale(weights, loc, sfit.log_inverse) if use_gates else weights
    if arm_name == "raw":
        tables = bank.score_tables(scaled)
    elif is_trex:
        atten = cal_info["walsh_attenuation"]
        tables = bank.score_tables(scaled, lambda x: walsh(x / atten))
    else:
        assert blocks_used is not None
        tables = [apply(t, blocks_used, inverse=True) for t in bank.score_tables(scaled)]

    (r, d), cov = estimate(endpoint_hist, tables, const)
    assert np.isfinite([r, d]).all() and d > 0.05
    energy_ha = float(shift + r / d)
    grad_ratio = np.array([1.0 / d, -r / (d * d)])
    shot_var = float(max(0.0, grad_ratio @ cov.sum(axis=2) @ grad_ratio))

    reg_var, probe_var = 0.0, 0.0
    if arm_name != "raw":
        p_end = endpoint_hist / endpoint_hist.sum(axis=1)[:, None]
        g_idx = np.repeat(np.arange(len(bank.masks)), bank.sizes)
        masks_flat = np.concatenate(bank.masks)
        signs_flat = np.concatenate(bank.sign)
        loc_flat = np.vstack(loc)
        w_eff = (np.vstack(scaled) @ grad_ratio) * signs_flat
        if is_trex:
            atten = cal_info["walsh_attenuation"]
            means = walsh(p_end) / atten
            moments_flat = means[g_idx, masks_flat] * w_eff
            dalpha = -np.bincount(masks_flat, weights=moments_flat, minlength=len(atten)) / atten
            labels = oa_patterns @ (1 << np.arange(n - 1, -1, -1))
            oa_grad = walsh(dalpha[None])[0, labels[:, None] ^ np.arange(1 << n)] / len(oa_patterns)
        else:
            assert blocks_used is not None
            score_mat = tables[0] * grad_ratio[0] + tables[1] * grad_ratio[1]
            inv_id = apply(np.eye(1 << n), blocks_used, inverse=True)
            cal_walsh = walsh(p_end @ inv_id.T)
            moments_flat = cal_walsh[g_idx, masks_flat] * w_eff
            partials = []
            for group, mat in blocks_used:
                u = _local_view(p_end, group, n)
                v = _local_view(score_mat, group, n)
                partials.append((group, -(v.T @ u) @ np.linalg.inv(mat).T))
            oa_grad = _lift_oa(partials, oa_patterns)

        if use_gates:
            sens = (moments_flat @ loc_flat) @ sfit.gradient
            gate_mats = [([q], np.array([[0.0, sens[n + q]], [sens[q], 0.0]])) for q in range(n)]
            oa_grad = oa_grad + _lift_oa(gate_mats, oa_patterns)
            probe_var = float(np.sum((sens[2 * n :] ** 2) * sfit.variances[2 * n :]))
        reg_var = _register_var(oa_hist, oa_grad)

    shot_se = 1000.0 * math.sqrt(shot_var)
    reg_se = 1000.0 * math.sqrt(max(0.0, reg_var))
    probe_se = 1000.0 * math.sqrt(max(0.0, probe_var))
    total_se = 1000.0 * math.sqrt(max(0.0, shot_var + reg_var + probe_var))
    err_root = 1000.0 * (energy_ha - bank.root)
    err_sel = 1000.0 * (energy_ha - selected_energy)
    return {
        "arm": arm_name,
        "err_root_mha": err_root,
        "err_sel_mha": err_sel,
        "shot_se_mha": shot_se,
        "reg_se_mha": reg_se,
        "probe_se_mha": probe_se,
        "cal_se_mha": math.hypot(reg_se, probe_se),
        "total_se_mha": total_se,
        "denominator": float(d),
        "covers_root_95": abs(err_root) <= Z95 * total_se,
        "covers_sel_95": abs(err_sel) <= Z95 * total_se,
    }


def _row_to_msb_dict(row: np.ndarray) -> dict[str, int]:
    return {format(i, "08b"): int(v) for i, v in enumerate(row) if int(v) > 0}


def mask_diagnostic(bank, hist, masks, shots_per_mask, weights, loc, fit, cal, const):
    """Between-mask SD of the linearized ratio under ideal HF and fitted product readout.

    Only setting totals survived collection. This is a model sensitivity, not
    a cluster SE or a variance to add directly to the pooled estimate.
    """
    settings = np.array([m["setting"] for m in masks])
    labels = np.array([m["mask_msb"] for m in masks])
    assert 0 <= labels.min() and labels.max() < 1 << bank.n
    counts = np.bincount(settings, minlength=len(hist))
    np.testing.assert_array_equal(counts * shots_per_mask, hist.sum(1))
    assert counts.min() > 0
    w = rescale(weights, loc, fit.log_inverse)
    tables = bank.score_tables(w, lambda x: walsh(x / cal["walsh_attenuation"]))
    (r, d), _ = estimate(hist, tables, const)
    scores = 1000 * (tables[0] / d - tables[1] * r / d**2)
    # Each row is a different mask, applied before readout and undone on output.
    states = np.arange(1 << bank.n)
    ix = states[:, None] ^ states[None, :]
    means = np.array(
        [
            (apply(p[ix], cal["sites"]) * score[ix]).sum(axis=1)
            for p, score in zip(bank.probs, scores, strict=True)
        ]
    )
    return float(np.sqrt(np.sum(means.var(axis=1) / counts)))


def verify_epoch(
    rec: dict[str, Any], bank: Any, loc: list[np.ndarray], sector: Any
) -> dict[str, Any]:
    """Independently re-verify digests, zero-SWAP audits, and all 5 arms of one epoch."""
    raw = rec["raw_data"]
    cfg = rec["config"]
    assert rec["transpilation_audit"]["zero_swap_verified"] is True
    audit = rec["transpilation_audit"]
    assert len(audit["settings"]) == 32
    for a in audit["settings"] + audit["probes"]:
        assert a["swap_count"] == 0 and a["isa_cz"] == a["logical_cz"]
    assert sum(a["isa_cz"] for a in audit["settings"]) == 36
    oa_pat = np.asarray(raw["oa32_patterns"], dtype=np.int64)
    oa_hist = np.asarray(raw["oa32_hist"], dtype=np.int64)
    probe_hist = np.asarray(raw["probe_hist"], dtype=np.int64)
    pilot_hist = np.asarray(raw["pilot_hist"], dtype=np.int64)
    end_hist = np.asarray(raw["endpoint_hist"], dtype=np.int64)
    trex_hist = np.asarray(raw["trex_hist"], dtype=np.int64)

    for key, arr in (
        ("oa32_hist_sha256", oa_hist),
        ("probe_hist_sha256", probe_hist),
        ("pilot_hist_sha256", pilot_hist),
        ("endpoint_hist_sha256", end_hist),
        ("trex_hist_sha256", trex_hist),
    ):
        assert array_digest(arr) == raw[key], f"digest mismatch on {key}"

    totals = [int(h.sum()) for h in (oa_hist, probe_hist, pilot_hist, end_hist, trex_hist)]
    assert totals == [x["total_shots"] for x in rec["usage_summary"]["stages"]]
    assert sum(totals) == rec["usage_summary"]["total_shots"]
    np.testing.assert_array_equal(oa_pat, bits(5) @ bits(5)[16:24].T % 2)
    # Verify HF endianness peak on setting 1
    hf_idx = int(HF_BITSTRING, 2)
    assert int(np.argmax(pilot_hist[1])) == hf_idx and int(np.argmax(end_hist[1])) == hf_idx
    assert diagnose_product_calibration(
        _row_to_msb_dict(oa_hist[0]), _row_to_msb_dict(oa_hist[16]), delta=0.05
    )["compatible"]

    cal_info = _fit_oa(oa_pat, oa_hist)
    assert cal_info["groups"] == [[q] for q in range(N_QUBITS)]
    probe_info = fit_probes(
        cal_info,
        probe_hist,
        int(cfg["probe_depth_1q"]),
        int(cfg["probe_depth_2q"]),
        depth_2q_short=cfg.get("probe_depth_2q_short"),
        extra_1q_long=float(cfg.get("extra_1q_per_2q_probe", 2.0)),
        extra_1q_short=cfg.get("extra_1q_per_2q_short"),
        probe_2q_target=str(cfg.get("probe_2q_target", "even")),
        probe_model=str(cfg.get("probe_model", "auto")),
    )

    v, shift = directions(bank, pilot_hist, cal_info["cal"], sector)[-1]
    selected_energy = float(bank.exact(v))
    target, const = bank.target(v, shift)
    _, (weights, _), plan_rec = build(
        bank,
        sector,
        pilot_hist,
        cal_info["cal"],
        probe_info["early_fit"],
        loc,
        target,
        const,
        uniform(int(cfg["endpoint_target_shots"]), len(loc)),
        sectors=blocks(bank.n)[:1],
    )
    assert plan_rec["max_matrix_error"] < 1e-8

    arms: dict[str, dict[str, Any]] = {}
    for arm_name in ("raw", "no_gate", "product", "learned", "trex"):
        h = trex_hist if arm_name == "trex" else end_hist
        row = score_arm(
            arm_name,
            bank,
            h,
            weights,
            const,
            shift,
            selected_energy,
            loc,
            oa_pat,
            oa_hist,
            cal_info,
            probe_info["spatial_fit"],
        )
        stored = rec["scoring"]["arms"][arm_name]
        # Cross-CPU OpenBLAS kernels shift directions()/build() weights by ~2e-8 mHa.
        np.testing.assert_allclose(
            row["err_root_mha"], stored["error_vs_bank_root_mha"], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            row["err_sel_mha"], stored["error_vs_selected_mha"], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(row["shot_se_mha"], stored["shot_se_mha"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            row["reg_se_mha"], stored["register_cal_se_mha"], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            row["probe_se_mha"], stored["probe_cal_se_mha"], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(row["total_se_mha"], stored["total_se_mha"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(row["denominator"], stored["denominator"], atol=1e-7, rtol=0)
        assert row["covers_root_95"] == stored["covers_bank_root_95"]
        assert row["covers_sel_95"] == stored["covers_selected_95"]
        arms[arm_name] = row

    # Pilot-on-endpoint-weights drift diagnostic
    pilot_nogate = score_arm(
        "no_gate",
        bank,
        pilot_hist,
        weights,
        const,
        shift,
        selected_energy,
        loc,
        oa_pat,
        oa_hist,
        cal_info,
        probe_info["spatial_fit"],
    )
    pilot_prod = score_arm(
        "product",
        bank,
        pilot_hist,
        weights,
        const,
        shift,
        selected_energy,
        loc,
        oa_pat,
        oa_hist,
        cal_info,
        probe_info["spatial_fit"],
    )

    out: dict[str, Any] = {
        "layout": rec["backend_snapshot"]["layout"],
        "total_shots": int(rec["usage_summary"]["total_shots"]),
        "actual_ru": float(rec["usage_summary"]["actual_ru"]),
        "selection_err_mha": 1000.0 * (selected_energy - float(bank.root)),
        "hf_pilot": float(pilot_hist[1, hf_idx] / pilot_hist[1].sum()),
        "hf_endpoint": float(end_hist[1, hf_idx] / end_hist[1].sum()),
        "hf_trex": float(trex_hist[1, hf_idx] / trex_hist[1].sum()),
        "max_pair_cov": cal_info["max_pair_covariance"],
        "learner_power": pair_covariance_power(oa_pat, oa_hist.astype(float)),
        "cal_info": cal_info,
        "probe_info": probe_info,
        "arms": arms,
        "pilot_nogate_sel_mha": pilot_nogate["err_sel_mha"],
        "pilot_prod_sel_mha": pilot_prod["err_sel_mha"],
    }

    def mask_sd(fit):
        return mask_diagnostic(
            bank, trex_hist, raw["trex_masks"], cfg["shot_chunk"] // cfg["trex_masks_per_chunk"],
            weights, loc, fit, cal_info, const,
        )

    out["mask_sd_mha"] = mask_sd(probe_info["spatial_fit"])
    # 2-depth ablation + q1 coherent 1Q-probe sensitivity check (when 6-row probes exist)
    if probe_hist.shape[0] == 6:
        ablation: dict[str, dict[str, Any]] = {}
        e_long = float(cfg["extra_1q_per_2q_probe"])
        e_short = float(cfg["extra_1q_per_2q_short"])
        for tag, use_med_q1 in (("measured", False), ("q1_median", True)):
            for m_name in ("single", "slope", "eff1"):
                pi = fit_probes(
                    cal_info,
                    probe_hist,
                    int(cfg["probe_depth_1q"]),
                    int(cfg["probe_depth_2q"]),
                    depth_2q_short=int(cfg["probe_depth_2q_short"]),
                    extra_1q_long=e_long,
                    extra_1q_short=e_short,
                    probe_2q_target=str(cfg["probe_2q_target"]),
                    probe_model=m_name,
                    median_q1=use_med_q1,
                )
                sfit = pi["spatial_fit"]
                key = f"{tag}:{m_name}"
                # The main table also reports learned readout under the single-depth fit.
                arm_names = ("product", "trex")
                if key == "measured:single":
                    arm_names = ("product", "learned", "trex")
                    out["single_mask_sd_mha"] = mask_sd(sfit)
                ablation[key] = {
                    arm: score_arm(
                        arm, bank, trex_hist if arm == "trex" else end_hist, weights, const,
                        shift, selected_energy, loc, oa_pat, oa_hist, cal_info, sfit,
                    )
                    for arm in arm_names
                }
        out["ablation"] = ablation
    return out


def check_probe_jacobians() -> None:
    """Central finite-difference check of the 48-parameter 2-depth probe Jacobian."""
    oa_pat = ((bits(5) @ bits(5)[16:24].T) % 2).astype(np.int64)
    states = bits(8)
    alpha = np.linspace(0.004, 0.011, 8)
    beta = np.linspace(0.006, 0.014, 8)
    oa_hist = np.zeros((32, 256), dtype=np.int64)
    for i, pat in enumerate(oa_pat):
        p = np.ones(256)
        for q in range(8):
            flip = alpha[q] if pat[q] == 0 else beta[q]
            p *= np.where(states[:, q] == (1 - pat[q]), flip, 1.0 - flip)
        oa_hist[i] = np.round(p * 100000).astype(np.int64)
    cal = _fit_oa(oa_pat, oa_hist)
    p1 = np.array(
        [
            np.linspace(0.03, 0.05, 8),
            1.0 - np.linspace(0.035, 0.055, 8),
            np.linspace(0.10, 0.14, 8),
            1.0 - np.linspace(0.11, 0.15, 8),
            np.linspace(0.025, 0.035, 8),
            1.0 - np.linspace(0.028, 0.038, 8),
        ]
    )

    def make_h(m: np.ndarray) -> np.ndarray:
        h = np.zeros((6, 256), dtype=float)
        for r in range(6):
            p = np.ones(256)
            for q in range(8):
                p *= np.where(states[:, q] == 1, m[r, q], 1.0 - m[r, q])
            h[r] = p * 100000.0
        return h

    h0 = make_h(p1)
    eps = 1e-6
    for model, median in ((m, flag) for m in ("single", "slope", "eff1") for flag in (False, True)):
        base = fit_probes(
            cal,
            h0,
            128,
            64,
            depth_2q_short=2,
            extra_1q_long=34.5,
            extra_1q_short=3.59375,
            median_q1=median,
            probe_2q_target="odd",
            probe_model=model,
        )
        jac = base["spatial_fit"].gradient
        assert jac.shape == (12, 48)
        for q in range(8):
            for is_beta in (0, 1):
                vals = []
                for sgn in (+1, -1):
                    ci = dict(cal, determinants=cal["determinants"].copy())
                    ci["determinants"][q] -= sgn * eps
                    vals.append(
                        fit_probes(
                            ci,
                            h0,
                            128,
                            64,
                            depth_2q_short=2,
                            extra_1q_long=34.5,
                            extra_1q_short=3.59375,
                            median_q1=median,
                            probe_2q_target="odd",
                            probe_model=model,
                        )["spatial_fit"].log_inverse
                    )
                np.testing.assert_allclose(
                    (vals[0] - vals[1]) / (2 * eps), jac[:, q + 8 * is_beta], atol=1e-9, rtol=0
                )
        for blk, rbase, qs in ((0, 0, range(8)), (1, 2, (1, 3, 5, 7)), (2, 4, (1, 3, 5, 7))):
            off = 16 if blk == 0 else (32 if blk == 1 else 40)
            for k, q in enumerate(qs):
                for kind in (0, 1):
                    vals = []
                    for sgn in (+1, -1):
                        m = p1.copy()
                        m[rbase + kind, q] += sgn * eps * (1 if kind == 0 else -1)
                        vals.append(
                            fit_probes(
                                cal,
                                make_h(m),
                                128,
                                64,
                                depth_2q_short=2,
                                extra_1q_long=34.5,
                                extra_1q_short=3.59375,
                                median_q1=median,
                                probe_2q_target="odd",
                                probe_model=model,
                            )["spatial_fit"].log_inverse
                        )
                    np.testing.assert_allclose(
                        (vals[0] - vals[1]) / (2 * eps),
                        jac[:, off + 2 * k + kind],
                        atol=1e-9,
                        rtol=0,
                    )


def render_learner(ep1: dict[str, Any], ep2: dict[str, Any]) -> str:
    """Learner detection power on each calibration register (positive pairs only)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    keys = ["calibration_shots", "max_positive_cov", "max_positive_cov_z", "max_positive_z",
            "median_se", "threshold_in_median_se"]
    w.writerow(["epoch", *keys])
    for name, data in (("epoch1", ep1), ("epoch2", ep2)):
        v = data["learner_power"]
        w.writerow([name, v["calibration_shots"], *(f"{v[k]:.6g}" for k in keys[1:])])
    return buf.getvalue()


def render_outputs(ep1: dict[str, Any], ep2: dict[str, Any]) -> tuple[str, str, str]:
    """Generate deterministic CSV summary and LaTeX table fragments."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        [
            "epoch",
            "layout_mode",
            "fit",
            "arm",
            "err_root_mha",
            "err_sel_mha",
            "shot_se_mha",
            "cal_se_mha",
            "total_se_mha",
            "denominator",
            "covers_root_95",
            "covers_sel_95",
            "se_scope",
            "model_mask_sd_mha",
        ]
    )
    # Raw and no-gate scores do not depend on a gate fit. Emit each only once.
    single = {**ep2["arms"], **ep2["ablation"]["measured:single"]}
    baseline = ("raw", "no_gate")
    corrected = ("product", "learned", "trex")
    for ep_name, mode, fit_label, scores, arms, mask_sd in (
        ("epoch1", "adjacent", "none", ep1["arms"], baseline, None),
        ("epoch1", "adjacent", "single_depth", ep1["arms"], corrected, ep1["mask_sd_mha"]),
        ("epoch2", "disjoint", "none", ep2["arms"], baseline, None),
        ("epoch2", "disjoint", "single_depth", single, corrected, ep2["single_mask_sd_mha"]),
        ("epoch2", "disjoint", "depth_one", ep2["arms"], corrected, ep2["mask_sd_mha"]),
    ):
        for arm in arms:
            r = scores[arm]
            w.writerow(
                [
                    ep_name,
                    mode,
                    fit_label,
                    arm,
                    f"{r['err_root_mha']:.6f}",
                    f"{r['err_sel_mha']:.6f}",
                    f"{r['shot_se_mha']:.6f}",
                    f"{r['cal_se_mha']:.6f}",
                    f"{r['total_se_mha']:.6f}",
                    f"{r['denominator']:.6f}",
                    int(r["covers_root_95"]),
                    int(r["covers_sel_95"]),
                    "fixed_randomizations",
                    f"{mask_sd:.6f}" if arm == "trex" else "",
                ]
            )

    arm_labels = {
        "raw": "Raw",
        "no_gate": "No gate",
        "product": "Product / learned",
        "trex": "Randomized (TREX)",
    }
    rows_tex = []
    for idx, (ep_lbl, data) in enumerate(
        (("Epoch 1 (adjacent)", ep1), ("Epoch 2 (disjoint)", ep2))
    ):
        shared = data["arms"] if idx == 0 else single
        rows = [(ep_lbl, "raw", shared), ("", "no_gate", shared),
                ("Single depth", "product", shared), ("", "trex", shared)]
        if idx == 1:
            rows.extend([("Depth one", "product", data["arms"]), ("", "trex", data["arms"])])
        for lead, arm, fit in rows:
            r = fit[arm]
            cov = "Yes" if r["covers_root_95"] else "No"
            rows_tex.append(
                f"{lead} & {arm_labels[arm]} & "
                f"${r['err_root_mha']:+.3f}$ & ${r['err_sel_mha']:+.3f}$ & "
                f"{r['shot_se_mha']:.3f} & {r['cal_se_mha']:.3f} & "
                f"{r['total_se_mha']:.3f} & {r['denominator']:.3f} & {cov}\\\\"
            )
        if idx == 0:
            rows_tex.append(r"\addlinespace")
    rows_tex.append(r"\bottomrule")

    ab = ep2["ablation"]
    model_labels = {
        "single": r"Single-depth ($d=64$)",
        "slope": r"Two-depth slope ($d=2,64$)",
        "eff1": r"Two-depth depth-1 ($\lambda_{\rm bnd}+\lambda_{\rm slope}$)",
    }
    ab_tex = []
    for m_name in ("single", "slope", "eff1"):
        mp = ab[f"measured:{m_name}"]["product"]
        mt = ab[f"measured:{m_name}"]["trex"]
        sp = ab[f"q1_median:{m_name}"]["product"]
        st = ab[f"q1_median:{m_name}"]["trex"]
        ab_tex.append(
            f"{model_labels[m_name]} & "
            f"${mp['err_root_mha']:+.3f}\\pm{mp['total_se_mha']:.3f}$ & "
            f"${mt['err_root_mha']:+.3f}\\pm{mt['total_se_mha']:.3f}$ & "
            f"${sp['err_root_mha']:+.3f}\\pm{sp['total_se_mha']:.3f}$ & "
            f"${st['err_root_mha']:+.3f}\\pm{st['total_se_mha']:.3f}$\\\\"
        )
    ab_tex.append(r"\bottomrule")
    return buf.getvalue(), "\n".join(rows_tex) + "\n", "\n".join(ab_tex) + "\n"


def reconcile_usage(bundle):
    """Distinguish the recorded account total from attributable job usage."""
    account = bundle["account_usage_summary"]
    jobs = [bundle["smoke"]["stage"], bundle["epoch1_untwirled_probes"]["meta"]]
    for key in ("epoch1_adjacent", "epoch2_disjoint"):
        usage = bundle[key]["usage_summary"]
        stages = usage["stages"]
        assert math.isclose(sum(s["actual_ru"] for s in stages), usage["actual_ru"])
        assert sum(s["actual_seconds"] for s in stages) == usage["actual_qpu_seconds"]
        jobs.extend(stages)
    ids = [j for s in jobs for j in s["job_ids"]]
    assert len(ids) == len(set(ids)) == 14
    assert all(s["backend_name"] == bundle["backend"] for s in jobs)
    assert all(s["shots_per_circuit"] * s["n_circuits"] == s["total_shots"] for s in jobs)
    # The early smoke receipt still read zero. Use the separately recorded final value.
    ru = account["smoke_finalized_ru"] + sum(s["actual_ru"] for s in jobs[1:])
    seconds = account["smoke_finalized_seconds"] + sum(s["actual_seconds"] for s in jobs[1:])
    return dict(
        jobs=len(ids),
        shots=sum(s["total_shots"] for s in jobs),
        attributed_ru=round(ru, 6),
        seconds=seconds,
        unattributed_ru=round(account["total_consumed_ru"] - ru, 6),
        unattributed_seconds=account["total_consumed_seconds"] - seconds,
    )


def assemble(work_root: Path) -> None:
    """Package live ibm_kingston provenance into kingston_hardware.json.gz."""
    smoke = json.loads((work_root / "beh2_smoke_kingston" / "smoke_record.json").read_text())
    ep1 = json.loads((work_root / "beh2_kingston_epoch1_adjacent" / "run_record.json").read_text())
    untw = json.loads(
        (
            work_root
            / "beh2_kingston_epoch1_adjacent"
            / "raw_stage2_probes_untwirled_coherent.json"
        ).read_text()
    )
    ep2 = json.loads((work_root / "beh2_kingston_epoch2_disjoint" / "run_record.json").read_text())
    # Account-level and finalized smoke receipts are external observations.
    # Never infer them by summing the (partly provisional) stage metadata.
    receipt = json.loads((work_root / "kingston_account.json").read_text())
    bundle = {
        "schema": "clifford_qc.kingston_hardware.v1",
        "backend": "ibm_kingston",
        "date_utc": "2026-12-17",
        "account_usage_summary": {
            "smoke_finalized_ru": float(receipt["smoke_finalized_ru"]),
            "smoke_finalized_seconds": float(receipt["smoke_finalized_seconds"]),
            "untwirled_probe_ru": float(untw["meta"]["actual_ru"]),
            "epoch1_ru": float(ep1["usage_summary"]["actual_ru"]),
            "epoch2_ru": float(ep2["usage_summary"]["actual_ru"]),
            "total_consumed_ru": float(receipt["total_consumed_ru"]),
            "total_consumed_seconds": float(receipt["total_consumed_seconds"]),
        },
        "smoke": smoke,
        "epoch1_untwirled_probes": untw,
        "epoch1_adjacent": ep1,
        "epoch2_disjoint": ep2,
    }
    reconcile_usage(bundle)
    raw = json.dumps(bundle, allow_nan=False, separators=(",", ":")).encode("utf-8")
    ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))


_SUMMARY_FLOAT_COLS = frozenset(
    {
        "err_root_mha",
        "err_sel_mha",
        "shot_se_mha",
        "cal_se_mha",
        "total_se_mha",
        "denominator",
        "model_mask_sd_mha",
    }
)


def _assert_summary_csv_close(expected_text: str, actual_text: str, atol: float = 1.1e-6) -> None:
    """Check kingston_summary.csv with exact discrete columns and 1-ULP float tolerance."""
    exp_rows = list(csv.reader(io.StringIO(expected_text)))
    act_rows = list(csv.reader(io.StringIO(actual_text)))
    assert exp_rows and act_rows and exp_rows[0] == act_rows[0], "stale artifact: kingston_summary.csv"
    header = exp_rows[0]
    assert len(exp_rows) == len(act_rows), "stale artifact: kingston_summary.csv"
    for r_idx, (erow, arow) in enumerate(zip(exp_rows[1:], act_rows[1:], strict=True), start=1):
        assert len(erow) == len(arow) == len(header), f"stale artifact row {r_idx}"
        for col, ev, av in zip(header, erow, arow, strict=True):
            if col in _SUMMARY_FLOAT_COLS and (ev != "" or av != ""):
                assert ev != "" and av != "", f"stale artifact col {col} row {r_idx}"
                np.testing.assert_allclose(float(av), float(ev), atol=atol, rtol=0)
            else:
                assert av == ev, f"stale artifact col {col} row {r_idx}: {av!r} != {ev!r}"


def check(write: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify archive digests, rescore both epochs, check Jacobians and committed tables."""
    if not __debug__:
        raise RuntimeError("Hardware verification requires assertions")
    bundle = json.loads(gzip.decompress(ARCHIVE.read_bytes()).decode("utf-8"))
    usage = reconcile_usage(bundle)
    assert usage == dict(
        jobs=14,
        shots=2035712,
        attributed_ru=9.392467,
        seconds=570,
        unattributed_ru=0.096309,
        unattributed_seconds=0,
    )
    manifest_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    for key in ("smoke", "epoch1_adjacent", "epoch2_disjoint"):
        assert bundle[key]["manifest"]["sha256"] == manifest_sha

    bank = beryllium()
    gates = [s.clifford.gates for s in bank.b["settings"]]
    loc = [_physical_location_hits(g, m, bank.n) for g, m in zip(gates, bank.masks, strict=True)]
    sector = restrictions(bank.words, bank.n, blocks(bank.n)[:1])

    # Verify archived untwirled CZ^64 coherent contrast collapse
    untw = np.asarray(bundle["epoch1_untwirled_probes"]["probe_hist"], dtype=float)
    p1_u = (untw / untw.sum(axis=1, keepdims=True)) @ bits(N_QUBITS)
    c2_untw = p1_u[3, 0::2] - p1_u[2, 0::2]
    assert float(c2_untw.min()) < -0.45

    ep1 = verify_epoch(bundle["epoch1_adjacent"], bank, loc, sector)
    ep2 = verify_epoch(bundle["epoch2_disjoint"], bank, loc, sector)
    ep2["usage"] = usage
    check_probe_jacobians()

    csv_text, rows_tex, ab_tex = render_outputs(ep1, ep2)
    targets = [
        (SUMMARY, csv_text),
        (HERE / "kingston_rows.tex", rows_tex),
        (HERE / "kingston_ablation_rows.tex", ab_tex),
        (HERE / "kingston_learner.csv", render_learner(ep1, ep2)),
    ]
    for path, content in targets:
        if write:
            path.write_text(content, encoding="utf-8")
        elif path == SUMMARY:
            # One 6-decimal entry sits 3.6e-9 from a half-way rounding point.
            _assert_summary_csv_close(path.read_text(encoding="utf-8"), content)
        else:
            assert path.read_text(encoding="utf-8") == content, f"stale artifact: {path.name}"
    return ep1, ep2


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path, help="Work directory containing live run folders")
    ap.add_argument("--write", action="store_true", help="Write summary CSV and TeX fragments")
    ns = ap.parse_args()
    if ns.assemble is not None:
        assemble(ns.assemble)
    e1, e2 = check(write=bool(ns.assemble or ns.write))
    print("Usage reconciliation", e2["usage"])
    print(
        f"Verified ibm_kingston archive: Epoch 1 (adjacent, {e1['total_shots']:,} shots) "
        f"prod={e1['arms']['product']['err_root_mha']:+.3f}, trex={e1['arms']['trex']['err_root_mha']:+.3f} mHa | "
        f"Epoch 2 (disjoint, {e2['total_shots']:,} shots) "
        f"single depth prod={e2['ablation']['measured:single']['product']['err_root_mha']:+.3f}, "
        f"trex={e2['ablation']['measured:single']['trex']['err_root_mha']:+.3f} mHa | "
        f"depth one prod={e2['arms']['product']['err_root_mha']:+.3f}, "
        f"trex={e2['arms']['trex']['err_root_mha']:+.3f} mHa."
    )
