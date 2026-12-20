"""Offline IBM Kingston hardware diagnostic for SCCG off-list pure-Z and expanded readers.

Strictly diagnostic (two single-epoch runs with different layouts, timings, and probes;
not confirmatory coverage). Uses only oa32_hist, probe_hist, and pilot_hist to fit weights,
then evaluates on the separate recorded endpoint_hist with the exact physical-gate and
OA-32 calibration covariance model from paper_calibrated_subspace/check_hardware.py.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from benchmarks.h2o_pooled_design import estimate, ridge, walsh
from benchmarks.mixed_channel import apply, bits
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_expanded_bank,
    build_reader_aggregation,
    pad_target,
)
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers
from paper_calibrated_subspace import check_hardware as hw
from benchmarks.sector_pilot import blocks, directions
from benchmarks.h2o_sector_split import restrictions


def oa32_features_factor(oa_patterns: np.ndarray, oa_hist: np.ndarray, blocks_used: list[Any]) -> np.ndarray:
    """Factor the OA-32 stratified assignment covariance in local block + singleton coordinates."""
    m, n = oa_patterns.shape
    x_idx, y_idx = np.nonzero(oa_hist)
    sizes = oa_hist.sum(axis=1)
    states = bits(n)
    parts = []
    for sites, mat in blocks_used:
        k = len(mat)
        w = 1 << np.arange(len(sites) - 1, -1, -1)
        ix = oa_patterns[x_idx][:, sites] @ w
        iy = states[y_idx][:, sites] @ w
        col = iy * k + ix
        parts.append(
            csr_matrix((np.full(len(x_idx), k / m), (np.arange(len(x_idx)), col)), shape=(len(x_idx), k * k))
        )
    # Singleton flip probabilities from the same OA-32 register
    flip = oa_patterns[x_idx] != states[y_idx]
    parts.append(
        csr_matrix(
            np.hstack([flip * (oa_patterns[x_idx] == j) for j in (0, 1)]) * (2.0 / m)
        )
    )
    from scipy.sparse import hstack

    f_mat = hstack(parts, format="csr")
    p = oa_hist[x_idx, y_idx] / sizes[x_idx]
    mean = csr_matrix((p, (x_idx, np.arange(len(x_idx)))), shape=(m, len(x_idx))) @ f_mat
    cov = f_mat.T @ f_mat.multiply((p / sizes[x_idx])[:, None]) - mean.T @ mean.multiply(1.0 / sizes[:, None])
    vals, vecs = np.linalg.eigh(cov.toarray())
    assert vals.min() > -1e-14
    keep = vals > 1e-18
    return vecs[:, keep] * np.sqrt(vals[keep])


def kingston_moments(
    n: int,
    blocks_used: list[Any],
    sfit: Any,
    oa_factor: np.ndarray,
    prob: np.ndarray,
    masks_by_g: list[np.ndarray],
    signs_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
    pilot_counts: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Build corrected counting covariance, SE-scaled OA-32 + probe Jacobian, and score ranges."""
    sizes = [len(m) for m in masks_by_g]
    g_arr = np.repeat(np.arange(len(sizes)), sizes)
    m_arr = np.concatenate(masks_by_g).astype(np.int64)
    sign_arr = np.concatenate(signs_by_g).astype(float)
    loc_arr = np.vstack(loc_by_g)

    dual = [(g, np.linalg.inv(mat)) for g, mat in blocks_used]
    scale = sign_arr * np.exp(loc_arr @ sfit.log_inverse)
    z = walsh(apply(prob, dual))
    bits_n = bits(n)
    j_parts = []
    for sites, mat in blocks_used:
        k = len(mat)
        sites_bits = 1 << (n - 1 - np.array(sites))
        local = bits(len(sites)) @ sites_bits
        complement = m_arr & ~int(sites_bits.sum())
        w_mat = walsh(np.eye(k))
        partial = z[g_arr[:, None], complement[:, None] | local] @ w_mat / k
        index = bits_n[m_arr][:, sites] @ (1 << np.arange(len(sites) - 1, -1, -1))
        scores = np.linalg.solve(mat.T, w_mat).T[index]
        j_parts.append(-(scores[:, :, None] * partial[:, None, :]).reshape(len(m_arr), -1))

    gate = z[g_arr, m_arr, None] * (loc_arr @ sfit.gradient)
    assignment = np.column_stack([*j_parts, gate[:, : 2 * n]]) @ oa_factor
    probe = gate[:, 2 * n :] * np.sqrt(np.maximum(0.0, sfit.variances[2 * n :]))
    u_all = np.column_stack([assignment, probe]) * scale[:, None]

    cuts = np.cumsum(sizes)[:-1]
    tables_full = apply(walsh(np.eye(1 << n)), blocks_used, inverse=True)
    cov, widths = [], []
    for i, rows in enumerate(np.split(np.arange(len(m_arr)), cuts)):
        table = tables_full[m_arr[rows]] * scale[rows, None]
        centered = table - (table @ prob[i])[:, None]
        c_mat = (centered * prob[i]) @ centered.T * (pilot_counts[i] / (pilot_counts[i] - 1.0))
        cov.append(c_mat)
        widths.append(np.ptp(table, axis=1))
    return cov, list(np.split(u_all, cuts)), widths


def score_kingston_general(
    n: int,
    root: float,
    selected_energy: float,
    endpoint_hist: np.ndarray,
    w_by_g: list[np.ndarray],
    masks_by_g: list[np.ndarray],
    signs_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
    const: np.ndarray,
    shift: float,
    oa_patterns: np.ndarray,
    oa_hist: np.ndarray,
    blocks_used: list[Any],
    sfit: Any,
) -> dict[str, Any]:
    """Score arbitrary expanded reader weights on Kingston endpoint_hist with exact OA-32+probe SE."""
    n_g = len(w_by_g)
    w_all = np.vstack(w_by_g)
    sign_arr = np.concatenate(signs_by_g)
    loc_arr = np.vstack(loc_by_g)
    scale = sign_arr * np.exp(loc_arr @ sfit.log_inverse)
    scaled_w = w_all * scale[:, None]

    sizes = [len(m) for m in masks_by_g]
    g_arr = np.repeat(np.arange(n_g), sizes)
    m_arr = np.concatenate(masks_by_g).astype(np.int64)
    tables = []
    for col in scaled_w.T:
        values = np.zeros((n_g, 1 << n), dtype=float)
        np.add.at(values, (g_arr, m_arr), col)
        tables.append(apply(walsh(values), blocks_used, inverse=True))

    (r, d), cov = estimate(endpoint_hist, tables, const)
    if not np.isfinite([r, d]).all() or d <= 0.05:
        return dict(failed=True, denominator=float(d))
    energy_ha = float(shift + r / d)
    grad_ratio = np.array([1.0 / d, -r / (d * d)])
    shot_var = float(max(0.0, grad_ratio @ cov.sum(axis=2) @ grad_ratio))

    p_end = endpoint_hist / endpoint_hist.sum(axis=1)[:, None]
    w_eff = scaled_w @ grad_ratio
    score_mat = tables[0] * grad_ratio[0] + tables[1] * grad_ratio[1]
    inv_id = apply(np.eye(1 << n), blocks_used, inverse=True)
    cal_walsh = walsh(p_end @ inv_id.T)
    moments_flat = cal_walsh[g_arr, m_arr] * w_eff
    partials = []
    for group, mat in blocks_used:
        u = hw._local_view(p_end, group, n)
        v = hw._local_view(score_mat, group, n)
        partials.append((group, -(v.T @ u) @ np.linalg.inv(mat).T))
    oa_grad = hw._lift_oa(partials, oa_patterns)

    sens = (moments_flat @ loc_arr) @ sfit.gradient
    gate_mats = [([q], np.array([[0.0, sens[n + q]], [sens[q], 0.0]])) for q in range(n)]
    oa_grad = oa_grad + hw._lift_oa(gate_mats, oa_patterns)
    probe_var = float(np.sum((sens[2 * n :] ** 2) * sfit.variances[2 * n :]))
    reg_var = hw._register_var(oa_hist, oa_grad)

    shot_se = 1000.0 * math.sqrt(shot_var)
    reg_se = 1000.0 * math.sqrt(max(0.0, reg_var))
    probe_se = 1000.0 * math.sqrt(max(0.0, probe_var))
    total_se = 1000.0 * math.sqrt(max(0.0, shot_var + reg_var + probe_var))
    err_root = 1000.0 * (energy_ha - root)
    err_sel = 1000.0 * (energy_ha - selected_energy)
    return dict(
        failed=False,
        err_root_mha=err_root,
        err_sel_mha=err_sel,
        shot_se_mha=shot_se,
        reg_se_mha=reg_se,
        probe_se_mha=probe_se,
        cal_se_mha=math.hypot(reg_se, probe_se),
        total_se_mha=total_se,
        width_95_mha=2.0 * hw.Z95 * total_se,
        denominator=float(d),
        covers_root_95=bool(abs(err_root) <= hw.Z95 * total_se),
        covers_sel_95=bool(abs(err_sel) <= hw.Z95 * total_se),
    )


def run_kingston_diagnostic() -> dict[str, Any]:
    """Run offline SCCG refits on archived IBM Kingston epochs 1 and 2."""
    archive = json.loads(gzip.decompress(hw.ARCHIVE.read_bytes()).decode("utf-8"))
    bank = hw.beryllium()
    eb = build_expanded_bank("beh2", bank)
    sector = restrictions(bank.words, bank.n, blocks(bank.n)[:1])
    gates = [s.clifford.gates for s in bank.b["settings"]]

    a_1l, n_sec1, n_l1 = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False
    )
    a_2l, n_sec2, n_l2 = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True
    )

    out: dict[str, Any] = {}
    cases = [
        ("epoch1_adjacent", "single"),
        ("epoch2_disjoint", "single"),
        ("epoch2_disjoint", "eff1"),
    ]
    for ep_name, probe_model in cases:
        rec = archive[ep_name]
        raw = rec["raw_data"]
        cfg = rec["config"]
        oa_pat = np.asarray(raw["oa32_patterns"], dtype=np.int64)
        oa_hist = np.asarray(raw["oa32_hist"], dtype=np.int64)
        probe_hist = np.asarray(raw["probe_hist"], dtype=np.int64)
        pilot_hist = np.asarray(raw["pilot_hist"], dtype=np.int64)
        end_hist = np.asarray(raw["endpoint_hist"], dtype=np.int64)

        cal_info = hw._fit_oa(oa_pat, oa_hist)
        blocks_used = cal_info["learned"]  # equals product on both Kingston epochs
        probe_info = hw.fit_probes(
            cal_info,
            probe_hist,
            int(cfg["probe_depth_1q"]),
            int(cfg["probe_depth_2q"]),
            depth_2q_short=cfg.get("probe_depth_2q_short"),
            extra_1q_long=float(cfg.get("extra_1q_per_2q_probe", 2.0)),
            extra_1q_short=cfg.get("extra_1q_per_2q_short"),
            probe_2q_target=str(cfg.get("probe_2q_target", "even")),
            probe_model=probe_model,
        )
        sfit = probe_info["spatial_fit"]
        oa_factor = oa32_features_factor(oa_pat, oa_hist, blocks_used)

        v, shift = directions(bank, pilot_hist, cal_info["cal"], sector)[-1]
        sel_energy = float(bank.exact(v))
        target, const = bank.target(v, shift)
        target_pad = pad_target(target, len(eb.all_words))
        rhs_1l = ambient_rhs(a_1l, n_sec1, n_l1, target_pad, const)
        rhs_2l = ambient_rhs(a_2l, n_sec2, n_l2, target_pad, const)

        pilot_sizes = pilot_hist.sum(axis=1)
        prob_pilot = pilot_hist / pilot_sizes[:, None]
        end_counts = end_hist.sum(axis=1)
        pen = ridge(bank.sizes, pilot_sizes)

        # Recorded original weights from check_hardware (uses cfg probe_model='auto' for planning)
        orig_probe_info = hw.fit_probes(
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
        phys_loc_target = [hw._physical_location_hits(g, m, bank.n) for g, m in zip(gates, bank.masks, strict=True)]
        _, (w_orig, _), _ = hw.build(
            bank, sector, pilot_hist, cal_info["cal"], orig_probe_info["early_fit"],
            phys_loc_target, target, const,
            hw.uniform(int(cfg["endpoint_target_shots"]), len(phys_loc_target)),
            sectors=blocks(bank.n)[:1],
        )

        case_key = f"{ep_name}__{probe_model}"
        arms_out: dict[str, Any] = {}
        arms_out["original_hardware"] = score_kingston_general(
            bank.n, bank.root, sel_energy, end_hist, w_orig,
            eb.target_masks, eb.target_signs, phys_loc_target,
            const, shift, oa_pat, oa_hist, blocks_used, sfit,
        )

        # Refit E_both (target), F_purez, F_purez_hard2l, F_safe, F_full at fixed end_counts using pilot_hist ONLY
        for arm_name, pname, hard2l in (
            ("E_both", "target", False),
            ("F_purez", "pure_z", False),
            ("F_purez_hard2l", "pure_z", True),
            ("F_safe", "coherence_safe", False),
            ("F_full", "full", False),
        ):
            idx_g, m_g, s_g, _, _ = select_pool_readers(eb, pname)
            phys_loc = [hw._physical_location_hits(g, m, bank.n) for g, m in zip(gates, m_g, strict=True)]
            cov, jac, wid = kingston_moments(
                bank.n, blocks_used, sfit, oa_factor, prob_pilot, m_g, s_g, phys_loc, pilot_sizes
            )
            p_mat = build_reader_aggregation(idx_g, len(eb.all_words))
            b_mat = ((a_2l if hard2l else a_1l) @ p_mat).tocsr()
            rhs_use = rhs_2l if hard2l else rhs_1l
            st = build_qp_state(cov, wid, pen, end_counts, jac, b_mat, rhs_use, cal_weight=1.0)
            w_by_g = list(np.split(st.w0, st.cuts))
            res = score_kingston_general(
                bank.n, bank.root, sel_energy, end_hist, w_by_g,
                m_g, s_g, phys_loc, const, shift, oa_pat, oa_hist, blocks_used, sfit,
            )
            res["n_readers"] = st.n_readers
            res["primal_defect"] = st.primal_defect
            arms_out[arm_name] = res

        out[case_key] = dict(
            epoch=ep_name,
            probe_model=probe_model,
            pilot_shots=int(pilot_hist.sum()),
            endpoint_shots=int(end_hist.sum()),
            selection_mha=float(1000.0 * (sel_energy - bank.root)),
            arms=arms_out,
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("benchmarks/sccg_kingston.json"))
    args = ap.parse_args()
    out = run_kingston_diagnostic()
    for k, rec in out.items():
        print(f"\n=== Kingston {k} (pilot={rec['pilot_shots']}, end={rec['endpoint_shots']}, sel={rec['selection_mha']:.4f} mHa) ===")
        for arm, s in rec["arms"].items():
            if s.get("failed"):
                print(f"  {arm:20s}: FAILED den={s['denominator']:.4f}")
            else:
                print(
                    f"  {arm:20s}: err={s['err_root_mha']:+.3f} mHa | "
                    f"shotSE={s['shot_se_mha']:.3f} regSE={s['reg_se_mha']:.3f} "
                    f"probeSE={s['probe_se_mha']:.3f} totSE={s['total_se_mha']:.3f} "
                    f"W95={s['width_95_mha']:.3f} cov={s['covers_root_95']} den={s['denominator']:.4f}"
                )
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
