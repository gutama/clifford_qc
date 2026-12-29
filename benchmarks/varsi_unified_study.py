"""Unified study closing all four adaptive measurement gaps in clifford_qc.

Executes three reproducible experiments directly on the core ``clifford_qc.measurement`` APIs
(without modifying any archived benchmark records or declarations):

  1. **Phase 1 Arms A--H + Repacking + Ratio-Aware VarSI (Gap 2 & Gap 4):**
     Compares existing LDF grouping, SI, VarSI-O, VarSI-R, VarSI-OR, and VarSI-OR + Rowland
     ad-hoc repacking under both wordwise (``P w = c``) and sector-constrained (``A P w = A c``)
     splitting across BeH2, LiH, stretched H4, correlated BeH2 80/20, open-chain Hubbard
     (U=2 -> U=4), and 16,811-word stretched H2O (demonstrating O(n) symplectic scaling with
     zero dense W x W covariance allocation), plus ratio-influence ``O_eff`` vs numerator-only.

  2. **Calibration-, Drift-, Loss-, and Gate-Aware Basis Discovery vs. Shot-Only Search (Gap 1):**
     Uses exact Woodbury + Schur pricing (``price_candidate_group``) with full correlated-block
     readout, 10% drift, electron-loss, and gate Jacobians on BeH2, LiH, and H4 -- directly
     testing the calibration-limited molecules where shot-only basis search previously degraded
     calibration error -- evaluated on fresh paired families (10100--10107) under stable,
     random 10%, common 10%, and single-qubit jump readout drift.

  3. **Unified Composition + Decoupled Pilot/Endpoint Basis Sets (Gap 3):**
     Composes calibrated endpoint groups, off-list SCCG readers, causal pre-drift calibration
     splitting, drift/loss-aware endpoint QP, and a dedicated multi-objective pilot basis set
     ``G_pilot != G_endpoint`` with full-covariance GLS pilot on BeH2 (HF), correlated BeH2
     80/20, and open-chain Hubbard (U=2 -> U=4) at matched 16M total shots.

Simulation only. Archived code and records are untouched.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.linalg import eigh

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks import drift_aware_planner as drift_mod
from benchmarks import h2o_adaptive_groups as ag
from benchmarks import mixed_channel as mc
from benchmarks import planner_stress as stress
from benchmarks import run_mixed_channel as t
from benchmarks.check_h2o_naive_baseline import pauli_operator
from benchmarks.h2o_pooled_design import Bank, estimate
from benchmarks.readout_shot_split import REGISTER, library_path
from benchmarks.sccg_core import load_bank_state
from benchmarks.sccg_readout_groups import scaled_calibration
from benchmarks.sccg_state_loss import CASES
from benchmarks.sector_pilot import blocks
from clifford_qc.measurement import (
    DEFAULT_DRIFT_PRIOR,
    DEFAULT_LOSS_PRIOR,
    DeterminantCovariance,
    StatevectorCovariance,
    SubspaceGLSPilot,
    adaptive_ridge,
    adhoc_repack,
    ambient_rhs,
    build_ambient_constraint_matrix,
    build_reader_aggregation,
    design_decoupled_bases,
    electron_loss_jacobian,
    evaluate_grouping_objective,
    orthonormal_range_basis,
    plan_adaptive_endpoint,
    posthoc_repack,
    ratio_influence_coefficients,
    readout_block_jacobian,
    readout_drift_jacobian,
    run_sccg_expansion,
    sector_restriction_matrix,
    select_calibrated_groups,
    select_grouping_candidate,
    solve_sector_qp,
    varsi_partition,
    walsh_transform,
)
from clifford_qc.models.lattice import hubbard

SCHEMA_VERSION = "varsi_unified_study.v1"
PAIR_CIRCUITS = ag.pair_circuits()
PAIR_READS = [ag.readouts(g) for g in PAIR_CIRCUITS]
PAIR_LAWS = [np.abs(ag.unitary(g)) ** 2 for g in PAIR_CIRCUITS]
PAIR_SET_TO_IDX = {frozenset((a, b) for a, b, _ in r): j for j, r in enumerate(PAIR_READS)}


# ---------------------------------------------------------------------------
# Helpers for Experiment 1 (Phase 1 Arms A--H + Repacking + Ratio-Aware)
# ---------------------------------------------------------------------------


def _overlapping_split_variance(
    codes: tuple[int, ...],
    groups: tuple[tuple[int, ...], ...],
    target_vec: np.ndarray,
    cov_provider: Any,
    sector_a: Any | None,
    *,
    ridge: float = 1e-6,
    iters: int = 16,
    init_shares: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Compute optimal continuous overlapping variance under ``Pw=c`` (sector_a=None) or ``APw=Ac``."""
    n_g = len(groups)
    n_w = len(codes)
    cov_by_g: list[np.ndarray] = []
    widths_by_g: list[np.ndarray] = []
    idx_by_g: list[np.ndarray] = []
    for grp in groups:
        idx = np.asarray(grp, dtype=np.int64)
        idx_by_g.append(idx)
        m = len(idx)
        c_mat = np.empty((m, m), dtype=float)
        for i in range(m):
            ci = codes[int(idx[i])]
            c_mat[i, i] = cov_provider.variance(ci)
            for j in range(i + 1, m):
                val = cov_provider.covariance(ci, codes[int(idx[j])])
                c_mat[i, j] = c_mat[j, i] = val
        cov_by_g.append(c_mat)
        widths_by_g.append(np.full(m, 2.0, dtype=float))

    p_mat = build_reader_aggregation(idx_by_g, n_w)
    if sector_a is None:
        b_amb = p_mat
        b_rhs = target_vec
    else:
        b_amb = sector_a @ p_mat
        b_rhs = np.asarray(sector_a @ target_vec, dtype=float)

    shares = (
        np.full(n_g, 1.0 / n_g, dtype=float)
        if init_shares is None
        else np.asarray(init_shares, dtype=float).copy()
    )
    shares /= shares.sum()
    q_b = None
    best_true_var = float("inf")
    best_shares = shares.copy()
    ridges = np.full(n_g, ridge, dtype=float)
    for step in range(iters):
        st = solve_sector_qp(
            cov_by_g, widths_by_g, ridges, shares, None, b_amb, b_rhs, q_b=q_b
        )
        q_b = st.q_b
        w_splits = st.weights_by_setting()
        g_vars = np.array(
            [max(0.0, float(wg[:, 0] @ cg @ wg[:, 0])) for wg, cg in zip(w_splits, cov_by_g, strict=True)],
            dtype=float,
        )
        sds = np.sqrt(g_vars)
        # True unregularized continuous shot cost (sum_g sqrt(V_g))^2 for fixed weights
        true_cost = float(sds.sum()) ** 2
        if true_cost < best_true_var:
            best_true_var = true_cost
            best_shares = shares.copy()
        if step < iters - 1:
            sd_sum = float(sds.sum())
            if sd_sum > 0.0:
                shares = np.maximum(0.85 * (sds / sd_sum) + 0.15 * shares, 1e-7)
                shares /= shares.sum()
    return best_true_var, best_shares


def _existing_pair_groups(bank: Any) -> list[ag.Group]:
    """Decode a bank's hardware pair-product settings into canonical pair-circuit index tuples."""
    n_pairs = bank.n // 2
    return [
        tuple(PAIR_SET_TO_IDX[ag.commuting_set(ag.pair_gates(s, k))] for k in range(n_pairs))
        for s in bank.b["settings"]
    ]


def _build_correlated_state_and_bank(case_name: str, cache_dir: Path) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (bank, psi, sector_basis_states, o_r_vec, o_d_vec) for any molecular or correlated bank."""
    if case_name == "water":
        cache_dir.mkdir(parents=True, exist_ok=True)
        bank = Bank(cache_dir / "water_cache.json")
        n = bank.n
        hf = int(bank.b["record"]["hf_index"])
        psi = np.zeros(1 << n, dtype=np.complex128)
        psi[hf] = 1.0
        v0 = eigh(bank.b["H"], bank.b["S"])[1][:, 0]
        target, _ = bank.target(v0, bank.root)
        sec = blocks(n)[0]
        return bank, psi, sec, target[:, 0].copy(), target[:, 1].copy()

    if case_name in ("beh2", "lih", "h4"):
        state, _ = load_bank_state(case_name, cache_dir)
        bank = state[0]
        n = bank.n
        hf = int(bank.b["record"]["hf_index"])
        psi = np.zeros(1 << n, dtype=np.complex128)
        psi[hf] = 1.0
        v0 = eigh(bank.b["H"], bank.b["S"])[1][:, 0]
        target, _ = bank.target(v0, bank.root)
        sec = blocks(n)[0]
        return bank, psi, sec, target[:, 0].copy(), target[:, 1].copy()

    if case_name == "beh2_corr_q20":
        bank, _, psi, _ = CASES["beh2_corr_q20"]()
        n = bank.n
        sec = blocks(n)[0]
        clean_raw = _state_group_probabilities(psi, n, _existing_pair_groups(bank))
        entries = bank.entries(clean_raw)
        m_ent = len(entries) // 2
        s_psi = bank.layout.matrix(entries[:m_ent])
        h_psi = bank.layout.matrix(entries[m_ent:])
        evals, evecs = eigh(h_psi, s_psi)
        target, _ = bank.target(evecs[:, 0], float(evals[0]))
        return bank, psi, sec, target[:, 0].copy(), target[:, 1].copy()

    if case_name == "hubbard4_u2":
        bank, _, _, _ = CASES["hubbard4"]()
        n = bank.n
        sec = blocks(n)[0]
        m2 = hubbard(4, t=1.0, U=2.0, periodic=False)
        terms2 = [(int(w), float(np.real(c))) for w, c in m2.hamiltonian.terms.items() if abs(c) > 1e-12]
        h2 = pauli_operator(n, terms2)
        _, evecs2 = np.linalg.eigh(h2[np.ix_(sec, sec)])
        psi = np.zeros(1 << n, dtype=np.complex128)
        psi[sec] = evecs2[:, 0]
        clean_raw = _state_group_probabilities(psi, n, _existing_pair_groups(bank))
        entries = bank.entries(clean_raw)
        m_ent = len(entries) // 2
        s_psi = bank.layout.matrix(entries[:m_ent])
        h_psi = bank.layout.matrix(entries[m_ent:])
        evals, evecs = eigh(h_psi, s_psi)
        target, _ = bank.target(evecs[:, 0], float(evals[0]))
        return bank, psi, sec, target[:, 0].copy(), target[:, 1].copy()

    raise ValueError(f"unknown case: {case_name}")


def run_experiment_1_phase1_arms(
    cache_dir: Path,
    *,
    include_water: bool = True,
    max_sweeps: int = 12,
) -> dict[str, Any]:
    """Experiment 1: Phase 1 Arms A--H + Repacking + Ratio-Aware VarSI + H2O symplectic scaling."""
    cases = ["beh2", "lih", "h4", "beh2_corr_q20", "hubbard4_u2"]
    if include_water:
        cases.append("water")

    results: dict[str, Any] = {}
    for name in cases:
        t0 = time.monotonic()
        print(f"  [Exp 1] {name}...", flush=True)
        bank, psi, sec, o_r_vec, o_d_vec = _build_correlated_state_and_bank(name, cache_dir)
        n = bank.n
        codes = tuple(int(c) for c in bank.words)
        n_w = len(codes)
        r_map = {codes[i]: float(o_r_vec[i]) for i in range(n_w) if abs(o_r_vec[i]) > 1e-15}
        d_map = {codes[i]: float(o_d_vec[i]) for i in range(n_w) if abs(o_d_vec[i]) > 1e-15}

        # Use O(1) DeterminantCovariance for HF banks, StatevectorCovariance for correlated superpositions
        if name in ("beh2", "lih", "h4", "water"):
            cov_prov: Any = DeterminantCovariance(n, int(bank.b["record"]["hf_index"]))
        else:
            cov_prov = StatevectorCovariance(psi, n)

        # Existing disjoint grouping (assigned owner per word)
        existing_groups_map: dict[int, list[int]] = {}
        for w_idx, g_id in enumerate(bank.group):
            existing_groups_map.setdefault(int(g_id), []).append(w_idx)
        existing_disjoint = tuple(tuple(existing_groups_map[g]) for g in sorted(existing_groups_map))

        # k = 2 block-commuting (matching hardware <= 1 CZ/pair)
        block_size = 2
        max_active = 2000 if n_w > 4000 else None
        sweeps_use = 4 if n_w > 4000 else max_sweeps

        j_exist_disj, _, _ = evaluate_grouping_objective(codes, existing_disjoint, r_map, cov_prov)
        sel = select_grouping_candidate(
            n,
            codes,
            block_size,
            r_map,
            cov_prov,
            cov_prov,
            variants=("si", "varsi_o", "varsi_r", "varsi_or"),
            max_sweeps=sweeps_use,
            max_active_words=max_active,
        )

        # Also test full-commuting (k = n) on 8-qubit banks
        fc_summary: dict[str, Any] | None = None
        if n <= 8:
            sel_fc = select_grouping_candidate(
                n,
                codes,
                n,
                r_map,
                cov_prov,
                cov_prov,
                variants=("si", "varsi_o", "varsi_r", "varsi_or"),
                max_sweeps=sweeps_use,
            )
            fc_summary = {
                k: dict(
                    n_settings=v.n_settings,
                    disjoint_var=round(v.objective, 6),
                    moves=v.moves_accepted,
                    queries=v.covariance_queries,
                )
                for k, v in sel_fc.candidates.items()
            }
            fc_summary["winner"] = sel_fc.winner_name

        # Overlapping wordwise (Pw=c) and sector-constrained (APw=Ac) Arms A--H on 8-qubit banks
        arms_overlap: dict[str, Any] = {}
        if n <= 8 and n_w <= 1500:
            sec_a = sector_restriction_matrix(codes, n, [sec])
            cand_map: dict[str, tuple[tuple[int, ...], ...]] = {
                "existing": existing_disjoint,
                "si": sel.candidates["si"].groups,
                "varsi_o": sel.candidates["varsi_o"].groups,
                "varsi_r": sel.candidates["varsi_r"].groups,
                "varsi_or": sel.candidates["varsi_or"].groups,
            }
            for cname, base_grps in cand_map.items():
                # Post-hoc repacking reveals all target words measurable by the circuits
                ph = posthoc_repack(n, codes, block_size, base_grps, r_map, cov_prov)
                ah = adhoc_repack(n, codes, block_size, base_grps, r_map, cov_prov, max_passes=3)
                j_pw, pw_shares = _overlapping_split_variance(codes, ph.groups, o_r_vec, cov_prov, None)
                j_apw_u, _ = _overlapping_split_variance(codes, ph.groups, o_r_vec, cov_prov, sec_a)
                j_apw_s, _ = _overlapping_split_variance(
                    codes, ph.groups, o_r_vec, cov_prov, sec_a, init_shares=pw_shares
                )
                j_apw = min(j_apw_u, j_apw_s)
                j_ah_apw, _ = _overlapping_split_variance(codes, ah.groups, o_r_vec, cov_prov, sec_a)
                arms_overlap[cname] = dict(
                    n_settings=len(base_grps),
                    posthoc_mean_mult=round(ph.mean_multiplicity, 3),
                    adhoc_mean_mult=round(ah.mean_multiplicity, 3),
                    wordwise_Pw_c=round(j_pw, 6),
                    sector_APw_Ac=round(j_apw, 6),
                    adhoc_sector_APw_Ac=round(j_ah_apw, 6),
                    sector_le_wordwise=bool(j_apw <= j_pw + 1e-6),
                )

        # Ratio-aware O_eff vs numerator-only O_R under realistic pilot shift offset (s_pilot = E_exact + 0.25)
        shift_offset = 0.25
        # With shifted numerator R' = R - shift_offset * D (so true ratio residual R'/D = -shift_offset)
        r_off_map = {
            c: r_map.get(c, 0.0) - shift_offset * d_map.get(c, 0.0)
            for c in set(r_map) | set(d_map)
        }
        o_eff_map = ratio_influence_coefficients(
            r_off_map, d_map, r_estimate=-shift_offset, d_estimate=1.0, source="pilot"
        )
        res_num_only = varsi_partition(
            n, codes, block_size, r_off_map, cov_prov, variant="varsi_or",
            max_sweeps=sweeps_use, max_active_words=max_active,
        )
        res_ratio_eff = varsi_partition(
            n, codes, block_size, o_eff_map, cov_prov, variant="varsi_or",
            max_sweeps=sweeps_use, max_active_words=max_active,
        )
        j_num_on_eff, _, _ = evaluate_grouping_objective(codes, res_num_only.groups, o_eff_map, cov_prov)
        j_eff_on_eff = res_ratio_eff.objective

        results[name] = dict(
            n_qubits=n,
            n_words=n_w,
            dense_pair_count=n_w * (n_w + 1) // 2,
            k2_disjoint=dict(
                existing=dict(n_settings=len(existing_disjoint), disjoint_var=round(j_exist_disj, 6)),
                **{
                    k: dict(
                        n_settings=v.n_settings,
                        disjoint_var=round(v.objective, 6),
                        sweeps=v.sweeps_completed,
                        moves=v.moves_accepted,
                        queries=v.covariance_queries,
                        elapsed_s=round(v.elapsed_seconds, 3),
                    )
                    for k, v in sel.candidates.items()
                },
                winner=sel.winner_name,
            ),
            fc_disjoint=fc_summary,
            overlap_arms=arms_overlap,
            ratio_aware_check=dict(
                shift_offset=shift_offset,
                numerator_only_on_Oeff=round(j_num_on_eff, 6),
                ratio_aware_on_Oeff=round(j_eff_on_eff, 6),
                relative_reduction_pct=round(
                    100.0 * (j_num_on_eff - j_eff_on_eff) / max(j_num_on_eff, 1e-12), 2
                ),
            ),
            elapsed_s=round(time.monotonic() - t0, 3),
        )
    return results


# ---------------------------------------------------------------------------
# Helpers for Experiment 2 (Calibration-, Drift-, Loss-, Gate-Aware Basis Discovery)
# ---------------------------------------------------------------------------


def _pair_group_spec_factory(
    bank: Any,
    model: ag.Model,
    sector: Any,
    fam: dict[str, Any],
    n_cal_plan: float,
    *,
    drift_prior: float = DEFAULT_DRIFT_PRIOR,
    loss_prior: float = DEFAULT_LOSS_PRIOR,
    include_calibration: bool = True,
) -> tuple[Any, np.ndarray]:
    """Build fast candidate-group specification builder with full readout+drift+loss+gate Jacobians."""
    n = bank.n
    hf = int(bank.b["record"]["hf_index"])
    sec_basis = blocks(n)[0]
    pops = np.zeros(len(sec_basis), dtype=float)
    pops[int(np.flatnonzero(sec_basis == hf)[0])] = 1.0
    cal, early = fam["cal"], fam["early"]
    rates = ag.planned_rates(early)
    rate_map = {q: rates[len(q) - 1] for q in t.locations(n)}
    learned_blocks = scaled_calibration(fam["hist"])[1]
    alpha = np.asarray(cal.cal.alpha, dtype=float)
    beta = np.asarray(cal.cal.beta, dtype=float)
    q_sec = orthonormal_range_basis(sector)
    sec_comp = np.asarray(q_sec.T @ sector, dtype=float)

    def build_spec(group: ag.Group) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        grp_obj = ag.Groups(bank, model, [group], fam["loss"])
        idx = grp_obj.idx[0]
        masks = grp_obj.masks[0]
        signs = grp_obj.sign[0]
        loc = grp_obj.loc[0]
        before = ag.noisy(grp_obj.gates, grp_obj.ideal, rate_map)
        gain = np.exp(np.column_stack([loc[:, :n].sum(1), loc[:, n:].sum(1)]) @ early.log_inverse)
        _, cov = model.covariance(group)
        # Range widths of inverse-readout gate-rescaled scores (conservative upper bound)
        inv_det = 1.0 / (1.0 - alpha - beta)
        bit = 1 << np.arange(n - 1, -1, -1)
        inside = (masks[:, None] & bit) != 0
        width = 2.0 * gain * np.prod(np.where(inside, inv_det[None, :], 1.0), axis=1)
        b_amb_g = sec_comp[:, idx]
        cz_cost = float(grp_obj.cz[0])

        if not include_calibration:
            u_g = np.zeros((len(idx), 0), dtype=float)
            return cov, width, u_g, b_amb_g, cz_cost

        j_ro_list, scale_ro = readout_block_jacobian(n, before, learned_blocks, [masks], [signs], [gain])
        j_dr_list = readout_drift_jacobian(n, before, alpha, beta, [masks], [signs], [gain])
        j_lo_list = electron_loss_jacobian(
            n, before, bank.words, [idx], [masks], [signs], [gain],
            basis=sec_basis, populations=pops, separate=True, loss_model="local_decay",
        )
        u_ro = j_ro_list[0] * np.sqrt(scale_ro / max(n_cal_plan, 1.0))[None, :]
        u_dr = drift_prior * j_dr_list[0]
        u_lo = loss_prior * j_lo_list[0]
        # Gate-probe variance proxy proportional to 1q and 2q location hits
        n1_hits = loc[:, :n].sum(axis=1, keepdims=True)
        n2_hits = loc[:, n:].sum(axis=1, keepdims=True)
        u_gate = np.hstack([0.002 * n1_hits, 0.004 * n2_hits])
        u_g = np.hstack([u_ro, u_dr, u_lo, u_gate])
        return cov, width, u_g, b_amb_g, cz_cost

    return build_spec, sec_comp


def discover_calibrated_library(
    state: tuple,
    system: str,
    dev_family: int,
    *,
    shortlist_size: int = 300,
    rounds: int = 2,
    add_per_round: int = 16,
    gate_cost_weight: float = 0.0,
) -> tuple[list[ag.Group], dict[str, Any]]:
    """Discover a calibrated (shot + readout + drift + loss + gate) measurement library.

    Uses a two-tier filter over the ``15**(n/2)`` two-qubit-pair product pool:
      1. Fast vectorized shot-dual shortlist (top ``shortlist_size`` candidates + existing
         + shot-only library), guaranteeing fast execution on 8 qubits.
      2. **Exact Woodbury + Schur calibrated pricing** (``price_candidate_group``) over the
         shortlist under the full correlated readout + 10% drift + electron loss + gate QP,
         iteratively adding top calibrated candidates, re-optimizing weights/shares, and
         pruning back to the exact original setting count while preserving sector rank.
    """
    bank, sector = state[:2]
    n = bank.n
    fam, model, design, existing, target, _ = ag.prepare(state, system, dev_family)
    size = len(existing)
    pool_shots = ag.endpoint_shots(n) + REGISTER

    # Determine provisional calibration budget on existing groups via DriftPlanner
    old_grps = ag.Groups(bank, model, existing, fam["loss"])
    hf = int(bank.b["record"]["hf_index"])
    dp0 = drift_mod.DriftPlanner(old_grps, design, sector, fam, target, pool_shots, hf)
    _, _, n_cal_init, _ = dp0.plan(None)
    end_shots = float(pool_shots - n_cal_init)

    # Fast shortlist from all 15**pairs product groups using shot-dual scores + existing + shot_only lib
    design.load(existing)
    _, dual, _ = design.optimize(target[:, 0], np.full(size, 1.0 / size), 80)
    every = np.array(list(itertools.product(range(len(model.sets)), repeat=model.pairs)), dtype=np.int8)
    scores_fast = ag.candidate_scores(design, dual, every)
    eff_shortlist = min(shortlist_size, 160) if size > 250 else shortlist_size
    top_idx = np.argsort(-scores_fast)[:eff_shortlist]

    shot_lib = [tuple(g) for g in json.loads(library_path(system).read_bytes())["groups"]]
    pool_set: dict[ag.Group, int] = {}
    candidate_pool: list[ag.Group] = []
    for g in list(existing) + list(shot_lib) + [tuple(int(x) for x in every[i]) for i in top_idx]:
        if g not in pool_set:
            pool_set[g] = len(candidate_pool)
            candidate_pool.append(g)

    build_spec, sec_comp = _pair_group_spec_factory(
        bank, model, sector, fam, float(n_cal_init), include_calibration=True
    )
    b_rhs = sec_comp @ target[:, 0]
    init_indices = [pool_set[g] for g in existing]

    eff_add = min(max(add_per_round, size // 12), 24, max(4, size // 2))
    sel = select_calibrated_groups(
        candidate_pool,
        init_indices,
        build_spec,
        b_rhs,
        total_endpoint_shots=end_shots,
        max_groups=size,
        rounds=rounds,
        add_per_round=eff_add,
        probe_share=max(1.0 / max(size, 8), 1.0 / 60.0),
        refit_steps=4 if size > 250 else 6,
        gate_cost_weight=gate_cost_weight,
    )
    chosen = [candidate_pool[i] for i in sel.selected_indices]
    meta = dict(
        system=system,
        dev_family=dev_family,
        n_settings=len(chosen),
        replaced_settings=len(set(chosen) - set(existing)),
        planned_n_cal=int(n_cal_init),
        objective_trace_mha2=[round(1e6 * v, 6) for v in sel.objective_trace],
    )
    return chosen, meta


def run_experiment_2_calibrated_discovery(
    cache_dir: Path,
    *,
    systems: tuple[str, ...] = ("beh2", "lih", "h4"),
    dev_family: int = 10000,
    test_families: tuple[int, ...] = (10100, 10101, 10102, 10103, 10104, 10105),
) -> dict[str, Any]:
    """Experiment 2: Calibrated basis discovery vs shot-only library vs existing groups."""
    out: dict[str, Any] = {}
    scenarios = ("base", "drift_random_10", "drift_common_10", "drift_jump")

    for sys_name in systems:
        t0 = time.monotonic()
        print(f"  [Exp 2] {sys_name}...", flush=True)
        state, _ = load_bank_state(sys_name, cache_dir)
        bank, sector = state[:2]
        n = bank.n
        hf = int(bank.b["record"]["hf_index"])
        pool = ag.endpoint_shots(n) + REGISTER

        cal_lib, cal_meta = discover_calibrated_library(state, sys_name, dev_family)
        print(f"    discovered {sys_name} ({cal_meta['replaced_settings']} replaced, trace={cal_meta['objective_trace_mha2']}) in {time.monotonic()-t0:.1f}s", flush=True)
        shot_lib = [tuple(g) for g in json.loads(library_path(sys_name).read_bytes())["groups"]]

        # Evaluate all three libraries on fresh paired test_families under the SAME DriftPlanner
        per_scen: dict[str, dict[str, list[float]]] = {
            sc: {"existing": [], "shot_only_lib": [], "calibrated_lib": []} for sc in scenarios
        }
        cz_means: dict[str, list[float]] = {"existing": [], "shot_only_lib": [], "calibrated_lib": []}
        cal_means: dict[str, list[float]] = {"existing": [], "shot_only_lib": [], "calibrated_lib": []}

        for fam_id in test_families:
            fam = stress.simulate(state, sys_name, fam_id, "base")
            model = ag.Model(bank, PAIR_CIRCUITS, fam["cal"], fam["early"])
            design = ag.Design(model, sector, bank.words)
            target, const = bank.target(fam["v"], fam["shift"])
            existing = ag.existing_groups(bank, model)

            lib_map = {
                "existing": existing,
                "shot_only_lib": shot_lib,
                "calibrated_lib": cal_lib,
            }
            plans: dict[str, tuple[ag.Groups, list[np.ndarray], np.ndarray, int]] = {}
            for arm_name, grp_list in lib_map.items():
                grps = ag.Groups(bank, model, grp_list, fam["endpoint_loss"])
                dp = drift_mod.DriftPlanner(grps, design, sector, fam, target, pool, hf)
                weights, counts, cal_shots, _ = dp.plan(None)
                plans[arm_name] = (grps, weights, counts, cal_shots)
                cz_means[arm_name].append(float(grps.cz @ counts / counts.sum()))
                cal_means[arm_name].append(float(cal_shots))

            for sc in scenarios:
                for arm_name, (grps, weights, counts, cal_shots) in plans.items():
                    err, shot_var = ag.evaluate(
                        grps, drift_mod.finish(fam, n, cal_shots, sc), weights, counts, const, bank.root
                    )
                    per_scen[sc][arm_name].append(err * err + shot_var)

        scen_summary: dict[str, Any] = {}
        for sc in scenarios:
            e_mse = float(np.mean(per_scen[sc]["existing"]))
            s_mse = float(np.mean(per_scen[sc]["shot_only_lib"]))
            c_mse = float(np.mean(per_scen[sc]["calibrated_lib"]))
            scen_summary[sc] = dict(
                existing_rmse_mha=round(math.sqrt(e_mse), 4),
                shot_only_rmse_mha=round(math.sqrt(s_mse), 4),
                calibrated_rmse_mha=round(math.sqrt(c_mse), 4),
                cal_vs_existing_mse_ratio=round(c_mse / max(e_mse, 1e-15), 4),
                cal_vs_shot_only_mse_ratio=round(c_mse / max(s_mse, 1e-15), 4),
            )

        out[sys_name] = dict(
            discovery=cal_meta,
            n_test_families=len(test_families),
            mean_cz_per_shot={k: round(float(np.mean(v)), 3) for k, v in cz_means.items()},
            mean_cal_shots_M={k: round(float(np.mean(v)) / 1e6, 3) for k, v in cal_means.items()},
            scenarios=scen_summary,
            elapsed_s=round(time.monotonic() - t0, 2),
        )
    return out


# ---------------------------------------------------------------------------
# Helpers for Experiment 3 (Unified Composition + Decoupled Pilot/Endpoint Bases)
# ---------------------------------------------------------------------------


def _pair_group_all_pure_z_and_target_readers(
    n: int,
    target_words: np.ndarray,
    group_list: list[ag.Group],
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[int]]:
    """Decode ALL target readers PLUS all off-list pure-Z parity readers for any pair-product library."""
    n_pairs = n // 2
    code_by_pair = np.array(
        [[(a << (4 * k)) | (b << (4 * k + 2)) for a, b, _ in r] for r in PAIR_READS for k in (0,)]
    )
    # Build per-pair (4,) local word code and sign tables
    pair_codes = [
        np.array([[(a << (4 * k)) | (b << (4 * k + 2)) for a, b, _ in r] for r in PAIR_READS], dtype=np.int64)
        for k in range(n_pairs)
    ]
    pair_signs = np.array([[x[2] for x in r] for r in PAIR_READS], dtype=float)
    del code_by_pair

    target_set = {int(w): i for i, w in enumerate(target_words)}
    off_z_set: set[int] = set()
    per_g_decoded: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    masks_all = np.arange(1, 1 << n, dtype=np.int64)

    for grp in group_list:
        codes_g = np.zeros(len(masks_all), dtype=np.int64)
        signs_g = np.ones(len(masks_all), dtype=float)
        for k, j in enumerate(grp):
            d = (masks_all >> (n - 2 - 2 * k)) & 3
            codes_g |= pair_codes[k][j, d]
            signs_g *= pair_signs[j, d]
        # Identify target words and off-list pure-Z words (all letters in {0, 3})
        letters = (codes_g[:, None] >> (2 * np.arange(n, dtype=np.int64))) & 3
        is_pure_z = np.all((letters == 0) | (letters == 3), axis=1)
        t_pos = [m_i for m_i, c in enumerate(codes_g) if int(c) in target_set]
        z_pos = [m_i for m_i, c in enumerate(codes_g) if int(c) not in target_set and bool(is_pure_z[m_i])]
        for m_i in z_pos:
            off_z_set.add(int(codes_g[m_i]))
        keep = np.array(t_pos + z_pos, dtype=np.int64)
        per_g_decoded.append((codes_g[keep], masks_all[keep], signs_g[keep]))

    off_words = np.array(sorted(off_z_set), dtype=np.int64)
    all_words = np.concatenate([np.asarray(target_words, dtype=np.int64), off_words])
    word_to_id = {int(w): i for i, w in enumerate(all_words)}

    idx_by_g: list[np.ndarray] = []
    masks_by_g: list[np.ndarray] = []
    signs_by_g: list[np.ndarray] = []
    n_target_by_g: list[int] = []
    for codes_g, masks_g, signs_g in per_g_decoded:
        ids = np.array([word_to_id[int(c)] for c in codes_g], dtype=np.int64)
        n_t = int(np.sum(ids < len(target_words)))
        idx_by_g.append(ids)
        masks_by_g.append(masks_g)
        signs_by_g.append(signs_g)
        n_target_by_g.append(n_t)

    return all_words, idx_by_g, masks_by_g, signs_by_g, n_target_by_g


def _state_group_probabilities(psi: np.ndarray, n: int, group_list: list[ag.Group]) -> np.ndarray:
    """Exact measurement outcome probabilities ``(G, 2**n)`` of pure state ``psi`` on pair-product groups."""
    n_pairs = n // 2
    pair_u = [ag.unitary(g) for g in PAIR_CIRCUITS]
    probs = np.empty((len(group_list), 1 << n), dtype=float)
    for g_idx, grp in enumerate(group_list):
        vec = psi.reshape((4,) * n_pairs)
        for k, j in enumerate(grp):
            vec = np.tensordot(pair_u[j], vec, axes=([1], [k]))
            vec = np.moveaxis(vec, 0, k)
        probs[g_idx] = np.abs(vec.ravel()) ** 2
    return probs


def _build_pilot_library_for_transitions(
    bank: Any,
    psi: np.ndarray,
    existing_groups: list[ag.Group],
    *,
    n_select: int,
) -> list[ag.Group]:
    """Construct a dedicated multi-objective pilot library ``G_pilot`` targeting subspace transitions.

    Uses ``design_decoupled_bases`` (VarSI portfolio on first-order transition functionals)
    mapped to the nearest hardware-compatible pair-product basis for every VarSI group,
    keeping exact sector coverage while specializing ``G_pilot`` to subspace selection!
    """
    n = bank.n
    codes = tuple(int(c) for c in bank.words)
    n_w = len(codes)
    # Build exact/provisional transition targets from reference pencil
    clean_p = _state_group_probabilities(psi, n, existing_groups)
    # Use ideal bank entries to construct transition sensitivity functionals
    m_ent = len(bank.b["constants"]) // 2
    # Approximate transition targets from existing bank matrices
    entries = bank.entries(clean_p)
    s_mat = bank.layout.matrix(entries[:m_ent])
    h_mat = bank.layout.matrix(entries[m_ent:])
    evals, evecs = eigh(h_mat, s_mat)
    e0, v0 = float(evals[0]), evecs[:, 0]
    trans_targets: list[dict[int, float]] = []
    for j in range(1, len(evals)):
        scale = 1.0 / math.sqrt(max(float(evals[j] - e0), 0.05))
        # Real symmetric off-diagonal coupling v_j^H (H - e0 S) v_0
        t_j = bank.target(0.5 * (v0 + evecs[:, j]), e0)[0][:, 0] - 0.25 * (
            bank.target(v0, e0)[0][:, 0] + bank.target(evecs[:, j], e0)[0][:, 0]
        )
        t_map = {codes[i]: float(scale * t_j[i]) for i in range(n_w) if abs(t_j[i]) > 1e-12}
        if t_map:
            trans_targets.append(t_map)
    if not trans_targets:
        return list(existing_groups)

    end_target = bank.target(v0, e0)[0]
    r_map = {codes[i]: float(end_target[i, 0]) for i in range(n_w) if abs(end_target[i, 0]) > 1e-12}
    d_map = {codes[i]: float(end_target[i, 1]) for i in range(n_w) if abs(end_target[i, 1]) > 1e-12}
    cov_prov = StatevectorCovariance(psi, n)
    dec = design_decoupled_bases(
        n,
        codes,
        block_size=2,
        pilot_targets=trans_targets,
        endpoint_numerator=r_map,
        endpoint_denominator=d_map,
        r_estimate=0.0,
        d_estimate=1.0,
        planning_covariance=cov_prov,
        validation_covariance=cov_prov,
        variants=("si", "varsi_o", "varsi_r", "varsi_or"),
        max_sweeps=8,
        apply_adhoc_repacking=False,
    )

    # Map each VarSI k=2 pilot group to a compatible pair-product circuit from PAIR_READS
    pair_sets = [frozenset((a, b) for a, b, _ in r) for r in PAIR_READS]
    n_pairs = n // 2
    mapped: list[ag.Group] = []
    seen: set[ag.Group] = set()
    for grp in dec.pilot_groups:
        pair_choices: list[int] = []
        for k in range(n_pairs):
            needed = set()
            for w_idx in grp:
                c = codes[w_idx]
                a = (c >> (4 * k)) & 3
                b = (c >> (4 * k + 2)) & 3
                if a or b:
                    needed.add((a, b))
            # Find cheapest pair circuit covering `needed`
            pick = 0
            for j, pset in enumerate(pair_sets):
                if needed.issubset(pset):
                    pick = j
                    break
            pair_choices.append(pick)
        g_tuple = tuple(pair_choices)
        if g_tuple not in seen:
            seen.add(g_tuple)
            mapped.append(g_tuple)
    # Pad with existing groups to guarantee complete bank coverage and equal setting count
    for g in existing_groups:
        if len(mapped) >= n_select:
            break
        if g not in seen:
            seen.add(g)
            mapped.append(g)
    # Always ensure all words are covered by keeping any missing existing groups
    covered = set()
    for g in mapped:
        m_idx = np.arange(1, 1 << n, dtype=np.int64)
        cg = np.zeros(len(m_idx), dtype=np.int64)
        for k, j in enumerate(g):
            d = (m_idx >> (n - 2 - 2 * k)) & 3
            pc = np.array([(a << (4 * k)) | (b << (4 * k + 2)) for a, b, _ in PAIR_READS[j]], dtype=np.int64)
            cg |= pc[d]
        covered.update(int(x) for x in cg)
    for g in existing_groups:
        if all(c in covered for c in codes):
            break
        if g not in seen:
            seen.add(g)
            mapped.append(g)
            m_idx = np.arange(1, 1 << n, dtype=np.int64)
            cg = np.zeros(len(m_idx), dtype=np.int64)
            for k, j in enumerate(g):
                d = (m_idx >> (n - 2 - 2 * k)) & 3
                pc = np.array([(a << (4 * k)) | (b << (4 * k + 2)) for a, b, _ in PAIR_READS[j]], dtype=np.int64)
                cg |= pc[d]
            covered.update(int(x) for x in cg)
    return mapped


def _discover_correlated_calibrated_library(
    bank: Any,
    psi: np.ndarray,
    sec: np.ndarray,
    pops: np.ndarray,
    existing_groups: list[ag.Group],
    target_vec: np.ndarray,
    *,
    total_endpoint_shots: float = 12_000_000.0,
    dev_family: int = 10000,
    rounds: int = 2,
    add_per_round: int = 8,
) -> list[ag.Group]:
    """Discover a calibrated endpoint group library on a correlated multi-determinant state.

    Uses ``select_calibrated_groups`` with exact Woodbury+Schur pricing under correlated
    block readout, 10% drift, global-mixture electron-loss, and gate-cost Jacobians on a
    held-out dev calibration draw (disjoint from evaluation families). The covariances and
    Jacobians come from the exact state ``psi``, so the library is oracle-planned.
    """
    n = bank.n
    n_pairs = n // 2
    size = len(existing_groups)
    a0, b0 = t.device(n)
    rng_dev = np.random.default_rng([20261229, dev_family])
    perm = rng_dev.permutation(n).tolist()
    blk_groups = [perm[:3], perm[3:6]] + [perm[q : q + 2] for q in range(6, n, 2)]
    truth_dev = [(g, t.channel(a0[g], b0[g], True)) for g in blk_groups]
    occ_q = pops @ (((sec[:, None] >> (n - 1 - np.arange(n, dtype=np.int64))) & 1).astype(float))
    loss_rate = 0.001 / max(float(occ_q.sum()), 1.0)
    reg_hist = t.register(truth_dev, n, loss_rate, rng_dev)
    learned_blocks = scaled_calibration(reg_hist)[1]
    alpha_hat = np.array([m[1, 0] for _, m in mc.calibration(reg_hist)[0]], dtype=float)
    beta_hat = np.array([m[0, 1] for _, m in mc.calibration(reg_hist)[0]], dtype=float)
    id_tables = walsh_transform(np.eye(1 << n, dtype=float))
    inv_tables = mc.apply(id_tables, learned_blocks, inverse=True)

    # Candidate pool: existing + VarSI-OR mapped groups + top 1-pair-swap neighbors of existing
    codes = tuple(int(c) for c in bank.words)
    target_set = {int(w): i for i, w in enumerate(bank.words)}
    r_map = {codes[i]: float(target_vec[i]) for i in range(len(codes)) if abs(target_vec[i]) > 1e-15}
    cov_prov = StatevectorCovariance(psi, n)
    varsi_res = varsi_partition(n, codes, 2, r_map, cov_prov, variant="varsi_or", max_sweeps=8)
    pair_sets = [frozenset((a, b) for a, b, _ in r) for r in PAIR_READS]
    varsi_mapped: list[ag.Group] = []
    for grp in varsi_res.groups:
        ch = []
        for k in range(n_pairs):
            needed = {
                ((codes[w_idx] >> (4 * k)) & 3, (codes[w_idx] >> (4 * k + 2)) & 3)
                for w_idx in grp
                if ((codes[w_idx] >> (4 * k)) & 3) or ((codes[w_idx] >> (4 * k + 2)) & 3)
            }
            pick = 0
            for j, pset in enumerate(pair_sets):
                if needed.issubset(pset):
                    pick = j
                    break
            ch.append(pick)
        varsi_mapped.append(tuple(ch))

    pair_codes = [
        np.array([[(a << (4 * k)) | (b << (4 * k + 2)) for a, b, _ in r] for r in PAIR_READS], dtype=np.int64)
        for k in range(n_pairs)
    ]
    pair_signs = np.array([[x[2] for x in r] for r in PAIR_READS], dtype=float)
    masks_all = np.arange(1, 1 << n, dtype=np.int64)

    def _decode_target(grp: ag.Group) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cg = np.zeros(len(masks_all), dtype=np.int64)
        sg = np.ones(len(masks_all), dtype=float)
        for k, j in enumerate(grp):
            d = (masks_all >> (n - 2 - 2 * k)) & 3
            cg |= pair_codes[k][j, d]
            sg *= pair_signs[j, d]
        pos = [m_i for m_i, c in enumerate(cg) if int(c) in target_set]
        if not pos:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=float)
        p_arr = np.array(pos, dtype=np.int64)
        ids = np.array([target_set[int(cg[m_i])] for m_i in pos], dtype=np.int64)
        return ids, masks_all[p_arr], sg[p_arr]

    neighbors: list[tuple[float, ag.Group]] = []
    seen_nb: set[ag.Group] = set(existing_groups) | set(varsi_mapped)
    abs_t = np.abs(target_vec)
    for g in existing_groups:
        for k in range(n_pairs):
            for alt in range(len(PAIR_READS)):
                if alt == g[k]:
                    continue
                cand = g[:k] + (alt,) + g[k + 1 :]
                if cand in seen_nb:
                    continue
                seen_nb.add(cand)
                ids, _, _ = _decode_target(cand)
                if len(ids) > 0:
                    neighbors.append((float(abs_t[ids].sum()), cand))
    neighbors.sort(key=lambda x: -x[0])

    pool_set: dict[ag.Group, int] = {}
    candidate_pool: list[ag.Group] = []
    for g in list(existing_groups) + varsi_mapped + [c for _, c in neighbors[:140]]:
        if g not in pool_set:
            ids, _, _ = _decode_target(g)
            if len(ids) > 0:
                pool_set[g] = len(candidate_pool)
                candidate_pool.append(g)

    sec_dense = sector_restriction_matrix(bank.words, n, [sec]).toarray()
    b_rhs = sec_dense @ target_vec
    init_indices = [pool_set[g] for g in existing_groups]
    n_cal_plan = float(REGISTER)

    def build_spec(grp: ag.Group) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        ids, ms, sg = _decode_target(grp)
        p_before = _state_group_probabilities(psi, n, [grp])
        p_after = mc.apply(p_before, learned_blocks)
        tab = inv_tables[ms] * sg[:, None]
        centered = tab - (tab @ p_after[0])[:, None]
        cov_g = (centered * p_after[0]) @ centered.T
        wid_g = np.ptp(tab, axis=1)
        j_ro_list, scale_ro = readout_block_jacobian(n, p_before, learned_blocks, [ms], [sg])
        j_dr_list = readout_drift_jacobian(n, p_before, alpha_hat, beta_hat, [ms], [sg])
        j_lo_list = electron_loss_jacobian(
            n, p_before, np.asarray(bank.words, dtype=np.int64), [ids], [ms], [sg], None,
            basis=sec, populations=pops, separate=True, loss_model="global_mixture",
        )
        u_g = np.hstack([
            j_ro_list[0] * np.sqrt(scale_ro / n_cal_plan)[None, :],
            DEFAULT_DRIFT_PRIOR * j_dr_list[0],
            DEFAULT_LOSS_PRIOR * j_lo_list[0],
        ])
        cz_cost = float(sum(1 for j in grp if any(len(gt[1]) == 2 for gt in PAIR_CIRCUITS[j])))
        return cov_g, wid_g, u_g, sec_dense[:, ids], cz_cost

    sel = select_calibrated_groups(
        candidate_pool,
        init_indices,
        build_spec,
        b_rhs,
        total_endpoint_shots=total_endpoint_shots,
        max_groups=size,
        rounds=rounds,
        add_per_round=min(add_per_round, max(4, size // 2)),
        probe_share=max(1.0 / max(size, 8), 1.0 / 40.0),
        refit_steps=6,
    )
    return [candidate_pool[i] for i in sel.selected_indices]


def run_experiment_3_unified_composition(
    cache_dir: Path,
    *,
    families: tuple[int, ...] = (10200, 10201, 10202, 10203),
    total_shots: int = 16_000_000,
) -> dict[str, Any]:
    """Experiment 3: Unified composition of calibrated groups + SCCG + drift/loss planner + decoupled pilot.

    Tested on BeH2 (HF), correlated BeH2 80/20 (M=5), and open-chain Hubbard U=2 -> U=4 (M=7)
    under combined readout noise, correlated assignment blocks, electron loss, and 10% common
    readout drift at strictly matched 16M total shots.

    Every arm is oracle-planned: endpoint covariances and Jacobians, and the pilot and
    correlated endpoint libraries, use exact state probabilities. Only the subspace direction,
    the shift, and the readout calibration come from sampled data.
    """
    out: dict[str, Any] = {}
    cases = ("beh2", "beh2_corr_q20", "hubbard4_u2")
    scenarios = ("base", "drift_common_10")

    for case_name in cases:
        t0 = time.monotonic()
        print(f"  [Exp 3] {case_name}...", flush=True)
        bank, psi, sec, o_r_ref, _ = _build_correlated_state_and_bank(case_name, cache_dir)
        n = bank.n
        hf = int(bank.b["record"]["hf_index"])
        pops = np.abs(psi[sec]) ** 2
        pops = pops / float(pops.sum())
        existing_groups = _existing_pair_groups(bank)

        # Build exact subspace matrices on psi
        clean_exist = _state_group_probabilities(psi, n, existing_groups)
        entries_ex = bank.entries(clean_exist)
        m_ent = len(entries_ex) // 2
        s_psi = bank.layout.matrix(entries_ex[:m_ent])
        h_psi = bank.layout.matrix(entries_ex[m_ent:])
        evals_psi, _ = eigh(h_psi, s_psi)
        exact_root = float(evals_psi[0])
        units = "mt" if case_name == "hubbard4_u2" else "mHa"

        # Build dedicated multi-objective pilot basis G_pilot (decoupled from endpoint!)
        pilot_groups_dec = _build_pilot_library_for_transitions(
            bank, psi, existing_groups, n_select=len(existing_groups)
        )
        # Discover calibrated endpoint library on held-out dev family (HF and correlated states alike!)
        if case_name == "beh2":
            st_hf, _ = load_bank_state("beh2", cache_dir)
            end_groups_cal, _ = discover_calibrated_library(st_hf, "beh2", dev_family=10000)
        else:
            end_groups_cal = _discover_correlated_calibrated_library(
                bank, psi, sec, pops, existing_groups, o_r_ref, dev_family=10000
            )

        # Precompute reader structures for existing, calibrated endpoint, and decoupled pilot groups
        def _prep_library(g_list: list[ag.Group]) -> dict[str, Any]:
            all_w, idx_g, masks_g, signs_g, n_t_g = _pair_group_all_pure_z_and_target_readers(
                n, np.asarray(bank.words, dtype=np.int64), g_list
            )
            p_clean = _state_group_probabilities(psi, n, g_list)
            # Single-electron loss probabilities (global state-mixture model, total loss 0.001)
            occ_q = pops @ (((sec[:, None] >> (n - 1 - np.arange(n, dtype=np.int64))) & 1).astype(float))
            loss_rate = 0.001 / max(float(occ_q.sum()), 1.0)
            p_lossy = p_clean.copy()
            # Dephased loss mixture over single-electron loss states
            lost_p = np.zeros_like(p_clean)
            total_lost = 0.0
            for q in range(n):
                bit = 1 << (n - 1 - q)
                for idx_s, x in enumerate(sec):
                    if x & bit and pops[idx_s] > 1e-14:
                        w_q = loss_rate * float(pops[idx_s])
                        e_vec = np.zeros(1 << n, dtype=np.complex128)
                        e_vec[int(x) ^ bit] = 1.0
                        lost_p += w_q * _state_group_probabilities(e_vec, n, g_list)
                        total_lost += w_q
            p_lossy = (1.0 - total_lost) * p_clean + lost_p
            a_amb, n_sec_r, n_loss_r = build_ambient_constraint_matrix(
                n, sec, hf, all_w, single_loss=(case_name == "beh2"), two_loss=False
            )
            a_sec_target = sector_restriction_matrix(bank.words, n, [sec])
            t_idx = [arr[:nt] for arr, nt in zip(idx_g, n_t_g, strict=True)]
            t_masks = [arr[:nt] for arr, nt in zip(masks_g, n_t_g, strict=True)]
            t_signs = [arr[:nt] for arr, nt in zip(signs_g, n_t_g, strict=True)]
            return dict(
                groups=g_list,
                all_words=all_w,
                idx_full=idx_g,
                masks_full=masks_g,
                signs_full=signs_g,
                n_target_by_g=n_t_g,
                t_idx=t_idx,
                t_masks=t_masks,
                t_signs=t_signs,
                p_clean=p_clean,
                p_lossy=p_lossy,
                a_amb=a_amb,
                n_sec=n_sec_r,
                n_loss=n_loss_r,
                a_sec_target=a_sec_target,
                loss_rate=loss_rate,
            )

        lib_exist = _prep_library(existing_groups)
        lib_cal = _prep_library(end_groups_cal)
        lib_pilot_dec = _prep_library(pilot_groups_dec)

        arms = ("baseline", "cal_groups", "sccg_only", "unified_shared", "unified_decoupled")
        mse_acc: dict[str, dict[str, list[float]]] = {sc: {a: [] for a in arms} for sc in scenarios}
        sel_acc: dict[str, dict[str, list[float]]] = {sc: {a: [] for a in arms} for sc in scenarios}
        sccg_added_acc: dict[str, list[int]] = {a: [] for a in arms}

        a0, b0 = t.device(n)
        for fam_id in families:
            rng = np.random.default_rng([20261229, fam_id])
            perm = rng.permutation(n).tolist()
            blk_groups = [perm[:3], perm[3:6]] + [perm[q : q + 2] for q in range(6, n, 2)]
            truth_cal = [(g, t.channel(a0[g], b0[g], True)) for g in blk_groups]
            reg_hist = t.register(truth_cal, n, lib_exist["loss_rate"], rng)
            learned_blocks = scaled_calibration(reg_hist)[1]
            alpha_hat = np.array([m[1, 0] for _, m in mc.calibration(reg_hist)[0]], dtype=float)
            beta_hat = np.array([m[0, 1] for _, m in mc.calibration(reg_hist)[0]], dtype=float)
            id_tables = walsh_transform(np.eye(1 << n, dtype=float))
            def inv_score_fn(tab: np.ndarray) -> np.ndarray:
                return mc.apply(tab, learned_blocks, inverse=True)

            def dual_fn(pr: np.ndarray) -> np.ndarray:
                return mc.apply(pr, [(g, m.T) for g, m in learned_blocks], inverse=True)

            def _solve_dir(word_means: np.ndarray) -> tuple[np.ndarray, float]:
                ents = bank.b["constants"] + bank.b["transform"] @ word_means
                s_hat = bank.layout.matrix(ents[:m_ent])
                h_hat = bank.layout.matrix(ents[m_ent:])
                s_hat = 0.5 * (s_hat + s_hat.conj().T)
                h_hat = 0.5 * (h_hat + h_hat.conj().T)
                s_ev, s_vec = np.linalg.eigh(s_hat)
                keep = s_ev > 1e-10 * max(1.0, float(s_ev[-1]))
                w_m = s_vec[:, keep] / np.sqrt(s_ev[keep])[None, :]
                ev_h, y_h = np.linalg.eigh(0.5 * (w_m.conj().T @ h_hat @ w_m + (w_m.conj().T @ h_hat @ w_m).conj().T))
                v_sol = w_m @ y_h[:, 0]
                return v_sol, float(np.real(ev_h[0]))

            def _make_targets(word_means: np.ndarray) -> np.ndarray:
                ents = bank.b["constants"] + bank.b["transform"] @ word_means
                s_hat = 0.5 * (bank.layout.matrix(ents[:m_ent]) + bank.layout.matrix(ents[:m_ent]).conj().T)
                h_hat = 0.5 * (bank.layout.matrix(ents[m_ent:]) + bank.layout.matrix(ents[m_ent:]).conj().T)
                s_ev, s_vec = np.linalg.eigh(s_hat)
                keep = s_ev > 1e-10 * max(1.0, float(s_ev[-1]))
                if int(np.sum(keep)) < 2:
                    return np.zeros((0, len(bank.words)), dtype=float)
                w_m = s_vec[:, keep] / np.sqrt(s_ev[keep])[None, :]
                ev_h, y_h = np.linalg.eigh(0.5 * (w_m.conj().T @ h_hat @ w_m + (w_m.conj().T @ h_hat @ w_m).conj().T))
                evecs = w_m @ y_h
                e0_h, v0_h = float(np.real(ev_h[0])), evecs[:, 0]
                rows = []
                for j in range(1, len(ev_h)):
                    sc_j = 1.0 / math.sqrt(max(float(np.real(ev_h[j]) - e0_h), 0.05))
                    t_j = bank.target(0.5 * (v0_h + evecs[:, j]), e0_h)[0][:, 0] - 0.25 * (
                        bank.target(v0_h, e0_h)[0][:, 0] + bank.target(evecs[:, j], e0_h)[0][:, 0]
                    )
                    if float(np.max(np.abs(t_j))) > 1e-12:
                        rows.append(sc_j * t_j)
                return np.vstack(rows) if rows else np.zeros((0, len(bank.words)), dtype=float)

            for sc in scenarios:
                if sc == "base":
                    truth_end = truth_cal
                else:
                    a1, b1 = np.clip(a0 * 1.10, 1e-6, 0.45), np.clip(b0 * 1.10, 1e-6, 0.45)
                    truth_end = [(g, t.channel(a1[g], b1[g], True)) for g, _ in truth_cal]

                # Run pilots: (a) 3.92M uniform baseline on lib_exist, (b) 1.96M GLS on lib_cal, (c) 1.96M GLS on lib_pilot_dec
                p_obs_ex = mc.apply(lib_exist["p_lossy"], truth_end)
                p_obs_cal = mc.apply(lib_cal["p_lossy"], truth_end)
                p_obs_dec = mc.apply(lib_pilot_dec["p_lossy"], truth_end)

                # Uniform 3.92M baseline pilot
                rng_p = np.random.default_rng([20270201, fam_id, 0 if sc == "base" else 1])
                c_unif = np.full(len(existing_groups), t.PILOT // len(existing_groups), dtype=np.int64)
                c_unif[: t.PILOT % len(existing_groups)] += 1
                h_unif = np.array([rng_p.multinomial(int(c), p) for c, p in zip(c_unif, p_obs_ex, strict=True)])
                # Simple shot-averaged word means for baseline pilot
                w_unif = walsh_transform(dual_fn(h_unif / c_unif[:, None]))
                w_num = np.zeros(len(bank.words))
                w_den = np.zeros(len(bank.words))
                for g_i, (idx_g, m_g, s_g) in enumerate(zip(lib_exist["t_idx"], lib_exist["t_masks"], lib_exist["t_signs"], strict=True)):
                    np.add.at(w_num, idx_g, float(c_unif[g_i]) * w_unif[g_i, m_g] * s_g)
                    np.add.at(w_den, idx_g, float(c_unif[g_i]))
                v_base, sh_base = _solve_dir(w_num / np.maximum(w_den, 1.0))

                # 1.96M full-covariance GLS pilot on shared calibrated endpoint basis
                gls_shared = SubspaceGLSPilot(
                    n, lib_cal["a_sec_target"], lib_cal["t_idx"], lib_cal["t_masks"], lib_cal["t_signs"],
                    score_transform=inv_score_fn, dual_transform=dual_fn, steps=40,
                )
                est_shared = gls_shared.run(
                    p_obs_cal, t.PILOT // 2, np.random.default_rng([20270202, fam_id, 0 if sc == "base" else 1]),
                    target_builder=_make_targets, direction_solver=_solve_dir,
                )
                assert est_shared.direction is not None and est_shared.shift is not None
                v_sh, sh_sh = est_shared.direction, est_shared.shift

                # 1.96M full-covariance GLS pilot on DECOUPLED pilot basis G_pilot!
                gls_dec = SubspaceGLSPilot(
                    n, lib_pilot_dec["a_sec_target"], lib_pilot_dec["t_idx"], lib_pilot_dec["t_masks"], lib_pilot_dec["t_signs"],
                    score_transform=inv_score_fn, dual_transform=dual_fn, steps=40,
                )
                est_dec = gls_dec.run(
                    p_obs_dec, t.PILOT // 2, np.random.default_rng([20270203, fam_id, 0 if sc == "base" else 1]),
                    target_builder=_make_targets, direction_solver=_solve_dir,
                )
                assert est_dec.direction is not None and est_dec.shift is not None
                v_dec, sh_dec = est_dec.direction, est_dec.shift

                def _eval_arm(
                    arm_name: str,
                    lib_end: dict[str, Any],
                    v_dir: np.ndarray,
                    shift_val: float,
                    pilot_shots: int,
                    *,
                    use_adaptive: bool,
                    use_sccg: bool,
                ) -> tuple[float, float, int]:
                    pool_end = total_shots - pilot_shots
                    target, const = bank.target(v_dir, shift_val)
                    n_all = len(lib_end["all_words"])
                    tpad = np.zeros((n_all, 2), dtype=float)
                    tpad[: len(bank.words)] = target
                    b_rhs = ambient_rhs(lib_end["a_amb"], lib_end["n_sec"], lib_end["n_loss"], tpad, const)

                    # Oracle planning: moments of all target + off-list pure-Z readers come from the
                    # exact state, not from the sampled pilot histograms
                    p_before = lib_end["p_clean"]
                    p_after = mc.apply(p_before, learned_blocks)
                    inv_tables = inv_score_fn(id_tables)
                    n_g_end = len(lib_end["groups"])
                    cov_full: list[np.ndarray] = []
                    wid_full: list[np.ndarray] = []
                    for g_i in range(n_g_end):
                        ms = lib_end["masks_full"][g_i]
                        sg = lib_end["signs_full"][g_i]
                        tab = inv_tables[ms] * sg[:, None]
                        centered = tab - (tab @ p_after[g_i])[:, None]
                        cov_full.append((centered * p_after[g_i]) @ centered.T)
                        wid_full.append(np.ptp(tab, axis=1))
                    ridges = adaptive_ridge([len(m) for m in lib_end["masks_full"]], np.full(n_g_end, 1e5))

                    j_ro_f, scale_ro = readout_block_jacobian(
                        n, p_before, learned_blocks, lib_end["masks_full"], lib_end["signs_full"]
                    )
                    j_dr_f = readout_drift_jacobian(
                        n, p_before, alpha_hat, beta_hat, lib_end["masks_full"], lib_end["signs_full"]
                    )
                    j_lo_f = electron_loss_jacobian(
                        n, p_before, lib_end["all_words"], lib_end["idx_full"],
                        lib_end["masks_full"], lib_end["signs_full"], None,
                        basis=sec, populations=pops, separate=True, loss_model="global_mixture",
                    )
                    j_fix_f = [
                        np.hstack([DEFAULT_DRIFT_PRIOR * jdr, DEFAULT_LOSS_PRIOR * jlo])
                        for jdr, jlo in zip(j_dr_f, j_lo_f, strict=True)
                    ]

                    if not use_adaptive:
                        # Baseline: target readers only, fixed REGISTER calibration, uniform endpoint counts, no drift/loss
                        cal_shots = REGISTER
                        end_cnt = np.full(n_g_end, (pool_end - cal_shots) // n_g_end, dtype=np.int64)
                        end_cnt[: (pool_end - cal_shots) % n_g_end] += 1
                        act_masks = [np.arange(len(lib_end["idx_full"][g])) < lib_end["n_target_by_g"][g] for g in range(n_g_end)]
                        p_act = build_reader_aggregation([lib_end["idx_full"][g][act_masks[g]] for g in range(n_g_end)], n_all)
                        st = solve_sector_qp(
                            [cov_full[g][np.ix_(act_masks[g], act_masks[g])] for g in range(n_g_end)],
                            [wid_full[g][act_masks[g]] for g in range(n_g_end)],
                            ridges, end_cnt.astype(float), None,
                            lib_end["a_amb"] @ p_act, b_rhs,
                        )
                        w_splits = st.weights_by_setting()
                        n_added = 0
                    else:
                        # Step 1: Adaptive pre-drift calibration split + drift/loss-aware counts on target readers
                        t_masks_bool = [np.arange(len(lib_end["idx_full"][g])) < lib_end["n_target_by_g"][g] for g in range(n_g_end)]
                        p_t = build_reader_aggregation([lib_end["idx_full"][g][t_masks_bool[g]] for g in range(n_g_end)], n_all)
                        plan = plan_adaptive_endpoint(
                            [cov_full[g][np.ix_(t_masks_bool[g], t_masks_bool[g])] for g in range(n_g_end)],
                            [wid_full[g][t_masks_bool[g]] for g in range(n_g_end)],
                            ridges,
                            lib_end["a_amb"] @ p_t,
                            b_rhs,
                            pool_end,
                            REGISTER,
                            readout_jac_by_g=[j_ro_f[g][t_masks_bool[g]] for g in range(n_g_end)],
                            readout_unit_scale=scale_ro,
                            fixed_jac_by_g=[j_fix_f[g][t_masks_bool[g]] for g in range(n_g_end)],
                            steps=10,
                        )
                        cal_shots = plan.calibration_shots
                        end_cnt = plan.counts
                        if use_sccg:
                            # Step 2: Compose off-list SCCG expansion on top of calibrated counts & Jacobians!
                            j_comb_f = [
                                np.hstack([j_ro_f[g] * np.sqrt(scale_ro / float(cal_shots))[None, :], j_fix_f[g]])
                                for g in range(n_g_end)
                            ]
                            sccg = run_sccg_expansion(
                                cov_full, wid_full, ridges, end_cnt.astype(float), j_comb_f,
                                lib_end["idx_full"], lib_end["n_target_by_g"],
                                lib_end["a_amb"], b_rhs,
                                max_added=40, batch_size=10,
                            )
                            act_masks = list(sccg.active_masks)
                            w_splits = sccg.final_state.weights_by_setting()
                            n_added = sccg.added_count
                        else:
                            act_masks = t_masks_bool
                            w_splits = list(plan.weights_by_setting)
                            n_added = 0

                    # Recalibrate pre-drift register to exact paid cal_shots
                    if cal_shots > REGISTER:
                        rng_c = np.random.default_rng([20270209, fam_id, cal_shots])
                        extra = cal_shots - REGISTER
                        x_b = mc.bits(n)
                        states_c = np.diag(1.0 - lib_end["loss_rate"] * x_b.sum(1))
                        ii, qq = np.nonzero(x_b)
                        states_c[ii, ii ^ (1 << (n - 1 - qq))] = lib_end["loss_rate"]
                        each, rem = divmod(extra, len(x_b))
                        h_cal = reg_hist + np.array(
                            [rng_c.multinomial(each + int(k < rem), row) for k, row in enumerate(mc.apply(states_c, truth_cal))]
                        )
                        final_blocks = scaled_calibration(h_cal)[1]
                    else:
                        final_blocks = learned_blocks

                    # Population first-order risk on true drifted + lossy endpoint channel
                    tables_rd = []
                    for col in range(2):
                        a_tab = np.zeros((n_g_end, 1 << n), dtype=float)
                        for g_i in range(n_g_end):
                            ms = lib_end["masks_full"][g_i][act_masks[g_i]]
                            sg = lib_end["signs_full"][g_i][act_masks[g_i]]
                            a_tab[g_i, ms] = w_splits[g_i][:, col] * sg
                        tables_rd.append(mc.apply(walsh_transform(a_tab), final_blocks, inverse=True))

                    p_true_end = mc.apply(lib_end["p_lossy"], truth_end)
                    (r_pop, d_pop), cov_pop = estimate(p_true_end * end_cnt[:, None], tables_rd, const, population=True)
                    grad = np.array([1.0 / d_pop, -r_pop / (d_pop * d_pop)])
                    err_mha = 1000.0 * float(shift_val + r_pop / d_pop - exact_root)
                    shot_mha2 = 1e6 * float((np.einsum("i,ijk,j->k", grad, cov_pop, grad) / end_cnt).sum())
                    exact_v = float(np.real(v_dir.conj() @ (h_psi @ v_dir)) / np.real(v_dir.conj() @ (s_psi @ v_dir)))
                    sel_mha = 1000.0 * (exact_v - exact_root)
                    return err_mha * err_mha + shot_mha2, sel_mha, n_added

                arm_configs = {
                    "baseline": (lib_exist, v_base, sh_base, t.PILOT, False, False),
                    "cal_groups": (lib_cal, v_sh, sh_sh, t.PILOT // 2, True, False),
                    "sccg_only": (lib_exist, v_sh, sh_sh, t.PILOT // 2, True, True),
                    "unified_shared": (lib_cal, v_sh, sh_sh, t.PILOT // 2, True, True),
                    "unified_decoupled": (lib_cal, v_dec, sh_dec, t.PILOT // 2, True, True),
                }
                for arm_name, (lib_e, vd, sv, psh, u_ad, u_sc) in arm_configs.items():
                    risk_mse, sel_err, n_add = _eval_arm(
                        arm_name, lib_e, vd, sv, psh, use_adaptive=u_ad, use_sccg=u_sc
                    )
                    mse_acc[sc][arm_name].append(risk_mse)
                    sel_acc[sc][arm_name].append(sel_err)
                    if sc == "base":
                        sccg_added_acc[arm_name].append(n_add)

        scen_out: dict[str, Any] = {}
        for sc in scenarios:
            base_mse = float(np.mean(mse_acc[sc]["baseline"]))
            scen_out[sc] = {
                a: dict(
                    rmse=round(math.sqrt(float(np.mean(mse_acc[sc][a]))), 4),
                    mse_ratio_vs_baseline=round(float(np.mean(mse_acc[sc][a])) / max(base_mse, 1e-15), 4),
                    mean_selection_err=round(float(np.mean(sel_acc[sc][a])), 4),
                )
                for a in arms
            }
        out[case_name] = dict(
            units=units,
            planning_inputs="exact_state_oracle",
            loss_model="global_mixture",
            n_qubits=n,
            n_families=len(families),
            end_cal_replaced_groups=len(set(end_groups_cal) - set(existing_groups)),
            pilot_decoupled_distinct_groups=len(set(pilot_groups_dec) - set(end_groups_cal)),
            mean_sccg_added={a: round(float(np.mean(v)), 2) for a, v in sccg_added_acc.items()},
            scenarios=scen_out,
            elapsed_s=round(time.monotonic() - t0, 2),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/cqc_varsi_cache"))
    ap.add_argument("--output", type=Path, default=Path("benchmarks/varsi_unified_study.json"))
    ap.add_argument("--skip-water", action="store_true", help="skip 16,811-word H2O in Experiment 1")
    ap.add_argument("--exp", choices=("all", "1", "2", "3"), default="all")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "evidence_role": "exploratory_unified_study",
        "total_shots": 16_000_000,
    }
    if args.exp in ("all", "1"):
        print("Running Experiment 1 (Phase 1 Arms A-H, Repacking, Ratio-Aware, H2O scaling)...", flush=True)
        payload["experiment_1_phase1_varsi"] = run_experiment_1_phase1_arms(
            args.cache, include_water=not args.skip_water
        )
    if args.exp in ("all", "2"):
        print("Running Experiment 2 (Calibrated Basis Discovery vs Shot-Only Search)...", flush=True)
        payload["experiment_2_calibrated_discovery"] = run_experiment_2_calibrated_discovery(args.cache)
    if args.exp in ("all", "3"):
        print("Running Experiment 3 (Unified Composition + Decoupled Pilot/Endpoint Bases)...", flush=True)
        payload["experiment_3_unified_composition"] = run_experiment_3_unified_composition(args.cache)
    payload["total_elapsed_s"] = round(time.monotonic() - t_start, 2)

    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} in {payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
