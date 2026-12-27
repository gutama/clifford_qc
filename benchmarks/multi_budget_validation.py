"""Multi-budget validation of the drift-aware planner and efficient pilot at 2M, 4M, 8M, and 16M shots.

Scales pilot and gate-probe budgets proportionally with total budget B while preserving a 160,000-shot
initial readout register floor (320,000 at 16M) so correlated readout blocks remain reliably identified
under the 6-SE scaled_calibration rule across all budgets:

  s = B / 16_000_000 in {1/8, 1/4, 1/2, 1}
  pilot_archived = int(round(3_920_000 * s))        -> 490k, 980k, 1.96M, 3.92M
  pilot_new      = pilot_archived // 2              -> 245k, 490k, 980k,  1.96M
  probe_shots    = int(round(20_000 * s))           -> 2.5k, 5k,   10k,   20k per branch
  reg_0          = max(160_000, int(round(320_000 * s))) -> 160k, 160k, 160k, 320k

At B = 16M, stage budgets and the archived `current/1` arm match pilot_drift.py exactly.
Calibration timing is strictly causal across all budgets:

  Epoch 1 (pre-drift): collect initial register reg_0 and early gate probe on truth_cal, size
    total pre-drift calibration shots N_cal >= reg_0 using ONLY Epoch-1 data and the classical
    Hartree-Fock reference direction e_0, and collect all (N_cal - reg_0) extra register shots
    immediately on truth_cal before any drift occurs.
  Epoch 2 (post-drift): readout drifts to truth_end; run pilot on truth_end and optimize
    endpoint weights/counts on the remaining (pool - N_cal) shots with N_cal locked.

All three arms pay exactly B total shots at every budget:

  current/1  archived pilot, archived planner and existing groups, fixed reg_0 readout calibration
  current    archived pilot, causal drift-aware planner (10% prior), fixed group library
  new        half-size efficient pilot, causal drift-aware planner (10% prior), fixed library

Scenarios: base (no drift), before/drift_random_10, before/drift_common_10, before/drift_jump
(all calibration strictly before drift; drift starts before the pilot, the unfavorable case).
Simulation only. Archived code and records are not changed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import block_diag, coo_matrix, csr_matrix
from scipy.sparse.linalg import splu

from benchmarks import drift_aware_planner as drift
from benchmarks import efficient_pilot as ep
from benchmarks import h2o_adaptive_groups as study
from benchmarks import mixed_channel as mc
from benchmarks import pilot_drift as pd
from benchmarks import planner_stress as stress
from benchmarks import run_mixed_channel as t
from benchmarks.automatic_shot_split import STEPS as PLANNER_STEPS
from benchmarks.automatic_shot_split import readout_jacobian
from benchmarks.h2o_basis_constraints import planning
from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_endpoint_variance import allocate, delta
from benchmarks.h2o_gate_scores import DEPTHS, GateFit, rescale
from benchmarks.h2o_gate_transfer import solve_words
from benchmarks.h2o_pooled_design import estimate, ridge
from benchmarks.h2o_sector_split import SectorSplit, aggregate
from benchmarks.loss_aware_planner import PRIOR as LOSS_PRIOR
from benchmarks.loss_aware_planner import loss_jacobian
from benchmarks.readout_shot_split import REGISTER, summarize
from benchmarks.sccg_readout_groups import scaled_calibration
from paper_calibrated_subspace.covariance import spatial_fit as spatial_fit_shots

BUDGETS = (2_000_000, 4_000_000, 8_000_000, 16_000_000)
REG_FLOOR = 160_000
SCHEMA_VERSION = "multi_budget_validation_v3"
CALIBRATION_TIMING = "pre_drift_locked"
SCENARIOS = ("base", "before/drift_random_10", "before/drift_common_10", "before/drift_jump")
SYSTEMS = pd.SYSTEMS
_CACHE: dict[tuple[str, str], tuple[tuple, list[study.Group]]] = {}
_EXISTING_GROUPS: dict[int, list[study.Group]] = {}


def cached_existing_groups(bank: Any, model: study.Model, cache_dir: Path | None = None) -> list[study.Group]:
    """Return existing_groups(bank, model), cached in memory and optionally on disk."""
    key = id(bank)
    if key in _EXISTING_GROUPS:
        return _EXISTING_GROUPS[key]
    disk = cache_dir / "existing_groups.json" if cache_dir is not None else None
    if disk is not None and disk.exists():
        groups = [tuple(g) for g in json.loads(disk.read_bytes())]
        _EXISTING_GROUPS[key] = groups
        return groups
    groups = study.existing_groups(bank, model)
    _EXISTING_GROUPS[key] = groups
    if disk is not None:
        disk.parent.mkdir(parents=True, exist_ok=True)
        disk.write_text(json.dumps(groups))
    return groups


def stage_budgets(total_shots: int, n: int) -> dict[str, int]:
    """Exact per-stage shot counts summing to total_shots for every arm."""
    if total_shots not in BUDGETS:
        raise ValueError(f"unsupported budget {total_shots}; expected one of {BUDGETS}")
    scale = total_shots / 16_000_000
    pilot_archived = int(round(t.PILOT * scale))
    pilot_new = pilot_archived // 2
    probe_shots = int(round(20_000 * scale))
    reg_0 = max(REG_FLOOR, int(round(REGISTER * scale)))
    early_probes = 4 * probe_shots
    refresh_probes = 3 * n * probe_shots
    gate_probes = early_probes + refresh_probes
    pool_current = total_shots - pilot_archived - gate_probes
    pool_new = total_shots - pilot_new - gate_probes
    endpoint_current = pool_current - reg_0
    assert pilot_archived % 4 == 0 and pilot_new % 2 == 0
    assert endpoint_current > 0 and pool_new > reg_0
    assert pilot_archived + gate_probes + reg_0 + endpoint_current == total_shots
    assert pilot_new + gate_probes + pool_new == total_shots
    return dict(
        total=total_shots,
        pilot_archived=pilot_archived,
        pilot_new=pilot_new,
        probe_shots=probe_shots,
        reg_0=reg_0,
        early_probes=early_probes,
        refresh_probes=refresh_probes,
        gate_probes=gate_probes,
        pool_current=pool_current,
        pool_new=pool_new,
        endpoint_current=endpoint_current,
    )


def assignment_for_shots(alpha: np.ndarray, beta: np.ndarray, reg_shots: int) -> Any:
    """Single-qubit assignment object with parameter_variance matched to reg_shots."""
    cal = t.assignment(alpha, beta)
    if reg_shots != REGISTER:
        cal.cal.parameter_variance = cal.cal.parameter_variance * (REGISTER / float(reg_shots))
    return cal


def single_qubit_fit_shots(hist: np.ndarray) -> Any:
    reg_shots = int(hist.sum())
    alpha, beta = np.array([[m[1, 0], m[0, 1]] for _, m in mc.calibration(hist)[0]]).T
    return assignment_for_shots(alpha, beta, reg_shots)


def probe_with_shots(
    a: np.ndarray,
    b: np.ndarray,
    rates: np.ndarray,
    loss: Any,
    rng: np.random.Generator,
    probe_shots: int,
    early: bool = False,
) -> np.ndarray:
    """Count-parameterized version of run_mixed_channel.probe."""
    n = len(a)
    sites = np.r_[0:n, 0:n:2]
    decay = np.r_[(1 - 4 * rates[:n] / 3) ** 128, (1 - 16 * rates[n:] / 15) ** 128]
    if early:
        sites, decay = sites[[0, n]], decay[[0, n]]
    flip = (1 - decay) / 2
    det = (1 - a - b)[sites]
    return rng.binomial(
        probe_shots,
        np.column_stack((a[sites] + flip * det, b[sites] + (flip + loss * decay) * det)),
    )


def fit_decay_with_shots(readout: Any, errors: np.ndarray, probe_shots: int) -> GateFit:
    """Count-parameterized version of h2o_gate_scores.fit_decay."""
    e = np.asarray(errors)
    if e.shape != (2, 2) or e.dtype.kind not in "iu" or np.any((e < 0) | (e > probe_shots)):
        raise ValueError("invalid gate calibration counts")
    p = e / float(probe_shots)
    contrast = 1 - p.sum(axis=1)
    det = readout.determinants[0]
    if det <= 0 or np.any(contrast <= 0):
        raise ArithmeticError("nonpositive gate or readout calibration contrast")
    inv = -np.log(contrast / det) / DEPTHS
    jac = np.zeros((2, 2 * readout.n + 4))
    jac[:, [0, readout.n]] = -1 / (DEPTHS[:, None] * det)
    jac[0, -4:-2] = 1 / (DEPTHS[0] * contrast[0])
    jac[1, -2:] = 1 / (DEPTHS[1] * contrast[1])
    var = np.r_[readout.parameter_variance, (p * (1 - p) / float(probe_shots)).ravel()]
    return GateFit(inv, jac, var)


def simulate_base(
    state: tuple,
    system: str,
    family: int,
    reg_0: int,
    probe_shots: int,
    pilot_shots: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Budget-parameterized planner_stress.simulate(..., 'base'). Also returns pre-readout pilot law."""
    bank, sector, gates, _, masks, _, rate = state
    n = bank.n
    alpha, beta = t.device(n)
    key = family + 10000 * (1 + t.SYSTEMS.index(system))
    before = np.full(n, rate, dtype=float)
    after = before.copy()
    rng = np.random.default_rng([20261214, key])
    perm = rng.permutation(n).tolist()
    sites = [perm[:3], perm[3:6]] + [perm[q : q + 2] for q in range(6, n, 2)]
    truth = [(g, t.channel(alpha[g], beta[g], True)) for g in sites]
    rates = t.pattern(key, n)
    drift_gate = float(rng.choice([0.8, 1.0, 1.2]))
    occupied = mc.bits(n)[bank.b["record"]["hf_index"]]
    prepared = t.prepare_losses(bank, occupied * after).probs
    p_pre = t.twirl_zz(study.noisy(gates, prepared, dict(zip(t.locations(n), rates, strict=True))), masks)
    p = t.apply(p_pre, truth)
    hist = stress.register(truth, n, before, rng, reg_0)
    cal = single_qubit_fit_shots(hist)
    early_counts = probe_with_shots(alpha, beta, rates, before[[0, 0]], rng, probe_shots, True)
    early = fit_decay_with_shots(cal.cal, early_counts, probe_shots)
    (h,), _ = t.pilot_data(bank, p, cal, key, 10, (pilot_shots,))
    v, shift = t.directions(bank, h, cal, sector)[-1]
    fam = dict(
        seed=family if system == "water" else key,
        alpha=alpha.copy(),
        beta=beta.copy(),
        truth=truth,
        rates=rates,
        drift=drift_gate,
        hist=hist,
        cal=cal,
        early=early,
        v=v,
        shift=shift,
        loss=before[np.r_[0:n, 0:n:2]],
        calibration_loss=before,
        endpoint_loss=after,
    )
    return fam, p_pre


def run_efficient_pilot(pilot_obj: ep.Pilot, probs: np.ndarray, shots: int, seed: int) -> tuple[np.ndarray, float, bool]:
    """efficient_pilot.Pilot.run with a safe uniform Stage-2 fallback if Stage-1 has rank < 2."""
    rng = np.random.default_rng([20270101, seed])
    first = shots // 2
    counts = first // pilot_obj.size + (np.arange(pilot_obj.size) < first % pilot_obj.size)
    hist = np.array([rng.multinomial(int(c), p) for c, p in zip(counts, probs, strict=True)])
    point = solve_words(pilot_obj.bank, pilot_obj.estimate(hist))[0]
    targets = ep.direction_targets(pilot_obj.bank, point)
    fallback = False
    if len(targets) == 0:
        fallback = True
        share = np.full(pilot_obj.size, 1.0 / pilot_obj.size)
    else:
        share = pilot_obj.shares(targets)
    counts2 = proportional(share, shots - first)
    hist += np.array([rng.multinomial(int(c), p) for c, p in zip(counts2, probs, strict=True)])
    assert int(hist.sum()) == shots
    v, shift = solve_words(pilot_obj.bank, pilot_obj.estimate(hist))[1:]
    return v, shift, fallback


def _hist_sha256(hist: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(hist, dtype=np.int64).tobytes()).hexdigest()


def collect_pre_drift_register(fam: dict[str, Any], n: int, shots: int, reg_0: int) -> dict[str, Any]:
    """Epoch 1: collect (shots - reg_0) additional pre-drift register shots from truth_cal before drift."""
    out = dict(fam)
    if shots > reg_0:
        rng = np.random.default_rng([20261227, fam["seed"]])
        out["hist"] = fam["hist"] + stress.register(fam["truth"], n, fam["calibration_loss"], rng, shots - reg_0)
        out["cal"] = single_qubit_fit_shots(out["hist"])
    return out


def apply_post_drift_channel(fam: dict[str, Any], n: int, scenario: str) -> dict[str, Any]:
    """Epoch 2: apply readout drift to truth channel and readout rates without touching pre-drift calibration."""
    _, random, common = drift.DRIFTS[scenario]
    out = dict(fam)
    alpha, beta = np.array(t.device(n), dtype=float)
    if random or common:
        z = np.random.default_rng([20261229, fam["seed"]]).normal(size=(2, n))
        alpha, beta = np.array(t.device(n)) * (1 + common) * np.maximum(1 + random * z, 0.0)
        out["truth"] = [(g, t.channel(alpha[g], beta[g], True)) for g, _ in fam["truth"]]
    if scenario == "drift_jump":
        factor = np.ones(n)
        factor[np.random.default_rng([20261230, fam["seed"]]).integers(n)] = 2.0
        alpha, beta = np.array(t.device(n)) * factor
        out["truth"] = [(g, t.channel(alpha[g], beta[g], True)) for g, _ in fam["truth"]]
    out["alpha"] = alpha
    out["beta"] = beta
    return out


def finish_budget(fam: dict[str, Any], n: int, shots: int, reg_0: int, scenario: str) -> dict[str, Any]:
    """Add pre-drift calibration shots above reg_0, then apply the readout drift scenario."""
    return apply_post_drift_channel(collect_pre_drift_register(fam, n, shots, reg_0), n, scenario)


def choose_pre_drift_calibration(
    bank: Any,
    drift_planner: ReusableDriftPlanner,
    pools: dict[str, int],
) -> dict[str, int]:
    """Epoch 1: size pre-drift calibration shots using ONLY Epoch-1 data and the classical HF reference e_0."""
    m_dim = len(bank.b["record"]["labels"])
    e0 = np.zeros(m_dim)
    e0[0] = 1.0
    target_pre, _ = bank.target(e0, float(bank.exact(e0)))
    return {arm: int(drift_planner.plan(target_pre, pool, None)[2]) for arm, pool in pools.items()}


class ExactFlipWoodburySolver:
    """Exact analytical flip-block + Sherman-Morrison-Woodbury solver for SectorSplit.

    When group covariances are block-diagonal by occupation-flip mask (exact for Hartree-Fock
    reference states, verified to <1e-10 at construction), A B A^T is block-diagonal by flip mask
    and solved directly via sparse LU + low-rank Woodbury update to ~1e-15 defect without CG.
    Automatically falls back to SectorSplit if cross-flip coupling exceeds 1e-10.
    """

    def __init__(
        self,
        idx: list[np.ndarray],
        cov: list[np.ndarray],
        widths: list[np.ndarray],
        penalty: np.ndarray,
        jacobian_base: np.ndarray,
        sector: Any,
        flip: np.ndarray,
    ) -> None:
        self.idx = idx
        self.a = sector
        self.at = sector.T.tocsr()
        self.index = np.concatenate(idx)
        self.cuts = np.cumsum(list(map(len, idx)))[:-1]
        self.jacobian_base = jacobian_base
        self.n_g = len(idx)
        self.size = sector.shape[1]
        self.k_cols = jacobian_base.shape[1]
        self.g_of_row = np.repeat(np.arange(self.n_g, dtype=np.int32), [len(i) for i in idx])

        precision: list[np.ndarray] = []
        max_off = 0.0
        for idx_g, c, width, r in zip(idx, cov, widths, penalty, strict=True):
            q = c.copy()
            q.flat[:: len(q) + 1] += r * np.maximum(1.0, (width / 2.0) ** 2)
            p = cho_solve(cho_factor(q), np.eye(len(q)))
            precision.append(p)
            fg = flip[idx_g]
            diff_mask = fg[:, None] != fg
            if np.any(diff_mask):
                max_off = max(max_off, float(np.max(np.abs(p[diff_mask]))))

        self.use_exact = max_off <= 1e-10
        if not self.use_exact:
            blank = [np.zeros((len(i), 1)) for i in idx]
            self._fallback = SectorSplit(idx, (cov, blank, widths, np.zeros(1)), penalty, sector)
            self._cov = cov
            return

        # Precompute block-diagonal CSR representations of same-flip precision and covariance.
        p_blocks = []
        c_blocks = []
        sf_rows, sf_cols, sf_p, sf_g = [], [], [], []
        for g, (idx_g, p_g, c_g) in enumerate(zip(idx, precision, cov, strict=True)):
            fg = flip[idx_g]
            ri, ci = np.nonzero(fg[:, None] == fg)
            m_g = len(idx_g)
            p_blocks.append(coo_matrix((p_g[ri, ci], (ri, ci)), shape=(m_g, m_g)))
            c_blocks.append(coo_matrix((c_g[ri, ci], (ri, ci)), shape=(m_g, m_g)))
            sf_rows.append(idx_g[ri])
            sf_cols.append(idx_g[ci])
            sf_p.append(p_g[ri, ci])
            sf_g.append(np.full(len(ri), g, dtype=np.int32))

        self.p_all_sf = block_diag(p_blocks, format="csr")
        self.c_all_sf = block_diag(c_blocks, format="csr")
        self.pj_base = self.p_all_sf @ jacobian_base

        jac_split = np.split(jacobian_base, self.cuts)
        pj_split = np.split(self.pj_base, self.cuts)
        self.gram_blocks = np.array([j.T @ pj for j, pj in zip(jac_split, pj_split, strict=True)])
        self.e_sum = csr_matrix(
            (np.ones(len(self.index)), (self.index, np.arange(len(self.index)))),
            shape=(self.size, len(self.index)),
        )

        sf_rows_a = np.concatenate(sf_rows).astype(np.int32)
        sf_cols_a = np.concatenate(sf_cols).astype(np.int32)
        self.sf_p = np.concatenate(sf_p)
        self.sf_g = np.concatenate(sf_g)
        keys = sf_rows_a.astype(np.int64) * self.size + sf_cols_a.astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        self.inv = inv.astype(np.int32)
        self.n_uniq = len(uniq)
        self.b_sf = coo_matrix(
            (np.ones(len(uniq)), ((uniq // self.size).astype(np.int32), (uniq % self.size).astype(np.int32))),
            shape=(self.size, self.size),
        ).tocsr()
        self.b_sf.sort_indices()

    def group_sd(self, weights: list[np.ndarray]) -> np.ndarray:
        if not self.use_exact:
            return np.array([np.sqrt(max(w[:, 0] @ c @ w[:, 0], 0.0)) for w, c in zip(weights, self._cov, strict=True)])
        w0 = np.concatenate([w[:, 0] for w in weights])
        q = w0 * (self.c_all_sf @ w0)
        return np.sqrt(np.maximum(np.bincount(self.g_of_row, weights=q, minlength=self.n_g), 0.0))

    def solve(
        self, target: np.ndarray, counts: np.ndarray, scale_sqrt: np.ndarray | None = None
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        if not self.use_exact:
            u = self.jacobian_base if scale_sqrt is None else self.jacobian_base * scale_sqrt[None, :]
            self._fallback.u = u
            self._fallback.j = np.split(u, self._fallback.cuts)
            return self._fallback.solve(target, counts)

        counts_f = np.asarray(counts, dtype=float)
        du_unscaled = counts_f[self.g_of_row, None] * self.pj_base
        v_unscaled = self.e_sum @ du_unscaled
        av = self.a @ v_unscaled
        gram = np.tensordot(counts_f, self.gram_blocks, 1)
        if scale_sqrt is not None:
            av = av * scale_sqrt[None, :]
            gram = gram * np.outer(scale_sqrt, scale_sqrt)
        gram.flat[:: self.k_cols + 1] += 1.0
        factor = cho_factor(gram, check_finite=False)
        correction = cho_solve(factor, av.T, check_finite=False)

        self.b_sf.data[:] = np.bincount(self.inv, weights=counts_f[self.sf_g] * self.sf_p, minlength=self.n_uniq)
        pre_sf = (self.a @ (self.b_sf @ self.at)).tocsc()
        lu_sf = splu(pre_sf)
        zv = lu_sf.solve(av)
        wood_mat = np.eye(self.k_cols) - correction @ zv
        rhs_mat = self.a @ target
        z0 = lu_sf.solve(rhs_mat)
        dual = z0 + zv @ np.linalg.solve(wood_mat, correction @ z0)

        corr_dual = correction @ dual
        if scale_sqrt is not None:
            unscaled = (self.at @ dual)[self.index] - self.jacobian_base @ (scale_sqrt[:, None] * corr_dual)
        else:
            unscaled = (self.at @ dual)[self.index] - self.jacobian_base @ corr_dual
        w_stacked = counts_f[self.g_of_row, None] * (self.p_all_sf @ unscaled)
        weights = list(np.split(w_stacked, self.cuts))
        err = aggregate(self.idx, weights, self.size) - target
        defect = float(np.max(np.abs(self.a @ err)))
        if defect >= 1e-8:
            raise ArithmeticError(f"sector constraints failed ({defect})")
        return weights, dict(iterations=[0, 0], defect=defect)


class FastDesignOptimizer:
    """Exact shape-bucketed implementation of study.Design.optimize (zero padding waste, ~1e-15 exact)."""

    def __init__(self, design: study.Design, n_words: int) -> None:
        self.design = design
        self.n_words = n_words
        keys = design.left.astype(np.int64) * n_words + design.right.astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        self.inv = inv.astype(np.int32)
        self.n_uniq = len(uniq)
        u_l = (uniq // n_words).astype(np.int32)
        u_r = (uniq % n_words).astype(np.int32)
        u_f = design.flip[u_l]
        u_al, u_ar = design.at[u_l], design.at[u_r]
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for f, b in enumerate(design.rows):
            buckets[b.shape].append(f)
        self.buckets: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for (h, w), fs in buckets.items():
            f_to_pos = {f: i for i, f in enumerate(fs)}
            idx_u = np.flatnonzero(np.isin(u_f, fs))
            pos = np.array([f_to_pos[int(f)] for f in u_f[idx_u]], dtype=np.int32)
            flat_k = (pos * w + u_al[idx_u]) * w + u_ar[idx_u]
            a_blk = np.stack([design.rows[f] for f in fs])
            at_blk = np.ascontiguousarray(a_blk.transpose(0, 2, 1))
            w_idx = np.flatnonzero(np.isin(design.flip, fs))
            w_pos = np.array([f_to_pos[int(f)] for f in design.flip[w_idx]], dtype=np.int32)
            w_at = design.at[w_idx]
            self.buckets.append((len(fs), h, w, idx_u, flat_k, a_blk, at_blk, w_idx, w_pos, w_at))

    def optimize_share(self, target0: np.ndarray, steps: int = 150) -> np.ndarray:
        des = self.design
        share = np.full(des.size, 1.0 / des.size)
        rhs_list = []
        for nb, _, w, _, _, a_blk, _, w_idx, w_pos, w_at in self.buckets:
            u_vec = np.zeros((nb, w))
            u_vec[w_pos, w_at] = target0[w_idx]
            rhs_list.append(np.einsum("frl,fl->fr", a_blk, u_vec)[:, :, None])
        dual = np.empty(self.n_words)
        for _ in range(steps):
            w_u = np.bincount(self.inv, weights=des.value * share[des.owner], minlength=self.n_uniq)
            for (nb, _, w, idx_u, flat_k, a_blk, at_blk, w_idx, w_pos, w_at), rhs in zip(
                self.buckets, rhs_list, strict=True
            ):
                info = np.zeros(nb * w * w)
                info[flat_k] = w_u[idx_u]
                normal = a_blk @ info.reshape(nb, w, w) @ at_blk
                y = np.linalg.solve(normal, rhs)[:, :, 0]
                dual[w_idx] = np.einsum("frl,fr->fl", a_blk, y)[w_pos, w_at]
            price = np.bincount(des.owner, dual[des.left] * des.value * dual[des.right], des.size)
            share = share * np.sqrt(np.maximum(price, 0.0))
            share = np.maximum(share / share.sum(), 1e-9)
            share /= share.sum()
        return share


class ReusableDriftPlanner:
    """Target-independent precomputation for BudgetDriftPlanner (exact to ~1e-12, ~20x faster)."""

    def __init__(
        self,
        groups: study.Groups,
        design: study.Design,
        sector: Any,
        fam: dict[str, Any],
        hf: int,
        *,
        reg_0: int = REGISTER,
        pilot_shots: int = t.PILOT,
        loss_prior: float = LOSS_PRIOR,
        drift_prior: float = drift.DRIFT,
    ) -> None:
        self.groups, self.design, self.reg_0 = groups, design, reg_0
        cal, early = fam["cal"], fam["early"]
        n = groups.n
        rates = study.planned_rates(early)
        before = study.noisy(groups.gates, groups.ideal, {q: rates[len(q) - 1] for q in t.locations(n)})
        after = np.array([study.assignment_probabilities(p, cal.cal.alpha, cal.cal.beta) for p in before])
        after *= pilot_shots / len(after)
        (cov, archived, widths, variances), hits = planning(groups, after, cal, early, groups.loc)
        readout, self.scale = readout_jacobian(groups, before, scaled_calibration(fam["hist"])[1])
        gain = [np.exp(h @ early.log_inverse)[:, None] for h in hits]
        base_jac = np.vstack(
            [np.hstack([j * k, a[:, -4:]]) for j, k, a in zip(readout, gain, archived, strict=True)]
        )
        loss_jac = np.vstack(loss_jacobian(groups, before, hf, gain, separate=True))
        drift_jac = np.vstack(
            drift.drift_jacobian(groups, before, np.asarray(cal.cal.alpha), np.asarray(cal.cal.beta), gain)
        )
        self.jacobian = np.hstack([base_jac, loss_jac, drift_jac])
        self.gate = np.r_[
            variances[-4:],
            np.full(loss_jac.shape[1], loss_prior**2),
            np.full(drift_jac.shape[1], drift_prior**2),
        ]
        self.cov = cov
        self.solver = ExactFlipWoodburySolver(
            groups.idx, cov, widths, ridge(groups.sizes, after.sum(1)), self.jacobian, sector, design.flip
        )
        design.load(groups.groups)
        self.fast_design = FastDesignOptimizer(design, sector.shape[1])

    def terms(self, weights: list[np.ndarray]) -> tuple[np.ndarray, float]:
        sd = self.solver.group_sd(weights)
        size = len(self.scale)
        slope = np.concatenate([w[:, 0] for w in weights]) @ self.jacobian[:, :size]
        return sd, float(slope**2 @ self.scale)

    def plan(self, target: np.ndarray, pool: int, calibration: int | None = None) -> tuple[list[np.ndarray], np.ndarray, int]:
        size = len(self.groups.groups)
        share = self.fast_design.optimize_share(target[:, 0], 150)
        shots = float(calibration if calibration is not None else min(4 * self.reg_0, pool / 2))
        for step in range(PLANNER_STEPS):
            scale_sqrt = np.sqrt(np.r_[self.scale / shots, self.gate])
            weights, _ = self.solver.solve(target, share * (pool - shots), scale_sqrt=scale_sqrt)
            sd, readout = self.terms(weights)
            if step < PLANNER_STEPS - 1:
                share = np.maximum(0.95 * sd / sd.sum() + 0.05 * share, 1e-9)
                share /= share.sum()
                if calibration is None:
                    split = np.sqrt(readout) / (np.sqrt(readout) + sd.sum())
                    shots = float(np.clip(split * pool, self.reg_0, pool / 2))
        spend = int(round(shots))
        counts = 2 + proportional(share, pool - spend - 2 * size)
        return weights, counts, spend


class ReusableRefit:
    """Target-independent precomputation for archived refit_budget (exact to ~1e-12)."""

    def __init__(
        self, groups: study.Groups, sector: Any, fam: dict[str, Any], pilot_shots: int, flip: np.ndarray | None = None
    ) -> None:
        self.groups, self.fam = groups, fam
        cal, early = fam["cal"], fam["early"]
        rates = study.planned_rates(early)
        planned = study.noisy(groups.gates, groups.ideal, {q: rates[len(q) - 1] for q in t.locations(groups.n)})
        h = np.array([study.assignment_probabilities(p, cal.cal.alpha, cal.cal.beta) for p in planned])
        h *= pilot_shots / len(h)
        moments, hits = planning(groups, h, cal, early, groups.loc)
        self.h = h
        self.hits = hits
        if flip is not None:
            cov, jac, widths, variances = moments
            u = np.vstack(jac) * np.sqrt(variances)
            self.solver: Any = ExactFlipWoodburySolver(
                groups.idx, cov, widths, ridge(groups.sizes, h.sum(1)), u, sector, flip
            )
        else:
            self.solver = SectorSplit(groups.idx, moments, ridge(groups.sizes, h.sum(1)), sector)

    def refit(self, target: np.ndarray, const: np.ndarray, start_counts: np.ndarray, steps: int) -> tuple[list[np.ndarray], np.ndarray]:
        counts = start_counts
        cal, early = self.fam["cal"], self.fam["early"]
        for _ in range(steps):
            weights, _ = self.solver.solve(target, counts)
            mu, blocks = estimate(self.h, self.groups.score_tables(rescale(weights, self.hits, early.log_inverse), cal.scores), const)
            counts = allocate(np.sqrt(delta(mu, blocks) * self.h.sum(1)), counts)
        return weights, counts


def evaluate_pre(
    groups: study.Groups,
    p_pre: np.ndarray,
    fam: dict[str, Any],
    weights: list[np.ndarray],
    counts: np.ndarray,
    const: np.ndarray,
    root: float,
    probe_shots: int,
    *,
    refresh_seed_offset: int = 0,
) -> tuple[float, float]:
    """Budget-parameterized evaluate using precomputed pre-readout endpoint distribution p_pre."""
    seed_seq = [20261225, fam["seed"]] if refresh_seed_offset == 0 else [20261225, fam["seed"], refresh_seed_offset]
    rng = np.random.default_rng(seed_seq)
    alpha, beta = fam["alpha"], fam["beta"]
    rates = fam["rates"] * fam["drift"]
    refresh = probe_with_shots(alpha, beta, rates, fam["loss"], rng, probe_shots)
    fit = spatial_fit_shots(fam["cal"].cal, refresh, probe_shots).log_inverse
    learned = scaled_calibration(fam["hist"])[1]
    tables = [t.apply(x, learned, inverse=True) for x in groups.score_tables(rescale(weights, groups.loc, fit))]
    p = t.apply(p_pre, fam["truth"])
    (r, d), cov = estimate(p * counts[:, None], tables, const, population=True)
    g = np.array([1 / d, -r / d**2])
    return 1000 * float(fam["shift"] + r / d - root), 1e6 * float((np.einsum("i,ijk,j->k", g, cov, g) / counts).sum())


def run_family_budget(
    state: tuple,
    system: str,
    family: int,
    library: list[study.Group],
    total_shots: int,
    drifts: tuple[str, ...] = pd.DRIFTS,
    cache_dir: Path | None = None,
    *,
    post_drift_seed_offset: int = 0,
) -> dict[str, Any]:
    """Run all three arms across base and before-pilot drift with strictly causal Epoch-1 calibration."""
    name = "water" if system == pd.EQUILIBRIUM else system
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    cfg = stage_budgets(total_shots, n)
    fam, p_pilot_arch_pre = simulate_base(state, name, family, cfg["reg_0"], cfg["probe_shots"], cfg["pilot_archived"])
    key = family + 10000 * (1 + t.SYSTEMS.index(name))
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    design = study.Design(model, sector, bank.words)
    old, new = (
        study.Groups(bank, model, g, fam["endpoint_loss"])
        for g in (cached_existing_groups(bank, model, cache_dir), library)
    )
    # Precompute target-independent pilot/endpoint pre-readout distributions and planner solvers ONCE!
    rates_pilot = dict(zip(t.locations(n), fam["rates"], strict=True))
    rates_end = dict(zip(t.locations(n), fam["rates"] * fam["drift"], strict=True))
    p_pilot_new_pre = t.twirl_zz(study.noisy(new.gates, new.lossy, rates_pilot), new.zz)
    p_end_old_pre = t.twirl_zz(study.noisy(old.gates, old.lossy, rates_end), old.zz)
    p_end_new_pre = t.twirl_zz(study.noisy(new.gates, new.lossy, rates_end), new.zz)

    refitter = ReusableRefit(old, sector, fam, cfg["pilot_archived"], flip=design.flip)
    drift_planner = ReusableDriftPlanner(
        new, design, sector, fam, hf, reg_0=cfg["reg_0"], pilot_shots=cfg["pilot_archived"]
    )
    pilot_obj = ep.Pilot(bank, new, design, fam)
    start = study.uniform(cfg["endpoint_current"], len(old.groups))

    # --- EPOCH 1 (STRICTLY PRE-DRIFT ON truth_cal) ---
    # Size and immediately collect all extra pre-drift calibration shots using ONLY Epoch-1 data!
    pre_cal_shots = choose_pre_drift_calibration(
        bank, drift_planner, {"current": cfg["pool_current"], "new": cfg["pool_new"]}
    )
    pre_fam = {
        "current/1": fam,
        "current": collect_pre_drift_register(fam, n, pre_cal_shots["current"], cfg["reg_0"]),
        "new": collect_pre_drift_register(fam, n, pre_cal_shots["new"], cfg["reg_0"]),
    }
    pre_drift_audit = {
        arm: dict(shots=int(pre_fam[arm]["hist"].sum()), hist_sha256=_hist_sha256(pre_fam[arm]["hist"]))
        for arm in ("current/1", "current", "new")
    }

    # --- EPOCH 2 (POST-DRIFT ON truth_end; pre-drift calibration is locked!) ---
    scenarios: dict[str, dict[str, Any]] = {}
    for seen in (None, *drifts):
        label = "base" if seen is None else f"before/{seen}"
        scenario = "base" if seen is None else seen
        shown_truth = fam["truth"] if seen is None else apply_post_drift_channel(fam, n, seen)["truth"]
        if seen is None and post_drift_seed_offset == 0:
            v_arch, shift_arch = fam["v"], fam["shift"]
        else:
            arch_key = key + 997 * post_drift_seed_offset
            (h_arch,), _ = t.pilot_data(
                bank, t.apply(p_pilot_arch_pre, shown_truth), fam["cal"], arch_key, 10, (cfg["pilot_archived"],)
            )
            v_arch, shift_arch = t.directions(bank, h_arch, fam["cal"], sector)[-1]
        v_new, shift_new, fallback = run_efficient_pilot(
            pilot_obj, t.apply(p_pilot_new_pre, shown_truth), cfg["pilot_new"], fam["seed"] + 997 * post_drift_seed_offset
        )
        plans: dict[str, tuple] = {}
        for arm, (a, b), pool, p_shots in (
            ("current", (v_arch, shift_arch), cfg["pool_current"], cfg["pilot_archived"]),
            ("new", (v_new, shift_new), cfg["pool_new"], cfg["pilot_new"]),
        ):
            target, const = bank.target(a, b)
            if arm == "current":
                this_c1 = pre_fam["current/1"] | dict(v=a, shift=b)
                w_old, c_old = refitter.refit(target, const, start, 3)
                assert int(c_old.sum()) + cfg["reg_0"] + cfg["pilot_archived"] + cfg["gate_probes"] == total_shots
                plans["current/1"] = (old, p_end_old_pre, this_c1, const, w_old, c_old, cfg["reg_0"], False)
            locked_cal = pre_cal_shots[arm]
            this_arm = pre_fam[arm] | dict(v=a, shift=b)
            w_p, c_p, s_p = drift_planner.plan(target, pool, locked_cal)
            assert int(s_p) == locked_cal
            assert int(c_p.sum()) + int(s_p) + p_shots + cfg["gate_probes"] == total_shots
            plans[arm] = (new, p_end_new_pre, this_arm, const, w_p, c_p, int(s_p), fallback if arm == "new" else False)
        arms: dict[str, Any] = {}
        for arm, (groups, p_pre, this, const, weights, counts, shots, fb) in plans.items():
            final = apply_post_drift_channel(this, n, scenario)
            error, shot = evaluate_pre(
                groups, p_pre, final, weights, counts, const, bank.root, cfg["probe_shots"],
                refresh_seed_offset=post_drift_seed_offset,
            )
            arms[arm] = dict(
                error=error,
                shot=shot,
                calibration=int(shots),
                endpoint=int(counts.sum()),
                direction=1000 * float(bank.exact(this["v"]) - bank.root),
                pilot_fallback=bool(fb),
            )
        scenarios[label] = arms
    return dict(
        system=system,
        family=family,
        budget=total_shots,
        stages=cfg,
        pre_drift_calibration=pre_drift_audit,
        scenarios=scenarios,
    )


def report(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for s in rows[0]["scenarios"]:
        arms = [r["scenarios"][s] for r in rows]
        out[s] = summarize([dict(arms=a) for a in arms])
        for arm, values in out[s].items():
            values["direction"] = float(np.mean([a[arm]["direction"] for a in arms]))
            values["calibration"] = float(np.mean([a[arm]["calibration"] for a in arms]))
            values["endpoint"] = float(np.mean([a[arm]["endpoint"] for a in arms]))
        alone = summarize([dict(arms={"current/1": a["current"], "new": a["new"]}) for a in arms])["new"]
        out[s]["new"] |= dict(
            pilot_ratio=alone["ratio"],
            pilot_interval=alone["ratio_interval"],
            pilot_better=alone["better"],
        )
    return out


def read_cached_rows(
    path: Path, schema: str, system: str, families: list[int], budget: int | None = None,
) -> list[dict[str, Any]] | None:
    """Only reuse matching family rows with a complete, invariant calibration audit."""
    try:
        part = json.loads(path.read_bytes())
        if part["schema_version"] != schema or part["calibration_timing"] != CALIBRATION_TIMING:
            return None
        rows = part["rows"]
        if not isinstance(rows, list) or len(rows) != len(families):
            return None
        for family, row in zip(families, rows, strict=True):
            if row["system"] != system or row["family"] != family or row.get("budget") != budget:
                return None
            audit = row["pre_drift_calibration"]
            scenarios = row["scenarios"]
            if not isinstance(scenarios, dict) or set(scenarios) != set(SCENARIOS):
                return None
            for arm in ("current/1", "current", "new"):
                digest = audit[arm]["hist_sha256"]
                shots = audit[arm]["shots"]
                if not isinstance(digest, str) or len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
                    return None
                if type(shots) is not int or shots <= 0:
                    return None
                if any(arms[arm]["calibration"] != shots for arms in scenarios.values()):
                    return None
        return rows
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        # Old, incomplete or interrupted writes are cache misses.
        return None


def write_cached_rows(path: Path, schema: str, rows: list[dict[str, Any]]) -> None:
    """Use the same versioned format for individual and aggregate checkpoints."""
    part = dict(schema_version=schema, calibration_timing=CALIBRATION_TIMING, rows=rows)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        json.dump(part, tmp, sort_keys=True, separators=(",", ":"))
    Path(tmp.name).replace(path)


def _one(task: tuple[str, int, int, str, str]) -> dict[str, Any]:
    system, family, budget, cache, part_dir = task
    tag = f"{budget // 1_000_000}M"
    f_file = Path(part_dir) / f"fam_{system}_{tag}_{family}.json"
    cached = read_cached_rows(f_file, SCHEMA_VERSION, system, [family], budget)
    if cached is not None:
        return cached[0]
    key = (system, cache)
    if key not in _CACHE:
        _CACHE[key] = pd.load(system, Path(cache))
    state, library = _CACHE[key]
    row = run_family_budget(state, system, family, library, budget, cache_dir=Path(cache))
    write_cached_rows(f_file, SCHEMA_VERSION, [row])
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    ap.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=list(BUDGETS))
    ap.add_argument("--start", type=int, default=9800)
    ap.add_argument("--n-mol", type=int, default=24)
    ap.add_argument("--n-water", type=int, default=8)
    ap.add_argument("--families", type=int, nargs="+", help="optional explicit family list to precompute into part-dir")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/clifford_qc_multibudget_cache"))
    ap.add_argument("--part-dir", type=Path, default=Path("/tmp/clifford_qc_multibudget_parts_v3"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--output", type=Path, default=Path("benchmarks/multi_budget_validation.json"))
    args = ap.parse_args()

    args.part_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    result: dict[str, Any] = dict(
        schema_version=SCHEMA_VERSION,
        calibration_timing=CALIBRATION_TIMING,
        budgets=list(args.budgets),
        reg_floor=REG_FLOOR,
        drift_prior=drift.DRIFT,
        pilot_scale=pd.SCALE,
        systems={},
    )
    for system in args.systems:
        count = args.n_water if system in ("water", pd.EQUILIBRIUM) else args.n_mol
        fams = list(args.families) if args.families else list(range(args.start, args.start + count))
        sys_cache = args.cache / system
        pd.load(system, sys_cache)
        sys_out: dict[str, Any] = dict(families=fams, budgets={})
        for budget in args.budgets:
            tag = f"{budget // 1_000_000}M"
            pfile = args.part_dir / f"{system}_{tag}.json"
            tb = time.monotonic()
            rows = None if args.families else read_cached_rows(pfile, SCHEMA_VERSION, system, fams, budget)
            if rows is None:
                tasks = [(system, f, budget, str(sys_cache), str(args.part_dir)) for f in fams]
                if args.jobs > 1:
                    with ProcessPoolExecutor(args.jobs) as pool:
                        rows = list(pool.map(_one, tasks))
                else:
                    rows = [_one(task) for task in tasks]
                if not args.families:
                    write_cached_rows(pfile, SCHEMA_VERSION, rows)
            if args.families:
                print(f"{system:12s} {tag:4s} families {fams} cached ({round(time.monotonic()-tb,1):.1f}s)", flush=True)
                continue
            summary = report(rows)
            b_rec = dict(budget=budget, elapsed_s=round(time.monotonic() - tb, 1), summary=summary, rows=rows)
            sys_out["budgets"][tag] = b_rec
            s_base = summary["base"]["new"]
            s_rand = summary["before/drift_random_10"]["new"]
            s_comm = summary["before/drift_common_10"]["new"]
            s_jump = summary["before/drift_jump"]["new"]
            print(
                f"{system:12s} {tag:4s} ({round(time.monotonic()-tb,1):5.1f}s) | "
                f"base {s_base['ratio']:.3f} | rand10 {s_rand['ratio']:.3f} | "
                f"comm10 {s_comm['ratio']:.3f} | jump {s_jump['ratio']:.3f} | "
                f"RMSE new={s_rand['rmse']:.3f} vs cur={summary['before/drift_random_10']['current/1']['rmse']:.3f} mHa",
                flush=True,
            )
        result["systems"][system] = sys_out
    if args.families:
        return  # Precomputation must leave the published record intact.
    result["elapsed_s"] = round(time.monotonic() - t0, 1)
    args.output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"wrote {args.output} ({result['elapsed_s']}s)")


if __name__ == "__main__":
    main()
