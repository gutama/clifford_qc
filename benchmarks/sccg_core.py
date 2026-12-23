"""Core off-list reader representation, ambient constraints, moments, and evaluation for SCCG."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import itertools
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, vstack

from benchmarks import audit_offlist_readers as rp01
from benchmarks import run_mixed_channel as t
from benchmarks import run_ordinary_confirmation as roc
from benchmarks import run_recent_device as recent
from benchmarks.h2o_pooled_design import Bank, digest, draw, estimate, ridge, walsh
from benchmarks.h2o_spatial_refresh import location_hits
from benchmarks.mixed_channel import apply, bits, calibration, register, twirl_zz
from benchmarks.sector_pilot import blocks
from paper_calibrated_subspace import replay as rp
from paper_calibrated_subspace.cancellation import features
from paper_calibrated_subspace.covariance import (
    Analysis,
    block_gradient,
    gate_partials,
    lift,
    register_variance,
)
from paper_calibrated_subspace.oracle import law
from paper_calibrated_subspace.review_stress import amplitudes

TOL = 1e-10
FIVE_CLASSES = ("null", "representable", "block_comp", "pt0_only", "dead")


@dataclass
class ExpandedBank:
    """Common padded word universe and per-setting target/off-list reader tables."""

    name: str
    bank: Any
    n: int
    hf: int
    basis: np.ndarray
    gates: list[Any]
    all_words: np.ndarray  # target words first, then sorted off-list words
    n_target_words: int
    # Target slots grouped by setting (exact match to bank.idx/masks/sign)
    target_idx: list[np.ndarray]
    target_masks: list[np.ndarray]
    target_signs: list[np.ndarray]
    target_loc: list[np.ndarray]
    # Off-list slots grouped by setting
    off_idx: list[np.ndarray]
    off_masks: list[np.ndarray]
    off_signs: list[np.ndarray]
    off_loc: list[np.ndarray]
    # Flat off-list slot table aligned with audit_offlist_readers.census()
    off_rows: np.ndarray  # (n_off_slots, 4): setting, word_code, sign, mask
    off_word_ids: np.ndarray  # index into all_words for each off-list slot
    off_loc_flat: np.ndarray  # (n_off_slots, n_locs)
    # 5-class classification (protected mode: spin sector + HF single-loss diagonals)
    word_class_sector: np.ndarray  # length n_off_words, values 0..4 into FIVE_CLASSES
    word_class_protected: np.ndarray
    slot_class_protected: np.ndarray
    # Structural tags per off-list word (length n_off_words)
    off_is_pure_z: np.ndarray
    off_slot_multiplicity: np.ndarray
    off_hits_1loss: np.ndarray
    off_hits_2loss: np.ndarray
    off_hits_fixed_pair: np.ndarray
    off_hits_vacuum: np.ndarray
    off_coherence_safe: np.ndarray
    # Rank accounting
    rank_sector: tuple[int, int]
    rank_protected: tuple[int, int]
    signed_map_sha256: str


def single_loss_states(n: int, hf: int) -> np.ndarray:
    """Occupied-site single-electron-loss basis indices, MSB-first qubit order."""
    return np.array([hf ^ (1 << q) for q in range(n - 1, -1, -1) if hf & (1 << q)], dtype=int)


def two_loss_states(n: int, hf: int) -> np.ndarray:
    """All unordered two-electron-loss basis indices from occupied HF orbitals."""
    occ = [q for q in range(n - 1, -1, -1) if hf & (1 << q)]
    return np.array(
        [hf ^ (1 << a) ^ (1 << b) for a, b in itertools.combinations(occ, 2)],
        dtype=int,
    )


def word_bitmasks(words: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (flip_x, phase_z, y_count) for packed Pauli words."""
    w = np.asarray(words, dtype=np.int64)
    letters = (w[:, None] >> (2 * np.arange(n))) & 3
    bit_wts = 1 << np.arange(n - 1, -1, -1)
    flip = ((letters == 1) | (letters == 2)) @ bit_wts
    phase = (letters >= 2) @ bit_wts
    y_count = (letters == 2).sum(axis=1)
    return flip, phase, y_count


def classify_five_way(
    n: int,
    basis: np.ndarray,
    hf: int,
    targets: np.ndarray,
    candidates: np.ndarray,
    cand_multiplicities: np.ndarray,
    *,
    protected: bool,
) -> tuple[np.ndarray, int, int]:
    """Decompose off-list words into (null, representable, block_comp, pt0_only, dead).

    Uses exact (flip, #Y mod 2) ambient real action blocks. A word outside
    range(B_target) is:
      - block_comp (2) if its out-of-span residual lies in the support of ker(R_out);
      - pt0_only   (3) if not cross-word compensable, but appears in >= 2 settings;
      - dead       (4) if single-setting and linearly independent of all other out-of-span words.
    """
    words = np.concatenate((targets, candidates)).astype(np.int64)
    labels = np.zeros(len(candidates), dtype=np.int8)
    if not len(words):
        return labels, 0, 0
    flip, phase, y_count = word_bitmasks(words, n)
    key = 2 * flip + (y_count % 2)
    parity = np.array([i.bit_count() % 2 for i in range(1 << n)])
    loss = single_loss_states(n, hf)
    old_rank = new_rank = 0
    n_t = len(targets)
    order = np.argsort(key, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        x = flip[group[0]]
        inputs = basis[np.isin(basis ^ x, basis) & (basis <= (basis ^ x))]
        if protected and x == 0:
            inputs = np.r_[inputs, loss].astype(int)
        if not len(inputs):
            continue
        matrix = 1.0 - 2.0 * parity[inputs[:, None] & phase[group]]
        # Keep exact signed phase (-1)**(y_count // 2) for ambient consistency
        sign_y = 1.0 - 2.0 * ((y_count[group] // 2) % 2)
        matrix = matrix * sign_y[None, :]
        count = int(np.count_nonzero(group < n_t))
        old_u, singular, _ = np.linalg.svd(matrix[:, :count], full_matrices=False)
        rank = int(np.count_nonzero(singular > TOL))
        old_rank += rank
        new_rank += rank
        if count == len(group):
            continue
        old_u = old_u[:, :rank]
        added = matrix[:, count:]
        residual = added - old_u @ (old_u.T @ added)
        cand_pos = group[count:] - n_t
        res_norms = np.linalg.norm(residual, axis=0)
        in_span = res_norms <= TOL
        labels[cand_pos[in_span]] = 1
        out_local = np.flatnonzero(~in_span)
        if len(out_local):
            r_out = residual[:, out_local]
            _, sr, vt = np.linalg.svd(r_out, full_matrices=True)
            rk_out = int(np.count_nonzero(sr > TOL))
            new_rank += rk_out
            null_basis = vt[rk_out:].T  # shape (len(out_local), null_dim)
            in_cross = (
                np.linalg.norm(null_basis, axis=1) > TOL
                if null_basis.shape[1]
                else np.zeros(len(out_local), dtype=bool)
            )
            for idx_loc, is_cross in zip(out_local, in_cross, strict=True):
                c_id = int(cand_pos[idx_loc])
                if is_cross:
                    labels[c_id] = 2
                elif cand_multiplicities[c_id] >= 2:
                    labels[c_id] = 3
                else:
                    labels[c_id] = 4
    return labels, old_rank, new_rank


def build_expanded_bank(name: str, bank: Any) -> ExpandedBank:
    """Build unified target + off-list reader tables and 5-class structural audit."""
    n = bank.n
    hf = int(bank.b["record"]["hf_index"])
    basis = blocks(n)[0]
    gates = [s.clifford.gates for s in bank.b["settings"]]
    off_rows, digest_hex = rp01.census(bank)

    target_words = np.asarray(bank.words, dtype=np.int64)
    off_words, inverse = np.unique(off_rows[:, 1].astype(np.int64), return_inverse=True)
    all_words = np.concatenate((target_words, off_words))
    n_target = len(target_words)
    off_word_ids = n_target + inverse
    mult = np.bincount(inverse, minlength=len(off_words))

    cls_sec, r_sec_old, r_sec_new = classify_five_way(
        n, basis, hf, target_words, off_words, mult, protected=False
    )
    cls_prot, r_prot_old, r_prot_new = classify_five_way(
        n, basis, hf, target_words, off_words, mult, protected=True
    )

    # Per-setting tables
    n_settings = len(bank.idx)
    target_idx = [np.asarray(x, dtype=np.int64) for x in bank.idx]
    target_masks = [np.asarray(x, dtype=np.int64) for x in bank.masks]
    target_signs = [np.asarray(x, dtype=float) for x in bank.sign]
    target_loc = [location_hits(g, m, n) for g, m in zip(gates, target_masks, strict=True)]

    off_idx: list[np.ndarray] = []
    off_masks: list[np.ndarray] = []
    off_signs: list[np.ndarray] = []
    off_loc: list[np.ndarray] = []
    g_col = off_rows[:, 0]
    cuts = np.searchsorted(g_col, np.arange(n_settings + 1))
    for g in range(n_settings):
        sl = slice(cuts[g], cuts[g + 1])
        m_g = off_rows[sl, 3].astype(np.int64)
        off_idx.append(off_word_ids[sl].astype(np.int64))
        off_masks.append(m_g)
        off_signs.append(off_rows[sl, 2].astype(float))
        off_loc.append(location_hits(gates[g], m_g, n))
    off_loc_flat = np.vstack(off_loc)

    # Coherent cross-block & pure-Z tags
    flip_off, _, _ = word_bitmasks(off_words, n)
    off_is_pure_z = flip_off == 0
    flips_1l = set(int(hf ^ s) for s in single_loss_states(n, hf))
    flips_2l = set(int(hf ^ s) for s in two_loss_states(n, hf))
    occ_msb = [q for q in range(n - 1, -1, -1) if hf & (1 << q)]
    fixed_pair_state = hf ^ (1 << occ_msb[0]) ^ (1 << occ_msb[1])
    flip_fixed_pair = int(hf ^ fixed_pair_state)
    off_hits_1loss = np.isin(flip_off, list(flips_1l))
    off_hits_2loss = np.isin(flip_off, list(flips_2l))
    off_hits_fixed_pair = flip_off == flip_fixed_pair
    off_hits_vacuum = flip_off == hf
    off_coherence_safe = ~(off_hits_1loss | off_hits_2loss | off_hits_vacuum)

    return ExpandedBank(
        name=name,
        bank=bank,
        n=n,
        hf=hf,
        basis=basis,
        gates=gates,
        all_words=all_words,
        n_target_words=n_target,
        target_idx=target_idx,
        target_masks=target_masks,
        target_signs=target_signs,
        target_loc=target_loc,
        off_idx=off_idx,
        off_masks=off_masks,
        off_signs=off_signs,
        off_loc=off_loc,
        off_rows=off_rows,
        off_word_ids=off_word_ids,
        off_loc_flat=off_loc_flat,
        word_class_sector=cls_sec,
        word_class_protected=cls_prot,
        slot_class_protected=cls_prot[inverse],
        off_is_pure_z=off_is_pure_z,
        off_slot_multiplicity=mult,
        off_hits_1loss=off_hits_1loss,
        off_hits_2loss=off_hits_2loss,
        off_hits_fixed_pair=off_hits_fixed_pair,
        off_hits_vacuum=off_hits_vacuum,
        off_coherence_safe=off_coherence_safe,
        rank_sector=(r_sec_old, r_sec_new),
        rank_protected=(r_prot_old, r_prot_new),
        signed_map_sha256=digest_hex,
    )


def build_ambient_word_matrix(
    n: int,
    basis: np.ndarray,
    hf: int,
    words: np.ndarray,
    *,
    single_loss: bool = True,
    two_loss: bool = False,
) -> tuple[csr_matrix, int, int]:
    """Build exact signed ambient action matrix A_amb in fixed coordinates.

    Returns (A_amb, n_sector_rows, n_loss_rows) where:
      - rows [:n_sector_rows] encode the exact real/imaginary upper-triangle spin-sector
        matrix entries (b, b^flip) with exact signs (-1)**(#Y // 2) * (-1)**popcount(b & z);
      - rows [n_sector_rows:] encode pure-Z diagonal evaluations on single-loss (and
        optionally two-loss) determinants, whose RHS is -const (identity offset).
    """
    words = np.asarray(words, dtype=np.int64)
    flip, phase, y_count = word_bitmasks(words, n)
    key = 2 * flip + (y_count % 2)
    parity = np.array([i.bit_count() % 2 for i in range(1 << n)])
    sign_y = 1.0 - 2.0 * ((y_count // 2) % 2)

    rows_i: list[np.ndarray] = []
    cols_j: list[np.ndarray] = []
    vals_v: list[np.ndarray] = []
    row_offset = 0

    order = np.argsort(key, kind="stable")
    if len(order):
        for group in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
            x = int(flip[group[0]])
            inputs = basis[np.isin(basis ^ x, basis) & (basis <= (basis ^ x))]
            if not len(inputs):
                continue
            mat = (1.0 - 2.0 * parity[inputs[:, None] & phase[group]]) * sign_y[group][None, :]
            nr, nc = mat.shape
            r_grid = np.repeat(np.arange(row_offset, row_offset + nr, dtype=np.int32), nc)
            c_grid = np.tile(group.astype(np.int32), nr)
            rows_i.append(r_grid)
            cols_j.append(c_grid)
            vals_v.append(mat.ravel())
            row_offset += nr

    n_sector_rows = row_offset
    loss_states_list = []
    if single_loss:
        loss_states_list.append(single_loss_states(n, hf))
    if two_loss:
        loss_states_list.append(two_loss_states(n, hf))

    n_loss_rows = 0
    if loss_states_list:
        loss_states = np.concatenate(loss_states_list)
        z_cols = np.flatnonzero(flip == 0)
        if len(z_cols):
            mat_l = 1.0 - 2.0 * parity[loss_states[:, None] & phase[z_cols]]
            nr, nc = mat_l.shape
            r_grid = np.repeat(np.arange(row_offset, row_offset + nr, dtype=np.int32), nc)
            c_grid = np.tile(z_cols.astype(np.int32), nr)
            rows_i.append(r_grid)
            cols_j.append(c_grid)
            vals_v.append(mat_l.ravel())
        n_loss_rows = len(loss_states)
        row_offset += n_loss_rows

    if rows_i:
        a_amb = csr_matrix(
            (np.concatenate(vals_v), (np.concatenate(rows_i), np.concatenate(cols_j))),
            shape=(row_offset, len(words)),
        )
    else:
        a_amb = csr_matrix((row_offset, len(words)), dtype=float)
    return a_amb, n_sector_rows, n_loss_rows


def loss_diagonal_matrix(n: int, states: np.ndarray, words: np.ndarray) -> csr_matrix:
    """Evaluate nonidentity pure-Z Pauli words on a list of basis states."""
    words = np.asarray(words, dtype=np.int64)
    flip, phase, _ = word_bitmasks(words, n)
    z_cols = np.flatnonzero(flip == 0)
    if not len(z_cols) or not len(states):
        return csr_matrix((len(states), len(words)), dtype=float)
    parity = np.array([i.bit_count() % 2 for i in range(1 << n)])
    mat = 1.0 - 2.0 * parity[np.asarray(states, dtype=int)[:, None] & phase[z_cols]]
    nr, nc = mat.shape
    rows = np.repeat(np.arange(nr, dtype=np.int32), nc)
    cols = np.tile(z_cols.astype(np.int32), nr)
    return csr_matrix((mat.ravel(), (rows, cols)), shape=(nr, len(words)))


def build_reader_aggregation(idx_by_g: list[np.ndarray], n_words: int) -> csr_matrix:
    """Unsigned 0/1 reader-to-word aggregation matrix P (shape: n_words x n_readers)."""
    cols_word = np.concatenate(idx_by_g).astype(np.int32)
    n_readers = len(cols_word)
    reader_idx = np.arange(n_readers, dtype=np.int32)
    return csr_matrix(
        (np.ones(n_readers, dtype=float), (cols_word, reader_idx)),
        shape=(n_words, n_readers),
    )


def pad_target(target: np.ndarray, n_all_words: int) -> np.ndarray:
    """Pad (n_target_words, k) target vector with zeros to the common word universe."""
    out = np.zeros((n_all_words, target.shape[1]), dtype=float)
    out[: len(target)] = target
    return out


def ambient_rhs(
    a_amb: csr_matrix,
    n_sector_rows: int,
    n_loss_rows: int,
    target_padded: np.ndarray,
    const: np.ndarray,
) -> np.ndarray:
    """Compute exact ambient RHS b = [A_sec c; -const * 1] for columns (R, D)."""
    b_sec = a_amb[:n_sector_rows] @ target_padded
    if n_loss_rows == 0:
        return b_sec
    b_loss = np.tile(-np.asarray(const, dtype=float)[None, :], (n_loss_rows, 1))
    return np.vstack([b_sec, b_loss])


def moments_for_readers(
    est: Analysis,
    prob: np.ndarray,
    factor: np.ndarray,
    masks_by_g: list[np.ndarray],
    signs_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
    pilot_counts: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Corrected counting covariances, SE-scaled calibration Jacobians, and score ranges.

    Exact generalization of paper_calibrated_subspace.cancellation.moments() to arbitrary
    reader selections (including off-list masks). Half-range is widths[g] / 2.
    """
    n = est.n
    sizes = [len(m) for m in masks_by_g]
    g_arr = np.repeat(np.arange(len(sizes)), sizes)
    m_arr = np.concatenate(masks_by_g).astype(np.int64)
    sign_arr = np.concatenate(signs_by_g).astype(float)
    loc_arr = np.vstack(loc_by_g)

    scale = sign_arr * np.exp(loc_arr @ est.fit.log_inverse)
    z = walsh(apply(prob, est.dual))
    bits_n = bits(n)
    j_parts = []
    for sites, mat in est.blocks:
        k = len(mat)
        sites_bits = 1 << (n - 1 - np.array(sites))
        local = bits(len(sites)) @ sites_bits
        complement = m_arr & ~int(sites_bits.sum())
        w_mat = walsh(np.eye(k))
        partial = z[g_arr[:, None], complement[:, None] | local] @ w_mat / k
        index = bits_n[m_arr][:, sites] @ (1 << np.arange(len(sites) - 1, -1, -1))
        scores = np.linalg.solve(mat.T, w_mat).T[index]
        j_parts.append(-(scores[:, :, None] * partial[:, None, :]).reshape(len(m_arr), -1))

    gate = z[g_arr, m_arr, None] * (loc_arr @ est.fit.gradient)
    # Optional derivative of attenuation logs on the learned assignment blocks (joint ZZ probe).
    block_jac = getattr(est, "log_block_gradient", None)
    if block_jac is not None:
        extra = z[g_arr, m_arr, None] * (loc_arr @ block_jac)
        ends = np.cumsum([j.shape[1] for j in j_parts])[:-1]
        j_parts = [j + e for j, e in zip(j_parts, np.split(extra, ends, axis=1), strict=True)]
    assignment = np.column_stack([*j_parts, gate[:, : 2 * n]]) @ factor
    p_ref = est.refresh.ravel() / est.refresh_shots
    refresh = gate[:, 2 * n :] * np.sqrt(p_ref * (1.0 - p_ref) / est.refresh_shots)
    u_all = np.column_stack([assignment, refresh]) * scale[:, None]

    cuts = np.cumsum(sizes)[:-1]
    tables_full = apply(walsh(np.eye(1 << n)), est.blocks, inverse=True)
    cov: list[np.ndarray] = []
    widths: list[np.ndarray] = []
    for i, rows in enumerate(np.split(np.arange(len(m_arr)), cuts)):
        if len(rows) == 0:
            cov.append(np.zeros((0, 0), dtype=float))
            widths.append(np.zeros(0, dtype=float))
            continue
        table = tables_full[m_arr[rows]] * scale[rows, None]
        centered = table - (table @ prob[i])[:, None]
        c_mat = (centered * prob[i]) @ centered.T
        if pilot_counts is not None:
            c_mat *= pilot_counts[i] / (pilot_counts[i] - 1)
        cov.append(c_mat)
        widths.append(np.ptp(table, axis=1))
    return cov, list(np.split(u_all, cuts)), widths


def score_tables_general(
    est: Analysis,
    w_by_g: list[np.ndarray],
    masks_by_g: list[np.ndarray],
    signs_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Build per-setting corrected score tables for arbitrary reader weights (R, D)."""
    n_settings = len(w_by_g)
    shape = (n_settings, 1 << est.n)
    w_all = np.vstack(w_by_g)
    sign_arr = np.concatenate(signs_by_g)
    loc_arr = np.vstack(loc_by_g)
    scale = sign_arr * np.exp(loc_arr @ est.fit.log_inverse)
    scaled_w = w_all * scale[:, None]

    sizes = [len(m) for m in masks_by_g]
    g_arr = np.repeat(np.arange(n_settings), sizes)
    m_arr = np.concatenate(masks_by_g).astype(np.int64)

    tables = []
    for col in scaled_w.T:
        values = np.zeros(shape, dtype=float)
        np.add.at(values, (g_arr, m_arr), col)
        tables.append(apply(walsh(values), est.blocks, inverse=True))
    return tables, scaled_w


def interval_general(
    est: Analysis,
    h: np.ndarray,
    tables: list[np.ndarray],
    scaled_w: np.ndarray,
    masks_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
    const: np.ndarray,
    den_floor: float = 0.05,
) -> tuple[float | None, float, np.ndarray | None]:
    """Fixed-plan covariance interval from observed histogram h for arbitrary readers."""
    (r, d), cov = estimate(h, tables, const)
    if not np.isfinite([r, d]).all() or d <= den_floor:
        return None, float(d), None
    g_vec = np.array([1.0 / d, -r / (d**2)])
    p = h / h.sum(1)[:, None]
    w_lin = scaled_w @ g_vec
    score = tables[0] * g_vec[0] + tables[1] * g_vec[1]
    grad = lift(block_gradient(p, score, est.blocks, est.n), est.n)

    sizes = [len(m) for m in masks_by_g]
    g_arr = np.repeat(np.arange(len(sizes)), sizes)
    m_arr = np.concatenate(masks_by_g).astype(np.int64)
    loc_arr = np.vstack(loc_by_g)
    means = walsh(apply(p, est.dual))
    moments_lin = means[g_arr, m_arr] * w_lin
    shared, de = gate_partials(est.fit, loc_arr, moments_lin, est.n)
    grad += shared
    block_jac = getattr(est, "log_block_gradient", None)
    if block_jac is not None:
        flat = (moments_lin @ loc_arr) @ block_jac
        ends = np.cumsum([len(m) ** 2 for _, m in est.blocks])[:-1]
        grad += lift([(s, v.reshape(len(m), len(m)))
                      for (s, m), v in zip(est.blocks, np.split(flat, ends), strict=True)], est.n)

    shot = float(g_vec @ cov.sum(2) @ g_vec)
    reg = register_variance(est.hist, grad)
    p_ref = est.refresh.ravel() / est.refresh_shots
    gate = float((de**2) @ (p_ref * (1.0 - p_ref) / est.refresh_shots))
    return float(r / d), float(d), np.array([shot, reg, gate]) * 1e6


def evaluate_general(
    est: Analysis,
    w_by_g: list[np.ndarray],
    masks_by_g: list[np.ndarray],
    signs_by_g: list[np.ndarray],
    loc_by_g: list[np.ndarray],
    const: np.ndarray,
    dirty: np.ndarray,
    clean: np.ndarray,
    counts: np.ndarray,
    shift: float,
    root: float,
    exact_v: float,
    hist: np.ndarray,
    den_floor: float = 0.05,
) -> dict[str, Any]:
    """Evaluate unregularized endpoint variance, calibration variance, bias, draw, and coverage.

    Logs denominator failures explicitly instead of aborting or conditioning them away.
    """
    tables, scaled_w = score_tables_general(est, w_by_g, masks_by_g, signs_by_g, loc_by_g)
    (r, d), c = estimate(dirty, tables, const, population=True)
    (r0, d0), c0 = estimate(clean, tables, const, population=True)
    pop_failed = bool((not np.isfinite([r, d, r0, d0]).all()) or min(d, d0) <= den_floor)

    ratio_obs, d_obs, parts_obs = interval_general(
        est, hist, tables, scaled_w, masks_by_g, loc_by_g, const, den_floor=den_floor
    )
    draw_failed = ratio_obs is None or parts_obs is None

    if pop_failed:
        return dict(
            pop_failed=True,
            draw_failed=draw_failed,
            denominator=float(d),
            denominator_obs=float(d_obs),
            shot=float("nan"),
            cal=float("nan"),
            reg=float("nan"),
            refresh=float("nan"),
            loss=float("nan"),
            error=float("nan"),
            endpoint_error=float("nan"),
            selection_error=float(1000.0 * (exact_v - root)),
            clean_mse=float("nan"),
            mse=float("nan"),
            draw=float("nan"),
            draw_endpoint=float("nan"),
            half_width=float("nan"),
            covered_root=False,
            covered_sel=False,
            tables=tables,
        )

    g_vec = np.array([1.0 / d, -r / (d**2)])
    shot = float(1e6 * (g_vec @ (c / counts).sum(2) @ g_vec))
    _, _, parts_pop = interval_general(
        est, dirty * counts[:, None], tables, scaled_w, masks_by_g, loc_by_g, const, den_floor=den_floor
    )
    assert parts_pop is not None
    reg_pop, ref_pop = float(parts_pop[1]), float(parts_pop[2])
    cal_pop = reg_pop + ref_pop

    sel_err = float(1000.0 * (exact_v - root))
    err_root = float(1000.0 * (shift + r / d - root))
    err_end = float(1000.0 * (shift + r / d - exact_v))
    loss_shift = float(1000.0 * (r / d - r0 / d0))
    g0 = np.array([1.0 / d0, -r0 / (d0**2)])
    clean_mse = float((err_root - loss_shift) ** 2 + 1e6 * (g0 @ (c0 / counts).sum(2) @ g0))
    mse_pred = float(err_root**2 + shot)

    if draw_failed:
        draw_root = float("nan")
        draw_end = float("nan")
        half_w = float("nan")
        cov_root = False
        cov_sel = False
    else:
        assert ratio_obs is not None and parts_obs is not None
        draw_root = float(1000.0 * (shift + ratio_obs - root))
        draw_end = float(1000.0 * (shift + ratio_obs - exact_v))
        half_w = float(1.96 * np.sqrt(max(0.0, float(parts_obs.sum()))))
        cov_root = bool(abs(draw_root) <= half_w)
        cov_sel = bool(abs(draw_end) <= half_w)

    return dict(
        pop_failed=False,
        draw_failed=draw_failed,
        denominator=float(d),
        denominator_obs=float(d_obs),
        shot=shot,
        cal=cal_pop,
        reg=reg_pop,
        refresh=ref_pop,
        loss=loss_shift,
        error=err_root,
        endpoint_error=err_end,
        selection_error=sel_err,
        clean_mse=clean_mse,
        mse=mse_pred,
        draw=draw_root,
        draw_endpoint=draw_end,
        half_width=half_w,
        covered_root=cov_root,
        covered_sel=cov_sel,
        tables=tables,
    )


def build_beh2_stresses(state: Any) -> dict[str, np.ndarray]:
    """Ideal circuit probabilities for all BeH2 leakage and correlated-input stresses."""
    bank, _, gates, _, _, prep, _ = state

    def amp(idx: int) -> np.ndarray:
        return np.array([amplitudes(g, idx) for g in gates])

    hf = amp(240)
    holes = [128 >> i for i in range(4)]
    one = np.mean([abs(amp(240 ^ x)) ** 2 for x in holes], axis=0)
    two = np.mean([abs(amp(240 ^ x ^ y)) ** 2 for x, y in itertools.combinations(holes, 2)], axis=0)
    pair_amp = amp(48)  # |00110000>
    vac_amp = amp(0)
    corr_amp = amp(60)  # |00111100> (in spin sector)

    return dict(
        triple=0.997 * bank.probs + 0.003 * one,
        double=0.999 * bank.probs + 0.001 * two,
        pair_mix=0.999 * bank.probs + 0.001 * abs(pair_amp) ** 2,
        pair_coh_0=abs(np.sqrt(0.999) * hf + np.sqrt(0.001) * pair_amp) ** 2,
        pair_coh_pi2=abs(np.sqrt(0.999) * hf + 1j * np.sqrt(0.001) * pair_amp) ** 2,
        pair_coh_pi=abs(np.sqrt(0.999) * hf - np.sqrt(0.001) * pair_amp) ** 2,
        vac_mix=0.999 * bank.probs + 0.001 * abs(vac_amp) ** 2,
        vac_coh_0=abs(np.sqrt(0.999) * hf + np.sqrt(0.001) * vac_amp) ** 2,
        vac_coh_pi=abs(np.sqrt(0.999) * hf - np.sqrt(0.001) * vac_amp) ** 2,
        corr_q20=abs(np.sqrt(0.8) * hf + np.sqrt(0.2) * corr_amp) ** 2,
        corr_q50=abs(np.sqrt(0.5) * hf + np.sqrt(0.5) * corr_amp) ** 2,
    )


def evaluate_stresses(
    tables: list[np.ndarray],
    const: np.ndarray,
    counts: np.ndarray,
    shift: float,
    root: float,
    clean_error: float,
    noisy_stresses: dict[str, np.ndarray],
    den_floor: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Evaluate population shift and predicted MSE across all stress distributions."""
    out: dict[str, dict[str, float]] = {}
    for tag, p in noisy_stresses.items():
        (r, d), cov = estimate(p, tables, const, population=True)
        if not np.isfinite([r, d]).all() or d <= den_floor:
            out[tag] = dict(failed=1.0, shift=float("nan"), mse=float("nan"), shot=float("nan"))
            continue
        g_vec = np.array([1.0 / d, -r / (d**2)])
        shot = float(1e6 * (g_vec @ (cov / counts).sum(2) @ g_vec))
        err = float(1000.0 * (shift + r / d - root))
        out[tag] = dict(
            failed=0.0,
            shift=err - clean_error,
            error=err,
            shot=shot,
            mse=err**2 + shot,
            den=float(d),
        )
    return out


@contextmanager
def device_profile(profile: str):
    """Temporarily bind readout marginals and channel without leaking global state."""
    orig_t_dev, orig_t_ch = t.device, t.channel
    orig_rp_dev, orig_rp_ch = rp.device, rp.channel
    try:
        if profile == "boston":
            dev_fn, _ = recent.marginals("boston")
            t.device = dev_fn
            t.channel = recent.capped_channel
            rp.device = dev_fn
            rp.channel = recent.capped_channel
        elif profile != "guadalupe":
            raise ValueError(f"unsupported profile: {profile}")
        yield
    finally:
        t.device, t.channel = orig_t_dev, orig_t_ch
        rp.device, rp.channel = orig_rp_dev, orig_rp_ch


def pilot_halves(
    bank: Any,
    pilot_prob: np.ndarray,
    cal: Any,
    key: int,
    stream: int = 10,
    budget: int = t.PILOT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (h_full, h_half1, h_half2) matching run_ordinary_confirmation.pilot_data()."""
    stage = budget // 4
    counts = roc.uniform(stage, len(pilot_prob))
    halves = []
    for k in (0, 2):
        first = roc.prefixes(pilot_prob, [counts], key, stream + k)[0]
        adapt = roc.adaptive(bank, first, cal, stage)
        second = roc.prefixes(pilot_prob, [adapt], key, stream + k + 1)[0]
        halves.append(first + second)
    h1, h2 = halves
    h_full = h1 + h2
    assert int(h_full.sum()) == budget
    return h_full, h1, h2


def simulate_family(
    state: Any,
    bank_name: str,
    family_id: int,
    *,
    profile: str = "guadalupe",
    extra_cal_epoch: bool = False,
) -> dict[str, Any]:
    """Simulate one complete family at 16M shots with pilot halves and optional 2nd cal epoch."""
    if not (0 <= family_id < 10000):
        raise ValueError(f"family_id {family_id} must satisfy 0 <= family_id < 10000 to avoid RNG collision")
    with device_profile(profile):
        row = t.trial(state, bank_name, family_id)
        data = rp.replay(state, row)

        bank, a_sec, gates, loc, masks, prep, loss_prob = state
        n = bank.n
        key = family_id + 10000 * (1 + t.SYSTEMS.index(bank_name))
        a0, b0 = t.device(n)
        truth = [(g, t.channel(a0[g], b0[g], True)) for g in row["groups"]]
        rates = t.pattern(key, n)
        drift = float(row["drift"])

        def dist(src: np.ndarray, d_factor: float) -> np.ndarray:
            return apply(twirl_zz(law(src, gates, rates, n, d_factor), masks), truth)

        pilot_law = dist(prep, 1.0)
        dirty_law = dist(prep, drift)
        clean_law = dist(bank.probs, drift)

        est = Analysis(data)
        est.arm("learned")
        cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in est.sites]).T)
        h_full, h1, h2 = pilot_halves(bank, pilot_law, cal, key)
        v, shift = t.directions(bank, h_full, cal, a_sec)[-1]
        target, const = bank.target(v, shift)
        np.testing.assert_allclose(est.const, const, atol=1e-11, rtol=0)

        out: dict[str, Any] = dict(
            bank_name=bank_name,
            profile=profile,
            family=family_id,
            row=row,
            data=data,
            est=est,
            factor=features(est),
            hist=data["observed_16"].astype(np.int64),
            counts=data["observed_16"].sum(1).astype(np.int64),
            h_full=h_full,
            h_half1=h1,
            h_half2=h2,
            v=v,
            shift=float(shift),
            exact_v=float(bank.exact(v)),
            root=float(bank.root),
            target=target,
            const=const,
            pilot_law=pilot_law,
            dirty_law=dirty_law,
            clean_law=clean_law,
            truth=truth,
            rates=rates,
            drift=drift,
            dist_fn=dist,
        )

        if extra_cal_epoch:
            # Independent calibration epoch (disjoint seed, same hidden channel & drift)
            rng2 = np.random.default_rng([2026121901, key])
            hist2 = register(truth, n, loss_prob, rng2)
            refresh2 = t.probe(a0, b0, rates * drift, loss_prob, rng2)
            data2 = dict(data, hist=hist2, refresh=refresh2)
            est2 = Analysis(data2)
            est2.arm("learned")
            out["est_cal2"] = est2
            out["factor_cal2"] = features(est2)

        return out


def load_bank_state(name: str, cache_dir: Path | None = None) -> tuple[Any, ExpandedBank]:
    """Load standard mixed-channel state + ExpandedBank for any of the four banks."""
    if name == "water" and cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Use Bank(cache_file) cleanly without version-pin error
        bank = Bank(cache_dir / "water_cache.json")
        n = bank.n
        gates = [s.clifford.gates for s in bank.b["settings"]]
        loc = [location_hits(g, m, n) for g, m in zip(gates, bank.masks, strict=True)]
        sector = t.restrictions(bank.words, n, blocks(n)[:1])
        occ = bits(n)[bank.b["record"]["hf_index"]]
        loss_p = 0.001 / occ.sum()
        prepared = t.prepare_losses(bank, occ * loss_p).probs
        state = (bank, sector, gates, loc, [t.zz_masks(g, n) for g in gates], prepared, loss_p)
    else:
        state = t.setup(name, cache_dir or Path("/tmp"))
    eb = build_expanded_bank(name, state[0])
    return state, eb
