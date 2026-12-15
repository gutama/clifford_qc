"""Secondary BeH2 planning experiment with matched endpoint covariance and leakage regularization."""

from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_basis_constraints import planning
from benchmarks.h2o_basis_diagnostics import diagonals
from benchmarks.h2o_endpoint_variance import allocate
from benchmarks.h2o_pooled_design import draw, ridge, walsh
from benchmarks.mixed_channel import apply, calibration, twirl_zz, xor_law
from paper_calibrated_subspace.oracle import setup_family, law
from paper_calibrated_subspace.replay import records


def design(bank, a, loc, inputs, cal, early, v, s, model, masked, penalty, goal="penalty"):
    target, const = bank.target(v, s)
    (_, jac, _, var), hits = planning(bank, inputs, cal, early, loc)
    # Early gates only. The assignment model is estimated from the mixed register.
    log = np.maximum(early.log_inverse, 0.0)
    rates = np.r_[
        np.repeat(0.75 * (1 - np.exp(-log[0])), 8),
        np.repeat(15 / 16 * (1 - np.exp(-log[1] / 2)), 4),
    ]
    pre = law(bank.probs, [z.clifford.gates for z in bank.b["settings"]], rates, 8, 1.0)
    if masked:
        flip = xor_law(model)
        op = flip[np.arange(256)[:, None] ^ np.arange(256)]
    else:
        op = apply(np.eye(256), model)
    probs = pre @ op
    inverse = np.linalg.solve(op, walsh(np.eye(256)))
    cov, means, blocks = [], [], []
    for z, m, sign, h, r in zip(
        probs, bank.masks, bank.sign, hits, ridge(bank.sizes, inputs.sum(1)), strict=True
    ):
        table = inverse[:, m] * (sign * np.exp(h @ early.log_inverse))
        mean = z @ table
        means.append(mean)
        block = ((table - mean).T * z) @ (table - mean)
        cov.append(block)
        blocks.append(block + r * np.diag(np.maximum(1, np.max(abs(table), axis=0) ** 2)))
    idx = np.concatenate(bank.idx)
    A = a.toarray()
    B = A[:, idx]
    L = diagonals(bank.words, np.eye(len(target)), np.zeros(len(target)), 240, 8)[1:5]
    U = np.vstack(jac) * np.sqrt(var)
    extra = U @ U.T + penalty * L[:, idx].T @ L[:, idx]
    rhs = A @ target
    obj = L @ target
    if goal in ("zeroR", "strong"):
        obj[:, 0] = -const[0]
    elif goal == "both":
        B = np.vstack([B, L[:, idx]])
        rhs = np.vstack([rhs, np.tile(-const, (len(L), 1))])
        assert np.linalg.matrix_rank(B) == 110
    linear = penalty * L[:, idx].T @ obj
    counts = np.full(len(loc), 11200000 // len(loc))
    for _ in range(3):
        q = block_diag(*(c / k for c, k in zip(blocks, counts, strict=True))) + extra
        factor = cho_factor(q)
        base = cho_solve(factor, linear)
        inv = cho_solve(factor, B.T)
        w = base + inv @ np.linalg.solve(B @ inv, rhs - B @ base)
        assert np.max(abs(B @ w - rhs)) < 1e-8
        weights = np.split(w, np.cumsum(bank.sizes)[:-1])
        r, d = const + np.concatenate(means) @ w
        assert d > 0.05
        grad = np.array([1 / d, -r / d**2])
        sd = [
            np.sqrt(max(0.0, (z @ grad) @ c @ (z @ grad)))
            for z, c in zip(weights, cov, strict=True)
        ]
        counts = allocate(np.asarray(sd), counts)
    return weights, counts


def family(state, row, data):
    bank, a, gates, loc, masks, prepared, loss = state
    truth, rates, model, cal, early, inputs, (v, s), _ = setup_family(state, row, data)
    pre = twirl_zz(law(prepared, gates, rates, 8, row["drift"]), masks)
    fit = t.spatial_fit(cal.cal, data["refresh"])
    target, const = bank.target(v, s)
    alpha = calibration(data["hist"])[-1]
    for mask in (False, True):
        p = apply(pre, truth)
        if mask:
            flip = xor_law(apply(np.eye(256), truth))
            p = pre @ flip[np.arange(256)[:, None] ^ np.arange(256)]
        for policy in ("shared", "matched", "penalty"):
            if policy == "shared":
                w = np.split(data["w"], np.cumsum(bank.sizes)[:-1])
                counts = data["observed_16"].sum(1).astype(int)
            else:
                w, counts = design(
                    bank,
                    a,
                    loc,
                    inputs,
                    cal,
                    early,
                    v,
                    s,
                    data["hist"] / data["hist"].sum(1)[:, None] if mask else model,
                    mask,
                    0.001**2 / 4 if policy == "penalty" else 0.0,
                )
            assert counts.sum() == 11200000
            scaled = t.rescale(w, loc, fit.log_inverse)
            tables = (
                bank.score_tables(scaled, lambda x: walsh(x / alpha))
                if mask
                else [apply(z, model, inverse=True) for z in bank.score_tables(scaled)]
            )
            # Identical seed label across plans for each arm. No calibration or planning on endpoint data.
            h = draw(p, counts, [2026121504, row["family"], int(mask)])
            err, _, _ = t.measure(h, tables, const, s, bank.root)
            (r, d), cov = t.estimate(p, tables, const, population=True)
            grad = np.array([1 / d, -r / d**2])
            var = grad @ (cov / counts).sum(2) @ grad
            diff = np.zeros_like(target)
            np.add.at(diff, np.concatenate(bank.idx), np.vstack(w))
            defect = diagonals(bank.words, diff - target, np.zeros(2), 240, 8)[1:5]
            yield dict(
                family=row["family"],
                mask=int(mask),
                plan=policy,
                error=err,
                expected=1000 * (s + r / d - bank.root),
                shot_var=1e6 * var,
                residual_defect=np.linalg.norm(defect[:, 0]) / 2,
                denominator_defect=np.linalg.norm(defect[:, 1]) / 2,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    state = t.setup("beh2", args.cache)
    with args.dest.open("w") as f:
        writer = None
        for r in records("beh2"):
            with np.load(args.cache / f"beh2_{r['family']}.npz") as src:
                for item in family(state, r, dict(src)):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(item), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(item)
