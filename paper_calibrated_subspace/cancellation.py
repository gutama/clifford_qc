"""Paired, fixed-allocation calibration sensitivity test on mixed-channel records."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import ridge, walsh, digest
from benchmarks.h2o_sector_split import SectorSplit, aggregate
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law
from paper_calibrated_subspace.replay import records, replay


def features(est):
    """Factor the shared stratified register covariance in local coordinates."""
    hist, n = est.hist, est.n
    x, y = np.nonzero(hist)
    size = hist.sum(1)
    bits = t.bits(n)
    parts = []
    for sites, mat in est.blocks:
        k = len(mat)
        index = bits[:, sites] @ (1 << np.arange(len(sites) - 1, -1, -1))
        col = index[y] * k + index[x]
        parts.append(
            csr_matrix(
                (np.full(len(x), k / len(hist)), (np.arange(len(x)), col)), shape=(len(x), k * k)
            )
        )
    # Include the two singleton flip probabilities per site from the SAME register.
    flip = bits[x] != bits[y]
    parts.append(csr_matrix(np.hstack([flip * (bits[x] == j) for j in (0, 1)]) * (2 / len(hist))))
    f = hstack(parts, format="csr")
    p = hist[x, y] / size[x]
    mean = csr_matrix((p, (x, np.arange(len(x)))), shape=(len(hist), len(x))) @ f
    cov = f.T @ f.multiply((p / size[x])[:, None]) - mean.T @ mean.multiply(1 / size[:, None])
    vals, vec = np.linalg.eigh(cov.toarray())
    assert vals.min() > -1e-15
    keep = vals > 1e-18
    return vec[:, keep] * np.sqrt(vals[keep])


def moments(est, prob, factor, pilot_counts=None):
    """Corrected counting covariance and SE-scaled Jacobian of every reader."""
    n, g, m = est.n, est.g, est.masks
    scale = est.sign * np.exp(est.loc @ est.fit.log_inverse)
    z = walsh(t.apply(prob, est.dual))
    j = []
    for sites, mat in est.blocks:
        # Undo only the local Walsh transform. The remaining parity is
        # fixed on the spectators. Differentiate B^-T on this local score.
        k = len(mat)
        sites_bits = 1 << (n - 1 - np.array(sites))
        local = t.bits(len(sites)) @ sites_bits
        complement = m & ~sites_bits.sum()
        w = walsh(np.eye(k))
        partial = z[g[:, None], complement[:, None] | local] @ w / k
        index = t.bits(n)[m][:, sites] @ (1 << np.arange(len(sites) - 1, -1, -1))
        scores = np.linalg.solve(mat.T, w).T[index]
        j.append(-(scores[:, :, None] * partial[:, None, :]).reshape(len(m), -1))
    gate = z[g, m, None] * (est.loc @ est.fit.gradient)
    assignment = np.column_stack([*j, gate[:, : 2 * n]]) @ factor
    p = est.refresh.ravel() / est.refresh_shots
    refresh = gate[:, 2 * n :] * np.sqrt(p * (1 - p) / est.refresh_shots)
    u = np.column_stack([assignment, refresh]) * scale[:, None]
    cuts = np.flatnonzero(np.diff(g)) + 1
    tables = t.apply(walsh(np.eye(1 << n)), est.blocks, inverse=True)
    cov, widths = [], []
    for i, rows in enumerate(np.split(np.arange(len(m)), cuts)):
        table = tables[m[rows]] * scale[rows, None]
        centered = table - (table @ prob[i])[:, None]
        c = (centered * prob[i]) @ centered.T
        if pilot_counts is not None:
            c *= pilot_counts[i] / (pilot_counts[i] - 1)
        cov.append(c)
        widths.append(np.ptp(table, axis=1))
    return cov, np.split(u, cuts), widths, np.ones(u.shape[1])


def evaluate(est, w, dirty, clean, counts, s, root, hist):
    est.w = w
    est.arm("learned")
    (r, d), c = t.estimate(dirty, est.tables, est.const, population=True)
    (r0, d0), c0 = t.estimate(clean, est.tables, est.const, population=True)
    assert min(d, d0) > 0.05
    g = np.array([1 / d, -r / d**2])
    shot = 1e6 * g @ (c / counts).sum(2) @ g
    _, _, parts = est.interval(dirty * counts[:, None])
    error = 1000 * (s + r / d - root)
    loss = 1000 * (r / d - r0 / d0)
    g0 = np.array([1 / d0, -r0 / d0**2])
    clean_mse = (error - loss) ** 2 + 1e6 * g0 @ (c0 / counts).sum(2) @ g0
    sample = t.measure(hist, est.tables, est.const, s, root)[0]
    return dict(
        shot=shot,
        cal=sum(parts[1:]),
        loss=loss,
        error=error,
        draw=sample,
        denominator=d,
        clean_mse=clean_mse,
        mse=error**2 + shot,
    ), g


def protected(bank, a, target, const):
    """Add full zero diagonals on each occupied-site loss to the affine target."""
    n = bank.n
    hf = bank.b["record"]["hf_index"]
    lost = np.array([hf ^ (1 << q) for q in range(n) if hf & (1 << q)])
    letters = (np.array(bank.words)[:, None] >> (2 * np.arange(n))) & 3
    diagonal = ((letters == 0) | (letters == 3)).all(1)
    loss = (1.0 - 2 * ((t.bits(n)[lost] @ (letters == 3).T) % 2)) * diagonal
    # Orthogonalize against the spin rows so the sector solver can use
    # an equivalent feasible representative with the original sector action.
    free = loss - (a.T @ (a @ loss.T)).T
    shift = free.T @ np.linalg.solve(free @ free.T, -const - loss @ target)
    assert np.max(abs(a @ shift)) < 1e-9
    assert np.max(abs(loss @ (target + shift) + const)) < 1e-9
    return vstack([a, csr_matrix(loss)], format="csr"), target + shift


def family(state, row, data):
    bank, a, gates, loc, masks, prep, _ = state
    n, name, i = bank.n, row["system"], row["family"]
    key = i + 10000 * (1 + t.SYSTEMS.index(name))
    est = Analysis(data)
    est.arm("learned")
    hist = data["observed_16"].astype(np.int64)
    counts = hist.sum(1)
    assert digest(hist) == row["results"][3]["observed"]
    assert counts.sum() + t.PILOT + 400000 + 60000 * n == 16000000
    assert digest(est.hist) == row["register"] and est.refresh.tolist() == row["refresh"]
    assert digest(data["w"]) == row["plan"]["steps"][-1][1]
    a0, b0 = t.device(n)
    truth = [(g, t.channel(a0[g], b0[g], True)) for g in row["groups"]]
    rates = t.pattern(key, n)

    def distribution(source, drift):
        return t.apply(t.twirl_zz(law(source, gates, rates, n, drift), masks), truth)

    pilot = distribution(prep, 1.0)
    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in est.sites]).T)
    (h,), receipt = t.pilot_data(bank, pilot, cal, key, 10, (t.PILOT,))
    assert receipt == row["pilot"]
    v, s = t.directions(bank, h, cal, a)[-1]
    target, const = bank.target(v, s)
    np.testing.assert_allclose(est.const, const, atol=1e-11, rtol=0)
    dirty, clean = (distribution(p, row["drift"]) for p in (prep, bank.probs))
    factor = features(est)
    sizes = h.sum(1)
    penalty = ridge(bank.sizes, sizes)
    original, _ = evaluate(est, data["w"], dirty, clean, counts, s, bank.root, hist)
    assert abs(original["draw"] - row["results"][3]["learned"][0]) < 1e-7
    meta = dict(bank=name, family=i)
    yield dict(**meta, source="original", coupled=1, **original)
    for source, p in (("endpoint", dirty), ("population", pilot), ("finite", h / sizes[:, None])):
        cov, jac, widths, var = moments(est, p, factor, sizes if source == "finite" else None)
        if source == "endpoint":
            oracle = np.vstack(jac)
        plans = [(source, 0, a, target), (source, 1, a, target)]
        if source == "finite":
            plans.append(("protected", 1, *protected(bank, a, target, const)))
        for label, coupled, constraint, rhs in plans:
            inputs = cov, jac, widths, var * coupled
            weights, _ = SectorSplit(bank.idx, inputs, penalty, constraint).solve(rhs, counts)
            assert np.max(abs(a @ (aggregate(bank.idx, weights, len(target)) - target))) < 1e-8
            w = np.vstack(weights)
            metrics, g = evaluate(est, w, dirty, clean, counts, s, bank.root, hist)
            # Compare the per-reader factor against the independent ratio derivative.
            check = 1e6 * np.linalg.norm((w @ g) @ oracle) ** 2
            np.testing.assert_allclose(check, metrics["cal"], atol=1e-10, rtol=1e-8)
            yield dict(**meta, source=label, coupled=coupled, **metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("bank", choices=t.SYSTEMS)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--fresh", action="store_true", help="Generate families 1200–1239")
    args = ap.parse_args()
    assert __debug__ and 0 <= args.part < args.parts
    args.dest.mkdir(exist_ok=True, parents=True)
    state = t.setup(args.bank, args.cache)
    cohort = range(1200, 1240) if args.fresh else records(args.bank)
    for item in cohort[args.part :: args.parts]:
        row = t.trial(state, args.bank, item) if args.fresh else item
        key = f"{args.bank}_{row['family']}"
        path = args.cache / (key + ".npz")
        if not args.fresh and path.exists():
            with np.load(path) as archive:
                data = dict(archive)
        else:
            data = replay(state, row)
        rows = list(family(state, row, data))
        with (args.dest / (key + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(key, flush=True)
