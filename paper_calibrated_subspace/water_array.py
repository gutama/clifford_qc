"""Paired 16M water replay using a 32-row binary orthogonal array for assignment."""

from itertools import combinations
from pathlib import Path
import argparse
import json

import numpy as np

from benchmarks import run_mixed_channel as t
from benchmarks.mixed_channel import bits, apply, channel, device, twirl_zz
from benchmarks.h2o_pooled_design import draw, digest
from paper_calibrated_subspace.replay import records


def array_inputs():
    x = bits(5) @ bits(5)[16:26].T % 2
    for group in combinations(range(10), 3):
        assert np.all(np.bincount(x[:, group] @ [4, 2, 1], minlength=8) == 4)
    return x


def sparse_fit(x, truth, loss, rng):
    n = x.shape[1]
    labels = x @ (1 << np.arange(n - 1, -1, -1))
    prep = np.zeros((len(x), 1 << n))
    prep[np.arange(len(x)), labels] = 1 - loss * x.sum(1)
    i, q = np.nonzero(x)
    prep[i, labels[i] ^ (1 << (n - 1 - q))] = loss
    hist = np.array([rng.multinomial(10000, p) for p in apply(prep, truth)])
    assert hist.sum() == 320000
    flip = np.arange(1 << n)[None, :] ^ labels[:, None]
    err = np.take_along_axis(hist, flip, axis=1).sum(0) / hist.sum()
    states = bits(n)
    mu = err @ states
    cov = (states.T * err) @ states - np.outer(mu, mu)
    groups = [{i} for i in range(n)]
    edges = []
    for i, j in sorted(combinations(range(n), 2), key=lambda ij: -cov[ij]):
        if cov[i, j] <= 0.00052:
            break
        u, v = [next(g for g in groups if k in g) for k in (i, j)]
        if u != v and len(u | v) <= 3:
            u.update(v)
            groups.remove(v)
            edges.append([i, j])

    def fit(group):
        w = 1 << np.arange(len(group) - 1, -1, -1)
        ix = x[:, group] @ w
        iy = states[:, group] @ w
        basis = np.eye(1 << len(group))
        mat = (basis[ix].T @ (hist @ basis[iy])).T
        return group, mat / mat.sum(0)

    return [fit([i]) for i in range(n)], [fit(sorted(g)) for g in groups], edges, digest(hist)


def run(state, row, cache=None):
    bank, sector, gates, loc, masks, prepared, loss = state
    i = row["family"]
    n = bank.n
    key = i + 10000
    rng = np.random.default_rng([20261215, key])
    a, b = device(n)
    truth = [(g, channel(a[g], b[g], True)) for g in row["groups"]]
    sites, model, edges, receipt = sparse_fit(array_inputs(), truth, loss, rng)
    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in sites]).T)
    early = t.fit_decay(cal.cal, np.array(row["early"]))
    rates = dict(zip(t.locations(n), t.pattern(key, n), strict=True))
    raw = np.array(
        [
            t.spatial(
                p, g, n, drift=(1.0, row["drift"]), rate_fn=lambda qs: rates[tuple(sorted(qs))]
            )
            for p, g in zip(prepared, gates, strict=True)
        ]
    )
    pilot = apply(twirl_zz(raw[:, 0], masks), truth)
    (h,), _ = t.pilot_data(bank, pilot, cal, key, 10, (t.PILOT,))
    v, shift = t.directions(bank, h, cal, sector)[-1]
    inputs = t.forward(bank, cal, early) * h.sum(1)[:, None]
    (w, c), const, _, cert = t.plan(bank, loc, sector, inputs, cal, early, t.PILOT, v, shift)
    fit = t.spatial_fit(cal.cal, np.array(row["refresh"]))
    tables = [
        apply(z, model, inverse=True) for z in bank.score_tables(t.rescale(w, loc, fit.log_inverse))
    ]
    true_edges = sorted(sorted([s, u]) for g in row["groups"] for s, u in zip(g, g[1:]))
    prob = apply(twirl_zz(raw[:, 1], masks), truth)
    moments = {}
    if cache is not None:
        from paper_calibrated_subspace.covariance import Analysis

        def score(tables, const, shift, c):
            (r, d), cov = t.estimate(prob, tables, const, population=True)
            g = np.array([1 / d, -r / d**2])
            return [
                float(1000 * (shift + r / d - bank.root)),
                float(1e6 * (g @ (cov / c).sum(2) @ g)),
            ]

        with np.load(cache / f"water_{i}.npz") as f:
            full = Analysis(f)
            full.arm("learned")
            x = score(full.tables, f["const"], f["shift"], f["observed_16"].sum(1))
        y = score(tables, const, shift, c)
        moments = dict(x=x, y=y)
    observed = draw(prob, c, rng)
    obs = t.measure(observed, tables, const, shift, bank.root)
    assert c.sum() + t.PILOT + 320000 + 80000 + 60000 * n == 16000000
    return dict(
        family=i,
        full=row["results"][3]["learned"][0],
        array=obs[0],
        denominator=obs[2],
        recovered=sorted(edges) == true_edges,
        **moments,
        selection=1000 * (bank.exact(v) - bank.root),
        register=receipt,
        endpoint=digest(observed),
        matrix_defect=cert["matrix"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--followup", action="store_true")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    state = t.setup("water", args.cache)
    for r in records("water")[args.part :: args.parts]:
        path = args.dest / (("water" if args.followup else "") + f"{r['family']}.json")
        if not path.exists():
            out = run(state, r, args.cache if args.followup else None)
            path.write_text(json.dumps(out, allow_nan=False))
            print(out, flush=True)
