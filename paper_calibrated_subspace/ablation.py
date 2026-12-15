"""Paired equality-constraint ablation with the pilot and calibration held fixed."""

from pathlib import Path
import argparse
import json

import numpy as np
from scipy.sparse import eye

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_sector_split import aggregate
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law, setup_family
from paper_calibrated_subspace.replay import records


def family(state, row, archive):
    bank, sector, gates, loc, masks, prepared, _ = state
    truth, rates, model, cal, early, inputs, (v, s), _ = setup_family(state, row, archive)
    target, const = bank.target(v, s)
    c = archive["observed_16"].sum(1).astype(int)
    assert c.sum() == row["results"][3]["shots"]
    assert abs(1000 * (bank.exact(v) - bank.root) - row["selection"]) < 1e-7
    word = eye(len(target), format="csr")
    (w, cw), _, _, _ = t.plan(bank, loc, word, inputs, cal, early, t.PILOT, v, s)
    assert c.sum() == cw.sum()
    del inputs
    dirty, clean = [
        t.apply(t.twirl_zz(law(p, gates, rates, bank.n, row["drift"]), masks), truth)
        for p in (prepared, bank.probs)
    ]
    est = Analysis(archive)
    assert est.edges == row["fitted"]
    rowdata = dict(bank=row["system"], family=row["family"], shots=int(c.sum()))
    for key, weights, counts in (("sector", archive["w"], c), ("word", np.vstack(w), cw)):
        change = (
            aggregate(bank.idx, np.split(weights, np.cumsum(bank.sizes)[:-1]), len(target)) - target
        )
        defect = np.max(abs(sector @ change if key == "sector" else change))
        assert defect < 1e-8
        est.w = weights
        est.arm("learned")
        (r, d), cov = t.estimate(dirty, est.tables, const, population=True)
        (r0, d0), _ = t.estimate(clean, est.tables, const, population=True)
        assert min(d, d0) > 0.05
        g = np.array([1 / d, -r / d**2])
        # Exact conditional moments, with first-order ratio propagation.
        shot = 1e6 * g @ (cov / counts).sum(2) @ g
        _, _, parts = est.interval(dirty * counts[:, None])
        if key == "sector":
            np.testing.assert_allclose(
                t.measure(archive["observed_16"].astype(int), est.tables, const, s, bank.root),
                row["results"][3]["learned"],
                atol=1e-7,
            )
        rowdata[key] = dict(
            shot=shot,
            calibration=sum(parts[1:]),
            loss=1000 * (r / d - r0 / d0),
            bias=1000 * (s + r / d - bank.exact(v)),
            error=1000 * (s + r / d - bank.root),
            defect=defect,
            denominator=d,
        )
    return rowdata


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for name in t.SYSTEMS:
        state = t.setup(name, args.cache)
        for row in records(name)[args.part :: args.parts]:
            key = f"{name}_{row['family']}"
            path = args.dest / (key + ".json")
            if path.exists():
                continue
            with np.load(args.cache / (key + ".npz")) as src:
                result = family(state, row, src)
            path.write_text(json.dumps(result, allow_nan=False))
            print(key, flush=True)
        del state
