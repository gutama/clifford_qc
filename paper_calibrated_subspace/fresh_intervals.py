"""Empirical fixed-fit intervals and paired calibration-reuse controls for S6."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import ridge
from benchmarks.h2o_sector_split import SectorSplit, aggregate
from paper_calibrated_subspace.cancellation import evaluate, features, moments, protected
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law
from paper_calibrated_subspace.replay import replay

HERE = Path(__file__).resolve().parent
MATCH = {
    "original": ("original", 1),
    "off": ("finite", 0),
    "on": ("finite", 1),
    "both": ("protected", 1),
}


def family(state, row, data, reference):
    bank, a, gates, _, masks, prep, loss = state
    n = bank.n
    key = row["family"] + 10000 * (1 + t.SYSTEMS.index(row["system"]))
    a0, b0 = t.device(n)
    truth = [(g, t.channel(a0[g], b0[g], True)) for g in row["groups"]]
    rates = t.pattern(key, n)
    drift = row["drift"]

    def dist(src, d):
        return t.apply(t.twirl_zz(law(src, gates, rates, n, d), masks), truth)

    pilot = dist(prep, 1.0)
    est = Analysis(data)
    est.arm("learned")
    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in est.sites]).T)
    (h,), receipt = t.pilot_data(bank, pilot, cal, key, 10, (t.PILOT,))
    assert receipt == row["pilot"]
    v, s = t.directions(bank, h, cal, a)[-1]
    target, const = bank.target(v, s)
    b, rhs = protected(bank, a, target, const)
    hist = data["observed_16"].astype(np.int64)
    counts, sizes = hist.sum(1), h.sum(1)
    assert counts.sum() == 11200000 and sizes.sum() == 3920000
    penalty = ridge(bank.sizes, sizes)
    # Extra simulated calibration only for the two diagnostic arms. Keep hidden
    # channels, original pilot, direction, allocation and endpoint draws fixed.
    rng = np.random.default_rng([2026121701, key])
    hist2 = t.register(truth, n, loss, rng)
    refresh2 = t.probe(a0, b0, rates * drift, loss, rng)
    assert hist2.sum() + 20000 * refresh2.size == 800000
    alt = Analysis(dict(data, hist=hist2, refresh=refresh2))
    alt.arm("learned")
    prob = h / sizes[:, None]
    cov, jac, widths, var = moments(est, prob, features(est), sizes)
    _, jac2, _, var2 = moments(alt, prob, features(alt), sizes)

    def solve(matrix, c, u, variance):
        w, _ = SectorSplit(bank.idx, (cov, u, widths, variance), penalty, matrix).solve(c, counts)
        summed = aggregate(bank.idx, w, len(target))
        assert np.max(abs(matrix @ (summed - c))) < 1e-8
        assert np.max(abs(a @ (summed - target))) < 1e-8
        return np.vstack(w)

    plans = dict(
        original=data["w"],
        off=solve(a, target, jac, var * 0),
        on=solve(a, target, jac, var),
        loss=solve(b, rhs, jac, var * 0),
        both=solve(b, rhs, jac, var),
        separate_penalty=solve(b, rhs, jac2, var2),
    )
    plans["separate_score"] = plans["both"]
    dirty, clean = dist(prep, drift), dist(bank.probs, drift)
    result = dict(selection=row["selection"])
    for arm, w in plans.items():
        fitted = alt if arm == "separate_score" else est
        metrics, _ = evaluate(fitted, w, dirty, clean, counts, s, bank.root, hist)
        # Covariance is estimated from the sampled histogram. Never substitute
        # population moments, root errors or the observed selection gap.
        ratio, den, parts = fitted.interval(hist)
        error = 1000 * (s + ratio - bank.root)
        assert den > 0.05 and abs(error - metrics["draw"]) < 1e-7
        if arm in MATCH:
            ref = reference[(row["system"], row["family"], *MATCH[arm])]
            for field in ("draw", "loss", "error", "cal", "shot"):
                np.testing.assert_allclose(metrics[field], float(ref[field]), rtol=0, atol=1e-7)
        result[arm] = dict(
            draw=error,
            denominator=den,
            parts=parts.tolist(),
            mse=metrics["mse"],
            loss=metrics["loss"],
            cal=metrics["cal"],
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("bank", choices=t.SYSTEMS[1:])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    assert __debug__ and 0 <= args.part < args.parts
    args.dest.mkdir(exist_ok=True, parents=True)
    with gzip.open(HERE / "cancellation.csv.gz", "rt") as f:
        reference = {
            (r["bank"], int(r["family"]), r["source"], int(r["coupled"])): r
            for r in csv.DictReader(f)
        }
    state = t.setup(args.bank, args.cache)
    for i in range(1200, 1240)[args.part :: args.parts]:
        row = t.trial(state, args.bank, i)
        stats = family(state, row, replay(state, row), reference)
        key = f"{args.bank}_{i}"
        (args.dest / (key + ".json")).write_text(json.dumps(stats, allow_nan=False))
        print(key, flush=True)
