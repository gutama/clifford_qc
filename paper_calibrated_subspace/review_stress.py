"""Exploratory post-review checks. Run each profile in its own process from the repo root.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper_calibrated_subspace/review_stress.py boston 0 1
Also run with guadalupe. Use disjoint partitions by replacing 0 1 with i k for 0 <= i < k.
"""

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

from benchmarks import run_mixed_channel as t
from benchmarks import run_recent_device as recent
from benchmarks.h2o_basis_diagnostics import diagonals
from benchmarks.h2o_pooled_design import digest, ridge
from benchmarks.h2o_sector_split import SectorSplit, aggregate
from paper_calibrated_subspace import replay as rp
from paper_calibrated_subspace import transfer as tr
from paper_calibrated_subspace.cancellation import evaluate, features, moments, protected
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law


def amplitudes(gates, index):
    state = np.eye(256, dtype=complex)[index]
    x = np.arange(256)
    for op, sites in gates:
        b = 128 >> sites[0]
        on = (x & b) != 0
        if op == "H":
            state = (np.where(on, -state, state) + state[x ^ b]) / np.sqrt(2)
        elif op == "CZ":
            state[on & ((x & (128 >> sites[1])) != 0)] *= -1
        elif op in ("S", "SDG"):
            state[on] *= 1j if op == "S" else -1j
        else:
            raise ValueError(op)
    return state


def sources(state):
    bank, _, gates, _, _, prep, _ = state

    def amp(f):
        return np.array([amplitudes(g, f) for g in gates])

    hf = amp(240)
    np.testing.assert_allclose(abs(hf) ** 2, bank.probs, atol=1e-12)
    holes = [128 >> i for i in range(4)]
    one = np.mean([abs(amp(240 ^ x)) ** 2 for x in holes], axis=0)
    np.testing.assert_allclose(0.999 * bank.probs + 0.001 * one, prep, atol=1e-12)
    two = np.mean([abs(amp(240 ^ x ^ y)) ** 2 for x, y in itertools.combinations(holes, 2)], axis=0)
    return dict(
        triple=0.997 * bank.probs + 0.003 * one,
        double=0.999 * bank.probs + 0.001 * two,
        pair=0.999 * bank.probs + 0.001 * abs(amp(48)) ** 2,
        coherent=abs(np.sqrt(0.999) * hf + np.sqrt(0.001) * amp(48)) ** 2,
    )


def graph_bootstrap(data, plans, hist, j):
    """Stratified assignment bootstrap, fixed weights, refit the graph in every replicate."""
    rng = np.random.default_rng([7132, j])
    k = data["hist"].sum(1)
    assert np.all(k == 1250)
    p = data["hist"] / k[:, None]
    h = hist / hist.sum(1)[:, None]
    draws = []
    for _ in range(200):
        cal = rng.multinomial(1250, p)
        fit = Analysis(dict(data, hist=cal))
        dual = [(g, np.linalg.inv(m)) for g, m in fit.learned]
        z = (
            t.walsh(t.apply(h, dual))[fit.g, fit.masks]
            * fit.sign
            * np.exp(fit.loc @ fit.fit.log_inverse)
        )
        vals = []
        for w in plans.values():
            r, d = fit.const + z @ w
            assert d > 0.05
            vals.append(1000 * r / d)
        draws.append(vals)
    return dict(zip(plans, np.var(draws, axis=0, ddof=1), strict=True))


def family(state, row, data, stress, bootstrap):
    bank, a, gates, _, masks, prep, _ = state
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
    hist = data["observed_16"].astype(np.int64)
    counts = hist.sum(1)
    assert digest(hist) == row["results"][3]["observed"]
    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in est.sites]).T)
    (h,), receipt = t.pilot_data(bank, pilot, cal, key, 10, (t.PILOT,))
    assert receipt == row["pilot"]
    v, s = t.directions(bank, h, cal, a)[-1]
    (small,), _ = t.pilot_data(bank, pilot, cal, key, 10, (1180000,))
    vs, _ = t.directions(bank, small, cal, a)[-1]
    selection_small = 1000 * (bank.exact(vs) - bank.root)
    target, const = bank.target(v, s)
    np.testing.assert_allclose(est.const, const, atol=1e-11, rtol=0)
    b, rhs = protected(bank, a, target, const)
    sizes = h.sum(1)
    assert counts.sum() == 11200000 and sizes.sum() == 3920000
    penalty = ridge(bank.sizes, sizes)
    cov, jac, widths, var = moments(est, h / sizes[:, None], features(est), sizes)

    def solve(matrix, c, variance):
        w, _ = SectorSplit(bank.idx, (cov, jac, widths, variance), penalty, matrix).solve(c, counts)
        summed = aggregate(bank.idx, w, len(target))
        assert np.max(abs(matrix @ (summed - c))) < 1e-8
        assert np.max(abs(a @ (summed - target))) < 1e-8
        return np.vstack(w)

    plans = {
        "original": data["w"],
        "off": solve(a, target, var * 0),
        "on": solve(a, target, var),
        "loss": solve(b, rhs, var * 0),
        "both": solve(b, rhs, var),
    }
    dirty, clean = dist(prep, drift), dist(bank.probs, drift)
    extra = {k: dist(x, drift) for k, x in stress.items()}
    boot = graph_bootstrap(data, plans, hist, row["family"]) if bootstrap else {}
    for arm, w in plans.items():
        metrics, _ = evaluate(est, w, dirty, clean, counts, s, bank.root, hist)
        ratio, den, parts = est.interval(hist)
        error = 1000 * (s + ratio - bank.root)
        assert den > 0.05 and abs(error - metrics["draw"]) < 1e-7
        if arm == "original":
            assert abs(error - row["results"][3]["learned"][0]) < 1e-7
        summed = aggregate(bank.idx, np.split(w, np.cumsum(bank.sizes)[:-1]), len(target))
        dg = diagonals(bank.words, summed, const, 240, n)
        if arm in ("both", "loss"):
            assert np.max(abs(dg[1:5])) < 1e-8
        rd, dd = dg[1:5].mean(0)
        ideal = (rd - (bank.exact(v) - s) * dd) / (0.999 * dg[0, 1] + 0.001 * dd)
        rec = dict(
            family=row["family"],
            arm=arm,
            exact=int(set(map(tuple, row["fitted"])) == tr.edges(row)),
            selection=row["selection"],
            small=selection_small,
            rd=rd,
            dd=dd,
            ideal=ideal,
            half=1.96 * np.sqrt(sum(parts)),
            **metrics,
        )
        eps = bank.exact(v) - s
        worst = (dg[1:5, 0] - eps * dg[1:5, 1]) / (0.999 * dg[0, 1] + 0.001 * dg[1:5, 1])
        assert min(0.999 * dg[0, 1] + 0.001 * dg[1:5, 1]) > 0.05
        rec["plus"] = max(0.0, float(max(worst)))
        rec["minus"] = max(0.0, float(-min(worst)))
        if bootstrap:
            rec["graph_half"] = 1.96 * np.sqrt(parts[0] + parts[2] + boot[arm])
        for tag, p in extra.items():
            (r, d), c = t.estimate(p, est.tables, est.const, population=True)
            assert d > 0.05
            g = np.array([1 / d, -r / d**2])
            e = 1000 * (s + r / d - bank.root)
            rec[tag + "_shift"] = e - (metrics["error"] - metrics["loss"])
            rec[tag + "_mse"] = e**2 + 1e6 * g @ (c / counts).sum(2) @ g
        yield rec


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    profile, i, k = sys.argv[1:4]
    assert profile in ("boston", "guadalupe") and 0 <= int(i) < int(k)
    if profile == "boston":
        recent.use("boston")
        rp.device = t.device
        rp.channel = t.channel
    state = t.setup("beh2", Path("."))
    stress = sources(state)
    with open(f"review_{profile}_{i}.csv", "w") as out:
        writer = None
        for j in range(1600 + int(i), 1800, int(k)):
            row = t.trial(state, "beh2", j)
            for rec in family(state, row, rp.replay(state, row), stress, profile == "boston"):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(rec), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(rec)
            out.flush()
            print(j, flush=True)
