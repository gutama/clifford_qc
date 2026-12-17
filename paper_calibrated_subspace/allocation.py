"""Fixed 16M two-policy experiment, using only families 304-342 to allocate shots."""

from pathlib import Path
import argparse
from copy import deepcopy
import json
import gzip

import numpy as np
from scipy.optimize import minimize_scalar

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import draw
from benchmarks.mixed_channel import apply, calibration, channel, device, twirl_zz
from paper_calibrated_subspace.covariance import Analysis, spatial_fit
from benchmarks.h2o_basis_constraints import build
from benchmarks.h2o_contrast_trials import uniform
from paper_calibrated_subspace.oracle import register_mean
from paper_calibrated_subspace.replay import records

HERE = Path(__file__).resolve().parent
TOTAL = 16_000_000
EARLY = 80_000


def baseline(n):
    return [t.PILOT, TOTAL - t.PILOT - 400000 - 60000 * n, 320000, 60000 * n]


def policy(name, archive):
    """Pilot mean squared selection penalty scales as P^-2 (working assumption).
    Remaining three variance terms have fixed fitted coefficients times 1/N.
    """
    train = records(name, True)
    n = train[0]["n"]
    base = baseline(n)
    sel = np.mean([r["selection"] ** 2 for r in train]) * t.PILOT**2
    # Use only the prespecified 16M cell of the training set.
    coef = np.mean([archive[f"{name}_{i}"][3]["components"] for i in range(304, 343)], 0) * base[1:]
    floors = np.array([1_000_000, 160_000, 5000 * 3 * n])

    def inner(pilot):
        free = np.ones(3, dtype=bool)
        alloc = floors.astype(float)
        while free.any():
            scale = np.sqrt(coef[free])
            alloc[free] = (TOTAL - EARLY - pilot - alloc[~free].sum()) * scale / scale.sum()
            low = alloc < floors
            if not low.any():
                break
            alloc[low] = floors[low]
            free[low] = False
        return alloc

    def loss(p):
        return sel / p**2 + np.sum(coef / inner(p))

    p = 4 * round(minimize_scalar(loss, method="bounded", bounds=(1e6, 10e6)).x / 4)
    _, a, g = inner(p)
    a = round(a)
    g = 3 * n * round(g / (3 * n))
    return [int(p), int(TOTAL - EARLY - p - a - g), int(a), int(g)]


def data(bank, loc, hist, refresh, w, const):
    return dict(
        hist=hist,
        refresh=refresh,
        w=np.vstack(w),
        loc=np.vstack(loc),
        const=const,
        sizes=bank.sizes,
        masks=np.concatenate(bank.masks),
        sign=np.concatenate(bank.sign),
    )


def integrated(law, tables, const, counts, shift, root):
    """Population ratio plus first-order variance of the paid endpoint."""
    (r, d), cov = t.estimate(law, tables, const, population=True)
    assert d > 0.05 and counts.min() >= 2
    grad = np.array([1 / d, -r / d**2])
    return dict(
        pop_error=1000 * (shift + r / d - root),
        variance=1e6 * grad @ (cov / counts).sum(2) @ grad,
        pop_den=d,
    )


def simulate(state, name, i, alternative, *, align=False, refit=False, integrate=False):
    if integrate and (align or not refit):
        raise ValueError("integration requires both validation-order plans")
    bank, sector, gates, loc, masks, prepared, loss = state
    n = bank.n
    key = i + 10000 * (1 + t.SYSTEMS.index(name))
    rng = np.random.default_rng([20261214, key])
    perm = rng.permutation(n).tolist()
    groups = [perm[:3], perm[3:6]] + [perm[q : q + 2] for q in range(6, n, 2)]
    drift = float(rng.choice([0.8, 1.0, 1.2]))
    rates = t.pattern(key, n)
    a, b = device(n)
    truth = [(g, channel(a[g], b[g], True)) for g in groups]
    edges = sorted(sorted([j, k]) for g in groups for j, k in zip(g, g[1:]))
    law = register_mean(truth, n, loss)
    lookup = dict(zip(t.locations(n), rates, strict=True))
    raw = np.array(
        [
            t.spatial(p, g, n, drift=(1.0, drift), rate_fn=lambda qs: lookup[tuple(sorted(qs))])
            for p, g in zip(prepared, gates, strict=True)
        ]
    )
    pilot, endpoint = [apply(twirl_zz(raw[:, j], masks), truth) for j in (0, 1)]
    probe = None if align else t.probe(a, b, rates, loss, rng, True)
    row = dict(system=name, family=i, drift=drift)
    for label, allocation in (("original", baseline(n)), ("allocated", alternative)):
        p, end, reg, gate = allocation
        assert sum(allocation) + EARLY == TOTAL and gate % (3 * n) == 0
        m, r = divmod(reg, len(law))
        hist = np.array([rng.multinomial(m + int(j < r), z) for j, z in enumerate(law)])
        if align:
            probe = t.probe(a, b, rates, loss, rng, True)
        sites, model, found, _, _ = calibration(hist)
        cal = t.assignment(*np.array([[x[1, 0], x[0, 1]] for _, x in sites]).T)
        cal.cal.parameter_variance *= 320000 / reg
        early = t.fit_decay(cal.cal, probe)
        (h,), _ = t.pilot_data(bank, pilot, cal, key, 10, (p,))
        v, s = t.directions(bank, h, cal, sector)[-1]
        inputs = t.forward(bank, cal, early) * h.sum(1)[:, None]
        if refit and label == "allocated":
            target, const = bank.target(v, s)
            _, (w, c), _ = build(
                bank,
                sector,
                inputs,
                cal,
                early,
                loc,
                target,
                const,
                uniform(end, len(loc)),
                sectors=t.blocks(n)[:1],
            )
            assert c.sum() == end
        else:
            (w, c), const, _, _ = t.plan(bank, loc, sector, inputs, cal, early, p, v, s)
        counts = 2 + t.proportional(c - 2, end - 2 * len(c))
        site = np.r_[0:n, 0:n:2]
        ar = rates * drift
        decay = np.r_[(1 - 4 * ar[:n] / 3) ** 128, (1 - 16 * ar[n:] / 15) ** 128]
        f = (1 - decay) / 2
        det = (1 - a - b)[site]
        shots = gate // (3 * n)
        refresh = rng.binomial(
            shots, np.column_stack((a[site] + f * det, b[site] + (f + loss * decay) * det))
        )
        logs = spatial_fit(cal.cal, refresh, shots).log_inverse
        tables = [apply(z, model, inverse=True) for z in bank.score_tables(t.rescale(w, loc, logs))]
        if align:
            from benchmarks.mixed_channel import xor_law

            flip = xor_law(apply(np.eye(1 << n), truth))
            masked = t.walsh(t.walsh(twirl_zz(raw[:, 1], masks)) * t.walsh(flip[None])) / (1 << n)
            masked = np.maximum(masked, 0.0)
            masked /= masked.sum(1)[:, None]
            for budget in (6, 8, 12):
                prior = 2 + t.proportional(c - 2, end + (budget - 16) * 1000000 - 2 * len(c))
                draw(endpoint, prior, rng)
                draw(masked, prior, rng)
        if integrate and label == "allocated":
            # Recreate the rescaled alternative at the same pre-draw RNG state.
            (w0, c0), const0, _, _ = t.plan(bank, loc, sector, inputs, cal, early, p, v, s)
            counts0 = 2 + t.proportional(c0 - 2, end - 2 * len(c0))
            assert counts0.sum() == counts.sum() == end
            tb0 = [
                apply(z, model, inverse=True) for z in bank.score_tables(t.rescale(w0, loc, logs))
            ]
            err0, _, d0 = t.measure(
                draw(endpoint, counts0, deepcopy(rng)), tb0, const0, s, bank.root
            )
            row["rescaled"] = dict(
                error=err0,
                denominator=d0,
                **integrated(endpoint, tb0, const0, counts0, s, bank.root),
            )
            del tb0
        h = draw(endpoint, counts, rng)
        assert hist.sum() + h.sum() + p + refresh.size * shots + probe.size * 20000 == TOTAL
        err, se, d = t.measure(h, tables, const, s, bank.root)
        item = dict(
            shots=allocation,
            error=err,
            selection=1000 * (bank.exact(v) - bank.root),
            denominator=d,
            recovered=sorted(found) == edges,
        )
        if label == "original":
            est = Analysis(data(bank, loc, hist, refresh, w, const))
            est.arm("learned")
            val, den, comp = est.interval(h)
            np.testing.assert_allclose(
                [1000 * (s + val - bank.root), den, np.sqrt(comp[0])], [err, d, se], atol=1e-8
            )
            item["components"] = comp.tolist()
            del est
        if integrate:
            item.update(integrated(endpoint, tables, const, counts, s, bank.root))
        row[label] = item
        if align:
            return row
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--training-dir", type=Path)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    if args.training_dir:
        archive = {
            f"{name}_{i}": json.loads((args.training_dir / f"{name}_{i}.json").read_bytes())
            for name in t.SYSTEMS
            for i in range(304, 343)
        }
    else:
        archive = json.loads(gzip.decompress((HERE / "diagnostics.json.gz").read_bytes()))
    for name in t.SYSTEMS:
        alt = policy(name, archive)
        state = t.setup(name, args.cache)
        for i in range(500, 540)[args.part :: args.parts]:
            path = args.dest / f"{name}_{i}.json"
            if not path.exists():
                out = simulate(state, name, i, alt)
                path.write_text(json.dumps(out, allow_nan=False))
                print(name, i, alt, flush=True)
        del state
