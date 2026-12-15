"""Factorial oracle checks, conditional on the archived BeH2 training measurements."""

from itertools import product
from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.linalg import eigh

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import draw, estimate
from benchmarks.mixed_channel import ANGLE, apply, bits, calibration, channel, device, twirl_zz
from paper_calibrated_subspace.replay import records


def law(prep, gates, rates, n, drift):
    lookup = dict(zip(t.locations(n), rates, strict=True))
    return np.array(
        [
            t.spatial(p, g, n, drift=(drift,), rate_fn=lambda qs: lookup[tuple(sorted(qs))])[0]
            for p, g in zip(prep, gates, strict=True)
        ]
    )


def register_mean(truth, n, loss):
    x = bits(n)
    prep = np.diag(1 - loss * x.sum(1))
    i, q = np.nonzero(x)
    prep[i, i ^ (1 << (n - 1 - q))] = loss
    return apply(prep, truth)


def setup_family(state, row, data):
    bank, sector, gates, loc, masks, prepared, loss = state
    n = bank.n
    a, b = device(n)
    truth = [(g, channel(a[g], b[g], True)) for g in row["groups"]]
    key = row["family"] + 10000 * (1 + t.SYSTEMS.index(row["system"]))
    rates = t.pattern(key, n)
    sites, model, *_ = calibration(data["hist"])
    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in sites]).T)
    early = t.fit_decay(cal.cal, np.array(row["early"]))
    pilot = apply(twirl_zz(law(prepared, gates, rates, n, 1.0), masks), truth)
    (h,), receipt = t.pilot_data(bank, pilot, cal, key, 10, (t.PILOT,))
    assert receipt == row["pilot"]
    inputs = t.forward(bank, cal, early) * h.sum(1)[:, None]
    observed = t.directions(bank, h, cal, sector)[-1]
    exact = eigh(bank.b["H"], bank.b["S"])[1][:, 0], bank.root
    return truth, rates, model, cal, early, inputs, observed, exact


def family(state, row, data):
    bank, sector, gates, loc, masks, prepared, loss = state
    n = bank.n
    truth, rates, model, cal, early, inputs, observed, exact = setup_family(state, row, data)
    laws = [
        apply(twirl_zz(law(p, gates, rates, n, row["drift"]), masks), truth)
        for p in (prepared, bank.probs)
    ]
    hist = data["observed_16"].astype(np.int64)
    samples = [hist, draw(laws[1], hist.sum(1), [2026121502, row["family"]])]
    pop_model = calibration(register_mean(truth, n, loss))[1]
    fit = t.spatial_fit(cal.cal, data["refresh"])
    r = rates * row["drift"]
    logs = -np.log(np.r_[1 - 4 * r[:n] / 3, (1 - 16 * r[n:] / 15) ** 2])
    zz = [
        np.array([np.cos(ANGLE) ** (-sum(int(m & f).bit_count() % 2 for f in flips)) for m in ms])
        for ms, flips in zip(bank.masks, masks, strict=True)
    ]
    for direction, (v, s) in zip(("pilot", "exact"), (observed, exact), strict=True):
        (w, c), const, _, _ = t.plan(bank, loc, sector, inputs, cal, early, t.PILOT, v, s)
        if direction == "pilot":
            np.testing.assert_array_equal(hist.sum(1), c)
            np.testing.assert_allclose(np.vstack(w), data["w"], atol=1e-9)
        for gate in ("fit", "active", "complete"):
            weights = t.rescale(w, loc, fit.log_inverse if gate == "fit" else logs)
            if gate == "complete":
                weights = [x * f[:, None] for x, f in zip(weights, zz, strict=True)]
            for readout, blocks in (("fit", model), ("population", pop_model), ("exact", truth)):
                tables = [apply(t0, blocks, inverse=True) for t0 in bank.score_tables(weights)]
                for clean, mean in product((0, 1), repeat=2):
                    h = laws[clean] if mean else samples[clean]
                    (num, den), _ = estimate(h, tables, const, population=bool(mean))
                    assert den > 0.05
                    error = 1000 * (s + num / den - bank.root)
                    if (direction, gate, readout, clean, mean) == ("pilot", "fit", "fit", 0, 0):
                        np.testing.assert_allclose(error, row["results"][3]["learned"][0], atol=1e-8)
                    if (gate, readout, clean, mean) == ("complete", "exact", 1, 1):
                        np.testing.assert_allclose(
                            error, 0.0 if direction == "exact" else row["selection"], atol=1e-7
                        )
                    yield dict(
                        family=row["family"],
                        direction=direction,
                        gate=gate,
                        assignment=readout,
                        clean_endpoint=clean,
                        expectations=mean,
                        error_mHa=error,
                        denominator=den,
                    )


def run(cache, dest):
    state = t.setup("beh2", cache)
    with dest.open("w") as f:
        writer = None
        for row in records("beh2"):
            with np.load(cache / f"beh2_{row['family']}.npz") as data:
                for item in family(state, row, data):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(item), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(item)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    run(**vars(p.parse_args()))
