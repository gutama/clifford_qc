"""Replay BeH2 loss contrasts on original and independent families."""

import sys, csv
import numpy as np
from pathlib import Path
from paper_calibrated_subspace import robust as rob
from paper_calibrated_subspace.replay import records, replay
from paper_calibrated_subspace.oracle import setup_family, law
from benchmarks import run_mixed_channel as t
from benchmarks.mixed_channel import apply, twirl_zz
from benchmarks.h2o_basis_diagnostics import diagonals
from benchmarks.h2o_pooled_design import draw


def run(state, row, data):
    bank, a, gates, loc, masks, prepared, loss = state
    truth, rates, model, cal, early, inputs, (v, s), _ = setup_family(state, row, data)
    probs = [
        apply(twirl_zz(law(p, gates, rates, 8, row["drift"]), masks), truth)
        for p in (prepared, bank.probs)
    ]
    fit = t.spatial_fit(cal.cal, data["refresh"])
    target, const = bank.target(v, s)
    for goal, factor in [
        ("shared", 0),
        ("matched", 0),
        ("penalty", 1),
        ("zeroR", 1),
        ("strong", 100),
        ("both", 0),
    ]:
        if goal == "shared":
            w = np.split(data["w"], np.cumsum(bank.sizes)[:-1])
            counts = data["observed_16"].sum(1).astype(int)
        else:
            w, counts = rob.design(
                bank, a, loc, inputs, cal, early, v, s, model, False, factor * 0.001**2 / 4, goal
            )
        assert counts.sum() == 11200000
        agg = np.zeros_like(target)
        np.add.at(agg, np.concatenate(bank.idx), np.vstack(w))
        dgs = diagonals(bank.words, agg, const, 240, 8)
        rd, dd = dgs[1:5].mean(0)
        eps = bank.exact(v) - s
        ideal = (rd - eps * dd) / (0.999 * dgs[0, 1] + 0.001 * dd)
        if goal == "both":
            assert abs(dgs[1:5]).max() < 1e-8
        tables = [
            apply(z, model, inverse=True)
            for z in bank.score_tables(t.rescale(w, loc, fit.log_inverse))
        ]
        (num, den), cov = t.estimate(probs[0], tables, const, population=True)
        (num0, den0), _ = t.estimate(probs[1], tables, const, population=True)
        g = np.array([1 / den, -num / den**2])
        estimated = t.measure(
            draw(probs[0], counts, [2026121504, row["family"], 0]), tables, const, s, bank.root
        )[0]
        yield [
            row["family"],
            goal,
            1000 * (num / den - num0 / den0),
            1000 * (s + num / den - bank.root),
            1e6 * (g @ (cov / counts).sum(2) @ g),
            estimated,
            ideal,
            rd,
            dd,
            eps,
            abs(dgs[1:5]).max(),
        ]


if __name__ == "__main__":
    cache = Path(sys.argv[2])
    state = t.setup("beh2", cache)
    bank, a, gates, loc, masks, prepared, loss = state
    assert loss == 0.00025

    fresh = int(sys.argv[1])
    out = []
    for i in [range(343, 383), range(500, 540), range(900, 940)][fresh]:
        if fresh:
            row = t.trial(state, "beh2", i)
            data = replay(state, row)
        else:
            row = records("beh2")[i - 343]
            with np.load(cache / f"beh2_{i}.npz") as src:
                data = dict(src)
        out.extend(run(state, row, data))
    with open(f"{sys.argv[3]}/loss{fresh}.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "family",
                "plan",
                "loss_effect_mHa",
                "mean_error_mHa",
                "var_mHa2",
                "draw_error_mHa",
                "ideal_loss_mHa",
                "r_leak",
                "d_leak",
                "eps",
                "max_leaked_diagonal",
            ]
        )
        w.writerows(out)
