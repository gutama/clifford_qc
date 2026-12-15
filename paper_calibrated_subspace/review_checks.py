"""Rebuild the paired ablation and revision summaries without rerunning the simulation."""

from pathlib import Path
import argparse, csv, json, gzip
import numpy as np
from paper_calibrated_subspace.results import (
    HERE,
    load,
    emit,
    resamples,
    ci,
    rms,
    compare,
    records,
    t,
)
from paper_calibrated_subspace.covariance import spatial_fit


def assemble(work):
    d = {}
    for name in t.SYSTEMS:
        for label, first in (("abl", 343), ("refit", 500)):
            for i in range(first, first + 40):
                key = f"{name}_{i}"
                d[key] = json.loads((work / label / (key + ".json")).read_bytes())
    d["water"] = [
        json.loads((work / "reply" / f"water{i}.json").read_bytes()) for i in range(343, 383)
    ]
    for idx in (0, 2):
        with open(work / "reply" / f"loss{idx}.csv") as f:
            d[f"loss{idx}"] = list(csv.DictReader(f))
    (HERE / "followup.json.gz").write_bytes(
        gzip.compress(json.dumps(d, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    )


def checks(write=False):
    data = load("followup")
    v = load("validation")
    ids = resamples(17)
    ab, refit = [], []
    for bank in t.SYSTEMS:
        vals = []
        for r in records(bank):
            item = data[f"{bank}_{r['family']}"]
            assert (item["bank"], item["family"], item["shots"]) == (
                bank,
                r["family"],
                r["results"][3]["shots"],
            )
            for k in ("word", "sector"):
                s = item[k]
                assert (
                    s["denominator"] > 0.05
                    and s["defect"] < 1e-8
                    and min(s["shot"], s["calibration"]) > 0
                )
                np.testing.assert_allclose(
                    s["error"] - s["bias"], r["selection"], atol=1e-7, rtol=0
                )
            vals.append(
                [
                    [item[k][m] for m in ("shot", "calibration", "loss", "bias", "error")]
                    for k in ("word", "sector")
                ]
            )
        w, s = np.array(vals).T.swapaxes(0, 1)
        ratio = w[0][ids].mean(1) / s[0][ids].mean(1)
        lo, hi = ci(ratio)
        for k, x in zip(("word", "sector"), (w, s), strict=True):
            ab.append(
                dict(
                    bank=bank,
                    constraint=k,
                    shot_var=x[0].mean(),
                    cal_var=x[1].mean(),
                    loss=x[2].mean(),
                    bias=x[3].mean(),
                    predicted_rmse=np.sqrt(np.mean(x[0] + x[4] ** 2)),
                    word_over_sector=w[0].mean() / s[0].mean(),
                    lower=lo,
                    upper=hi,
                )
            )
        keys = [f"{bank}_{i}" for i in range(500, 540)]
        for key in keys:
            u = data[key]
            assert u["allocated"]["shots"] == v[key]["allocated"]["shots"]
            assert sum(u["allocated"]["shots"]) == 15920000 and u["allocated"]["denominator"] > 0.05
            np.testing.assert_allclose(
                u["original"]["error"], v[key]["original"]["error"], atol=1e-7, rtol=0
            )
        x, y = [np.array([v[k][a]["error"] for k in keys]) for a in ("original", "allocated")]
        z = np.array([data[k]["allocated"]["error"] for k in keys])
        refit.append(dict(bank=bank, rescaled=rms(y), **compare(x, z)))
        if bank in ("lih", "beh2"):
            reg, aligned = [np.array([data[k][a] for k in keys]) for a in ("registered", "aligned")]
            np.testing.assert_allclose(reg, aligned, rtol=0, atol=1e-8)
            print(bank, "registered vs refit", compare(reg, z))
        if bank == "lih":
            for errors in (
                np.array([r["results"][3]["learned"][0] for r in records(bank)]),
                x,
                reg,
            ):
                j = abs(errors).argsort()[::-1]
                print(
                    "LiH RMSE, mean, median abs, max abs, top three share",
                    rms(errors),
                    errors.mean(),
                    np.median(abs(errors)),
                    abs(errors).max(),
                    sum(errors[j[:3]] ** 2) / sum(errors**2),
                )
            keep = abs(x).argsort()[:-3]
            print("LiH trimmed", rms(x[keep]), rms(y[keep]), rms(z[keep]))
    emit("ablation", ab, write)
    emit("refit", refit, write)
    for run in (0, 2):
        rows = data[f"loss{run}"]
        for plan in ("shared", "matched", "penalty", "zeroR", "strong", "both"):
            subset = [r for r in rows if r["plan"] == plan]
            start = 343 if run == 0 else 900
            assert [int(r["family"]) for r in subset] == list(range(start, start + 40))
            loss, mean, var, draw, defect = np.array(
                [
                    [float(r[k]) for r in subset]
                    for k in (
                        "loss_effect_mHa",
                        "mean_error_mHa",
                        "var_mHa2",
                        "draw_error_mHa",
                        "max_leaked_diagonal",
                    )
                ]
            )
            if plan == "shared":
                base = draw
            if plan == "both":
                assert defect.max() < 1e-8
            print(run, plan, loss.mean(), mean.mean(), np.sqrt(var.mean()), compare(base, draw))
    water = data["water"]
    oa = load("array")
    for i, r in enumerate(water, 343):
        assert r["family"] == i and r["recovered"] and r["endpoint"] == oa[str(i)]["endpoint"]
        row = data[f"water_{i}"]["sector"]
        np.testing.assert_allclose(r["x"], [row["error"], row["shot"]], atol=1e-7)
    x, y = [np.array([r[k] for r in water]).T for k in ("x", "y")]
    mse = [a[0] ** 2 + a[1] for a in [x, y]]
    diff = mse[1] - mse[0]
    print(
        "Array RMSE, shot SD, predicted RMSE, MSE change",
        rms(np.array([x[0], y[0]])),
        np.sqrt([x[1].mean(), y[1].mean()]),
        np.sqrt(np.mean(mse, 1)),
        diff.mean(),
        ci(diff[ids].mean(1)),
    )
    a, b = t.device(8)
    fit = t.assignment(a, b).cal
    errors = np.full((12, 2), 500)
    np.testing.assert_allclose(
        spatial_fit(fit, errors, 5000).log_inverse, t.spatial_fit(fit, 4 * errors).log_inverse
    )
    for invalid in (250, 1000):
        with np.testing.assert_raises((ArithmeticError, ValueError)):
            spatial_fit(fit, errors, invalid)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    work = ap.parse_args().assemble
    if work:
        assemble(work)
    checks(bool(work))
