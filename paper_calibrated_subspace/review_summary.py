"""Recreate the reported stress diagnostics and paired percentile intervals."""

from pathlib import Path
import csv
import gzip
import json
import numpy as np
from scipy.stats import binomtest


def read(path):
    return np.genfromtxt(
        path, delimiter=",", names=True, dtype=None, encoding="utf-8", autostrip=True
    )


def interval(x):
    return np.percentile(x, [2.5, 97.5]).round(6)


def ci(x):
    return binomtest(int(x.sum()), len(x)).proportion_ci()


def report():
    rng = np.random.default_rng(20261218)
    ids = rng.integers(200, size=(10000, 200))
    ref = read("review_reference.csv")
    assert len(ref) == 600
    for p in (0, 0.2, 0.5):
        a = ref[ref["p"] == p]
        assert np.array_equal(a["family"], np.arange(1600, 1800))
        print(
            "correlated",
            p,
            *(a[key].mean() for key in ("word", "sector")),
            a["word"].mean() / a["sector"].mean(),
            interval(a["word"][ids].mean(1) / a["sector"][ids].mean(1)),
        )
    for profile in ("guadalupe", "boston"):
        x = np.hstack([read(f) for f in sorted(Path(".").glob("review_" + profile + "_*.csv"))])
        assert len(x) == 1000
        fits = {}
        for arm in ["original", "off", "on", "loss", "both"]:
            a = np.sort(x[x["arm"] == arm], order="family")
            fits[arm] = a
            assert np.array_equal(a["family"], np.arange(1600, 1800))
            hit = abs(a["draw"]) <= a["half"]
            added = (a["draw"] <= a["half"] + a["plus"]) & (a["draw"] >= -a["half"] - a["minus"])
            width = 2 * a["half"]
            print(
                profile,
                arm,
                "hits",
                hit.sum(),
                np.round(ci(hit), 4),
                "wider",
                added.sum(),
                (width + a["plus"] + a["minus"]).mean().round(4),
            )
            print(
                "pred,obs,width,rd,ideal,shift,stress (shift,rms)",
                np.round(
                    [
                        np.sqrt(a["mse"].mean()),
                        np.mean(a["draw"] ** 2) ** 0.5,
                        np.mean(width),
                        np.mean(a["rd"]),
                        np.mean(a["ideal"]),
                        np.mean(a["loss"]),
                        *(
                            q
                            for n in ["triple", "double", "pair", "coherent"]
                            for q in [a[n + "_shift"].mean(), np.mean(a[n + "_mse"]) ** 0.5]
                        ),
                    ],
                    5,
                ),
            )
            if profile == "boston":
                boot = abs(a["draw"]) <= a["graph_half"]
                bad = a["exact"] == 0
                print(
                    "graph hits, width, incomplete, incomplete hits (default, bootstrap)",
                    boot.sum(),
                    2 * a["graph_half"].mean(),
                    bad.sum(),
                    hit[bad].sum(),
                    boot[bad].sum(),
                )
        for key, y in [
            ("mse", "off"),
            ("mse", "loss"),
            ("double_mse", "loss"),
            ("coherent_mse", "loss"),
        ]:
            diff = fits["both"][key] - fits[y][key]
            print(key, "both minus", y, diff.mean(), interval(diff[ids].mean(1)))
        u = a["small"] ** 2
        v = a["selection"] ** 2
        print(
            "selection",
            u.mean(),
            v.mean(),
            u.mean() / v.mean(),
            interval(u[ids].mean(1) / v[ids].mean(1)),
        )
    bundle = json.load(gzip.open("boston_beh2.json.gz"))
    for cohort in bundle["cohorts"].values():
        sample = np.array(
            [row["both"]["draw"] ** 2 - row["off"]["draw"] ** 2 for row in cohort.values()]
        )
        rs = np.random.default_rng(17).integers(40, size=(10000, 40))
        print("both minus off sampled", sample.mean(), interval(sample[rs].mean(1)))
    for row in csv.DictReader(open("transfer_budgets.csv")):
        if row["budget_M"] == "16":
            print("TREX", row["profile"], row["bank"], row["trex_cov_hits"])


if __name__ == "__main__":
    report()
