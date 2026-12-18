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


def sampled_contrasts(cohorts):
    """Use manuscript order regardless of JSON serialization order."""
    for name, start in (("heldout", 343), ("fresh", 1200)):
        cohort = cohorts[name]
        keys = [f"beh2_{j}" for j in range(start, start + 40)]
        assert set(cohort) == set(keys)
        sample = np.array(
            [cohort[k]["both"]["draw"] ** 2 - cohort[k]["off"]["draw"] ** 2 for k in keys]
        )
        rs = np.random.default_rng(17).integers(40, size=(10000, 40))
        lo, hi = interval(sample[rs].mean(1))
        yield name, start, sample.mean(), lo, hi


def report(directory=Path(".")):
    rng = np.random.default_rng(20261218)
    ids = rng.integers(200, size=(10000, 200))
    ref = read(directory / "review_reference.csv")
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
        x = np.hstack([read(f) for f in sorted(directory.glob("review_" + profile + "_*.csv"))])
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
        u = fits["original"]["small"] ** 2
        v = fits["original"]["selection"] ** 2
        print(
            "selection",
            u.mean(),
            v.mean(),
            u.mean() / v.mean(),
            interval(u[ids].mean(1) / v[ids].mean(1)),
        )
    with gzip.open(directory / "boston_beh2.json.gz") as f:
        contrasts = list(sampled_contrasts(json.load(f)["cohorts"]))
    for name, first, delta, lo, hi in contrasts:
        print(
            f"{name} ({first}-{first + 39}) Both minus Off sampled MSE: "
            f"{delta:.6f} [{lo:.6f}, {hi:.6f}] mHa^2"
        )
    with (directory / "transfer_budgets.csv").open() as f:
        for row in csv.DictReader(f):
            if row["budget_M"] == "16":
                print("TREX", row["profile"], row["bank"], row["trex_cov_hits"])
    return contrasts


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    report()
