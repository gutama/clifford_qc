"""Reproduce S5 and S6 checks from family records without simulating any circuits."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from paper_calibrated_subspace.replay import records
from paper_calibrated_subspace.results import load

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "endpoint_checks.json.gz"
BANKS = ("h4", "lih", "beh2")
ARMS = ("original", "off", "on", "loss", "both", "separate_penalty", "separate_score")
PAIRS = {
    "original": ("original", 1),
    "off": ("finite", 0),
    "on": ("finite", 1),
    "both": ("protected", 1),
}


def rms(errors):
    return np.sqrt(np.mean(np.square(errors)))


def fresh(data):
    with gzip.open(HERE / "cancellation.csv.gz", "rt") as f:
        ref = {
            (r["bank"], int(r["family"]), r["source"], int(r["coupled"])): r
            for r in csv.DictReader(f)
        }
    for bank in BANKS:
        rows = [data[f"{bank}_{i}"] for i in range(1200, 1240)]
        selected = np.array([r["selection"] for r in rows])
        hits = {}
        assert np.isfinite(selected).all()
        print(
            bank,
            "RMSE, predicted, cal variance, loss, shot hits, root hits, selected hits, width, exact CI",
        )
        for arm in ARMS:

            def field(name):
                return np.array([r[arm][name] for r in rows])

            errors = field("draw")
            parts = field("parts")
            assert parts.shape == (40, 3) and parts.min() >= 0 and np.isfinite(parts).all()
            assert field("denominator").min() > 0.05 and np.isfinite(errors).all()
            for metric in ("mse", "cal", "loss"):
                assert np.isfinite(field(metric)).all()
            assert min(field("mse").min(), field("cal").min()) >= 0
            if arm in PAIRS:
                for i, row in enumerate(rows, 1200):
                    match = ref[(bank, i, *PAIRS[arm])]
                    for k in ("draw", "cal", "loss", "mse"):
                        np.testing.assert_allclose(row[arm][k], float(match[k]), rtol=0, atol=1e-7)
            radius = 1.96 * np.sqrt(parts.sum(1))
            hits[arm] = abs(errors) <= radius
            k = int(hits[arm].sum())
            ci = binomtest(k, 40).proportion_ci()
            print(
                arm,
                *(
                    f"{x:.6f}"
                    for x in [
                        rms(errors),
                        np.sqrt(field("mse").mean()),
                        field("cal").mean(),
                        field("loss").mean(),
                    ]
                ),
                sum(abs(errors) <= 1.96 * np.sqrt(parts[:, 0])),
                k,
                sum(abs(errors - selected) <= radius),
                f"{2 * radius.mean():.4f} [{ci.low:.4f},{ci.high:.4f}]",
            )
            if arm.startswith("separate"):
                print(
                    "lost, gained", sum(hits["both"] & ~hits[arm]), sum(~hits["both"] & hits[arm])
                )

        expected = {
            "h4": (39, 38, 39, 38, 39, 39, 39),
            "lih": (37, 35, 34, 36, 38, 38, 38),
            "beh2": (35, 36, 22, 37, 38, 39, 36),
        }
        assert tuple(hits[arm].sum() for arm in ARMS) == expected[bank]
        draw = {arm: np.array([r[arm]["draw"] for r in rows]) for arm in ARMS}
        improved_abs = int(np.sum(np.abs(draw["both"]) < np.abs(draw["original"])))
        expected_abs = {"h4": 24, "lih": 34, "beh2": 27}
        assert improved_abs == expected_abs[bank]
        idx = np.random.default_rng(17).integers(40, size=(10000, 40))
        inter = draw["both"] ** 2 - draw["loss"] ** 2 - draw["on"] ** 2 + draw["off"] ** 2
        inter_ci = np.quantile(inter[idx].mean(1), [0.025, 0.975])
        print(
            f"  abs improved vs original: {improved_abs}/40 | "
            f"interaction (Both-Loss-On+Off): {inter.mean():+.6f} "
            f"[{inter_ci[0]:+.4f},{inter_ci[1]:+.4f}]"
        )
        if bank == "beh2":
            np.testing.assert_allclose(inter.mean(), -0.069213, rtol=0, atol=1e-5)
            np.testing.assert_allclose(inter_ci, [-0.1069, -0.0328], rtol=0, atol=5e-4)


def volatility(data, followup):
    groups = np.array(
        [
            [r["results"][3]["learned"][0] for r in records("lih")],
            [followup[f"lih_{i}"]["registered"] for i in range(500, 540)],
            [data[f"lih_{i}"]["original"]["draw"] for i in range(1200, 1240)],
        ]
    )
    assert groups.shape == (3, 40)
    sample = np.random.default_rng(17).choice(groups.ravel(), size=(10000, 40))
    print(
        "LiH registered-order RMSEs, pooled RMSE and 40-draw percentiles",
        np.sqrt(np.mean(groups**2, axis=1)),
        rms(groups),
        np.percentile(np.sqrt(np.mean(sample**2, axis=1)), [2.5, 97.5]),
    )


def water(data, followup):
    old = load("validation")
    mse = {}
    for label, archive, arm in (
        ("original", old, "original"),
        ("rescaled", old, "allocated"),
        ("allocated", followup, "allocated"),
    ):
        keys = [f"water_{i}" for i in range(500, 540)]
        rows = np.array([data[k][label] for k in keys])
        assert rows.shape == (40, 4) and np.isfinite(rows).all()
        draw, error, variance, den = rows.T
        assert den.min() > 0.05 and variance.min() >= 0
        np.testing.assert_allclose(
            draw, [archive[k][arm]["error"] for k in keys], rtol=0, atol=1e-7
        )
        mse[label] = error**2 + variance
        print(
            label,
            "sampled, population, shot SD, predicted",
            rms(draw),
            rms(error),
            np.sqrt(variance.mean()),
            np.sqrt(mse[label].mean()),
        )
    np.testing.assert_allclose(
        [np.sqrt(mse[k].mean()) for k in ("original", "rescaled", "allocated")],
        [1.0817, 1.0832, 1.0823],
        rtol=0,
        atol=0.00005,
    )
    idx = np.random.default_rng(17).integers(40, size=(10000, 40))
    for left, right in (
        ("rescaled", "original"),
        ("allocated", "original"),
        ("allocated", "rescaled"),
    ):
        delta = mse[left] - mse[right]
        print(left, "minus", right, delta.mean(), np.percentile(delta[idx].mean(1), [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    args = ap.parse_args()
    assert __debug__
    keys = {f"{bank}_{i}" for bank in BANKS for i in range(1200, 1240)} | {
        f"water_{i}" for i in range(500, 540)
    }
    if args.assemble:
        data = {k: json.loads((args.assemble / (k + ".json")).read_text()) for k in keys}
    else:
        data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    assert set(data) == keys
    followup = load("followup")
    fresh(data)
    volatility(data, followup)
    water(data, followup)
    from paper_calibrated_subspace import boston_beh2

    boston_beh2.check(write=False)
    if args.assemble:
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    main()
