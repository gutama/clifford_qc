"""Assemble or verify paired family statistics. Run without flags for a fast check."""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SYSTEMS = ("water", "h4", "lih", "beh2")
ARMS = [
    ("original", 1),
    ("endpoint", 0),
    ("endpoint", 1),
    ("population", 0),
    ("population", 1),
    ("finite", 0),
    ("finite", 1),
    ("protected", 1),
]
METRICS = ("shot", "cal", "loss", "error", "draw", "denominator", "clean_mse", "mse")


def cohorts():
    for first in (343, 1200):
        for bank in SYSTEMS if first == 343 else SYSTEMS[1:]:
            yield bank, first


def assemble(folder):
    output = io.StringIO()
    for bank, first in cohorts():
        for i in range(first, first + 40):
            with (folder / f"{bank}_{i}.csv").open() as f:
                rows = list(csv.reader(f))
            assert len(rows) == len(ARMS) + 1
            if not output.tell():
                output.write(",".join(rows[0]) + "\n")
            assert rows[0] == ["bank", "family", "source", "coupled", *METRICS]
            csv.writer(output, lineterminator="\n").writerows(rows[1:])
    return output.getvalue()


def summarize(data):
    rows = iter(csv.DictReader(io.StringIO(data)))
    with (HERE / "ablation.csv").open() as f:
        ref = {r["bank"]: r for r in csv.DictReader(f) if r["constraint"] == "sector"}
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "bank",
            "first",
            "source",
            "coupled",
            "shot",
            "cal",
            "loss",
            "mean_error",
            "predicted_rmse",
            "sampled_rmse",
            "clean_rmse",
            "delta_mse_vs_original",
            "lower",
            "upper",
            "sampled_delta_mse_vs_original",
            "sampled_lower",
            "sampled_upper",
        ]
    )
    for bank, first in cohorts():
        raw = []
        for i in range(first, first + 40):
            for source, coupled in ARMS:
                r = next(rows)
                assert (r["bank"], int(r["family"]), r["source"], int(r["coupled"])) == (
                    bank,
                    i,
                    source,
                    coupled,
                )
                raw.append([float(r[k]) for k in METRICS])
        values = np.array(raw).reshape(40, len(ARMS), -1)
        assert np.isfinite(values).all()
        shot, cal, loss, error, draw, den, clean, mse = values.transpose(2, 0, 1)
        assert min(shot.min(), cal.min(), clean.min()) >= 0 and den.min() > 0.05
        np.testing.assert_allclose(mse, shot + error**2, rtol=1e-12)
        if first == 343:
            for field, actual in [
                ("shot_var", shot[:, 0].mean()),
                ("cal_var", cal[:, 0].mean()),
                ("loss", loss[:, 0].mean()),
                ("predicted_rmse", np.sqrt(mse[:, 0].mean())),
            ]:
                assert abs(actual - float(ref[bank][field])) < 1e-8
        resamples = np.random.default_rng(17).integers(40, size=(10000, 40))
        for j, arm in enumerate(ARMS):
            delta = mse[:, j] - mse[:, 0]
            ci = np.quantile(delta[resamples].mean(1), [0.025, 0.975])
            sdelta = draw[:, j] ** 2 - draw[:, 0] ** 2
            sci = np.quantile(sdelta[resamples].mean(1), [0.025, 0.975])
            metrics = [
                shot[:, j].mean(),
                cal[:, j].mean(),
                loss[:, j].mean(),
                error[:, j].mean(),
                np.sqrt(mse[:, j].mean()),
                np.sqrt(np.mean(draw[:, j] ** 2)),
                np.sqrt(clean[:, j].mean()),
                delta.mean(),
                *ci,
                sdelta.mean(),
                *sci,
            ]
            writer.writerow([bank, first, *arm, *(f"{x:.9f}" for x in metrics)])
        v = (shot + cal).mean(0)
        saved = (v[5] - v[6]) / (v[5] - v[2])
        print(
            bank,
            first,
            "calibration reduction %.2f%%, variance gain retained %.2f%%"
            % (100 * (1 - cal[:, 6].mean() / cal[:, 5].mean()), 100 * saved),
        )
        for j, k in [(6, 5), (7, 6), (7, 0)]:
            diff = mse[:, j] - mse[:, k]
            print(
                ARMS[j],
                "minus",
                ARMS[k],
                diff.mean(),
                np.quantile(diff[resamples].mean(1), [0.025, 0.975]),
            )
    assert next(rows, None) is None
    return out.getvalue()


def tables(summary):
    """Derive the manuscript rows from the same checked family means."""
    groups = {}
    for r in csv.DictReader(io.StringIO(summary)):
        key = (r["bank"], int(r["first"]))
        groups.setdefault(key, []).append({m: float(r[m]) for m in list(r)[4:]})
    names = dict(water=r"\water", h4=r"\hf", lih="LiH", beh2=r"\bh")
    result = {"variance_rows": [], "risk_rows": [], "paired_rows": []}
    savings = []
    for (bank, first), rows in groups.items():
        name = names[bank]
        orig, _, endpoint, _, pop, off, on, both = rows
        if first == 343:
            v = [z["shot"] + z["cal"] for z in (off, on, pop, endpoint)]
            savings.append((v[0] - v[1]) / (v[0] - v[3]))
            result["variance_rows"].append(
                [name, *(f"{x:.4f}" for x in (off["cal"], on["cal"], *v))]
            )
            result["risk_rows"].append(
                [
                    name,
                    *(f"{z['predicted_rmse']:.3f}" for z in (orig, off, on, both)),
                    f"${both['loss']:+.5f}$",
                ]
            )
        result["paired_rows"].append(
            [
                "Initial" if first == 343 else "Fresh",
                name,
                *(f"{z[m]:.3f}" for m in ("predicted_rmse", "sampled_rmse") for z in (orig, both)),
                f"$[{both['lower']:+.3f},{both['upper']:+.3f}]$",
                f"$[{both['sampled_lower']:+.3f},{both['sampled_upper']:+.3f}]$",
            ]
        )
    output = {
        k: "".join(" & ".join(row) + r"\\" + "\n" for row in rows) + "\\bottomrule\n"
        for k, rows in result.items()
    }
    text = [f"{100 * x:.2f}\\%" for x in savings]
    output["retained"] = (
        r"Relative to the same finite uncoupled baseline, the coupled pilot retains "
        + ", ".join(text[:3])
        + " and "
        + text[3]
        + r" of the endpoint-law reduction in combined variance, in table order. "
        + r"We divide the Off-to-On difference by the Off-to-endpoint-law difference. "
        + r"This contrast includes drift as well as finite-pilot estimation. "
        + r"On water the exact pilot and endpoint columns agree to four decimals. The main cost there comes from estimating moments."
        + "\n"
    )
    return output


def check_readers():
    with (HERE / "readers.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["bank"] for r in rows] == list(reversed(SYSTEMS))
    for r in rows:
        assert all(int(r[k]) == 0 for k in ("missing", "extra", "wrong", "unread"))
        assert int(r["physical"]) == int(r["stored"]) == int(r["rank"]) + int(r["sector_nullity"])
    assert sum(int(r["stored"]) for r in rows) == 123964


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    assert __debug__
    check_readers()
    archive, summary = HERE / "cancellation.csv.gz", HERE / "cancellation_summary.csv"
    if args.assemble:
        data = assemble(args.assemble)
        result = summarize(data)
        archive.write_bytes(gzip.compress(data.encode(), mtime=0))
        summary.write_text(result)
    else:
        result = summarize(gzip.decompress(archive.read_bytes()).decode())
        if args.write:
            summary.write_text(result)
        else:
            assert result == summary.read_text()
    for key, text in tables(result).items():
        file = HERE / (key + ".tex")
        if args.assemble or args.write:
            file.write_text(text)
        else:
            assert file.read_text() == text
