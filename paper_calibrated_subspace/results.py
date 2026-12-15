"""Rebuild all post hoc summaries. All energies in mHa, budgets in shots except budget_M."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from paper_calibrated_subspace.allocation import HERE, policy, baseline, t
from paper_calibrated_subspace.replay import records
from paper_calibrated_subspace.water_array import array_inputs

FLOOR = 0.01


def pack(work):
    for file, folder, ids in [
        ("diagnostics", "diag", [f"{s}_{i}" for s in t.SYSTEMS for i in range(304, 383)]),
        ("validation", "alloc", [f"{s}_{i}" for s in t.SYSTEMS for i in range(500, 540)]),
        ("array", "oa", list(map(str, range(343, 383)))),
    ]:
        obj = {k: json.loads((work / folder / (k + ".json")).read_bytes()) for k in sorted(ids)}
        (HERE / (file + ".json.gz")).write_bytes(
            gzip.compress(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
        )


def load(file):
    return json.loads(gzip.decompress((HERE / (file + ".json.gz")).read_bytes()))


def emit(name, rows, write):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(rows[0]))
    for r in rows:
        assert list(r) == list(rows[0])
        writer.writerow([f"{x:.9f}" if isinstance(x, float) else x for x in r.values()])
    path = HERE / (name + ".csv")
    if write:
        path.write_text(buf.getvalue())
    else:
        assert path.read_text() == buf.getvalue(), path


def rms(x):
    return np.sqrt(np.mean(x**2, axis=-1))


def scores(error, scale, train_error, train_scale):
    absolute = np.sort(abs(train_error))[37]
    normalized = np.sort(abs(train_error) / np.maximum(FLOOR, train_scale))[37] * np.maximum(
        FLOOR, scale
    )
    diff = 2 * (normalized - absolute)
    lo, hi = ci(diff[resamples()].mean(1))
    return dict(
        split_hits=sum(abs(error) <= absolute),
        normalized_hits=sum(abs(error) <= normalized),
        split_width=2 * absolute,
        normalized_width=2 * normalized.mean(),
        width_delta=diff.mean(),
        width_lo=lo,
        width_hi=hi,
        scale_min=min(scale.min(), train_scale.min()),
    )


def resamples(seed=2026121505):
    return np.random.default_rng(seed).integers(0, 40, (10000, 40))


def ci(x):
    return np.quantile(x, [0.025, 0.975])


def compare(x, y, seed=17):
    diff = y**2 - x**2
    lo, hi = ci(diff[resamples(seed)].mean(1))
    return dict(original=rms(x), alternative=rms(y), delta_mse=diff.mean(), lo=lo, hi=hi)


def diagnostics(write):
    archive = load("diagnostics")
    held = load("heldout_covariance")["rows"]
    fresh = load("validation")
    assert len(archive) == 316 and len(fresh) == 160
    tables = []
    validation = []
    for name in t.SYSTEMS:
        train = records(name, True)
        test = records(name)
        rows = train + test
        assert [r["family"] for r in rows] == list(range(304, 383))
        sel = np.array([r["selection"] for r in test])
        assert sel.min() > -1e-7
        archive_rows = [archive[f"{name}_{i}"] for i in range(304, 383)]
        comp = np.array([[z["components"] for z in r] for r in archive_rows])
        np.testing.assert_allclose(
            comp[39:],
            [r["components"]["learned"] for r in held if r["system"] == name],
            rtol=1e-7,
            atol=1e-12,
        )
        for j, b in enumerate(t.BUDGETS):
            obs = np.array([r["results"][j]["learned"] for r in rows])
            np.testing.assert_allclose(obs[:, 1] ** 2, comp[:, j, 0], rtol=1e-7)
            err, d = obs[39:, 0], obs[39:, 2]
            ep = err - sel
            sd = np.sqrt(comp[:, j].sum(1))
            radius = 1.96 * sd[39:]
            rmlo, rmhi = ci(rms(err[resamples()]))
            hits = int((abs(err) <= 1.6).sum())
            hlo, hhi = binomtest(hits, 40).proportion_ci()

            def field(k):
                return np.array([r[j][k] for r in archive_rows[39:]])

            cv = field("relative_se")
            z = field("ratio_bias")
            den = np.quantile(d, [0, 0.05, 0.5, 0.95])
            tab = dict(
                bank=name,
                budget_M=b,
                root_hits=sum(abs(err) <= radius),
                endpoint_hits=sum(abs(ep) <= radius),
                selection=sel.mean(),
                endpoint=ep.mean(),
                endpoint_se=ep.std(ddof=1) / np.sqrt(40),
                root_bias=err.mean(),
                selection_sd=sel.std(ddof=1),
                endpoint_sd=ep.std(ddof=1),
                selection_endpoint_cov=np.cov(sel, ep)[0, 1],
                z_sd=np.std(ep / sd[39:], ddof=1),
                d_min=den[0],
                d05=den[1],
                d50=den[2],
                d95=den[3],
                d_failures=sum(d <= 0.05),
                cv_median=np.median(cv),
                cv_max=cv.max(),
                mean_ratio_bias=z.mean(),
                max_abs_ratio_bias=max(abs(z)),
                shot_only_bias=field("shot_bias").mean(),
                rmse=rms(err),
                rmse_lo=rmlo,
                rmse_hi=rmhi,
                hit_probability=hits / 40,
                hit_lo=hlo,
                hit_hi=hhi,
                **scores(err, sd[39:], obs[:39, 0], sd[:39]),
            )
            tables.append(tab)
            if b == 16:
                trials = [fresh[f"{name}_{i}"] for i in range(500, 540)]
                orig = baseline(train[0]["n"])
                alt = policy(name, archive)
                assert all(
                    r["original"]["shots"] == orig
                    and r["allocated"]["shots"] == alt
                    and r["family"] == 500 + i
                    and r["system"] == name
                    for i, r in enumerate(trials)
                )
                x, y = [
                    np.array([r[label]["error"] for r in trials]) for label in ("original", "allocated")
                ]
                se = np.sqrt([sum(r["original"]["components"]) for r in trials])
                validation.append(
                    dict(
                        bank=name,
                        pilot=alt[0],
                        endpoint=alt[1],
                        assignment=alt[2],
                        refresh=alt[3],
                        **compare(x, y),
                        cov_hits=sum(abs(x) <= 1.96 * se),
                        **scores(x, se, obs[:39, 0], sd[:39]),
                    )
                )
    emit("targets", tables, write)
    emit("validation", validation, write)
    array_inputs()
    oa = load("array")
    assert len(oa) == 40
    x, y = np.array([[oa[str(i)][k] for i in range(343, 383)] for k in ("full", "array")])
    np.testing.assert_allclose(x, [r["results"][3]["learned"][0] for r in records("water")])
    emit("array", [dict(graph_hits=sum(r["recovered"] for r in oa.values()), **compare(x, y))], write)


def other(write):
    for file, keys in (
        ("oracle", ["direction", "gate", "assignment", "clean_endpoint", "expectations"]),
        ("stress", ["stress", "arm"]),
        ("robust", ["mask", "plan"]),
    ):
        groups = {}
        with (HERE / (file + ".csv")).open() as f:
            for r in csv.DictReader(f):
                groups.setdefault(tuple(r[k] for k in keys), []).append(r)
        assert len(groups) == dict(oracle=72, stress=37, robust=6)[file]
        result = []
        for key, rows in groups.items():
            assert [int(r["family"]) for r in rows] == list(range(343, 383))

            def get(k):
                return np.array([float(r[k]) for r in rows])

            error = get("error" if file == "robust" else "error_mHa")
            values = dict(zip(keys, key))
            values.update(mean=error.mean(), se=error.std(ddof=1) / np.sqrt(40), rmse=rms(error))
            if file == "stress":
                found = get("found").sum()
                values.update(
                    precision=get("correct").sum() / found if found else "NA",
                    recall=get("correct").sum() / get("true").sum(),
                    exact=int(get("clusters").sum()),
                    worst_condition=max(get("condition")),
                    hits=sum(abs(error) <= 1.96 * get("se_mHa")),
                )
            elif file == "robust":
                values.update(
                    defect=get("residual_defect").mean(),
                    expected=get("expected").mean(),
                    rms_shot_se=np.sqrt(get("shot_var").mean()),
                )
            elif key == ("exact", "complete", "exact", "1", "1"):
                assert np.max(abs(error)) < 1e-7
            elif key == ("pilot", "fit", "fit", "0", "0"):
                np.testing.assert_allclose(
                    error, [r["results"][3]["learned"][0] for r in records("beh2")], atol=1e-8
                )
            result.append(values)
        emit(file + "_summary", result, write)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    args = ap.parse_args()
    assert __debug__
    if args.assemble:
        pack(args.assemble)
    diagnostics(bool(args.assemble))
    other(bool(args.assemble))
    print("Validated target, conformal, allocation, array, oracle, robustness and stress tables.")
