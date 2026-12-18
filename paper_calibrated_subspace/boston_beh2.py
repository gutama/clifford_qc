"""Exploratory BeH2 four-fit comparison under the 2026 ibm_boston readout profile.

Replays the 40 held-out Boston BeH2 families (343-382) from transfer_records.json.gz
and simulates 40 fresh Boston BeH2 families (1200-1239) using the same capped-edge
readout channel (benchmarks/run_recent_device.py).

For every family, compares five fixed-count plans at 16M shots:
  - original: registered early-model plan from the Boston transfer run
  - off:      finite-pilot counting covariance only (neither intervention)
  - on:       finite-pilot counting + shared calibration penalty only
  - loss:     finite-pilot counting + both single-electron loss constraints only
  - both:     finite-pilot counting + shared calibration penalty + loss constraints

When evaluating the population loss shift, each family's pilot, learned graph,
calibration, weights within each fit, and setting counts are held fixed while
toggling endpoint electron loss.

Usage:
  # Fast offline verification of archived boston_beh2.json.gz and derived table/CSV:
  PYTHONPATH=. python paper_calibrated_subspace/boston_beh2.py

  # Regenerate archive and tables (requires single-threaded BLAS):
  PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
      python paper_calibrated_subspace/boston_beh2.py --run /tmp/boston_beh2_cache --write
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.stats import binomtest

from benchmarks import run_mixed_channel as t
from benchmarks import run_recent_device as recent
from benchmarks.h2o_pooled_design import digest, ridge
from benchmarks.h2o_sector_split import SectorSplit, aggregate
from paper_calibrated_subspace import replay as rp
from paper_calibrated_subspace import transfer as tr
from paper_calibrated_subspace.cancellation import evaluate, features, moments, protected
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "boston_beh2.json.gz"
SUMMARY_CSV = HERE / "boston_beh2_summary.csv"
TABLE_TEX = HERE / "boston_beh2_rows.tex"
ARMS = ("original", "off", "on", "loss", "both")
COHORTS = (("heldout", range(343, 383)), ("fresh", range(1200, 1240)))
BOOTSTRAP_SEED = 17
BOOTSTRAP_DRAWS = 10000


SCHEMA = "clifford_qc.boston_beh2_four_fit.v2"


def parent_sha256() -> dict[str, str]:
    """Bind the held-out replay and fresh simulations to their exact input files."""
    inputs = (
        tr.ARCHIVE,
        recent.CONFIGS / "boston_marginals.json",
        recent.CONFIGS / "phase19_banks" / "beh2.json",
    )
    return {
        path.relative_to(HERE.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in inputs
    }


def run_family(
    state: Any, row: dict[str, Any], data: dict[str, Any], *, check_plan_digest: bool = True
) -> dict[str, Any]:
    """Run all five fixed-count fits on one Boston BeH2 family at 16M shots."""
    bank, a, gates, _, masks, prep, _ = state
    n = bank.n
    key = row["family"] + 10000 * (1 + t.SYSTEMS.index(row["system"]))
    a0, b0 = t.device(n)
    truth = [(g, recent.capped_channel(a0[g], b0[g], True)) for g in row["groups"]]
    rates = t.pattern(key, n)
    drift = row["drift"]

    def dist(src: np.ndarray, d: float) -> np.ndarray:
        return t.apply(t.twirl_zz(law(src, gates, rates, n, d), masks), truth)

    pilot = dist(prep, 1.0)
    est = Analysis(data)
    est.arm("learned")
    hist = data["observed_16"].astype(np.int64)
    counts = hist.sum(1)
    assert digest(hist) == row["results"][3]["observed"]
    assert digest(est.hist) == row["register"] and est.refresh.tolist() == row["refresh"]
    if check_plan_digest:
        assert digest(data["w"]) == row["plan"]["steps"][-1][1]

    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in est.sites]).T)
    (h,), receipt = t.pilot_data(bank, pilot, cal, key, 10, (t.PILOT,))
    assert receipt == row["pilot"]
    v, s = t.directions(bank, h, cal, a)[-1]
    target, const = bank.target(v, s)
    np.testing.assert_allclose(est.const, const, atol=1e-11, rtol=0)
    b, rhs = protected(bank, a, target, const)

    sizes = h.sum(1)
    assert counts.sum() == 11200000 and sizes.sum() == 3920000
    penalty = ridge(bank.sizes, sizes)
    prob = h / sizes[:, None]
    cov, jac, widths, var = moments(est, prob, features(est), sizes)

    def solve(matrix: Any, c: np.ndarray, variance: np.ndarray) -> np.ndarray:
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

    # Hold pilot, learned graph, calibration, weights and counts fixed when toggling endpoint loss.
    dirty, clean = dist(prep, drift), dist(bank.probs, drift)
    true_edges = tr.edges(row)
    fitted_edges = set(map(tuple, row["fitted"]))
    out: dict[str, Any] = {
        "family": int(row["family"]),
        "exact_graph": bool(fitted_edges == true_edges),
        "missed_edges": int(len(true_edges - fitted_edges)),
        "spurious_edges": int(len(fitted_edges - true_edges)),
        "selection": float(row["selection"]),
    }
    for arm, w in plans.items():
        metrics, _ = evaluate(est, w, dirty, clean, counts, s, bank.root, hist)
        ratio, den, parts = est.interval(hist)
        error = float(1000 * (s + ratio - bank.root))
        assert den > 0.05 and abs(error - metrics["draw"]) < 1e-7
        if arm == "original":
            assert abs(error - row["results"][3]["learned"][0]) < 1e-7
        out[arm] = {
            "draw": error,
            "error": float(metrics["error"]),
            "loss": float(metrics["loss"]),
            "denominator": float(den),
            "parts": [float(x) for x in parts],
            "shot": float(metrics["shot"]),
            "cal": float(metrics["cal"]),
            "mse": float(metrics["mse"]),
        }
    return out


def generate(cache: Path) -> dict[str, Any]:
    """Replay held-out Boston BeH2 (343-382) and run fresh Boston BeH2 (1200-1239)."""
    src = recent.use("boston")
    rp.device = t.device
    rp.channel = recent.capped_channel
    cache.mkdir(parents=True, exist_ok=True)
    state = t.setup("beh2", cache)

    tr_archive = json.loads(gzip.decompress(tr.ARCHIVE.read_bytes()))
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "parent_sha256": parent_sha256(),
        "profile": {
            "backend": src["backend"],
            "date": src["date"],
            "sha256": src["sha256"],
            "sites": src["sites"],
            "generator": "capped",
        },
        "cohorts": {},
    }

    for cohort_name, fam_range in COHORTS:
        records_out = {}
        t0 = time.monotonic()
        is_heldout = cohort_name == "heldout"
        for fam in fam_range:
            key = f"beh2_{fam}"
            if is_heldout:
                row = tr_archive["rows"][key]
                comp = tr_archive["components"][key]
            else:
                row = t.trial(state, "beh2", fam)
                comp = None
            data = rp.replay(state, row, numerical=is_heldout)
            rec = run_family(state, row, data, check_plan_digest=not is_heldout)
            if comp is not None:
                np.testing.assert_allclose(
                    rec["original"]["parts"],
                    comp["components"]["learned"][3],
                    rtol=0,
                    atol=1e-7,
                )
            records_out[key] = rec
        result["cohorts"][cohort_name] = records_out
        print(
            f"boston beh2 {cohort_name}: {len(records_out)} families in {time.monotonic() - t0:.1f}s"
        )
    return result


def summarize_cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute RMSE, loss shift, interval widths, directional misses, and CIs for one cohort."""
    n = len(rows)
    sel = np.array([r["selection"] for r in rows], dtype=float)
    exact = np.array([r["exact_graph"] for r in rows], dtype=bool)
    resamples = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))

    arms_out: dict[str, dict[str, Any]] = {}
    draws: dict[str, np.ndarray] = {}
    mses: dict[str, np.ndarray] = {}
    for arm in ARMS:
        draw = np.array([r[arm]["draw"] for r in rows], dtype=float)
        err_pop = np.array([r[arm]["error"] for r in rows], dtype=float)
        loss = np.array([r[arm]["loss"] for r in rows], dtype=float)
        parts = np.array([r[arm]["parts"] for r in rows], dtype=float)
        mse = np.array([r[arm]["mse"] for r in rows], dtype=float)
        cal = np.array([r[arm]["cal"] for r in rows], dtype=float)
        den = np.array([r[arm]["denominator"] for r in rows], dtype=float)
        assert parts.shape == (n, 3) and parts.min() >= 0 and np.isfinite(parts).all()
        assert den.min() > 0.05 and np.isfinite(draw).all()

        draws[arm] = draw
        mses[arm] = mse
        se = np.sqrt(parts.sum(1))
        rad = 1.96 * se
        sel_err = draw - sel

        root_hi = int(np.sum(draw > rad))
        root_lo = int(np.sum(draw < -rad))
        root_hits = int(np.sum(np.abs(draw) <= rad))
        assert root_hits + root_hi + root_lo == n

        sel_hi = int(np.sum(sel_err > rad))
        sel_lo = int(np.sum(sel_err < -rad))
        sel_hits = int(np.sum(np.abs(sel_err) <= rad))
        assert sel_hits + sel_hi + sel_lo == n

        exact_root_hits = int(np.sum(np.abs(draw[exact]) <= rad[exact]))
        exact_root_hi = int(np.sum(draw[exact] > rad[exact]))
        exact_root_lo = int(np.sum(draw[exact] < -rad[exact]))
        exact_sel_hits = int(np.sum(np.abs(sel_err[exact]) <= rad[exact]))

        ci_binom = binomtest(root_hits, n).proportion_ci()
        arms_out[arm] = {
            "n": n,
            "exact_graphs": int(exact.sum()),
            "loss_shift_mha": float(loss.mean()),
            "mean_error_mha": float(draw.mean()),
            "mean_pop_error_mha": float(err_pop.mean()),
            "sampled_rmse_mha": float(np.sqrt(np.mean(draw**2))),
            "predicted_rmse_mha": float(np.sqrt(mse.mean())),
            "cal_var_mha2": float(cal.mean()),
            "rms_se_mha": float(np.sqrt(np.mean(se**2))),
            "width_mha": float(np.mean(2.0 * rad)),
            "root_hits": root_hits,
            "root_hi": root_hi,
            "root_lo": root_lo,
            "sel_hits": sel_hits,
            "sel_hi": sel_hi,
            "sel_lo": sel_lo,
            "exact_root_hits": exact_root_hits,
            "exact_root_hi": exact_root_hi,
            "exact_root_lo": exact_root_lo,
            "exact_sel_hits": exact_sel_hits,
            "root_ci_lo": float(ci_binom.low),
            "root_ci_hi": float(ci_binom.high),
        }

    # Sampled MSE interaction: Both - Loss - On + Off
    inter = draws["both"] ** 2 - draws["loss"] ** 2 - draws["on"] ** 2 + draws["off"] ** 2
    inter_ci = np.quantile(inter[resamples].mean(1), [0.025, 0.975])

    # Paired Both minus Original (sampled and predicted MSE)
    ds_orig = draws["both"] ** 2 - draws["original"] ** 2
    ds_orig_ci = np.quantile(ds_orig[resamples].mean(1), [0.025, 0.975])
    dp_orig = mses["both"] - mses["original"]
    dp_orig_ci = np.quantile(dp_orig[resamples].mean(1), [0.025, 0.975])

    return {
        "n": n,
        "exact_graphs": int(exact.sum()),
        "mean_selection_mha": float(sel.mean()),
        "arms": arms_out,
        "interaction_sampled_mse": float(inter.mean()),
        "interaction_ci": [float(inter_ci[0]), float(inter_ci[1])],
        "both_vs_orig_sampled_dmse": float(ds_orig.mean()),
        "both_vs_orig_sampled_ci": [float(ds_orig_ci[0]), float(ds_orig_ci[1])],
        "both_vs_orig_pred_dmse": float(dp_orig.mean()),
        "both_vs_orig_pred_ci": [float(dp_orig_ci[0]), float(dp_orig_ci[1])],
        "both_beats_orig_abs": int(np.sum(np.abs(draws["both"]) < np.abs(draws["original"]))),
    }


def render_outputs(summaries: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Render deterministic CSV summary and LaTeX table rows."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    cols = [
        "cohort",
        "arm",
        "n",
        "exact_graphs",
        "loss_shift_mha",
        "mean_error_mha",
        "sampled_rmse_mha",
        "predicted_rmse_mha",
        "cal_var_mha2",
        "width_mha",
        "root_hits",
        "root_hi",
        "root_lo",
        "sel_hits",
        "sel_hi",
        "sel_lo",
        "exact_root_hits",
        "exact_root_hi",
        "exact_root_lo",
        "exact_sel_hits",
    ]
    w.writerow(cols)
    for cname in ("heldout", "fresh"):
        for arm in ARMS:
            r = summaries[cname]["arms"][arm]
            w.writerow(
                [
                    cname,
                    arm,
                    r["n"],
                    r["exact_graphs"],
                    f"{r['loss_shift_mha']:.6f}",
                    f"{r['mean_error_mha']:.6f}",
                    f"{r['sampled_rmse_mha']:.6f}",
                    f"{r['predicted_rmse_mha']:.6f}",
                    f"{r['cal_var_mha2']:.6f}",
                    f"{r['width_mha']:.6f}",
                    r["root_hits"],
                    r["root_hi"],
                    r["root_lo"],
                    r["sel_hits"],
                    r["sel_hi"],
                    r["sel_lo"],
                    r["exact_root_hits"],
                    r["exact_root_hi"],
                    r["exact_root_lo"],
                    r["exact_sel_hits"],
                ]
            )

    arm_labels = {
        "original": "Original (Table~\\ref{tab:transfer})",
        "off": "Neither (Off)",
        "on": "Penalty only (On)",
        "loss": "Loss constraints only",
        "both": "Both interventions",
    }
    tex_lines = []
    for idx, (cname, clabel) in enumerate((("heldout", "343--382"), ("fresh", "1200--1239"))):
        for j, arm in enumerate(ARMS):
            r = summaries[cname]["arms"][arm]
            lead = clabel if j == 0 else ""
            lbl = arm_labels[arm] if (cname == "heldout" or arm != "original") else "Original"
            tex_lines.append(
                f"{lead} & {lbl} & "
                f"${r['loss_shift_mha']:+.4f}$ & {r['sampled_rmse_mha']:.3f} & "
                f"{r['width_mha']:.3f} & "
                f"{r['root_hits']}/{r['n']} ({r['root_hi']},{r['root_lo']}) & "
                f"{r['sel_hits']}/{r['n']} ({r['sel_hi']},{r['sel_lo']})\\\\"
            )
        if idx == 0:
            tex_lines.append(r"\addlinespace")
    tex_lines.append(r"\bottomrule")
    return buf.getvalue(), "\n".join(tex_lines) + "\n"


def check(write: bool = False) -> dict[str, dict[str, Any]]:
    """Verify archived Boston BeH2 four-fit records against transfer_records and tables."""
    assert __debug__
    bundle = json.loads(gzip.decompress(ARCHIVE.read_bytes()).decode("utf-8"))
    tr_archive = json.loads(gzip.decompress(tr.ARCHIVE.read_bytes()).decode("utf-8"))

    assert bundle["schema"] == SCHEMA, "unexpected Boston archive schema"
    assert bundle.get("parent_sha256") == parent_sha256(), "Boston parent SHA-256 mismatch"
    _, src = recent.marginals("boston")
    assert bundle["profile"] == {
        **{k: src[k] for k in ("backend", "date", "sha256", "sites")},
        "generator": "capped",
    }, "Boston profile mismatch"

    # Cross-check held-out original arm against transfer_records.json.gz
    held = bundle["cohorts"]["heldout"]
    assert list(held) == [f"beh2_{i}" for i in range(343, 383)]
    for i in range(343, 383):
        key = f"beh2_{i}"
        rec = held[key]
        trow = tr_archive["rows"][key]
        tcomp = tr_archive["components"][key]
        assert rec["exact_graph"] == (set(map(tuple, trow["fitted"])) == tr.edges(trow))
        np.testing.assert_allclose(rec["selection"], trow["selection"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            rec["original"]["draw"], trow["results"][3]["learned"][0], rtol=0, atol=1e-7
        )
        np.testing.assert_allclose(
            rec["original"]["parts"], tcomp["components"]["learned"][3], rtol=0, atol=1e-7
        )

    fresh = bundle["cohorts"]["fresh"]
    assert list(fresh) == [f"beh2_{i}" for i in range(1200, 1240)]

    summaries = {
        cname: summarize_cohort([bundle["cohorts"][cname][f"beh2_{i}"] for i in fam_range])
        for cname, fam_range in COHORTS
    }
    csv_text, tex_text = render_outputs(summaries)
    for path, content in ((SUMMARY_CSV, csv_text), (TABLE_TEX, tex_text)):
        if write:
            path.write_text(content, encoding="utf-8")
        else:
            assert path.read_text(encoding="utf-8") == content, f"stale artifact: {path.name}"
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, help="Cache directory to (re)generate boston_beh2.json.gz")
    ap.add_argument("--write", action="store_true", help="Write summary CSV and TeX table rows")
    args = ap.parse_args()
    assert __debug__
    if args.run is not None:
        bundle = generate(args.run)
        raw = json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))
    summaries = check(write=bool(args.run or args.write))
    for cname, s in summaries.items():
        print(
            f"\n=== Boston BeH2 {cname} (n={s['n']}, exact_graphs={s['exact_graphs']}, "
            f"mean_sel={s['mean_selection_mha']:+.4f} mHa) ==="
        )
        for arm in ARMS:
            r = s["arms"][arm]
            print(
                f"  {arm:8s}: loss={r['loss_shift_mha']:+.4f} mean={r['mean_error_mha']:+.4f} "
                f"RMSE={r['sampled_rmse_mha']:.3f} (pred={r['predicted_rmse_mha']:.3f}) "
                f"width={r['width_mha']:.3f} "
                f"root={r['root_hits']}/{r['n']} (hi={r['root_hi']},lo={r['root_lo']}) "
                f"sel={r['sel_hits']}/{r['n']} (hi={r['sel_hi']},lo={r['sel_lo']}) "
                f"exact_root={r['exact_root_hits']}/{r['exact_graphs']} "
                f"(hi={r['exact_root_hi']},lo={r['exact_root_lo']})"
            )
        print(
            f"  interaction (Both-Loss-On+Off): {s['interaction_sampled_mse']:+.4f} "
            f"CI=[{s['interaction_ci'][0]:+.4f},{s['interaction_ci'][1]:+.4f}] mHa^2"
        )
        print(
            f"  Both vs Original sampled dMSE:  {s['both_vs_orig_sampled_dmse']:+.4f} "
            f"CI=[{s['both_vs_orig_sampled_ci'][0]:+.4f},{s['both_vs_orig_sampled_ci'][1]:+.4f}] mHa^2 "
            f"(pred CI=[{s['both_vs_orig_pred_ci'][0]:+.4f},{s['both_vs_orig_pred_ci'][1]:+.4f}], "
            f"abs_improved={s['both_beats_orig_abs']}/{s['n']})"
        )


if __name__ == "__main__":
    main()
