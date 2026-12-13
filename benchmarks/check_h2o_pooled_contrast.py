"""Audit frozen choices, exact errors, variances, costs and protocol bindings.

Histogram and weight hashes are replay identifiers. This structural checker
does not claim to regenerate unretained shots or refit the 144 split plans.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_h2o_naive_baseline import exact_bank
from benchmarks.h2o_pooled_design import DATA, DECL, G, N, PROTOCOL, digest, old
from benchmarks.run_h2o_pooled_contrast import cases

A = "3be2ae97455d54980ad6eec1c6fa1a161d51e7a2"
BCD = "7df3f160294617376a27dfc429d8c3c8a35a283b"
FILE = DATA / "h2o_pooled_contrast_results.json.gz"
SCHEMA = "clifford_qc.h2o_pooled_contrast.v1"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def close(a, b):
    assert np.allclose(a, b, rtol=1e-10, atol=1e-12), (a, b)


def counts(values, total):
    assert len(values) == G and sum(values) == total
    assert all(type(n) is int and n >= 2 for n in values)


def covariance(values, n):
    c = np.array(values)
    assert c.shape == (n, n) and np.isfinite(c).all()
    close(c, c.T)
    assert np.linalg.eigvalsh(c).min() >= -1e-12
    return c


def exact(v, s, h):
    vector = np.array(v) @ np.array([1., 1j])
    assert vector.shape == (7,) and np.isfinite(vector).all()
    return float((vector.conj() @ h @ vector).real / (vector.conj() @ s @ vector).real)


def check_selection(row):
    validation = row["validation"]
    cov = sum(covariance(validation[k], 6) for k in ("shot_cov", "calibration_cov"))
    vals, grads = [], []
    for i, shift in enumerate(row["shifts"]):
        basis = np.eye(6)
        num = basis[0] if not i else basis[0] + basis[2*i]
        den = basis[2*i+1]
        r, d = np.array([num, den]) @ validation["mean"]
        vals.append(shift+r/d if d > .05 + 1.96*np.sqrt(den @ cov @ den) else None)
        grads.append((num-den*r/d)/d if vals[-1] is not None else None)
    options = [(0., 0)]
    for i, pair in enumerate(validation["contrasts"], 1):
        if vals[0] is None or vals[i] is None:
            assert pair is None
        else:
            g = grads[i]-grads[0]
            diff, se = vals[i]-vals[0], math.sqrt(max(0., g @ cov @ g))
            close(pair, [diff, se])
            options.append((diff+1.96*se, i))
    assert len(validation["contrasts"]) == 2 and min(options)[1] == row["choice"]


def check_endpoint(e, shots, seed, vector, shift, s, h, root, noisy):
    assert e["shots"] == shots and e["seed"] == seed
    counts(e["counts"], shots)
    close(e["direction"], vector)
    close(e["shift"], shift)
    q = exact(vector, s, h)
    close(q, e["exact"])
    close(e["selection"], (q-root)*1000)
    diag = e["solver"]
    assert len(diag["iterations"]) == len(diag["residual"]) == 2
    assert all(type(k) is int and 0 <= k <= 8000 for k in diag["iterations"])
    assert all(0 <= r <= 1e-8 for r in diag["residual"])
    assert 0 <= diag["conservation"] < 1e-9 and 0 <= diag["gap"] < 1e-6
    assert len(diag["weights_sha256"]) == len(e["hist_sha256"]) == 64
    shot = covariance(e["shot_cov"], 2)
    shared = covariance(e["calibration_cov"], 2)
    assert covariance(e["predicted_cov"], 2)[0, 0] > 0 and e["population_var"] > 0
    r, d = e["mean"]
    if d-1.645*math.sqrt(max(0., shot[1, 1]+shared[1, 1])) > .05:
        close(e["estimate"], shift+r/d)
        g = np.array([1/d, -r/d**2])
        close(e["delta_var"], g @ shot @ g)
    else:
        assert e["estimate"] is e["delta_var"] is None
    if not noisy:
        close(shared, 0.)
        assert abs(e["population"]-q) < 1e-9
    else:
        assert shared[0, 0] > 0 and math.isfinite(e["true_cal_population"])


def check_record(record, prior):
    assert record["schema"] == SCHEMA and record["protocol"] == PROTOCOL
    assert record["commits"] == [A, BCD]
    sources = record["source"]
    assert sources["protocol"] == PROTOCOL
    assert set(sources) == {"package", "protocol", "benchmarks/h2o_pooled_design.py",
                            "benchmarks/h2o_contrast_trials.py", "benchmarks/run_h2o_pooled_contrast.py",
                            "benchmarks/run_h2o_split_endpoint.py", "benchmarks/run_h2o_direction_pilot.py",
                            "benchmarks/noisy_readout_product.py", "benchmarks/run_sampled_ratio.py",
                            "docs/restart/H2O_POOLED_CONTRAST_PROTOCOL.md",
                            "docs/restart/h2o_split_endpoint_results.json.gz",
                            "docs/restart/h2o_split_endpoint_pilot_histograms.json.gz"}
    assert sources["package"] == git("rev-parse", f"{BCD}:clifford_qc").decode().strip()
    assert sources["package"] == git("rev-parse", f"{A}:clifford_qc").decode().strip()
    for first, second in [(PROTOCOL, A), (A, BCD)]:
        git("merge-base", "--is-ancestor", first, second)
    for path, sha in sources.items():
        if path in ("package", "protocol"):
            continue
        assert hashlib.sha256(git("show", f"{BCD}:{path}")).hexdigest() == sha
    for path, commit in [("docs/restart/H2O_POOLED_CONTRAST_PROTOCOL.md", PROTOCOL),
                         ("benchmarks/h2o_pooled_design.py", A)]:
        assert sources[path] == hashlib.sha256(git("show", f"{commit}:{path}")).hexdigest()
    for name in ("h2o_split_endpoint_results.json.gz", "h2o_split_endpoint_pilot_histograms.json.gz",
                 "H2O_POOLED_CONTRAST_PROTOCOL.md"):
        assert sources["docs/restart/"+name] == hashlib.sha256((DATA / name).read_bytes()).hexdigest()
    s, h, root, _, _ = exact_bank(DECL)
    seen = {seed for row in prior["rows"] for seed in row["seeds"].values()}

    def seed(*coords):
        number = int(np.random.SeedSequence([2026121309, *coords]).generate_state(1, np.uint64)[0])
        assert number not in seen
        seen.add(number)
        return number

    hist_ids = set()

    def observe(key):
        assert len(key) == 64 and key not in hist_ids
        hist_ids.add(key)

    total = 0
    for i, base in enumerate(prior["rows"]):
        pair = record["retained"][2*i:2*i+2]
        assert pair[0]["pilot_hash"] == pair[1]["pilot_hash"]
        for arm, e in enumerate(pair, 1):
            assert (e["phase"], e["arm"], e["replica"]) == (1, arm, i)
            direction = base["direction"]
            assert e["counts"] == base["arms"]["split_regularized"]["plan"]["counts"]
            assert e["solver"]["fit_counts"] == digest(np.array(e["counts"], dtype=np.int64))
            check_endpoint(e, 500032, seed(1, 0, i, arm), direction["coefficients"],
                           direction["sampled_root"], s, h, root, False)
            observe(e["hist_sha256"])
            total += e["shots"]
    assert len(record["retained"]) == 64
    for row, (phase, cell, i, budget) in zip(record["fresh"], cases(), strict=True):
        assert (row["phase"], row["cell"], row["replica"], row["budget"]) == (phase, cell, i, budget)
        assert row["seeds"] == [seed(phase, cell, i, j) for j in range(8)]
        cost = row.get("calibration", {}).get("shots", 0)
        assert cost == (budget//50 if phase == 4 else 0)
        if cost:
            for k in ("alpha", "beta"):
                rates = np.array(row["calibration"][k])
                assert rates.shape == (N,) and np.all((rates >= 0) & (rates < .5))
                close(rates*cost/2, np.rint(rates*cost/2))
        n = budget-cost
        assert len(row["halves"]) == 2 and row["pilot_shots"] == n//2
        for half in row["halves"]:
            counts(half["counts"], n//8)
            assert len(half["histograms"]) == 2
            for key in half["histograms"]:
                observe(key)
        observe(row["validation"]["hist_hash"])
        counts(row["validation"]["counts"], n//10)
        assert len(row["directions"]) == len(row["errors"]) == len(row["shifts"]) == 3
        for v, err in zip(row["directions"], row["errors"], strict=True):
            close(err, 1000*(exact(v, s, h)-root))
        check_selection(row)
        total += cost + n//2 + n//10
        if phase == 2:
            continue
        for name, k, size, stream in (("selected", row["choice"], 2*n//5, 6), ("control", 0, n//2, 7)):
            check_endpoint(row[name], size, row["seeds"][stream], row["directions"][k],
                           row["shifts"][k], s, h, root, phase == 4)
            if phase == 4 and cell == 0:
                assert abs(row[name]["true_cal_population"]-row[name]["exact"]) < 1e-9
            observe(row[name]["hist_sha256"])
            total += size
    assert total == 398562048
    return total


def med(xs):
    return float(np.median(list(xs)))


def describe(rows, root):
    valid = [r for r in rows if r["estimate"] is not None]
    bank = [1000*abs(r["estimate"]-root) for r in valid]
    out = dict(resolved=len(valid), selection=med(r["selection"] for r in rows),
               endpoint=med(1000*abs(r["estimate"]-r["exact"]) for r in valid),
               bank=med(bank), hits=sum(x <= 1.6 for x in bank),
               residual_ratio=med(r["shot_cov"][0][0]/r["predicted_cov"][0][0] for r in valid),
               delta_ratio=med(r["delta_var"]/r["predicted_cov"][0][0] for r in valid))
    if "population_var" in rows[0]:
        out["population_ratio"] = med(r["population_var"]/r["predicted_cov"][0][0] for r in rows)
    if "raw" in rows[0]:
        out.update(raw=med(1000*abs(r["raw"]-r["exact"]) for r in rows if r["raw"] is not None),
                   gate=med(1000*(r["true_cal_population"]-r["exact"]) for r in rows),
                   gate_abs=med(1000*abs(r["true_cal_population"]-r["exact"]) for r in rows),
                   calibration=med(1000*abs(r["population"]-r["true_cal_population"]) for r in rows))
    return out


def summarize(record, prior):
    root = prior["system"]["exact_bank_root"]
    ref = []
    for row in prior["rows"]:
        a = row["arms"]["split_regularized"]
        e = a["endpoint"]
        ref.append(dict(selection=row["direction"]["selection_error_mHa"], exact=e["exact_quotient"],
                        estimate=e["estimate"], shot_cov=a["evaluation"]["shot_covariance"],
                        predicted_cov=a["plan"]["pilot_predicted_target_covariance"], delta_var=e["shot_variance"]))
    summary = {"stage1": describe(ref, root)}
    for j, name in enumerate(("pooled", "adaptive")):
        summary[name] = describe(record["retained"][j::2], root)
    def lower_ratio(a, b):
        return sum(x["delta_var"]/x["predicted_cov"][0][0] < y["delta_var"]/y["predicted_cov"][0][0]
                   for x, y in zip(a, b, strict=True))

    adaptive, pooled = record["retained"][1::2], record["retained"][::2]
    summary["paired_diagnostics"] = dict(
        pooling_ratio_lower=lower_ratio(pooled, ref),
        adaptive_ratio_lower=lower_ratio(adaptive, pooled),
        adaptive_error_lower=sum(abs(x["estimate"]-x["exact"]) < abs(y["estimate"]-y["exact"])
                                 for x, y in zip(adaptive, pooled, strict=True)))
    rows = [r for r in record["fresh"] if r["phase"] == 2]
    errors = np.array([r["errors"] for r in rows])
    inc = errors[:, 0]
    selected = np.array([r["errors"][r["choice"]] for r in rows])
    wins, losses = int(sum(selected < inc)), int(sum(selected > inc))
    p = old.baseline.sign_test(wins, losses) if wins+losses else 1.
    summary["contrast"] = dict(wins=wins, losses=losses, ties=len(rows)-wins-losses, p=p,
                               improved=bool(wins > losses and p < .05 and med(selected) <= .75*med(inc)),
                               incumbent=med(inc), selected=med(selected), oracle=med(errors.min(axis=1)),
                               opportunities=int(sum(errors.min(axis=1) < inc)),
                               opportunities_over_tolerance=int(sum(inc-errors.min(axis=1) > 1.6)),
                               missed=sum(r["errors"][r["choice"]] > min(r["errors"]) and
                                          min(r["errors"]) < r["errors"][0] for r in rows),
                               se=med(1000*c[1] for r in rows for c in r["validation"]["contrasts"] if c))
    for phase, labels in [(3, ["1M", "4M", "16M"]), (4, ["readout", "combined"])]:
        for cell, label in enumerate(labels):
            rows = [r for r in record["fresh"] if (r["phase"], r["cell"]) == (phase, cell)]
            summary[label] = {arm: describe([r[arm] for r in rows], root) for arm in ("selected", "control")}
            summary[label]["switches"] = sum(r["choice"] != 0 for r in rows)
    return summary


def assemble(dest):
    def read(name):
        return json.loads((dest / name).read_bytes())
    a = [read(f"a{i:02}_{arm}.json") for i in range(32) for arm in (1, 2)]
    fresh = [read(f"p{phase}_{cell}_{i:02}.json") for phase, cell, i, _ in cases()]
    source = fresh[0]["source"]
    for r in fresh:
        assert r.pop("source") == source
    return dict(schema=SCHEMA, protocol=PROTOCOL, commits=[A, BCD], source=source, retained=a, fresh=fresh)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    ap.add_argument("--record", type=Path, default=FILE)
    args = ap.parse_args()
    prior = old.baseline.framework.load_record(DATA / "h2o_split_endpoint_results.json.gz")
    record = assemble(args.assemble) if args.assemble else old.baseline.framework.load_record(args.record)
    total = check_record(record, prior)
    summary = summarize(record, prior)
    if args.assemble:
        record.update(summary=summary, new_shots=total)
        data = json.dumps(record, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()
        with args.record.open("xb") as f:
            f.write(gzip.compress(data, mtime=0))
    else:
        assert total == record["new_shots"] and summary == record["summary"]
    print(json.dumps(summary, indent=2), "New shots", total)


if __name__ == "__main__":
    main()
