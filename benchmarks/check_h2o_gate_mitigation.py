"""Audit the registered frozen H2O gate experiment without repeating the large solves."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_finite_shot_validation import numeric_equal
from benchmarks.check_h2o_pooled_contrast import close, counts, covariance, exact, exact_bank, git
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL, old
from benchmarks.run_h2o_gate_mitigation import PARENT, PROTOCOL

PRODUCER = "f924f43549806392bc62b43a74abccb77a199473"
FILE = DATA / "h2o_gate_mitigation_results.json.gz"
SCHEMA = "clifford_qc.h2o_gate_mitigation.v1"
ARMS = ("control", "gate")


def stream(i, k):
    return int(np.random.SeedSequence([2026121317, i, k]).generate_state(1, np.uint64)[0])


def check_calibration(row, parent):
    """Independent closed-form calibration distribution, without propagating errors."""
    alpha, beta = (np.array(parent["calibration"][k]) for k in ("alpha", "beta"))
    fitted = np.asarray(row["gate_errors"])
    assert fitted.shape == (2, 2) and fitted.dtype.kind in "iu"
    for k, (length, decay) in enumerate(((128, 1-4*.001/3), (64, (1-16*.003/15)**2))):
        flip = (1-decay**length)/2
        for bit, p in enumerate((ALPHA[0], BETA[0])):
            rng = np.random.default_rng(stream(row["family"], 2*k+bit))
            assert fitted[k, bit] == rng.binomial(20000, p+flip*(1-ALPHA[0]-BETA[0]))
    rates = fitted/20000
    close(row["log_inverse"], np.log((1-alpha[0]-beta[0])/(1-rates.sum(1))) / [128, 64])
    var = np.r_[alpha*(1-alpha)/40000, beta*(1-beta)/40000, (rates*(1-rates)/20000).ravel()]
    close(row["primitive_variances"], var)
    return var


def check_observation(obs, shift, var=None):
    shot = covariance(obs["shot_cov"], 2)
    r, d = obs["mean"]
    assert np.isfinite([r, d]).all()
    if var is None:
        assert d > .05
    else:
        jac = np.asarray(obs["gradient"])
        assert jac.shape == (len(var), 2) and np.isfinite(jac).all()
        shared = covariance(obs["shared_cov"], 2)
        if np.ndim(var) == 2:
            close(shared, jac.T @ covariance(var, len(var)) @ jac)
        else:
            close(shared, (jac.T*var) @ jac)
        if d-1.645*math.sqrt(max(0., shot[1, 1]+shared[1, 1])) <= .05:
            assert obs["estimate"] is obs["shot_var"] is obs["calibration_var"] is None
            return
    close(obs["estimate"], shift+r/d)
    g = np.array([1/d, -r/d**2])
    close(obs["delta_var" if var is None else "shot_var"], g @ shot @ g)
    if var is not None:
        close(obs["calibration_var"], g @ shared @ g)


def check_rows(rows, parents, s, h):
    seen, hashes = set(), set()
    assert len(rows) == len(parents) == 8
    for i, (row, prior) in enumerate(zip(rows, parents, strict=True)):
        assert row["family"] == prior["replica"] == i and row["commit"] == PRODUCER
        assert "failure" not in row, "failed family requires explicit failure accounting"
        assert len(bytes.fromhex(row["pilot"])) == 32
        close(row["shift"], prior["shifts"][0])
        close(row["exact"], exact(prior["directions"][0], s, h))
        assert prior["pilot_shots"] == 1960000 and prior["calibration"]["shots"] == 80000
        var = check_calibration(row, prior)
        seen.update(stream(i, k) for k in range(4))
        for arm, start, budget in (("control", 100, 1960000), ("gate", 200, 1880000)):
            plan = row[arm]
            assert len(plan["draws"]) == 16
            counts(plan["counts"], budget)
            diag = plan["solver"]
            assert len(diag["iterations"]) == len(diag["residual"]) == 2
            assert all(type(k) is int and 0 <= k <= 8000 for k in diag["iterations"])
            assert all(0 <= r <= 1e-8 for r in diag["residual"])
            assert 0 <= diag["conservation"] < 1e-9 and 0 <= diag["gap"] <= 1e-6
            assert covariance(plan["predicted_shot_cov"], 2)[0, 0] > 0
            check_observation(plan["population"], row["shift"])
            assert plan["population"]["delta_var"] > 0
            if arm == "control":
                assert plan["counts"] == prior["control"]["counts"]
                assert diag["weights_sha256"] == prior["control"]["solver"]["weights_sha256"]
                close(plan["population"]["estimate"], prior["control"]["population"])
            else:
                for key in ("low", "high", "off", "oracle"):
                    check_observation(plan[key], row["shift"])
                assert abs(plan["oracle"]["estimate"]-row["exact"]) < 1e-9
            for k, obs in enumerate(plan["draws"]):
                assert obs["seed"] == stream(i, start+k) and obs["seed"] not in seen
                assert len(bytes.fromhex(obs["hist"])) == 32 and obs["hist"] not in hashes
                seen.add(obs["seed"])
                hashes.add(obs["hist"])
                check_observation(obs, row["shift"], var if arm == "gate" else var[:20])
                if arm == "gate":
                    r, d = obs["off_mean"]
                    assert np.isfinite([r, d]).all()
                    if d > .05:
                        close(obs["off"], row["shift"]+r/d)
                    else:
                        assert obs["off"] is None
    assert len(seen) == 8*(4+2*16) and len(hashes) == 256


def med(xs):
    values = list(xs)
    return float(np.median(values)) if values else None


def summarize(rows, root):
    out = {"selection": med(1000*(r["exact"]-root) for r in rows)}
    for arm in ARMS:
        absolute = [1000*abs(r[arm]["population"]["estimate"]-r["exact"]) for r in rows]
        first = [(r, r[arm]["draws"][0]) for r in rows if r[arm]["draws"][0]["estimate"] is not None]
        draws = [(r, d) for r in rows for d in r[arm]["draws"] if d["estimate"] is not None]
        ep = np.array([1000*(d["estimate"]-r["exact"]) for r, d in draws])
        bank = [1000*abs(d["estimate"]-root) for r, d in first]
        repeats = [[d["estimate"] for d in r[arm]["draws"] if d["estimate"] is not None]
                   for r in rows]
        dispersion = med(np.var(xs, ddof=1)/r[arm]["population"]["delta_var"]
                         for xs, r in zip(repeats, rows, strict=True) if len(xs) > 1)
        out[arm] = dict(empirical_over_population=dispersion, bias=med(absolute), max_bias=max(absolute), bias_hits=sum(b <= 1.6 for b in absolute),
                        first_resolved=len(first), resolved=len(draws),
                        endpoint=med(1000*abs(d["estimate"]-r["exact"]) for r, d in first),
                        bank=med(bank), bank_hits=sum(x <= 1.6 for x in bank),
                        repeat_rmse=float(np.sqrt(np.mean(ep**2))) if ep.size else None,
                        repeat_bank_hits=sum(abs(d["estimate"]-root) <= .0016 for r, d in draws),
                        shot_se=med(1000*math.sqrt(r[arm]["population"]["delta_var"]) for r in rows),
                        calibration_se=med(1000*math.sqrt(max(d["calibration_var"], 0)) for _, d in draws))
    for key in ("low", "high", "off", "oracle"):
        errors = [1000*(r["gate"][key]["estimate"]-r["exact"]) for r in rows]
        out[key] = dict(signed=med(errors), absolute=med(map(abs, errors)), maximum=max(map(abs, errors)))
    out["same_shots_off"] = med(1000*abs(r["gate"]["draws"][0]["off"]-r["exact"])
                                for r in rows if r["gate"]["draws"][0]["off"] is not None)
    ratio = med(r["gate"]["population"]["delta_var"]/r["control"]["population"]["delta_var"]
                for r in rows)
    reduction = 1-out["gate"]["bias"]/out["control"]["bias"]
    out.update(variance_ratio=ratio, reduction=reduction,
               advance=bool(all(out[a]["first_resolved"] == 8 for a in ARMS)
                            and out["gate"]["bias"] <= 1.6 and reduction >= .75 and ratio <= 1.25))
    out["new_primary_shots"] = len(rows)*(80000+1960000+1880000)
    out["diagnostic_shots"] = len(rows)*15*(1960000+1880000)
    return out


def check(path=FILE, assemble=None):
    git("merge-base", "--is-ancestor", PROTOCOL, PRODUCER)
    for p in ("docs/restart/H2O_GATE_MITIGATION_PROTOCOL.md", "docs/restart/"+PARENT.name):
        assert git("show", f"{PROTOCOL}:{p}") == (ROOT / p).read_bytes()
    source = dict(commit=PRODUCER, protocol=PROTOCOL,
                  tree=git("rev-parse", f"{PRODUCER}^{{tree}}").decode().strip(),
                  prior_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest())
    if assemble:
        rows = [json.loads((assemble / f"family_{k}.json").read_bytes()) for k in range(8)]
    else:
        doc = old.baseline.framework.load_record(path)
        assert doc["schema"] == SCHEMA and source == doc["source"]
        rows = doc["rows"]
    parents = [r for r in old.baseline.framework.load_record(PARENT)["fresh"]
               if (r["phase"], r["cell"]) == (4, 1)]
    s, h, root, _, _ = exact_bank(DECL)
    check_rows(rows, parents, s, h)
    summary = summarize(rows, root)
    if assemble:
        doc = dict(schema=SCHEMA, source=source, rows=rows, summary=summary)
        data = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        with path.open("xb") as f:
            f.write(gzip.compress(data, mtime=0))
    else:
        assert numeric_equal(summary, doc["summary"])
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    ap.add_argument("--record", type=Path, default=FILE)
    args = ap.parse_args()
    print(json.dumps(check(args.record, args.assemble), indent=2))
