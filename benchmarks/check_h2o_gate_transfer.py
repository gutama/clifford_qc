"""Verify the paired gate-transfer record and derive paired decisions from its receipts."""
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
from benchmarks.check_h2o_gate_mitigation import check_observation, med
from benchmarks.check_h2o_pooled_contrast import close, counts, exact, exact_bank, git
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL, K, N, old

PRODUCER = "5bdffdea73208814965cf30c1fde8bc37140b8d0"
PROTOCOL = "95720d5716728c376e0b9f2bd036a698037849ee"
PARENT = "5835191cae2bddcaa739b91c23a7c763f8cb90e2"
FILE = DATA / "h2o_gate_transfer_results.json.gz"
SCHEMA = "clifford_qc.h2o_gate_transfer.v1"
POLICIES = ("endpoint", "full")
CHANNELS = ("stationary", "lower", "higher")
BUDGETS = (4000000, 16000000)


def calibration(row):
    c, budget, seeds = row["calibration"], row["budget"], row["seeds"]
    n = budget//100
    rng = np.random.default_rng(seeds[0])
    bits = (np.arange(K)[:, None] >> np.arange(N-1, -1, -1)) & 1
    for bit, p in enumerate((ALPHA, BETA)):
        mismatch = bits != bit
        prob = np.prod(np.where(mismatch, p, 1-p), axis=1)
        errors = rng.multinomial(n, prob/prob.sum()) @ mismatch
        close(c[("alpha", "beta")[bit]], errors/n)
    alpha, beta = np.array(c["alpha"]), np.array(c["beta"])
    rates = np.array(c["gate_errors"])
    assert rates.shape == (2, 2) and rates.dtype.kind in "iu"
    for k, contrast in enumerate(((1-4*.001/3)**128, (1-16*.003/15)**128)):
        for bit, p in enumerate((ALPHA[0], BETA[0])):
            rng = np.random.default_rng(seeds[1+2*k+bit])
            flip = p + (1-contrast)*(1-ALPHA[0]-BETA[0])/2
            assert rates[k, bit] == rng.binomial(20000, flip)
    rates = rates/20000
    close(c["log_inverse"], np.log((1-alpha[0]-beta[0])/(1-rates.sum(1))) / [128, 64])
    var = np.r_[alpha*(1-alpha)/n, beta*(1-beta)/n, (rates*(1-rates)/20000).ravel()]
    close(c["primitive_variances"], var)
    return var


def unique_counts(pair):
    """A common prefix and disjoint tails cost the per-setting maximum."""
    return sum(max(x, y) for x, y in zip(*pair, strict=True))


def verify(row, b, i, s, h, root):
    assert (row["budget"], row["family"], row["commit"]) == (b, i, PRODUCER)
    streams = [0, 1, 2, 3, 4, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 40, 41, 42, 50, 51, 52]
    assert row["seeds"] == [int(np.random.SeedSequence([2026121321, b, i, k])
                                .generate_state(1, np.uint64)[0]) for k in streams]
    assert "failure" not in row, "retain failed receipt and account for unavailable estimates"
    var = calibration(row)
    stage = b*49//400
    endpoint = b - 4*stage - 2*(b//100) - 80000
    assert len(row["halves"]) == 2
    pilot_cost = 2*(b//100) + 80000
    for half in row["halves"]:
        assert len(half["counts"]) == len(half["second"]) == 2
        for values in half["counts"]:
            counts(values, stage)
        for key in [half["first"], *half["second"]]:
            assert len(bytes.fromhex(key)) == 32
        pilot_cost += stage + unique_counts(half["counts"])
    for name in POLICIES:
        plan = row[name]
        close(plan["exact"], exact(plan["direction"], s, h))
        assert plan["exact"] >= root-1e-9 and np.isfinite(plan["shift"])
        counts(plan["counts"], endpoint)
        diag = plan["solver"]
        for key in (plan["pilot"], diag["weights_sha256"], diag["fit_counts"]):
            assert len(bytes.fromhex(key)) == 32
        assert len(diag["iterations"]) == len(diag["residual"]) == 2
        assert all(type(k) is int and 0 <= k <= 8000 for k in diag["iterations"])
        assert all(0 <= x <= 1e-8 for x in diag["residual"])
        assert 0 <= diag["conservation"] < 1e-9 and 0 <= diag["gap"] <= 1e-6
        assert len(plan["channels"]) == 3
        for channel in plan["channels"]:
            assert len(bytes.fromhex(channel["hist"])) == 32
            for key, primitive in (("on", var), ("off", var[:2*N])):
                obs = channel[key]
                check_observation(obs, plan["shift"], primitive)
                check_observation(obs["population"], plan["shift"])
                assert obs["population"]["delta_var"] > 0
    cost = unique_counts([row[name]["counts"] for name in POLICIES])
    return pilot_cost, cost


def cell(rows, policy, j, key, root):
    pairs = [(r[policy]["exact"], r[policy]["channels"][j][key]) for r in rows]
    valid = [(e, obs["estimate"]) for e, obs in pairs if obs["estimate"] is not None]
    errors = [1000*(obs["population"]["estimate"]-e) for e, obs in pairs]
    return dict(resolved=len(valid), hits=sum(abs(y-root) <= .0016 for _, y in valid),
                bank=med(1000*abs(y-root) for _, y in valid),
                endpoint=med(1000*abs(y-e) for e, y in valid),
                signed=med(errors), bias=med(map(abs, errors)),
                shot_se=med(1000*math.sqrt(o["population"]["delta_var"]) for _, o in pairs))


def summarize(rows, root):
    out = {}
    for b in BUDGETS:
        subset = [r for r in rows if r["budget"] == b]
        assert len(subset) == 8
        by_policy = {}
        for name in POLICIES:
            selection = med(1000*(r[name]["exact"]-root) for r in subset)
            policy = by_policy[name] = dict(selection=selection)
            for j, channel in enumerate(CHANNELS):
                stats = {k: cell(subset, name, j, k, root) for k in ("off", "on")}
                stats["variance_ratio"] = med(c["on"]["population"]["delta_var"] /
                                              c["off"]["population"]["delta_var"]
                                              for c in (r[name]["channels"][j] for r in subset))
                policy[channel] = stats
        a, f = (by_policy[name] for name in POLICIES)
        wins = sum(r["full"]["exact"] < r["endpoint"]["exact"] for r in subset)
        resolved = all(by_policy[p][c][k]["resolved"] == 8
                       for p in POLICIES for c in CHANNELS for k in ("on", "off"))
        passed = (resolved and wins >= 6 and f["selection"] <= .9*a["selection"]
                  and f["stationary"]["on"]["bank"] <= a["stationary"]["on"]["bank"])
        out[str(b)] = dict(**by_policy, wins=wins, selection_pass=passed)
    decisions = dict(full_pilot=all(d["selection_pass"] for d in out.values()))
    for name in POLICIES:
        stats = [d[name][ch] for d in out.values() for ch in CHANNELS]
        decisions[name] = dict(
            robust=all(t["on"]["resolved"] == 8 and t["on"]["bias"] <= 1.6
                       and t["variance_ratio"] <= 1.25 for t in stats),
            accuracy=all(out["16000000"][name][ch]["on"]["hits"] >= 6 for ch in CHANNELS))
    return dict(budgets=out, decisions=decisions)


def audit(rows):
    s, h, root, _, _ = exact_bank(DECL)
    index = [(b, i) for b in BUDGETS for i in range(8)]
    assert len(rows) == len(index)
    costs = [verify(r, b, i, s, h, root) for r, (b, i) in zip(rows, index, strict=True)]
    assert len({k for r in rows for k in r["seeds"]}) == 22*len(index)
    assert len({half["first"] for r in rows for half in r["halves"]}) == 2*len(index)
    for name in POLICIES:
        assert len({c["hist"] for r in rows for c in r[name]["channels"]}) == 3*len(index)
    pilot, endpoint = map(sum, zip(*costs, strict=True))
    return dict(**summarize(rows, root), costs=dict(calibration_and_pilot=pilot,
                per_channel=endpoint, primary=pilot+endpoint, total=pilot+3*endpoint))


def check(path=FILE, assemble=None):
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == PARENT
    protocol = "docs/restart/H2O_GATE_TRANSFER_PROTOCOL.md"
    assert git("show", f"{PROTOCOL}:{protocol}") == (ROOT / protocol).read_bytes()
    source = dict(commit=PRODUCER, protocol=PROTOCOL,
                  tree=git("rev-parse", f"{PRODUCER}^{{tree}}").decode().strip())
    if assemble:
        rows = [json.loads((assemble / f"b{b}_{i}.json").read_bytes())
                for b in BUDGETS for i in range(8)]
    else:
        doc = old.baseline.framework.load_record(path)
        assert doc["schema"] == SCHEMA and doc["source"] == source
        rows = doc["rows"]
    body = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(body).hexdigest()
    summary = audit(rows)
    if assemble:
        doc = dict(schema=SCHEMA, source=source, summary=summary, rows=rows, rows_sha256=digest)
        data = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        with path.open("xb") as f:
            f.write(gzip.compress(data, mtime=0))
    else:
        assert digest == doc["rows_sha256"] and numeric_equal(summary, doc["summary"])
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    ap.add_argument("--record", type=Path, default=FILE)
    args = ap.parse_args()
    print(json.dumps(check(args.record, args.assemble), indent=2))
