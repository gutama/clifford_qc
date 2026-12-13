"""Audit pilot-based updates, cost, score covariances and the frozen decisions."""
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
from benchmarks.check_h2o_gate_transfer import CHANNELS, calibration
from benchmarks.check_h2o_pooled_contrast import close, counts, exact, exact_bank, git
from benchmarks.h2o_endpoint_variance import ARMS, BUDGET, ENDPOINT, STAGE, seed
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL, G, N, digest, old
from benchmarks.h2o_spatial_refresh import allocations
from benchmarks.run_h2o_endpoint_variance import PROTOCOL

PRODUCER = "265028d07152ef42942200511dd68a36e4df3762"
BASE = "2c467efe382509f9d9f5a5f1168bc2ff9806d771"
FILE = DATA / "h2o_endpoint_variance_results.json.gz"
SCHEMA = "clifford_qc.h2o_endpoint_variance.v1"


def update(sd, previous):
    """Rebuild the two largest-remainder tranches, breaking ties by setting."""
    def tranche(v, n):
        raw = n*v/v.sum()
        floor = raw.astype(np.int64)
        order = np.lexsort((np.arange(G), floor-raw))
        floor[order[:n-floor.sum()]] += 1
        return floor

    x = np.asarray(sd)
    assert x.shape == (G,) and np.isfinite(x).all() and x.min() >= 0 and x.max() > 0
    extra = ENDPOINT-2*G
    return 2+tranche(x, extra-extra//20)+tranche(previous, extra//20)


def plans(row):
    counts(row["protected"], 7760000)
    prev = allocations(row["protected"])[-1]
    assert row["control"] == prev.tolist() and len(row["trace"]) == 4
    result = [prev]
    for step, record in enumerate(row["trace"]):
        d = record["solver"]
        assert len(bytes.fromhex(d["weights_sha256"])) == len(bytes.fromhex(d["fit_counts"])) == 32
        assert len(d["iterations"]) == len(d["residual"]) == 2
        assert all(type(x) is int and 0 <= x <= 8000 for x in d["iterations"])
        assert all(0 <= x <= 1e-8 for x in d["residual"])
        assert 0 <= d["conservation"] < 1e-9 and 0 <= d["gap"] <= 1e-6
        if step:
            assert d["fit_counts"] == digest(prev)
        prev = update(record["sd"], prev)
        counts(record["counts"], ENDPOINT)
        assert prev.tolist() == record["counts"]
        if step in (0, 3):
            result.append(prev)
    return result


def refresh_variance(errors, i, j, rates):
    assert np.asarray(errors).shape == (15, 2) and np.asarray(errors).dtype.kind in "iu"
    for k, q in enumerate([*range(10), 0, 2, 4, 6, 8]):
        decay = 1-(4/3 if k < N else 16/15)*rates[k]
        flip = (1-decay**128)/2
        for b, p in enumerate((ALPHA[q], BETA[q])):
            rng = np.random.default_rng(seed(i, 100*j+2*k+b))
            assert errors[k][b] == rng.binomial(20000, p+flip*(1-ALPHA[q]-BETA[q]))
    p = np.asarray(errors)/20000
    assert p.sum(1).max() < 1
    return (p*(1-p)/20000).ravel()


def verify(row, i, s, h, hashes):
    assert row["family"] == i and row["commit"] == PRODUCER
    assert "failure" not in row, "retain failure and account for missing cells"
    rates = np.random.default_rng(seed(i, 0)).choice([.7, 1.3], 15)
    rates[[0, 10]] = 1.
    rates *= [.001]*10+[.003]*5
    close(row["rates"], rates)
    readout = calibration(dict(calibration=row["calibration"], budget=BUDGET,
                               seeds=[seed(i, k) for k in range(1, 6)]))[:2*N]
    assert len(row["halves"]) == 2 and len(bytes.fromhex(row["pilot"])) == 32
    for half in row["halves"]:
        counts(half["counts"], STAGE)
        for name in ("first", "second"):
            assert len(bytes.fromhex(half[name])) == 32 and half[name] not in hashes
            hashes.add(half[name])
    close(exact(row["direction"], s, h), row["exact"])
    costs = plans(row)
    for j, (b, drift) in enumerate(zip(row["channels"], (1., .8, 1.2), strict=True), 1):
        var = np.r_[readout, refresh_variance(b["errors"], i, j, rates*drift)]
        for arm, c in zip(ARMS, costs, strict=True):
            o = b[arm]
            assert len(bytes.fromhex(o["hist"])) == 32 and o["hist"] not in hashes
            hashes.add(o["hist"])
            check_observation(o, row["shift"], var)
            check_observation(o["population"], row["shift"])
            v = np.array(o["per_setting"])
            assert v.shape == (G,) and np.isfinite(v).all() and v.min() >= 0
            measured = o["population"]["delta_var"]
            assert measured > 0 and np.isclose(v @ (1/c), measured, atol=1e-15, rtol=1e-10)
            assert np.sqrt(v).sum()**2/ENDPOINT <= measured+1e-15
        close(b["control"]["per_setting"], b["counts"]["per_setting"])
        close(b["control"]["population"]["mean"], b["counts"]["population"]["mean"])
    return int(np.max(costs, axis=0).sum())


def cell(rows, j, arm, root):
    obs = [r["channels"][j][arm] for r in rows]
    valid = [(o, r["exact"]) for o, r in zip(obs, rows, strict=True) if o["estimate"] is not None]
    pop = [o["population"] for o in obs]
    ratios = [o["delta_var"]/r["channels"][j]["control"]["population"]["delta_var"]
              for o, r in zip(pop, rows, strict=True)]
    return dict(
        resolved=len(valid), wins=sum(x < 1 for x in ratios), ratio=med(ratios),
        hits=sum(abs(o["estimate"]-root) <= .0016 for o, _ in valid),
        bias=med(1000*abs(o["estimate"]-r["exact"]) for o, r in zip(pop, rows, strict=True)),
        shot_se=med(1000*math.sqrt(o["delta_var"]) for o in pop),
        floor_se=med(1000*np.sqrt(o["per_setting"]).sum()/math.sqrt(ENDPOINT) for o in obs),
        calibration_se=med(1000*math.sqrt(o["calibration_var"]) for o, _ in valid),
        endpoint=med(1000*abs(o["estimate"]-e) for o, e in valid),
        bank=med(1000*abs(o["estimate"]-root) for o, _ in valid))


def decisions(channels):
    resolved = all(s["resolved"] == 8 for c in channels.values() for s in c.values())
    advance = resolved and all(c["refit"]["wins"] >= 6 and c["refit"]["ratio"] <= .90
                               and c["refit"]["bias"] <= min(1.6, c["control"]["bias"]+.2)
                               for c in channels.values())
    return dict(advance=advance, accuracy=all(c["refit"]["hits"] >= 6 for c in channels.values()))


def audit(rows):
    assert len(rows) == 8 and STAGE*4+320000+80000+600000+ENDPOINT == BUDGET == 16000000
    streams = [*range(6), 10, 11, 20, 21, *(100*j+k for j in (1, 2, 3)
                                           for k in (*range(30), 40, 41, 42))]
    assert len({seed(i, k) for i in range(8) for k in streams}) == 8*109
    s, h, root, _, _ = exact_bank(DECL)
    hashes = set()
    cost = sum(verify(r, i, s, h, hashes) for i, r in enumerate(rows))
    shared = 8*(320000+80000+4*STAGE)
    refresh = 8*3*600000
    channels = {ch: {a: cell(rows, j, a, root) for a in ARMS} for j, ch in enumerate(CHANNELS)}
    return dict(selection=med(1000*(r["exact"]-root) for r in rows), channels=channels,
                costs=dict(shared=shared, refresh=refresh, endpoints=3*cost, total=shared+refresh+3*cost),
                **decisions(channels))


def check(path=FILE, assemble=None):
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    protocol = "docs/restart/H2O_ENDPOINT_VARIANCE_PROTOCOL.md"
    assert (ROOT / protocol).read_bytes() == git("show", f"{PROTOCOL}:{protocol}")
    source = dict(commit=PRODUCER, protocol=PROTOCOL,
                  tree=git("rev-parse", PRODUCER+"^{tree}").decode().strip())
    if assemble:
        rows = [json.loads((assemble / f"family_{i}.json").read_bytes()) for i in range(8)]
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
