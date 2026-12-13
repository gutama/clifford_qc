"""Audit matched 16M calibration schedules. Full replay regenerates histogram hashes."""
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
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL, N, old
from benchmarks.h2o_spatial_refresh import ARMS, ENDPOINT, allocations
from benchmarks.run_h2o_spatial_refresh import PARENT, PROTOCOL

PRODUCER = "881236477725a335c8d8eb259d87ec806d8c1a20"
BASE = "a1c3c7b3c3532fc5a14d59c95eaa6e166a58d19b"
FILE = DATA / "h2o_spatial_refresh_results.json.gz"
SCHEMA = "clifford_qc.h2o_spatial_refresh.v1"


def map_variance(errors, parent, epoch, drift, seen):
    """Check all site and edge probes independently of the producer's decay fit."""
    e = np.array(errors)
    assert e.shape == (15, 2) and e.dtype.kind in "iu"
    for k, q in enumerate([*range(10), 0, 2, 4, 6, 8]):
        if epoch == 0 and k in (0, 10):
            assert errors[k] == parent["calibration"]["gate_errors"][int(k == 10)]
            continue
        if k < 10:
            rate = .001 if k == 0 else (.0013 if k % 2 else .0007)
            decay = 1-4*rate*drift/3
        else:
            decay = 1-16*(.003 if k == 10 else .0039)*drift/15
        # Each of 64 routed CZs contributes two native exposures.
        flip = (1-decay**128)/2
        for bit, p in enumerate((ALPHA[q], BETA[q])):
            ss = np.random.SeedSequence([2026121322, parent["family"], 100*epoch+2*k+bit])
            seed = int(ss.generate_state(1, np.uint64)[0])
            assert seed not in seen
            seen.add(seed)
            rng = np.random.default_rng(seed)
            assert e[k, bit] == rng.binomial(20000, p+flip*(1-ALPHA[q]-BETA[q]))
    p = e/20000
    assert np.all(p.sum(axis=1) < 1)
    return p*(1-p)/20000


def verify(row, parent, i, s, h, seen, hashes):
    assert row["commit"] == PRODUCER and row["family"] == parent["family"] == i
    assert "failure" not in row, "retain failed receipt and account for missing cells"
    ref = parent["endpoint"]
    assert row["pilot"] == ref["pilot"] and row["weights"] == ref["solver"]["weights_sha256"]
    close(ref["exact"], exact(ref["direction"], s, h))
    assert row["counts"] == [a.tolist() for a in allocations(ref["counts"])]
    for c, endpoint, gates in zip(row["counts"], ENDPOINT, (80000, 160000, 600000, 680000), strict=True):
        counts(c, endpoint)
        assert endpoint + gates + 320000 + 7840000 == 16000000
    base = calibration(parent)[:2*N]
    early = map_variance(row["early"], parent, 0, 1., seen)
    for j, (block, drift) in enumerate(zip(row["channels"], (1., .8, 1.2), strict=True)):
        late = map_variance(block["late"], parent, j+1, drift, seen)
        for k in range(4):
            ss = np.random.SeedSequence([2026121322, i, 100*(j+1)+40+k])
            seed = int(ss.generate_state(1, np.uint64)[0])
            assert seed not in seen
            seen.add(seed)
        for arm, v in zip(ARMS, (early[[0, 10]], late[[0, 10]], early, late), strict=True):
            obs = block[arm]
            assert len(bytes.fromhex(obs["hist"])) == 32 and obs["hist"] not in hashes
            hashes.add(obs["hist"])
            check_observation(obs, ref["shift"], np.r_[base, v.ravel()])
            check_observation(obs["population"], ref["shift"])
            assert obs["population"]["delta_var"] > 0
        assert numeric_equal(block["single_early"]["population"],
                             ref["channels"][j]["on"]["population"])
        d = block["diagnostics"]
        assert len(d["omitted"]) == 5 and np.isfinite([*d["omitted"], d["true_gate"]]).all()
        close(d["all_sites"], block["spatial_refresh"]["population"]["estimate"])
        assert abs(d["oracle"]-ref["exact"]) < 1e-8


def cell(blocks, arm, energies, root):
    obs = [b[arm] for b in blocks]
    valid = [(o, e) for o, e in zip(obs, energies, strict=True) if o["estimate"] is not None]
    pop = [o["population"] for o in obs]
    baseline = [b["single_early"]["population"] for b in blocks]
    bias = [abs(o["estimate"]-e) for o, e in zip(pop, energies, strict=True)]
    return dict(
        resolved=len(valid), hits=sum(abs(o["estimate"]-root) <= .0016 for o, _ in valid),
        bias=med(1000*x for x in bias),
        wins=sum(x < abs(b["estimate"]-e) for x, b, e in zip(bias, baseline, energies, strict=True)),
        ratio=med(o["delta_var"]/b["delta_var"] for o, b in zip(pop, baseline, strict=True)),
        shot_se=med(1000*math.sqrt(o["delta_var"]) for o in pop),
        calibration_se=med(1000*math.sqrt(o["calibration_var"]) for o, _ in valid),
        endpoint=med(1000*abs(o["estimate"]-e) for o, e in valid),
        bank=med(1000*abs(o["estimate"]-root) for o, _ in valid))


def summarize(rows, energies, root):
    channels, diagnostics = {}, {}
    for j, name in enumerate(CHANNELS):
        blocks = [r["channels"][j] for r in rows]
        channels[name] = {a: cell(blocks, a, energies, root) for a in ARMS}
        errors = [[1000*abs(x-e) for x in (*d["omitted"], d["true_gate"], d["oracle"])]
                  for d, e in zip((b["diagnostics"] for b in blocks), energies, strict=True)]
        diagnostics[name] = np.median(errors, axis=0).tolist()
    resolved = all(s["resolved"] == 8 for c in channels.values() for s in c.values())
    target = [c["spatial_refresh"] for c in channels.values()]
    advance = resolved and all(t["bias"] <= 1.6 and t["wins"] >= 6 and t["ratio"] <= 1.25
                               for t in target)
    return dict(selection=med(1000*(e-root) for e in energies), channels=channels,
                diagnostics=diagnostics, advance=advance, accuracy=all(t["hits"] >= 6 for t in target))


def audit(rows):
    s, h, root, _, _ = exact_bank(DECL)
    parents = [p for p in old.baseline.framework.load_record(PARENT)["rows"] if p["budget"] == 16000000]
    assert len(parents) == len(rows) == 8
    seen = {seed for p in parents for seed in p["seeds"]}
    hashes = set()
    for i, (row, parent) in enumerate(zip(rows, parents, strict=True)):
        verify(row, parent, i, s, h, seen, hashes)
    assert len(hashes) == 96
    # Reuse the pilot and two original calibration locations. Nested endpoints
    # and shared refreshes cost only the largest draw at each epoch.
    early = 8*13*40000
    refresh = 8*3*15*40000
    endpoints = 8*3*max(ENDPOINT)
    costs = dict(early=early, refresh=refresh, endpoints=endpoints, total=early+refresh+endpoints)
    return dict(costs=costs, **summarize(rows, [p["endpoint"]["exact"] for p in parents], root))


def check(path=FILE, assemble=None):
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    for file in (PARENT, DATA / "H2O_SPATIAL_REFRESH_PROTOCOL.md"):
        assert file.read_bytes() == git("show", f"{PROTOCOL}:{file.relative_to(ROOT)}")
    source = dict(commit=PRODUCER, protocol=PROTOCOL, parent=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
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
