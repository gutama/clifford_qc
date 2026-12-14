"""Audit both basis designs and their comparison with the registered graph-word fit."""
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
from benchmarks.check_h2o_endpoint_variance import refresh_variance
from benchmarks.check_h2o_gate_mitigation import check_observation, med
from benchmarks.check_h2o_gate_transfer import CHANNELS
from benchmarks.check_h2o_pooled_contrast import close, exact, exact_bank, git
from benchmarks.h2o_basis_constraints import ARMS, PROBE, Product, seed
from benchmarks.h2o_endpoint_variance import ENDPOINT
from benchmarks.h2o_pooled_design import DATA, DECL, N, digest, draw, old
from benchmarks.run_h2o_basis_constraints import PARENT, PROTOCOL

PRODUCER = "d31f3670de2eeaf5b63c3cf67aa1a9ed1923dff5"
BASE = "337d9d5d51660e400a145a8526bfabab67a342de"
FILE = DATA / "h2o_basis_constraints_results.json.gz"
SCHEMA = "clifford_qc.h2o_basis_constraints.v1"
LOCAL = 4131


def counts(values, n):
    assert len(values) == n and all(type(x) is int and x >= 2 for x in values)
    assert sum(values) + (n*PROBE if n == LOCAL else 0) + 8840000 == 16000000


def verify(r, p, i, s, h, local, seen):
    assert r["family"] == p["family"] == i and r["commit"] == PRODUCER
    assert "failure" not in r, "failed families require explicit miss accounting"
    close(exact(p["direction"], s, h), p["exact"])
    assert r["probe"] == digest(draw(local, [128]*LOCAL, seed(i, 0)))
    assert r["graph"]["start"] == p["trace"][0]["counts"]
    for name, n in (("graph", 1344), ("product", LOCAL)):
        rec = r[name]
        counts(rec["start"], n)
        assert 0 <= rec["max_matrix_error"] < 1e-8 and np.isfinite(rec["max_word_change"])
        assert len(rec["trace"]) == 3
        for step in rec["trace"]:
            counts(step["counts"], n)
            assert len(bytes.fromhex(step["weights"])) == 32
            assert len(step["iterations"]) == 2 and 0 <= step["defect"] < 1e-8
            assert all(type(x) is int and 0 <= x <= 3000 for x in step["iterations"])
    for j, (block, drift) in enumerate(zip(r["channels"], (1., .8, 1.2), strict=True)):
        v = refresh_variance(p["channels"][j]["errors"], i, j+1, np.array(p["rates"])*drift)
        var = np.r_[p["calibration"]["primitive_variances"][:2*N], v]
        for arm in ARMS[1:]:
            obs = block[arm]
            assert len(bytes.fromhex(obs["hist"])) == 32 and obs["hist"] not in seen
            seen.add(obs["hist"])
            check_observation(obs, p["shift"], var)
            check_observation(obs["population"], p["shift"])
            assert obs["population"]["delta_var"] > 0 and 0 <= obs["oracle_error"] < 1e-8
    local_record = r["product"]
    return int(np.maximum(local_record["start"], local_record["trace"][-1]["counts"]).sum())


def cell(blocks, arm, energies, root):
    obs = [b[arm] for b in blocks]
    valid = [(o, e) for o, e in zip(obs, energies, strict=True) if o["estimate"] is not None]
    pop = [o["population"] for o in obs]

    def comparison(base):
        ratios = [o["delta_var"]/b[base]["population"]["delta_var"]
                  for o, b in zip(pop, blocks, strict=True)]
        return dict(ratio=med(ratios), wins=sum(x < 1 for x in ratios))

    return dict(resolved=len(valid), hits=sum(abs(o["estimate"]-root) <= .0016 for o, _ in valid),
                control=comparison("graph_word"), within=comparison(arm.split("_")[0]+"_word"),
                shot_se=med(1000*math.sqrt(o["delta_var"]) for o in pop),
                cal_se=med(1000*math.sqrt(o["calibration_var"]) for o, _ in valid),
                bias=med(1000*abs(o["estimate"]-e) for o, e in zip(pop, energies, strict=True)),
                endpoint=med(1000*abs(o["estimate"]-e) for o, e in valid),
                bank=med(1000*abs(o["estimate"]-root) for o, _ in valid))


def decisions(channels, arm):
    advance = all(c[arm]["resolved"] == 8 and c[arm]["control"]["wins"] >= 6
                  and c[arm]["control"]["ratio"] <= .90
                  and c[arm]["bias"] <= min(1.6, c["graph_word"]["bias"]+.2)
                  for c in channels.values())
    return dict(advance=advance, accuracy=all(c[arm]["hits"] >= 6 for c in channels.values()))


def audit(rows):
    parents = old.baseline.framework.load_record(PARENT)["rows"]
    assert len(rows) == len(parents) == 8
    s, h, root, _, hf = exact_bank(DECL)
    words = old.baseline.framework.load_record(DATA / "h2o_split_endpoint_results.json.gz")["system"]["audit"]["words"]
    local = Product(words).probabilities(hf)
    assert len(local) == LOCAL
    seen = set()
    cost = sum(verify(r, p, i, s, h, local, seen) for i, (r, p) in enumerate(zip(rows, parents, strict=True)))
    assert len(seen) == 72
    energies = [p["exact"] for p in parents]
    channels = {}
    for j, ch in enumerate(CHANNELS):
        blocks = [dict(graph_word=p["channels"][j]["refit"], **r["channels"][j])
                  for r, p in zip(rows, parents, strict=True)]
        channels[ch] = {a: cell(blocks, a, energies, root) for a in ARMS}
    probes = 8*LOCAL*PROBE
    graph = 24*ENDPOINT
    return dict(channels=channels, decisions={a: decisions(channels, a) for a in ARMS[1:]},
                costs=dict(probes=probes, graph=graph, product=3*cost, total=probes+graph+3*cost),
                max_oracle_error=max(b[a]["oracle_error"] for r in rows for b in r["channels"] for a in ARMS[1:]),
                max_matrix_error=max(r[k]["max_matrix_error"] for r in rows for k in ("graph", "product")))


def check(path=FILE, assemble=None):
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    protocol = "docs/restart/H2O_BASIS_CONSTRAINTS_PROTOCOL.md"
    assert (ROOT / protocol).read_bytes() == git("show", f"{PROTOCOL}:{protocol}")
    assert git("show", f"{BASE}:{PARENT.relative_to(ROOT)}") == PARENT.read_bytes()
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
