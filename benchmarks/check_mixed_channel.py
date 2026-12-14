"""Audit shot receipts, hidden graphs, held-out cost curves and interval coverage."""
from __future__ import annotations

import argparse
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_finite_shot_validation import numeric_equal
from benchmarks.check_h2o_pooled_contrast import close, exact_bank, git
from benchmarks.check_sector_pilot import SIZES, encoded
from benchmarks.check_water_planner import hashes
from benchmarks.h2o_endpoint_variance import pattern
from benchmarks.h2o_pooled_design import DATA, DECL, digest
from benchmarks.mixed_channel import DEVICE, channel, device, register
from benchmarks.run_mixed_channel import ARMS, BUDGETS, PILOT, PROTOCOL, SYSTEMS, beryllium, probe
from benchmarks.sector_pilot import lih

PRODUCER = "8875ede0311158a24c7240e4668c20297a8fefd0"
BASE = "de936588a1fb69f539b07ce505dd98cf541d855d"
SCHEMA = "clifford_qc.mixed_channel.v1"
DIAGNOSTICS = ("no_zz", "device")


def provenance():
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    for rev, filename in [(PROTOCOL, "docs/restart/MIXED_CHANNEL_PROTOCOL.md"),
                          (PROTOCOL, str(DEVICE.relative_to(ROOT))),
                          (PRODUCER, "benchmarks/run_mixed_channel.py"),
                          (PRODUCER, "benchmarks/mixed_channel.py")]:
        assert (ROOT/filename).read_bytes() == git("show", f"{rev}:{filename}")
    return dict(protocol=PROTOCOL, producer=PRODUCER, base=BASE,
                tree=git("rev-parse", PRODUCER+"^{tree}").decode().strip())


def reference(name):
    if name == "beh2":
        bank = beryllium()
        return bank.n, len(bank.idx), len(bank.words), bank.root, bank.b["record"]["exact_ground"]
    exact = lih()[1] if name == "lih" else exact_bank(
        DECL if name == "water" else dict(DECL, system=dict(DECL["system"], id="h4_stretched")))
    return *SIZES[name][:3], exact[2], exact[3]


def edges(row):
    return {tuple(sorted(pair)) for g in row["groups"] for pair in zip(g, g[1:])}


def verify_graph(row, rng, replay):
    n = row["n"]
    perm = rng.permutation(n).tolist()
    groups = [perm[:3], perm[3:6]]+[perm[k:k+2] for k in range(6, n, 2)]
    assert groups == row["groups"] and row["drift"] == rng.choice([.8, 1., 1.2])
    pairs = list(combinations(range(n), 2))
    cov = np.array(row["correlations"])
    assert cov.shape == (len(pairs),) and np.isfinite(cov).all()
    labels = np.arange(n)
    found = []
    for k in np.argsort(-cov, kind="stable"):
        i, j = pairs[k]
        comp = (labels == labels[i]) | (labels == labels[j])
        if cov[k] > .00052 and labels[i] != labels[j] and comp.sum() <= 3:
            labels[comp] = labels[i]
            found.append([i, j])
    assert found == row["fitted"]
    if replay:
        a, b = device(n)
        loss = .001/(n-4)
        joint = [(g, channel(a[g], b[g], True)) for g in groups]
        h = register(joint, n, loss, rng)
        assert digest(h) == row["register"]
        # Independently group counts by XOR mask.
        mask = np.arange(1 << n)
        freq = np.bincount((mask[:, None] ^ mask).ravel(),
                           weights=(h/h.sum(1)[:, None]).ravel())/len(h)
        x = np.array([[int(c) for c in f"{i:0{n}b}"] for i in mask])
        mu = freq @ x
        close(cov, [(freq @ (x[:, i]*x[:, j]))-mu[i]*mu[j] for i, j in pairs])
        rates = pattern(row["family"]+10000*(1+SYSTEMS.index(row["system"])), n)
        assert row["early"] == probe(a, b, rates, loss, rng, True).tolist()
        assert row["refresh"] == probe(a, b, rates*row["drift"], loss, rng).tolist()


def verify(row, name, i, ref, replay=False):
    assert row["system"] == name and row["family"] == i and row["producer"] == PRODUCER
    n = row["n"]
    assert (n, row["settings"], row["words"]) == ref[:3]
    close([row["root"], row["ground"]], ref[3:])
    assert row["selection"] >= -1e-5 and np.isfinite(row["selection"])
    key = i+10000*(1+SYSTEMS.index(name))
    verify_graph(row, np.random.default_rng([20261214, key]), replay)
    hashes(row["register"])
    assert len(row["pilot"]) == 2
    for (stage,) in row["pilot"]:
        hashes(*stage[:3])
        assert stage[3] == PILOT//4
    for label, size in [("early", 2), ("refresh", 3*n//2)]:
        e = np.asarray(row[label])
        assert e.shape == (size, 2) and np.all((e >= 0) & (e <= 20000))
    overhead = PILOT+400000+60000*n
    assert 0 <= row["plan"]["matrix"] < 1e-8 and len(row["plan"]["steps"]) == 3
    for allocation, weights, defect, total, minimum in row["plan"]["steps"]:
        hashes(allocation, weights)
        assert 0 <= defect < 1e-8 and total+overhead == 16000000 and minimum >= 2
    for obs, budget in zip(row["results"], BUDGETS, strict=True):
        assert obs["budget"] == budget and obs["shots"]+overhead == budget*1000000
        hashes(obs["observed"], obs["masked"], obs["counts"])
        if budget == 16:
            assert obs["counts"] == row["plan"]["steps"][-1][0]
        for key in ARMS+(DIAGNOSTICS if budget == 16 else ()):
            error, se, denom = obs[key]
            assert np.isfinite([error, se, denom]).all() and se > 0 and denom > .05


def coverage(covered, radius):
    k = int(covered.sum())
    ci = binomtest(k, len(covered)).proportion_ci()
    return dict(count=k, interval=[float(ci.low), float(ci.high)], width=float(2*np.mean(radius)))


def metrics(triples):
    data = np.asarray(triples)
    assert data.shape == (79, 3)
    radius = np.sort(np.abs(data[:39, 0]))[37]
    e, se = data[39:, :2].T
    return dict(rms=float(np.sqrt(np.mean(e**2))), bias=float(e.mean()), hits=int((np.abs(e) <= 1.6).sum()),
                conformal=coverage(np.abs(e) <= radius, radius),
                plugin=coverage(np.abs(e) <= 1.96*se, 1.96*se))


def summarize(rows):
    hold = rows[39:]
    correct = [edges(r) == set(map(tuple, r["fitted"])) for r in hold]
    out = dict(exact_graph=sum(correct), false_device_edges=sum(len(r["results"][3]["device_edges"])
                                                               for r in hold),
               gap=1000*(rows[0]["root"]-rows[0]["ground"]), costs={}, curves={}, contrasts={})
    for arm in ARMS+DIAGNOSTICS:
        curve = [dict(budget=b, **metrics([r["results"][j][arm] for r in rows]))
                 for j, b in enumerate(BUDGETS) if arm in ARMS or b == 16]
        out["curves"][arm] = curve
        if arm in ARMS:
            passes = [r["budget"] for r in curve if r["rms"] <= 1.6]
            out["costs"][arm] = dict(first=min(passes, default=None),
                                     reversals=[b for b in BUDGETS if passes and b > min(passes) and b not in passes])
    idx = np.random.default_rng(2301).integers(40, size=(10000, 40))

    def errors(arm):
        return np.array([r["results"][3][arm][0] for r in hold])

    for arm in ARMS[1:]+DIAGNOSTICS:
        diff = errors("learned")**2-errors(arm)**2
        out["contrasts"][arm] = dict(mean_mse_diff=float(diff.mean()), wins=int((diff < 0).sum()),
                                     interval=np.quantile(diff[idx].mean(1), [.025, .975]).tolist())
    return out


def check(dest, assemble=None, replay=False):
    assert __debug__
    source = provenance()
    results = {}
    for name in SYSTEMS:
        path = dest/f"mixed_channel_{name}.json.gz"
        if assemble:
            rows = [json.loads((assemble/f"{name}_{i}.json").read_bytes()) for i in range(304, 383)]
        else:
            doc = json.loads(gzip.decompress(path.read_bytes()))
            rows = doc["rows"]
        ref = reference(name)
        assert len(rows) == len({r["register"] for r in rows}) == 79
        assert len({o[k] for r in rows for o in r["results"]
                    for k in ("observed", "masked")}) == 2*79*len(BUDGETS)
        for i, row in enumerate(rows, 304):
            verify(row, name, i, ref, replay)
        record = dict(schema=SCHEMA, source=source, rows=rows, summary=summarize(rows),
                      sha256=hashlib.sha256(encoded(rows)).hexdigest())
        if assemble:
            dest.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(encoded(record), mtime=0))
        else:
            assert numeric_equal(record, doc)
        results[name] = record["summary"]
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=DATA)
    ap.add_argument("--assemble", type=Path)
    ap.add_argument("--replay-registers", action="store_true")
    args = ap.parse_args()
    for name, summary in check(args.dest, args.assemble, args.replay_registers).items():
        print(name, summary["costs"], summary["curves"]["learned"][3])
