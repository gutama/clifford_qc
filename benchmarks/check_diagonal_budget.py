"""Audit paired preparation-leakage records and recompute registered decisions."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_finite_shot_validation import numeric_equal
from benchmarks.check_h2o_gate_mitigation import check_observation
from benchmarks.check_h2o_pooled_contrast import close, exact, exact_bank, git
from benchmarks.check_sector_pilot import SIZES, calibration, encoded
from benchmarks.h2o_endpoint_variance import pattern, refresh
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import DATA, DECL
from benchmarks.run_diagonal_budget import ARMS, LEVELS, PILOT, PROTOCOL, preparation
from benchmarks.run_sampled_ratio import JointShotSimulator
from benchmarks.sector_pilot import SYSTEMS, lih, prepare

PRODUCER = "510b859ebfd4907569667fbaecdf777b8d72da75"
BASE = "d02f32c577b9a549da74aa61cd2fe992bd98e6f1"
SCHEMA = "clifford_qc.diagonal_budget.v1"


def counts(c, g, total):
    assert len(c) == g and all(type(x) is int and x >= 2 for x in c)
    assert sum(c) == total
    return np.array(c)


def quotient(pair, fraction, shift):
    v = np.asarray(pair)
    assert v.shape == (2, 2) and np.isfinite(v).all()
    r, d = v[0] + fraction*(v[1]-v[0])
    assert d > .05
    return shift+r/d


def verify(r, k, level, name, bank, seen, circuit):
    i = 32+8*SYSTEMS.index(name)+k
    s, h, root = bank[:3]
    n, g = SIZES[name][:2]
    site = [0, 1, 2, 3, 6, 7, 8, 9][k] if n == 10 else k
    f = LEVELS[level]
    assert r["family"] == i and "failure" not in r, "account for any failed family before reporting"
    info = dict(r["info"])
    close(info.pop("root"), root)  # eigvalsh can round differently by BLAS kernel
    assert info == dict(system=name, family=i, site=site, fraction=f, commit=PRODUCER,
                        circuit=circuit)
    assert len(r["distributions"]) == 3
    assert all(len(bytes.fromhex(v)) == 32 for v in r["distributions"])
    rates = pattern(i, n)
    close(r["rates"], rates)
    var = calibration(r, n)
    variances = []
    for j, (e, drift) in enumerate(zip(r["errors"], DRIFT, strict=True), 1):
        assert e == refresh(i, j, rates*drift).tolist()
        p = np.array(e)/20000
        variances.append(np.r_[var, (p*(1-p)/20000).ravel()])
    cost = 0
    assert len(r["halves"]) == 2
    for half in r["halves"]:
        second = []
        for x, b in zip(half, PILOT, strict=True):
            assert len(bytes.fromhex(x["first"])) == len(bytes.fromhex(x["second"])) == 32
            second.append(counts(x["counts"], g, b//4))
        cost += max(PILOT)//4+int(np.max(second, axis=0).sum())
    final = []
    for d, budget in zip(r["fits"], PILOT, strict=True):
        assert d["pilot"] == budget and set(d["arms"]) == set(ARMS)
        assert d["hist"] not in seen and len(bytes.fromhex(d["hist"])) == 32
        seen.add(d["hist"])
        close(d["ideal"], exact(d["vector"], s, h))
        assert d["ideal"] >= root-1e-9
        close(d["ideal"], quotient(d["original"], 0, d["shift"]))
        close(d["mixed"], quotient(d["original"], f, d["shift"]))
        for a, arm in d["arms"].items():
            close(arm["effective"], quotient(arm["operator"], f, d["shift"]))
            assert 0 <= arm["max_matrix_error"] < 1e-8 and 0 <= arm["z_defect"]
            diff = np.abs(np.array(arm["operator"])-d["original"])
            assert diff[0].max() < 1e-8
            if a == "diagonal":
                assert arm["z_defect"] < 1e-8 and diff.max() < 1e-8
            assert len(arm["trace"]) == 3
            for step in arm["trace"]:
                c = counts(step["counts"], g, 16000000-400000-60000*n-budget)
                assert len(step["iterations"]) == 2 and all(0 <= t <= 3000 for t in step["iterations"])
                assert len(bytes.fromhex(step["weights"])) == 32 and 0 <= step["defect"] < 1e-8
            final.append(c)
            for obs, v in zip(arm["channels"], variances, strict=True):
                assert len(bytes.fromhex(obs["hist"])) == 32 and 0 <= obs["oracle_error"] < 1e-8
                check_observation(obs, d["shift"], v)
                check_observation(obs["population"], d["shift"])
                assert obs["population"]["delta_var"] > 0
    return cost + 3*int(np.max(final, axis=0).sum())


def metrics(fits, a, root):
    def block(key, population=False):
        return np.array([[(x["population"] if population else x)[key]
                          for x in d["arms"][a]["channels"]] for d in fits], dtype=float)

    var = block("delta_var", True)*1e6
    pop = block("estimate", True)
    sample = block("estimate")
    original = np.array([d["mixed"] for d in fits])[:, None]
    effective = np.array([d["arms"][a]["effective"] for d in fits])[:, None]
    mismatch = np.abs(effective-original)*1000
    loss = np.mean(var+((pop-root)*1000)**2, axis=1)
    bank_hits = (np.abs(sample-root) <= .0016).sum(axis=0)
    mixed_hits = (np.abs(sample-original) <= .0016).sum(axis=0)
    resolved = bool(np.isfinite(sample).all())

    def med(x):
        return np.median(x, axis=0).tolist()

    record = dict(bank_hits=bank_hits.tolist(), mixed_hits=mixed_hits.tolist(),
                  resolved=resolved, bank_pass=bool(resolved and min(bank_hits) >= 6),
                  shot_se=med(np.sqrt(var)), calibration_se=med(np.sqrt(block("calibration_var"))*1000)
                  if resolved else None, mixed_bias=med(np.abs(pop-original)*1000),
                  bank_mae=med(np.abs(sample-root)*1000) if resolved else None,
                  mismatch=float(np.median(mismatch)), maximum=float(mismatch.max()),
                  loss=loss.tolist(), rms=float(np.sqrt(loss.mean())))
    return record, var


def summarize(rows, root):
    result = []
    for j, b in enumerate(PILOT):
        fits = [r["fits"][j] for r in rows]
        ideal = np.array([x["ideal"] for x in fits])
        shift = (np.array([x["mixed"] for x in fits])-ideal)*1000
        ordinary, base = metrics(fits, "sector", root)
        protected, var = metrics(fits, "diagonal", root)
        result.append(dict(pilot=b, selection=float(np.median(ideal-root)*1000),
                           preparation_shift=float(np.median(np.abs(shift))),
                           sector=ordinary, diagonal=protected, ratio=np.median(var/base, axis=0).tolist()))
    return result


def decide(levels):
    decisions = []
    for j in (1, 2):
        stats = []
        for level in levels:
            base, row = level[0]["diagonal"], level[j]["diagonal"]
            ref, loss = np.asarray(base["loss"]), np.asarray(row["loss"])
            wins = int(np.sum(loss < ref))
            stats.append(dict(wins=wins, ratio=float(loss.mean()/ref.mean()),
                              passed=bool(base["resolved"] and row["resolved"] and
                                          wins >= 6 and loss.mean() < ref.mean())))
        decisions.append(dict(pilot=PILOT[j], levels=stats, passed=all(x["passed"] for x in stats)))
    eligible = [j for j, d in enumerate(decisions, 1) if d["passed"]]
    best = min(eligible, key=lambda j: np.mean([level[j]["diagonal"]["loss"] for level in levels]),
               default=0)
    cells = [x for level in levels for x in level]
    operator = all(x["diagonal"]["maximum"] < 1e-5 for x in cells)
    practical = operator and all(max(x["ratio"]) <= 1.5 and x["diagonal"]["resolved"]
                                 and x["sector"]["resolved"] for x in cells)
    return dict(operator=operator, practical=practical, comparisons=decisions, pilot=PILOT[best])


def statevectors(name, groups, work):
    """Independently prepare each flipped input and reconstruct the original target."""
    bank = prepare(name, work)
    hf = bank.b["record"]["hf_index"]
    largest_p = largest_pair = 0.
    for triple in zip(*groups, strict=True):
        q = triple[0]["info"]["site"]
        state = np.zeros(1 << bank.n, complex)
        state[hf ^ (1 << (bank.n-1-q))] = 1.
        sim = JointShotSimulator(state, bank.n)
        flipped = np.array([sim.probabilities(s) for s in bank.b["settings"]])
        frames = []
        for p in (bank.probs, flipped):
            entries = bank.entries(p)
            frames.append((bank.layout.matrix(entries[:49]), bank.layout.matrix(entries[49:])))
        for row in triple:
            f = row["info"]["fraction"]
            p = preparation(bank, q, f).probs
            largest_p = max(largest_p, float(np.max(np.abs(p-((1-f)*bank.probs+f*flipped)))))
            for fit in row["fits"]:
                v = np.array(fit["vector"]) @ np.array([1., 1j])
                pair = [[np.vdot(v, (h-fit["shift"]*s) @ v), np.vdot(v, s @ v)] for s, h in frames]
                largest_pair = max(largest_pair, float(np.max(np.abs(np.array(pair)-fit["original"]))))
    assert largest_p < 1e-12 and largest_pair < 1e-9
    print(name, "statevector probability and operator errors", largest_p, largest_pair, file=sys.stderr)


def check(name, dest=DATA, assemble=None, direct=False):
    assert __debug__ and (PILOT, LEVELS) == ((7840000, 3920000, 1960000), (0., .001, .01))
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    protocol = "docs/restart/DIAGONAL_BUDGET_PROTOCOL.md"
    assert (ROOT/protocol).read_bytes() == git("show", f"{PROTOCOL}:{protocol}")
    prior = DATA/f"sector_pilot_{name}.json.gz"
    assert prior.read_bytes() == git("show", f"{BASE}:{prior.relative_to(ROOT)}")
    circuit = json.loads(gzip.decompress(prior.read_bytes()))["rows"][0]["info"]["circuit"]
    source = dict(protocol=PROTOCOL, producer=PRODUCER, base=BASE,
                  tree=git("rev-parse", PRODUCER+"^{tree}").decode().strip())
    bank = (lih()[1] if name == "lih" else exact_bank(DECL if name == "water" else
            dict(DECL, system=dict(DECL["system"], id="h4_stretched"))))
    path = dest/f"diagonal_budget_{name}.json.gz"
    if assemble:
        groups = [[json.loads((assemble/f"{name}_{k}_{level}.json").read_bytes()) for k in range(8)]
                  for level in range(3)]
    else:
        doc = json.loads(gzip.decompress(path.read_bytes()))
        assert doc["schema"] == SCHEMA and doc["source"] == source
        groups = doc["groups"]
    assert len(groups) == 3 and all(len(g) == 8 for g in groups)
    seen = set()
    cost = 8*(400000+3*60000*SIZES[name][0])
    for level, rows in enumerate(groups):
        for k, r in enumerate(rows):
            cost += verify(r, k, level, name, bank, seen, circuit)
            assert all(r[key] == groups[0][k][key] for key in ("rates", "errors", "calibration"))
    for triple in zip(*groups, strict=True):
        for j in range(3):
            assert len({r["distributions"][j] for r in triple}) == 3
    if direct:
        with tempfile.TemporaryDirectory() as tmp:
            statevectors(name, groups, Path(tmp)/"direct")
    levels = [summarize(rows, bank[2]) for rows in groups]
    summary = dict(levels=levels, shots=cost, decision=decide(levels))
    digest = hashlib.sha256(encoded(groups)).hexdigest()
    if assemble:
        record = dict(schema=SCHEMA, source=source, summary=summary, groups=groups, sha256=digest)
        with path.open("xb") as f:
            f.write(gzip.compress(encoded(record), mtime=0))
    else:
        assert digest == doc["sha256"] and numeric_equal(summary, doc["summary"])
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    ap.add_argument("--dest", type=Path, default=DATA)
    ap.add_argument("--system", choices=SYSTEMS, nargs="+", default=SYSTEMS)
    ap.add_argument("--statevectors", action="store_true")
    args = ap.parse_args()
    print(json.dumps({s: check(s, args.dest, args.assemble, args.statevectors) for s in args.system}, indent=2))
