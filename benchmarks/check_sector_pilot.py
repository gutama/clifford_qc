"""Check the recorded pilots, costs, constrained fits and matched comparisons."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_finite_shot_validation import numeric_equal
from benchmarks.check_h2o_gate_mitigation import check_observation
from benchmarks.check_h2o_pooled_contrast import close, exact, exact_bank, git
from benchmarks.h2o_contrast_trials import uniform
from benchmarks.h2o_endpoint_variance import STAGE, pattern, refresh, seed
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL
from benchmarks.run_sector_pilot import PROTOCOL
from benchmarks.sector_diagonal import EXTRA
from benchmarks.sector_pilot import ARMS, PILOTS, SYSTEMS, lih

PRODUCER = "5fe78a197eba67f3efb7e1cd1ed7855f8c5f85b0"
BASE = "cba5c18f9595054a426b63c1f412622298575623"
SCHEMA = "clifford_qc.sector_pilot.v1"
SIZES = {"water": (10, 1344, 16811, 108019, [4832, 10523], [4842, 4869]),
         "h4": (8, 433, 2719, 10222, [608, 1269], [616, 661]),
         "lih": (8, 213, 1411, 5054, [494, 873], [502, 516])}


def calibration(row, n):
    i, c = row["family"], row["calibration"]
    rng = np.random.default_rng(seed(i, 1))
    bits = (np.arange(1 << n)[:, None] >> np.arange(n-1, -1, -1)) & 1
    for bit, p in enumerate((ALPHA[:n], BETA[:n])):
        wrong = bits != bit
        prob = np.prod(np.where(wrong, p, 1-p), axis=1)
        errors = rng.multinomial(160000, prob/prob.sum()) @ wrong
        close(c[("alpha", "beta")[bit]], errors/160000)
    a, b = np.array(c["alpha"]), np.array(c["beta"])
    e = np.array(c["gate_errors"])
    for k, decay in enumerate(((1-4*.001/3)**128, (1-16*.003/15)**128)):
        for bit, p in enumerate((ALPHA[0], BETA[0])):
            rng = np.random.default_rng(seed(i, 2+2*k+bit))
            assert e[k, bit] == rng.binomial(20000, p+(1-decay)*(1-ALPHA[0]-BETA[0])/2)
    p = e/20000
    close(c["log_inverse"], np.log((1-a[0]-b[0])/(1-p.sum(1)))/[128, 64])
    var = np.r_[a*(1-a)/160000, b*(1-b)/160000]
    close(c["primitive_variances"], np.r_[var, (p*(1-p)/20000).ravel()])
    return var


def leakage(diags, fraction):
    # Dimensions are operator design, determinant and (residual, denominator).
    v = np.asarray(diags)
    mixed = (1-fraction)*v[:, :1]+fraction*v[:, 1:]
    assert np.all(mixed[:, :, 1] > .05)
    energy = mixed[:, :, 0]/mixed[:, :, 1]
    return np.abs(energy[0]-energy[1])*1000


def verify(row, extra, i, name, bank):
    s, h, root, ground, hf = bank
    info = row["info"]
    assert row["family"] == i == extra["family"] and "failure" not in row
    assert info["system"] == name and info["commit"] == PRODUCER
    assert tuple(info[k] for k in ("n", "settings", "words", "readers", "constraints")) == SIZES[name][:-1]
    close([info["root"], info["ground"], info["hf"]], [root, ground, hf])
    assert row["pilot"] == extra["pilot"] and len(bytes.fromhex(row["pilot"])) == 32
    n, g = info["n"], info["settings"]
    rates = pattern(i, n)
    close(row["rates"], rates)
    var = calibration(row, n)
    assert len(row["halves"]) == 2
    for half in row["halves"]:
        assert len(bytes.fromhex(half["first"])) == len(bytes.fromhex(half["second"])) == 32
        assert len(half["counts"]) == g and sum(half["counts"]) == STAGE and min(half["counts"]) >= 2
    for key in PILOTS:
        d = row["selected"][key]
        close(d["exact"], exact(d["vector"], s, h))
        assert d["exact"] >= root-1e-9 and np.isfinite(d["shift"])
    cost = 400000+4*STAGE
    refresh_cost = 40000*len(rates)
    shots = 16000000-cost-refresh_cost
    for key in (*ARMS, *EXTRA):
        fit = extra[key] if key in EXTRA else row["designs"][key]
        assert fit["start"] == uniform(shots, g).tolist()
        assert len(fit["trace"]) == 3 and 0 <= fit["max_matrix_error"] < 1e-8
        for step in fit["trace"]:
            c = step["counts"]
            assert len(c) == g and all(type(x) is int and x >= 2 for x in c) and sum(c) == shots
            assert len(bytes.fromhex(step["weights"])) == 32 and 0 <= step["defect"] < 1e-8
            assert len(step["iterations"]) == 2 and max(step["iterations"]) <= 3000
        choice = row["selected"]["assigned" if key == "assigned" else "projected"]
        diag = np.array(fit["diagonals"])
        assert diag.shape == (2, n+1, 2) and np.isfinite(diag).all()
        assert np.max(np.abs(diag[0, 0]-diag[1, 0])) < 1e-8
        r, d = diag[0, 0]
        assert d > .05 and abs(choice["shift"]+r/d-choice["exact"]) < 1e-8
        if key != "assigned":
            close(diag[0], row["designs"]["projected"]["diagonals"][0])
        if key in EXTRA:
            assert len(fit["population"]) == 3 and fit["constraints"] == SIZES[name][-1][EXTRA.index(key)]
            assert np.max(np.abs(diag[0]-diag[1])) < 1e-8
    assert extra["diagonal"]["z_defect"] < 1e-8
    max_counts = np.max([row["designs"][a]["trace"][-1]["counts"] for a in ARMS], axis=0)
    for j, (ch, drift) in enumerate(zip(row["channels"], DRIFT, strict=True), 1):
        e = refresh(i, j, rates*drift)
        assert ch["errors"] == e.tolist()
        p = e/20000
        full_var = np.r_[var, (p*(1-p)/20000).ravel()]
        for key in (*ARMS, *EXTRA):
            shift = row["selected"]["assigned" if key == "assigned" else "projected"]["shift"]
            if key in ARMS:
                obs = ch[key]
                assert 0 <= obs["oracle_error"] < 1e-8 and len(bytes.fromhex(obs["hist"])) == 32
                check_observation(obs, shift, full_var)
                pop = obs["population"]
            else:
                pop = extra[key]["population"][j-1]
            check_observation(pop, shift)
            assert pop["delta_var"] > 0
    return cost+3*(refresh_cost+int(max_counts.sum()))


def summarize(rows, extra):
    root = rows[0]["info"]["root"]
    gaps = np.array([[1000*(r["selected"][a]["exact"]-root) for a in PILOTS] for r in rows])
    med = np.median(gaps, axis=0)
    wins = (gaps[:, 2:] < gaps[:, :2]).sum(axis=0)
    res = dict(selection=med.tolist(), wins=wins.tolist(),
               pilot_pass=bool(med[2] < min(med[:2]) and wins[0] >= 6))
    for a in (*ARMS, *EXTRA):
        choice = "assigned" if a == "assigned" else "projected"
        energies = np.array([r["selected"][choice]["exact"] for r in rows])
        ref = np.array([[c["projected"]["population"]["delta_var"] for c in r["channels"]] for r in rows])
        fits = [r["designs"][a] for r in rows] if a in ARMS else [e[a] for e in extra]
        pop = ([[c[a]["population"] for c in r["channels"]] for r in rows] if a in ARMS
               else [e[a]["population"] for e in extra])
        var = np.array([[p["delta_var"] for p in block] for block in pop])
        bias = np.array([[p["estimate"] for p in block] for block in pop])-energies[:, None]
        ratio = np.median(var/ref, axis=0)
        leaks = np.array([np.concatenate([leakage(f["diagonals"], p) for f in fits])
                          for p in (.001, .005, .01)])
        res[a] = dict(shot_se=np.median(1000*np.sqrt(var), axis=0).tolist(),
                      ratio=ratio.tolist(), bias=np.median(1000*np.abs(bias), axis=0).tolist(),
                      leakage_median=np.median(leaks, axis=1).tolist(), leakage_max=leaks.max(axis=1).tolist(),
                      matrix_error=max(f["max_matrix_error"] for f in fits))
        if a == "adjacent":
            res["guard_pass"] = bool(leaks.max() < 1e-5 and max(ratio) <= 1.5)
        if a in ARMS:
            obs = [[c[a] for c in r["channels"]] for r in rows]
            hits = np.sum([[o["estimate"] is not None and abs(o["estimate"]-root) <= .0016
                            for o in block] for block in obs], axis=0)
            assert all(o["estimate"] is not None for block in obs for o in block), "report unresolved SE separately"
            cal = np.array([[o["calibration_var"] for o in block] for block in obs])
            res[a].update(hits=hits.tolist(), bank_pass=bool(min(hits) >= 6),
                          cal_se=np.median(1000*np.sqrt(cal), axis=0).tolist())
    return res


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def check(name, dest=DATA, assemble=None):
    assert __debug__
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    protocol = "docs/restart/SECTOR_PILOT_PROTOCOL.md"
    assert (ROOT/protocol).read_bytes() == git("show", f"{PROTOCOL}:{protocol}")
    source = dict(protocol=PROTOCOL, producer=PRODUCER,
                  tree=git("rev-parse", PRODUCER+"^{tree}").decode().strip(),
                  supplement=hashlib.sha256((ROOT/"benchmarks/sector_diagonal.py").read_bytes()).hexdigest())
    path = dest/f"sector_pilot_{name}.json.gz"
    if assemble:
        rows, extra = [[json.loads((assemble/f"{prefix}{name}_{k}.json").read_bytes())
                        for k in range(8)] for prefix in ("", "extra_")]
    else:
        doc = json.loads(gzip.decompress(path.read_bytes()))
        assert doc["schema"] == SCHEMA and doc["source"] == source
        rows, extra = doc["rows"], doc["extra"]
    assert len(rows) == len(extra) == len({r["pilot"] for r in rows}) == 8
    assert all(row["info"] == rows[0]["info"] for row in rows)
    bank = (lih()[1] if name == "lih" else exact_bank(DECL if name == "water" else
            dict(DECL, system=dict(DECL["system"], id="h4_stretched"))))
    start = 8*(1+SYSTEMS.index(name))
    cost = sum(verify(r, e, start+k, name, bank)
               for k, (r, e) in enumerate(zip(rows, extra, strict=True)))
    summary = dict(**summarize(rows, extra), simulated_shots=cost)
    digest = hashlib.sha256(encoded([rows, extra])).hexdigest()
    if assemble:
        record = dict(schema=SCHEMA, source=source, summary=summary, rows=rows, extra=extra, sha256=digest)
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
    args = ap.parse_args()
    print(json.dumps({s: check(s, args.dest, args.assemble) for s in args.system}, indent=2))
