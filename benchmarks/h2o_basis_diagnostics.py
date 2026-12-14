"""Post hoc repeated graph endpoints and preparation leakage sensitivity."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_h2o_pooled_contrast import exact_bank
from benchmarks.h2o_basis_constraints import planning
from benchmarks.h2o_endpoint_variance import BUDGET, ENDPOINT, channels, pilot, seed
from benchmarks.h2o_gate_scores import rescale
from benchmarks.h2o_pooled_design import DATA, DECL, N, digest, draw, old, ridge, save, setup
from benchmarks.h2o_sector_split import SectorSplit, aggregate, restrictions
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.run_h2o_basis_constraints import PARENT
from benchmarks.run_h2o_gate_transfer import calibrate

FILE = DATA / "h2o_basis_diagnostics.json.gz"
PRIMARY = DATA / "h2o_basis_constraints_results.json.gz"
REPEATS = 64


def diagonals(words, coeff, const, hf, n=N):
    """Ideal residual and denominator on HF and the one-bit-flipped states."""
    letters = (np.array(words)[:, None] >> (2*np.arange(n))) & 3
    keep = np.all((letters == 0) | (letters == 3), axis=1)
    basis = np.array([hf, *(hf ^ (1 << q) for q in range(n-1, -1, -1))])
    bits = (basis[:, None] >> np.arange(n-1, -1, -1)) & 1
    signs = 1-2*((bits @ (letters[keep] == 3).T) % 2)
    return const + signs @ coeff[keep]


def generate(bank, a, loc, parent, record):
    i = parent["family"]
    p = channels(bank, np.array(parent["rates"]))[0]
    cal, early, _ = calibrate(bank, BUDGET, {k: seed(i, k+1) for k in range(5)})
    h, halves = pilot(bank, p, cal, i)
    assert halves == parent["halves"] and digest(h) == parent["pilot"]
    target, const = bank.target(np.array(parent["direction"]) @ np.array([1., 1j]), parent["shift"])
    moments, _ = planning(bank, h, cal, early, loc)
    trace = record["graph"]["trace"]
    solver = SectorSplit(bank.idx, moments, ridge(bank.sizes, h.sum(1)), a)
    w, _ = solver.solve(target, np.array(trace[-2]["counts"]))
    assert digest(np.vstack(w)) == trace[-1]["weights"]
    fit = spatial_fit(cal.cal, np.array(parent["channels"][0]["errors"]))
    tables = bank.score_tables(rescale(w, loc, fit.log_inverse), cal.scores)
    c = np.array(trace[-1]["counts"])
    samples = []
    for j in range(REPEATS):
        rng = np.random.SeedSequence([2026121405, i, j]).generate_state(1, np.uint64)[0]
        x = draw(p, c, rng)
        assert np.array_equal(x.sum(1), c)
        mu = const+np.array([(np.einsum("ij,ij->i", x, t)/c).sum() for t in tables])
        samples.append(dict(hist=digest(x), mean=mu.tolist()))
    diag = [diagonals(bank.words, coeff, const, bank.b["record"]["hf_index"]).tolist()
            for coeff in (target, aggregate(bank.idx, w, len(target)))]
    return dict(family=i, weights=trace[-1]["weights"], samples=samples, diagonals=diag)


def summarize(records, rows, parents, controls, root):
    errors, variances, hits = [], [], []
    leakage = {x: [] for x in (.001, .005, .01)}
    hashes = set()
    assert len(records) == len(rows) == len(parents) == len(controls) == 8
    for i, (d, r, p, c) in enumerate(zip(records, rows, parents, controls, strict=True)):
        assert d["family"] == r["family"] == p["family"] == c["family"] == i
        assert d["weights"] == r["graph"]["trace"][-1]["weights"]
        diag = np.asarray(d["diagonals"])
        assert diag.shape == (2, 11, 2) and np.isfinite(diag).all()
        np.testing.assert_allclose(diag[0, 0], diag[1, 0], atol=1e-8, rtol=0)
        assert abs(p["shift"]+diag[0, 0, 0]/diag[0, 0, 1]-p["exact"]) < 1e-8
        for fraction, differences in leakage.items():
            mixed = (1-fraction)*diag[:, :1]+fraction*diag[:, 1:]
            assert np.all(mixed[:, :, 1] > .05)
            differences.append(1000*np.abs(np.diff(mixed[:, :, 0]/mixed[:, :, 1], axis=0)[0]))
        obs = [[o[1] for o in c["samples"]], d["samples"]]
        for group in obs:
            for x in group:
                assert len(bytes.fromhex(x["hist"])) == 32 and x["hist"] not in hashes
                hashes.add(x["hist"])
        y = np.array([[o["mean"] for o in group] for group in obs])
        assert y.shape == (2, REPEATS, 2) and np.isfinite(y).all() and np.all(y[:, :, 1] > .05)
        e = p["shift"]+y[:, :, 0]/y[:, :, 1]
        variances.append(e.var(axis=1, ddof=1))
        errors.append(1000*np.abs(e-root))
        hits.append((np.abs(e-root) <= .0016).sum(axis=1))
    var = np.array(variances)
    sensitivity = {str(f): dict(median=float(np.median(d)), maximum=float(np.max(d)),
                                above=int(np.sum(np.asarray(d) > 1.6))) for f, d in leakage.items()}
    return dict(shots=8*REPEATS*ENDPOINT, sd=(1000*np.sqrt(var.mean(0))).tolist(),
                variance_ratio=float(var[:, 1].sum()/var[:, 0].sum()),
                wins=int(np.sum(var[:, 1] < var[:, 0])), hits=np.sum(hits, axis=0).tolist(),
                bank=np.median(errors, axis=(0, 2)).tolist(),
                hits_by_family=np.array(hits).tolist(), leakage=sensitivity)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", type=Path, default=FILE)
    ap.add_argument("--primary", type=Path, default=PRIMARY)
    ap.add_argument("--dest", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--generate", nargs="+", type=int, choices=range(8))
    mode.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    load = old.baseline.framework.load_record
    parents = load(PARENT)["rows"]
    if args.generate or args.assemble:
        if not args.dest:
            ap.error("pass --dest to generate or assemble")
    if args.generate:
        bank, dest = setup(args.dest)
        a = restrictions(bank.words)
        loc = [location_hits(s.clifford.gates, m) for s, m in zip(bank.b["settings"], bank.masks, strict=True)]
        for i in args.generate:
            rec = json.loads((dest / f"family_{i}.json").read_bytes())
            path = dest/f"diagnostic_{i}.json"
            if path.exists():
                raise FileExistsError(path)
            save(path, generate(bank, a, loc, parents[i], rec))
            print(i, "ok", flush=True)
        return
    primary = load(args.primary)
    if args.assemble:
        records = [json.loads((args.dest / f"diagnostic_{i}.json").read_bytes()) for i in range(8)]
        doc = dict(primary=primary["rows_sha256"], records=records)
    else:
        doc = load(args.record)
        assert doc["primary"] == primary["rows_sha256"]
    controls = load(DATA / "h2o_endpoint_repeats.json.gz")["records"]
    stats = summarize(doc["records"], primary["rows"], parents, controls, exact_bank(DECL)[2])
    if args.assemble:
        with args.record.open("xb") as f:
            f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
