"""Post hoc stable-rate check of empirical ratio spread on the eight fixed designs."""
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

from benchmarks.check_h2o_endpoint_variance import FILE, plans
from benchmarks.h2o_endpoint_variance import BUDGET, channels, design, pattern, pilot, seed
from benchmarks.h2o_gate_scores import exposures, rescale
from benchmarks.h2o_gate_transfer import paired
from benchmarks.h2o_pooled_design import DATA, N, digest, old, save, setup
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.run_h2o_gate_transfer import calibrate

REPEATS = 64
ARMS = ("control", "refit")
RECORD = DATA / "h2o_endpoint_repeats.json.gz"


def repeat(bank, hits, locations, row):
    i = row["family"]
    p = channels(bank, pattern(i))[0]
    cal, early, _ = calibrate(bank, BUDGET, {k: seed(i, k+1) for k in range(5)})
    h, _ = pilot(bank, p, cal, i)
    designs, meta, const, _ = design(bank, cal, early, hits, h)
    for key, value in json.loads(json.dumps(meta, allow_nan=False)).items():
        assert value == row[key], key
    fit = spatial_fit(cal.cal, row["channels"][0]["errors"])
    tables = [bank.score_tables(rescale(w, locations, fit.log_inverse), cal.scores)
              for w, _ in designs[::2]]
    counts = [c for _, c in designs[::2]]
    samples = []
    for j in range(REPEATS):
        seeds = np.random.SeedSequence([2026121402, i, j]).generate_state(3, np.uint64)
        draws = paired(p, counts, seeds)
        means = []
        for x, score, c in zip(draws, tables, counts, strict=True):
            assert np.array_equal(x.sum(1), c)
            mu = const + np.array([(np.einsum("ij,ij->i", x, t)/c).sum() for t in score])
            means.append(dict(hist=digest(x), mean=mu.tolist()))
        samples.append(means)
    return dict(family=i, samples=samples)


def paired_intervals(energies, root):
    """Percentile intervals conditional on fixed families, preserving paired draws."""
    rng = np.random.default_rng(2026121403)
    x = np.asarray(energies)
    ratios, changes = [], []
    for _ in range(100):
        sample = rng.integers(REPEATS, size=(200, 8, REPEATS))
        draws = x[np.arange(8)[None, :, None], sample]
        variance = draws.var(axis=2, ddof=1).sum(axis=1)
        ratios.extend(variance[:, 1]/variance[:, 0])
        hits = (np.abs(draws-root) <= .0016).mean(axis=(1, 2))
        changes.extend(100*(hits[:, 1]-hits[:, 0]))
    return dict(variance_ratio=np.quantile(ratios, [.025, .975]).tolist(),
                hit_change_pp=np.quantile(changes, [.025, .975]).tolist())


def summarize(rows, records, root):
    assert len(rows) == len(records) == 8
    variances, predicted, errors, hits, hashes = [], [], [], [], set()
    energies = []
    cost = 0
    for i, (row, rec) in enumerate(zip(rows, records, strict=True)):
        assert row["family"] == rec["family"] == i and len(rec["samples"]) == REPEATS
        c = plans(row)
        cost += REPEATS*int(np.maximum(c[0], c[2]).sum())
        for pair in rec["samples"]:
            for obs in pair:
                assert len(bytes.fromhex(obs["hist"])) == 32 and obs["hist"] not in hashes
                hashes.add(obs["hist"])
        x = np.array([[o["mean"] for o in pair] for pair in rec["samples"]])
        assert x.shape == (REPEATS, 2, 2) and np.isfinite(x).all() and x[:, :, 1].min() > .05
        energy = row["shift"]+x[:, :, 0]/x[:, :, 1]
        energies.append(energy)
        variances.append(energy.var(axis=0, ddof=1))
        predicted.append([row["channels"][0][a]["population"]["delta_var"] for a in ARMS])
        errors.append(np.abs(energy-root)*1000)
        hits.append((np.abs(energy-root) <= .0016).sum(axis=0))
    variance = np.asarray(variances)
    return dict(shots=cost, bootstrap=paired_intervals(energies, root),
                rms_within_family_sd=(1000*np.sqrt(variance.mean(0))).tolist(),
                ratio=float(variance[:, 1].sum()/variance[:, 0].sum()),
                predicted_ratio=float(np.sum(predicted, axis=0)[1]/np.sum(predicted, axis=0)[0]),
                wins=int(np.sum(variance[:, 1] < variance[:, 0])),
                hits=np.sum(hits, axis=0).tolist(), bank=np.median(errors, axis=(0, 1)).tolist())


def main():
    from benchmarks.check_h2o_pooled_contrast import exact_bank
    from benchmarks.h2o_pooled_design import DECL

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path)
    ap.add_argument("--record", type=Path, default=RECORD)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--families", nargs="+", type=int, choices=range(8))
    group.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    primary = old.baseline.framework.load_record(FILE)
    rows = primary["rows"]
    if args.families or args.assemble:
        if args.dest is None:
            ap.error("--dest required for generation")
    if args.families:
        bank, dest = setup(args.dest)
        gates = [s.clifford.gates for s in bank.b["settings"]]
        hits = [exposures(N, g, m) for g, m in zip(gates, bank.masks, strict=True)]
        locations = [location_hits(g, m) for g, m in zip(gates, bank.masks, strict=True)]
        for i in args.families:
            path = dest / f"repeat_{i}.json"
            if path.exists():
                raise FileExistsError(path)
            save(path, repeat(bank, hits, locations, rows[i]))
            print(i, "ok", flush=True)
        return
    if args.assemble:
        records = [json.loads((args.dest/f"repeat_{i}.json").read_bytes()) for i in range(8)]
        doc = dict(parent=primary["rows_sha256"], records=records)
    else:
        doc = old.baseline.framework.load_record(args.record)
        assert doc["parent"] == primary["rows_sha256"]
    stats = summarize(rows, doc["records"], exact_bank(DECL)[2])
    if args.assemble:
        with args.record.open("xb") as f:
            f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
