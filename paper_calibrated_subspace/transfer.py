"""Exploratory transfer to a recent readout snapshot: intervals, summaries and the paper table.

Steps (all energies in mHa):
  1. benchmarks/run_recent_device.py writes one record per family (304-382) and bank.
  2. `python paper_calibrated_subspace/transfer.py intervals ROWS CACHE OUT` replays the held-out
     families (343-382) and stores fixed-graph covariance components for every arm and budget.
  3. `python paper_calibrated_subspace/transfer.py pack ROWS OUT` archives both in transfer_records.json.gz.
  4. `python paper_calibrated_subspace/transfer.py summarize` pairs each family with its registered
     Guadalupe namesake and writes transfer_*.csv and transfer_rows.tex (from the archive by default).
Neither the root nor the training families enter a covariance interval.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from benchmarks import run_mixed_channel as t
from benchmarks import run_recent_device as recent
from paper_calibrated_subspace import replay as rp
from paper_calibrated_subspace.covariance import analyze

HERE = Path(__file__).parent
FAMILIES = range(304, 383)
SEED = 2026121505


ARCHIVE = HERE/"transfer_records.json.gz"


def load_rows(folder, name):
    if folder is None:
        rows = json.loads(gzip.decompress(ARCHIVE.read_bytes()))["rows"]
        return [rows[f"{name}_{i}"] for i in FAMILIES]
    return [json.loads((folder/f"{name}_{i}.json").read_bytes()) for i in FAMILIES]


def load_components(folder, name):
    if folder is None:
        comps = json.loads(gzip.decompress(ARCHIVE.read_bytes()))["components"]
        return [comps[f"{name}_{i}"] for i in range(343, 383)]
    return [json.loads((folder/f"{name}_{i}.json").read_bytes()) for i in range(343, 383)]


def pack(rows, comps):
    obj = dict(rows={f"{n}_{i}": r for n in t.SYSTEMS for i, r in zip(FAMILIES, load_rows(rows, n))},
               components={f"{n}_{i}": c for n in t.SYSTEMS for i, c in zip(range(343, 383), load_components(comps, n))})
    ARCHIVE.write_bytes(gzip.compress(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode(), mtime=0))


def intervals(folder, cache, out, device, systems=t.SYSTEMS, part=0, parts=1):
    """Replay held-out families with the recent rates and capped channel, then differentiate."""
    recent.use(device)
    rp.device = t.device
    rp.channel = recent.capped_channel
    out.mkdir(parents=True, exist_ok=True)
    for name in systems:
        rows = load_rows(folder, name)
        state = t.setup(name, cache)
        for row in rows[39:][part::parts]:
            stem = f"{name}_{row['family']}"
            dest = out/(stem+".json")
            if dest.exists():
                continue
            npz = cache/(stem+".npz")
            if not npz.exists():
                np.savez(npz.with_suffix(".tmp.npz"), **rp.replay(state, row))
                npz.with_suffix(".tmp.npz").replace(npz)
            result = analyze(npz, row)
            dest.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
            dest.with_suffix(".tmp").replace(dest)
            print(stem, flush=True)
        del state


def edges(row):
    return {tuple(sorted(pair)) for g in row["groups"] for pair in zip(g, g[1:])}


def rms(x, axis=-1):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def resamples():
    return np.random.default_rng(SEED).integers(0, 40, (10000, 40))


def profile(rows, comps):
    """Metrics for one bank under one readout profile. rows: 79 records; comps: 40 held-out components."""
    test = rows[39:]
    out = dict(exact_graphs=sum(set(map(tuple, r["fitted"])) == edges(r) for r in test))
    sel = np.array([r["selection"] for r in test])
    per_budget = []
    for j, budget in enumerate(t.BUDGETS):
        entry = dict(budget_M=budget)
        for arm in t.ARMS:
            err = np.array([r["results"][j][arm][0] for r in test])
            entry[f"{arm}_rmse"] = rms(err)
            var = np.array([c["components"][arm][j] for c in comps])
            sd = np.sqrt(var.sum(1))
            entry[f"{arm}_cov_hits"] = int(sum(abs(err) <= 1.96*sd))
        err = np.array([r["results"][j]["learned"][0] for r in test])
        train = np.array([r["results"][j]["learned"][0] for r in rows[:39]])
        var = np.array([c["components"]["learned"][j] for c in comps])
        sd, shot = np.sqrt(var.sum(1)), np.sqrt(var[:, 0])
        radius = np.sort(abs(train))[37]
        entry.update(
            hits=int(sum(abs(err) <= 1.6)),
            shot_hits=int(sum(abs(err) <= 1.96*shot)),
            cov_hits=int(sum(abs(err) <= 1.96*sd)),
            endpoint_hits=int(sum(abs(err-sel) <= 1.96*sd)),
            split_hits=int(sum(abs(err) <= radius)),
            shot_width=float(np.mean(2*1.96*shot)),
            cov_width=float(np.mean(2*1.96*sd)),
            split_width=float(2*radius),
            mean_error=float(err.mean()),
            selection=float(sel.mean()),
            rms_counting_se=float(np.sqrt(var[:, 0].mean())),
            rms_assignment_se=float(np.sqrt(var[:, 1].mean())),
            rms_refresh_se=float(np.sqrt(var[:, 2].mean())),
        )
        per_budget.append(entry)
    for arm in t.ARMS:
        cross = [e["budget_M"] for e in per_budget if e[f"{arm}_rmse"] <= 1.6]
        out[f"{arm}_crossing"] = cross[0] if cross else None
    return out, per_budget


def emit(path, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(rows[0]))
    for r in rows:
        writer.writerow([f"{x:.9f}" if isinstance(x, float) else x for x in r.values()])
    path.write_text(buf.getvalue())


def summarize(folder, comps_dir, device):
    registered = json.loads(gzip.decompress((HERE/"heldout_covariance.json.gz").read_bytes()))["rows"]
    labels = {"water": r"\water", "h4": r"\hf", "lih": "LiH", "beh2": r"\bh"}
    budgets, summary, tex = [], [], []
    idx = resamples()
    for name in t.SYSTEMS:
        new_rows = load_rows(folder, name)
        new_comps = load_components(comps_dir, name)
        old_rows = rp.records(name, True)+rp.records(name)
        old_comps = [r for r in registered if r["system"] == name]
        assert [r["family"] for r in old_rows] == [r["family"] for r in new_rows] == list(FAMILIES)
        assert [c["family"] for c in old_comps] == [c["family"] for c in new_comps] == list(range(343, 383))
        both = {}
        for label, rows, comps in (("guadalupe", old_rows, old_comps), (device, new_rows, new_comps)):
            head, per = profile(rows, comps)
            both[label] = (head, per)
            for e in per:
                budgets.append(dict(profile=label, bank=name, **e))
        j = t.BUDGETS.index(16)
        x = np.array([r["results"][j]["learned"][0] for r in old_rows[39:]])
        y = np.array([r["results"][j]["learned"][0] for r in new_rows[39:]])
        diff = y**2-x**2
        lo, hi = np.quantile(diff[idx].mean(1), [.025, .975])
        g, d = both["guadalupe"][1][j], both[device][1][j]
        row = dict(bank=name)
        for label in ("guadalupe", device):
            head, per = both[label]
            e = per[j]
            cov_lo, cov_hi = binomtest(e["cov_hits"], 40).proportion_ci()
            row.update({f"{label}_{k}": v for k, v in dict(
                exact_graphs=head["exact_graphs"], learned_rmse=e["learned_rmse"], trex_rmse=e["trex_rmse"],
                product_rmse=e["product_rmse"], no_gate_rmse=e["no_gate_rmse"],
                learned_crossing=head["learned_crossing"], trex_crossing=head["trex_crossing"],
                hits=e["hits"], shot_hits=e["shot_hits"], cov_hits=e["cov_hits"], cov_lo=cov_lo, cov_hi=cov_hi,
                split_hits=e["split_hits"], cov_width=e["cov_width"], rms_assignment_se=e["rms_assignment_se"],
                rms_counting_se=e["rms_counting_se"]).items()})
        row.update(delta_mse=float(diff.mean()), delta_lo=float(lo), delta_hi=float(hi))
        summary.append(row)
        dash = lambda v: "---" if v is None else str(v)
        tex.append(" & ".join([
            labels[name], str(both["guadalupe"][0]["exact_graphs"]), str(both[device][0]["exact_graphs"]),
            f"{g['learned_rmse']:.3f}", f"{d['learned_rmse']:.3f}", f"{d['trex_rmse']:.3f}",
            f"{d['product_rmse']:.3f}", dash(both[device][0]["learned_crossing"]),
            f"{g['cov_hits']}", f"{d['shot_hits']}", f"{d['cov_hits']}", f"{d['split_hits']}",
        ])+r"\\")
    emit(HERE/"transfer_budgets.csv", budgets)
    emit(HERE/"transfer_summary.csv", summary)
    (HERE/"transfer_rows.tex").write_text("\n".join(tex)+"\n\\bottomrule\n")
    for r in summary:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("intervals")
    a.add_argument("rows", type=Path)
    a.add_argument("cache", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--device", default="boston")
    a.add_argument("--systems", nargs="+", default=list(t.SYSTEMS))
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    k = sub.add_parser("pack")
    k.add_argument("rows", type=Path)
    k.add_argument("components", type=Path)
    s = sub.add_parser("summarize")
    s.add_argument("rows", type=Path, nargs="?")
    s.add_argument("components", type=Path, nargs="?")
    s.add_argument("--device", default="boston")
    args = ap.parse_args()
    assert __debug__
    if args.cmd == "intervals":
        intervals(args.rows, args.cache, args.out, args.device, args.systems, args.part, args.parts)
    elif args.cmd == "pack":
        pack(args.rows, args.components)
    else:
        summarize(args.rows, args.components, args.device)
