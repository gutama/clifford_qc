"""Prospective split confirmation on fresh ordinary fixed-spin pilots."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import build, evaluate
from benchmarks.h2o_basis_diagnostics import diagonals
from benchmarks.h2o_contrast_trials import uniform
from benchmarks.h2o_endpoint_variance import channels, pattern, prefixes, refresh, seed
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import digest, old, save
from benchmarks.h2o_sector_split import aggregate
from benchmarks.h2o_spatial_refresh import spatial_fit
from benchmarks.run_diagonal_budget import adaptive, mixed, preparation, setup, site
from benchmarks.run_h2o_gate_transfer import calibrate
from benchmarks.sector_pilot import SYSTEMS, blocks, directions

PROTOCOL = "52b982270420df1671a4d0f2f3c3b4cc29a2f3d4"
BUDGETS = (7840000, 3920000)


def pilot_data(bank, p, cal, i, stream, budgets):
    stages = [b//4 for b in budgets]
    counts = [uniform(s, len(p)) for s in stages]
    hist = [np.zeros_like(p, dtype=np.int64) for _ in budgets]
    halves = []
    for k in (0, 2):
        first = prefixes(p, counts, i, stream+k)
        adapt = [adaptive(bank, x, cal, n) for x, n in zip(first, stages, strict=True)]
        second = prefixes(p, adapt, i, stream+k+1)
        half = []
        for total, h, c, v in zip(hist, first, adapt, second, strict=True):
            assert np.array_equal(c, v.sum(1))
            total += h+v
            half.append([digest(h), digest(c), digest(v), int(c.sum())])
        halves.append(half)
    assert [int(h.sum()) for h in hist] == list(budgets)
    return hist, halves


def endpoint(bank, budget):
    return 16000000-400000-60000*bank.n-budget


def plan(bank, loc, a, h, cal, early, budget, v, shift):
    target, const = bank.target(v, shift)
    initial = uniform(endpoint(bank, budget), len(loc))
    _, design, record = build(bank, a, h, cal, early, loc, target, const, initial,
                              sectors=blocks(bank.n)[:1])
    coeff = aggregate(bank.idx, design[0], len(target))
    hf = bank.b["record"]["hf_index"]
    diag = diagonals(bank.words, coeff, const, hf, bank.n)
    assert abs(mixed(diag[:2], shift, 0)-bank.exact(v)) < 1e-8
    return design, const, diag, certificate(record)


def certificate(record):
    steps = []
    for step in record["trace"]:
        counts = np.array(step["counts"], dtype=np.int64)
        steps.append([digest(counts), step["weights"], step["defect"], int(counts.sum()), int(counts.min())])
    return dict(matrix=record["max_matrix_error"], steps=steps)


def compact(obs):
    if obs["estimate"] is None:
        raise ArithmeticError("unresolved endpoint")
    pop = obs["population"]
    return dict(hist=obs["hist"], mean=obs["mean"], estimate=obs["estimate"], shot=obs["shot_var"],
                cal=obs["calibration_var"], population=pop["estimate"], variance=pop["delta_var"],
                oracle=obs["oracle_error"])


def confirmation(bank, loc, matrices, i, q, level):
    f = (0., .001)[level]
    rates = pattern(i, bank.n)
    probs = channels(preparation(bank, q, f), rates)
    cal, early, receipt = calibrate(bank, 16000000, {k: seed(i, k+1) for k in range(5)})
    stream = 10*(1+level)
    hist, halves = pilot_data(bank, probs[0], cal, i, stream, BUDGETS)
    fits, plans = [], []
    for b, h in zip(BUDGETS, hist, strict=True):
        v, shift = directions(bank, h, cal, matrices[0])[-1]
        design, const, diag, cert = plan(bank, loc, matrices[0], h, cal, early, b, v, shift)
        plans.append((design, const))
        fits.append(dict(pilot=b, pooled=digest(h), vector=old.baseline.encode(v), shift=shift,
                         ideal=bank.exact(v), effective=mixed(diag[[0, q+1]], shift, f),
                         cert=cert, observations=[]))
    for j, (p, drift) in enumerate(zip(probs, DRIFT, strict=True), 1):
        fit = spatial_fit(cal.cal, refresh(i, j, rates*drift))
        samples = prefixes(p, [d[1] for d, _ in plans], i, stream+3+j)
        for row, (d, const), sample in zip(fits, plans, samples, strict=True):
            obs = evaluate(bank, p, cal, fit, loc, d, sample, const, row["shift"],
                           row["effective"], rates*drift)
            row["observations"].append(compact(obs))
    return dict(halves=halves, fits=fits, calibration=receipt)


def loss(row, root):
    return float(np.mean([o["variance"]+(o["population"]-root)**2
                          for o in row["observations"]])*1e6)


def decision(groups):
    result = []
    for rows in groups:
        assert len(rows) == 32
        pairs = np.array([[loss(x, r["info"]["root"]) for x in r["fits"]] for r in rows])
        idx = np.random.default_rng(22031).integers(32, size=(20000, 32))
        boot = pairs[idx].mean(1)
        lo, hi = np.quantile(boot[:, 1]/boot[:, 0], [.025, .975])
        ratio = pairs[:, 1].mean()/pairs[:, 0].mean()
        wins = int((pairs[:, 1] < pairs[:, 0]).sum())
        result.append(dict(wins=wins, ratio=float(ratio), interval=[float(lo), float(hi)],
                           passed=bool(ratio < 1 and hi < 1 and wins >= 24)))
    return dict(levels=result, pilot=BUDGETS[int(all(x["passed"] for x in result))])


def registered(ap, args, parent):
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    sha = git("rev-parse", "HEAD")
    if (sha != args.registered_commit or git("rev-parse", "HEAD^") != parent
            or git("status", "--porcelain", "--", "benchmarks", "clifford_qc", "docs/restart")):
        ap.error("use the clean registered producer")
    if not __debug__ or any(os.environ.get(k+"_NUM_THREADS") != "1" for k in ("MKL", "OPENBLAS", "OMP")):
        ap.error("use assertions and one numerical thread")
    assert (platform.python_version(), np.__version__, scipy.__version__) == (
        "3.12.16", "2.5.5", "1.18.1")
    args.dest.mkdir(exist_ok=True, parents=True)
    return sha


def parser(description, n):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(n), default=range(n))
    return ap


def run(path, info, func, *args):
    if path.exists():
        prior = json.loads(path.read_bytes())
        assert prior["info"] == info
        return
    start = time.monotonic()
    try:
        result = func(*args)
    except ArithmeticError as exc:
        result = dict(failure=str(exc))
    save(path, dict(info=info, **result))
    print(path.name, round(time.monotonic()-start, 2), result.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    ap = parser(__doc__, 32)
    args = ap.parse_args()
    sha = registered(ap, args, PROTOCOL)
    bank, loc, matrices, _ = setup(args.system, args.dest)
    for k in args.families:
        i = 56+32*SYSTEMS.index(args.system)+k
        q = site(bank.n, k % 8)
        for level in range(2):
            info = dict(name=args.system, family=i, level=level, site=q, root=bank.root, commit=sha)
            run(args.dest/f"confirm_{args.system}_{k}_{level}.json", info, confirmation,
                bank, loc, matrices, i, q, level)
