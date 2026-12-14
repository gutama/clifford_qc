"""Exploratory diagonal guards on frozen projected directions, without new draws."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, vstack

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import build
from benchmarks.h2o_basis_diagnostics import diagonals
from benchmarks.h2o_contrast_trials import uniform
from benchmarks.h2o_endpoint_variance import BUDGET, channels, pilot, seed
from benchmarks.h2o_gate_scores import rescale
from benchmarks.h2o_pooled_design import digest, save
from benchmarks.h2o_sector_split import aggregate, restrictions
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.run_h2o_gate_mitigation import population
from benchmarks.run_h2o_gate_transfer import calibrate
from benchmarks.sector_pilot import SYSTEMS, blocks, prepare

EXTRA = ("toggles", "diagonal")


def guards(words, n, hf):
    """Replace only the zero-flip block. Leave all off-diagonal freedom intact."""
    basis = blocks(n)[0]
    a = restrictions(words, n, [basis])
    letters = (np.asarray(words)[:, None] >> (2*np.arange(n))) & 3
    z = np.flatnonzero(np.all((letters == 0) | (letters == 3), axis=1))
    other = a[a[:, z].getnnz(axis=1) == 0]
    rows = np.r_[basis, hf ^ (1 << np.arange(n))]
    sign = 1-2*(((rows[:, None] >> np.arange(n-1, -1, -1)) & 1) @ (letters[z] == 3).T % 2)
    _, s, vt = np.linalg.svd(sign.astype(float), full_matrices=False)
    selector = csr_matrix((np.ones(len(z)), (np.arange(len(z)), z)), shape=(len(z), len(words)))
    return z, (vstack([other, csr_matrix(vt[s > 1e-10]) @ selector], format="csr"),
               vstack([other, selector], format="csr"))


def run(bank, loc, z, matrices, row):
    i, n = row["family"], bank.n
    hf = row["info"]["hf"]
    probs = channels(bank, np.array(row["rates"]))
    cal, early, receipt = calibrate(bank, BUDGET, {k: seed(i, k+1) for k in range(5)})
    h, halves = pilot(bank, probs[0], cal, i)
    assert receipt == row["calibration"] and digest(h) == row["pilot"] and halves == row["halves"]
    choice = row["selected"]["projected"]
    v = np.array(choice["vector"]) @ np.array([1., 1j])
    target, const = bank.target(v, choice["shift"])
    counts = uniform(7760000-40000*len(row["rates"]), len(loc))
    result = dict(family=i, pilot=row["pilot"])
    for arm, matrix in zip(EXTRA, matrices, strict=True):
        _, (w, c), record = build(bank, matrix, h, cal, early, loc, target, const, counts,
                                  sectors=blocks(n)[:1])
        coeff = aggregate(bank.idx, w, len(target))
        defect = float(np.max(np.abs(coeff[z]-target[z])))
        if arm == "diagonal":
            assert defect < 1e-8
        pops = []
        for p, r in zip(probs, row["channels"], strict=True):
            fit = spatial_fit(cal.cal, np.array(r["errors"]))
            tables = bank.score_tables(rescale(w, loc, fit.log_inverse), cal.scores)
            pops.append(population(p, tables, const, c, choice["shift"]))
        result[arm] = dict(**record, constraints=matrix.shape[0], z_defect=defect,
                           diagonals=[diagonals(bank.words, x, const, hf, n).tolist()
                                      for x in (target, coeff)], population=pops)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(8), default=range(8))
    args = ap.parse_args()
    bank = prepare(args.system, args.dest)
    loc = [location_hits(s.clifford.gates, m, bank.n)
           for s, m in zip(bank.b["settings"], bank.masks, strict=True)]
    z, matrices = guards(bank.words, bank.n, bank.b["record"]["hf_index"])
    print(args.system, [m.shape for m in matrices], flush=True)
    for k in args.families:
        path = args.dest/f"{args.system}_{k}.json"
        dest = path.with_name("extra_"+path.name)
        row = json.loads(path.read_bytes())
        assert row["info"]["system"] == args.system and not dest.exists()
        save(dest, run(bank, loc, z, matrices, row))
        print(row["family"], flush=True)
