"""Exploratory screen: let the planner choose how many shots readout calibration gets.

Order of a run: 320,000 calibration shots, pilot, plan and split, extra calibration, endpoint. The plan
uses only data taken before the split. It replaces the archived calibration penalty, which assumes
independent readout errors, by the first-order error of the fitted correlated blocks. Total 16M shots.

  current/1   archived planner and split
  library/4   fixed library, archived penalty, 1.28M calibration shots
  joint/K     fixed library, corrected penalty, K x 320,000 calibration shots
  auto        fixed library, corrected penalty, split chosen by the planner
  auto_old    existing groups, corrected penalty, split chosen by the planner

Simulation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import h2o_adaptive_groups as study
from benchmarks import mixed_channel as mc
from benchmarks import run_mixed_channel as t
from benchmarks.h2o_basis_constraints import planning
from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_pooled_design import ridge, walsh
from benchmarks.h2o_sector_split import SectorSplit
from benchmarks.readout_shot_split import REGISTER, library_path, summarize
from benchmarks.sccg_core import load_bank_state
from benchmarks.sccg_readout_groups import scaled_calibration

STEPS = 12
FIXED = (1, 4, 16)
Blocks = list[tuple[list[int], np.ndarray]]


def readout_jacobian(groups: study.Groups, probs: np.ndarray, blocks: Blocks) -> tuple[list[np.ndarray], np.ndarray]:
    """First-order change of each corrected word mean with the fitted channel.

    `probs` are planned distributions before readout. Columns are independent unit variables for the
    multinomial noise of each fitted channel column. The second result is their variance times the
    number of calibration shots.
    """
    n, moments = groups.n, walsh(probs)
    parts: list[list[np.ndarray]] = [[] for _ in groups.masks]
    scale = []
    for sites, matrix in blocks:
        size = len(matrix)
        bit = np.array([1 << (n - 1 - q) for q in sites])
        x = mc.bits(len(sites))
        spread = x @ bit
        sign = 1. - 2 * ((x @ x.T) % 2)
        score = sign @ np.linalg.inv(matrix)
        noise = np.array([np.diag(np.sqrt(c)) - np.outer(c, np.sqrt(c)) for c in matrix.T])
        effect = np.einsum("ao,ioz->aiz", score, noise)
        for g, masks in enumerate(groups.masks):
            inside = ((masks[:, None] & bit) != 0) @ (1 << np.arange(len(sites) - 1, -1, -1))
            rest = masks & ~int(bit.sum())
            joint = moments[g][rest[:, None] | spread] @ sign / size
            value = -(joint[:, :, None] * effect[inside]).reshape(len(masks), -1)
            parts[g].append(value * groups.sign[g][:, None])
        scale.append(np.full(size * size, float(size)))
    return [np.hstack(p) for p in parts], np.concatenate(scale)


class Planner:
    """Weights, endpoint counts and calibration shots for one set of groups."""

    def __init__(self, groups: study.Groups, design: study.Design, sector: Any, fam: dict[str, Any],
                 target: np.ndarray, pool: int) -> None:
        self.groups, self.target, self.pool = groups, target, pool
        cal, early = fam["cal"], fam["early"]
        rates = study.planned_rates(early)
        before = study.noisy(groups.gates, groups.ideal, {q: rates[len(q) - 1] for q in t.locations(groups.n)})
        after = np.array([study.assignment_probabilities(p, cal.cal.alpha, cal.cal.beta) for p in before])
        after *= t.PILOT / len(after)
        (cov, archived, widths, variances), hits = planning(groups, after, cal, early, groups.loc)
        readout, self.scale = readout_jacobian(groups, before, scaled_calibration(fam["hist"])[1])
        gain = [np.exp(h @ early.log_inverse)[:, None] for h in hits]
        # Keep the archived columns for the four gate-probe counts.
        self.jacobian = np.vstack([np.hstack([j * k, a[:, -4:]]) for j, k, a in zip(readout, gain, archived, strict=True)])
        self.gate = variances[-4:]
        self.cov = cov
        blank = [np.zeros((len(i), 1)) for i in groups.idx]
        self.solver = SectorSplit(groups.idx, (cov, blank, widths, np.zeros(1)), ridge(groups.sizes, after.sum(1)), sector)
        design.load(groups.groups)
        size = len(groups.groups)
        self.share = design.optimize(target[:, 0], np.full(size, 1 / size), 150)[0]

    def terms(self, weights: list[np.ndarray]) -> tuple[np.ndarray, float]:
        """Shot standard deviation per group, and readout variance times calibration shots."""
        sd = np.array([np.sqrt(max(w[:, 0] @ c @ w[:, 0], 0.)) for w, c in zip(weights, self.cov, strict=True)])
        size = len(self.scale)
        slope = np.concatenate([w[:, 0] for w in weights]) @ self.jacobian[:, :size]
        return sd, float(slope**2 @ self.scale)

    def plan(self, calibration: int | None) -> tuple[list[np.ndarray], np.ndarray, int, dict[str, float]]:
        """`calibration=None` lets the planner choose the shots."""
        shots = float(calibration or 4 * REGISTER)
        share = self.share
        for step in range(STEPS):
            self.solver.u = self.jacobian * np.sqrt(np.r_[self.scale / shots, self.gate])
            self.solver.j = np.split(self.solver.u, self.solver.cuts)
            weights, _ = self.solver.solve(self.target, share * (self.pool - shots))
            sd, readout = self.terms(weights)
            if step < STEPS - 1:
                share = np.maximum(.95 * sd / sd.sum() + .05 * share, 1e-9)
                share /= share.sum()
                if calibration is None:
                    split = np.sqrt(readout) / (np.sqrt(readout) + sd.sum())
                    shots = float(np.clip(split * self.pool, REGISTER, self.pool / 2))
        spend = int(round(shots))
        size = len(share)
        counts = 2 + proportional(share, self.pool - spend - 2 * size)
        shot = float((sd**2 / counts).sum())
        return weights, counts, spend, dict(shot=1e6 * shot, readout=1e6 * readout / spend)


def recalibrate(fam: dict[str, Any], n: int, shots: int) -> dict[str, Any]:
    """Add calibration shots after planning. Only the endpoint correction uses them."""
    extra = shots - REGISTER
    if extra == 0:
        return fam
    x = mc.bits(n)
    states = np.diag(1 - fam["loss"] * x.sum(1))
    i, q = np.nonzero(x)
    states[i, i ^ (1 << (n - 1 - q))] = fam["loss"]
    each, rest = divmod(extra, len(x))
    rng = np.random.default_rng([20261227, fam["seed"]])
    hist = fam["hist"] + np.array([rng.multinomial(each + int(k < rest), row)
                                   for k, row in enumerate(mc.apply(states, fam["truth"]))])
    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in mc.calibration(hist)[0]]).T)
    return fam | dict(hist=hist, cal=cal)


def run_family(state: tuple, system: str, family: int, library: list[study.Group]) -> dict[str, Any]:
    bank, sector = state[:2]
    n = bank.n
    fam, model, design, existing, target, const = study.prepare(state, system, family)
    pool = study.endpoint_shots(n) + REGISTER
    old, new = (study.Groups(bank, model, g, fam["loss"]) for g in (existing, library))
    arms = {}

    def score(name: str, groups: study.Groups, weights: list[np.ndarray], counts: np.ndarray, shots: int,
              predicted: dict[str, float] | None = None) -> None:
        assert counts.sum() + shots == pool and counts.min() >= 2
        final = recalibrate(fam, n, shots)
        assert final["hist"].sum() == shots
        error, shot = study.evaluate(groups, final, weights, counts, const, bank.root)
        clean = study.evaluate(groups, final, weights, counts, const, bank.root, ["readout"])[0]
        arms[name] = dict(error=error, shot=shot, readout=error - clean, calibration=shots, predicted=predicted)

    ends = study.endpoint_shots(n)
    score("current/1", old, *study.refit(old, sector, fam, target, const, study.uniform(ends, len(existing)), 3), REGISTER)
    weights, counts, _ = study.converge(new, design, sector, fam, target, const, pool - 4 * REGISTER)
    score("library/4", new, weights, counts, 4 * REGISTER)
    planner = Planner(new, design, sector, fam, target, pool)
    for k in FIXED:
        score(f"joint/{k}", new, *planner.plan(k * REGISTER))
    score("auto", new, *planner.plan(None))
    score("auto_old", old, *Planner(old, design, sector, fam, target, pool).plan(None))
    return dict(system=system, family=family, arms=arms)


def report(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Adds the check of predicted against actual readout error."""
    out = summarize(rows)
    for arm, values in out.items():
        parts = [r["arms"][arm] for r in rows]
        values["calibration"] = float(np.mean([p["calibration"] for p in parts]))
        values["readout_rms"] = float(np.sqrt(np.mean([p["readout"]**2 for p in parts])))
        if parts[0]["predicted"]:
            values["predicted_readout_rms"] = float(np.sqrt(np.mean([p["predicted"]["readout"] for p in parts])))
            values["predicted_shot"] = float(np.mean([p["predicted"]["shot"] for p in parts]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=t.SYSTEMS, required=True)
    ap.add_argument("--family", type=int, nargs="+", required=True)
    ap.add_argument("--cache", type=Path, required=True, help="directory for the compiled bank")
    ap.add_argument("--output", type=Path, required=True, help="directory for one record per family")
    args = ap.parse_args()
    library = [tuple(g) for g in json.loads(library_path(args.system).read_bytes())["groups"]]
    state, _ = load_bank_state(args.system, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    for family in args.family:
        row = run_family(state, args.system, family, library)
        (args.output / f"{args.system}_{family}.json").write_text(json.dumps(row) + "\n")
        print(args.system, family, flush=True)


if __name__ == "__main__":
    main()
