"""Exploratory screen: add state-preparation loss to the automatic shot-split planner.

A lost electron changes the endpoint state. Calibration states lose electrons too, so the fitted
readout correction absorbs part of the effect. Both shifts are linear in the unknown loss rate of each
orbital. The planner penalizes them as if each rate had standard deviation PRIOR. It never sees the
simulated rate (0.001 divided by the number of electrons).

  current/1  archived planner and split
  auto       automatic split without loss
  loss       automatic split with the loss penalty
  loss/1     loss penalty with the present 320,000 calibration shots

Simulation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import automatic_shot_split as split
from benchmarks import h2o_adaptive_groups as study
from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import walsh
from benchmarks.readout_shot_split import REGISTER, library_path
from benchmarks.sccg_core import load_bank_state

PRIOR = 1e-3


def loss_jacobian(groups: study.Groups, before: np.ndarray, hf: int, gain: list[np.ndarray],
                  separate: bool = False) -> list[np.ndarray]:
    """Change of each corrected word mean per unit loss rate of each orbital.

    `separate` returns endpoint columns, then calibration columns, instead of their sum.

    `before` holds planned distributions before readout and `gain` the gate correction of each word.
    """
    n, moments = groups.n, walsh(before)
    codes = np.asarray(groups.words)
    z = ((codes[:, None] >> (2 * np.arange(n))) & 3)
    diagonal = np.all((z == 0) | (z == 3), axis=1)
    occupied = np.array([(hf >> (n - 1 - q)) & 1 for q in range(n)])
    value = np.where(diagonal, 1. - 2 * (((z == 3) @ occupied) % 2), 0.)
    out = []
    for g, masks in enumerate(groups.masks):
        ends, calibrations = [], []
        for q in range(n):
            bit = 1 << (n - 1 - q)
            # Endpoint: removing an electron flips the sign of every Z on that orbital.
            i = groups.idx[g]
            endpoint = -2. * occupied[q] * value[i] * (z[i, q] == 3)
            # Calibration: the fitted channel already contains this decay of the outcome bit.
            shift = np.where(masks & bit, moments[g][masks] - moments[g][masks ^ bit], 0.)
            ends.append(endpoint)
            calibrations.append(shift * groups.sign[g] * gain[g][:, 0])
        a, b = np.column_stack(ends), np.column_stack(calibrations)
        out.append(np.hstack([a, b]) if separate else a + b)
    return out


class LossPlanner(split.Planner):
    def __init__(self, groups: study.Groups, design: study.Design, sector: Any, fam: dict[str, Any],
                 target: np.ndarray, pool: int, hf: int, prior: float = PRIOR,
                 separate: bool = False) -> None:
        super().__init__(groups, design, sector, fam, target, pool)
        n, early = groups.n, fam["early"]
        rates = study.planned_rates(early)
        before = study.noisy(groups.gates, groups.ideal, {q: rates[len(q) - 1] for q in t.locations(n)})
        gain = [np.exp(np.column_stack([x[:, :n].sum(1), x[:, n:].sum(1)]) @ early.log_inverse)[:, None]
                for x in groups.loc]
        self.loss = np.vstack(loss_jacobian(groups, before, hf, gain, separate))
        self.jacobian = np.hstack([self.jacobian, self.loss])
        self.gate = np.r_[self.gate, np.full(self.loss.shape[1], prior**2)]

    def slope(self, weights: list[np.ndarray]) -> np.ndarray:
        """Energy change per unit loss rate of each orbital."""
        return np.concatenate([w[:, 0] for w in weights]) @ self.loss


def run_family(state: tuple, system: str, family: int, library: list[study.Group],
               priors: dict[str, float] | None = None) -> dict[str, Any]:
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    fam, model, design, existing, target, const = study.prepare(state, system, family)
    pool = study.endpoint_shots(n) + REGISTER
    old, new = (study.Groups(bank, model, g, fam["loss"]) for g in (existing, library))
    arms = {}

    def score(name: str, groups: study.Groups, weights: list[np.ndarray], counts: np.ndarray, shots: int,
              predicted: dict[str, float] | None = None) -> None:
        assert counts.sum() + shots == pool and counts.min() >= 2
        final = split.recalibrate(fam, n, shots)
        error, shot = study.evaluate(groups, final, weights, counts, const, bank.root)
        clean, lossless = (study.evaluate(groups, final, weights, counts, const, bank.root, [x])[0]
                           for x in ("readout", "loss"))
        arms[name] = dict(error=error, shot=shot, readout=error - clean, loss=error - lossless,
                          calibration=shots, predicted=predicted)

    start = study.uniform(study.endpoint_shots(n), len(existing))
    score("current/1", old, *study.refit(old, sector, fam, target, const, start, 3), REGISTER)
    score("auto", new, *split.Planner(new, design, sector, fam, target, pool).plan(None))
    for name, prior in (priors or {"loss": PRIOR}).items():
        planner = LossPlanner(new, design, sector, fam, target, pool, hf, prior)
        score(name, new, *planner.plan(None))
        if priors is None:
            score(f"{name}/1", new, *planner.plan(REGISTER))
    return dict(system=system, family=family, arms=arms)


def report(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = split.report(rows)
    for arm, values in out.items():
        x = np.array([r["arms"][arm]["loss"] for r in rows])
        values["loss_mean"], values["loss_sd"] = float(x.mean()), float(x.std(ddof=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=t.SYSTEMS, required=True)
    ap.add_argument("--family", type=int, nargs="+", required=True)
    ap.add_argument("--cache", type=Path, required=True, help="directory for the compiled bank")
    ap.add_argument("--output", type=Path, required=True, help="directory for one record per family")
    ap.add_argument("--priors", type=float, nargs="+", help="development only: compare these rate priors")
    args = ap.parse_args()
    library = [tuple(g) for g in json.loads(library_path(args.system).read_bytes())["groups"]]
    state, _ = load_bank_state(args.system, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    priors = {f"loss_{x:g}": x for x in args.priors} if args.priors else None
    for family in args.family:
        row = run_family(state, args.system, family, library, priors)
        (args.output / f"{args.system}_{family}.json").write_text(json.dumps(row) + "\n")
        print(args.system, family, flush=True)


if __name__ == "__main__":
    main()
