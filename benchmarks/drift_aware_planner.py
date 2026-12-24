"""Exploratory screen: add readout drift to the loss-aware planner, then repeat the stress test.

Readout rates may move between calibration and the endpoint. The correction then uses old rates, and each
corrected word mean shifts linearly in the relative change of each rate. The planner treats these changes
as unknown: one per qubit and direction, and one shared by all, each with relative standard deviation
DRIFT. Calibration and endpoint loss rates are separate unknowns, as in the `separate` stress arm. The
planner never sees which scenario it is in.

  current/1  archived planner and split
  loss/1     loss-aware planner with the present 320,000 calibration shots
  separate   automatic split with separate loss rates, no drift
  drift      the same with the drift penalty

Scenarios are those of planner_stress, plus `drift_jump`: both readout rates of one random qubit double.
That does not have the form the planner assumes.

Set before the new families ran: DRIFT = 0.1, chosen on families 6401-6412; families 6501-6524 for H4, LiH
and BeH2, and 6501-6508 for water with the drift scenarios only (`--priors 0.1`). Bar: in every scenario
on every molecule, the 95% interval of the `drift` arm's mean squared error ratio to current/1 lies
below 1. Simulation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import h2o_adaptive_groups as study
from benchmarks import planner_stress as stress
from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import walsh
from benchmarks.loss_aware_planner import LossPlanner
from benchmarks.readout_shot_split import REGISTER, library_path, summarize
from benchmarks.sccg_core import load_bank_state

DRIFT = .1
DRIFTS = stress.DRIFTS | dict(drift_jump=("base", 0., 0.))


def drift_jacobian(groups: study.Groups, before: np.ndarray, alpha: np.ndarray, beta: np.ndarray,
                   gain: list[np.ndarray]) -> list[np.ndarray]:
    """Change of each corrected word mean per unit relative change of each readout rate after calibration.

    Columns are P(1|0) of each qubit, P(0|1) of each qubit, then all of them together.
    """
    n, moments = groups.n, walsh(before)
    bit = 1 << np.arange(n - 1, -1, -1)
    keep = 1 - alpha - beta
    out = []
    for g, masks in enumerate(groups.masks):
        inside = (masks[:, None] & bit) != 0
        full, rest = moments[g][masks][:, None], moments[g][masks[:, None] ^ bit]
        up = np.where(inside, -(rest + full) * alpha / keep, 0.)
        down = np.where(inside, (rest - full) * beta / keep, 0.)
        each = np.hstack([up, down])
        out.append(np.hstack([each, each.sum(1, keepdims=True)]) * (groups.sign[g] * gain[g][:, 0])[:, None])
    return out


class DriftPlanner(LossPlanner):
    def __init__(self, groups: study.Groups, design: study.Design, sector: Any, fam: dict[str, Any],
                 target: np.ndarray, pool: int, hf: int, drift: float = DRIFT) -> None:
        super().__init__(groups, design, sector, fam, target, pool, hf, separate=True)
        n, early, cal = groups.n, fam["early"], fam["cal"].cal
        rates = study.planned_rates(early)
        before = study.noisy(groups.gates, groups.ideal, {q: rates[len(q) - 1] for q in t.locations(n)})
        gain = [np.exp(np.column_stack([x[:, :n].sum(1), x[:, n:].sum(1)]) @ early.log_inverse)[:, None]
                for x in groups.loc]
        self.drift = np.vstack(drift_jacobian(groups, before, np.asarray(cal.alpha), np.asarray(cal.beta), gain))
        self.jacobian = np.hstack([self.jacobian, self.drift])
        self.gate = np.r_[self.gate, np.full(self.drift.shape[1], drift**2)]


def finish(fam: dict[str, Any], n: int, shots: int, scenario: str) -> dict[str, Any]:
    """Extra calibration, then the drift that the endpoint sees."""
    _, random, common = DRIFTS[scenario]
    out = stress.finish(fam, n, shots, random, common)
    if scenario == "drift_jump":
        factor = np.ones(n)
        factor[np.random.default_rng([20261230, fam["seed"]]).integers(n)] = 2.
        alpha, beta = np.array(t.device(n)) * factor
        out["truth"] = [(g, t.channel(alpha[g], beta[g], True)) for g, _ in fam["truth"]]
    return out


def run_family(state: tuple, system: str, family: int, library: list[study.Group],
               priors: list[float] | None = None, losses: list[str] | None = None) -> dict[str, Any]:
    """`priors` is for development: unstressed loss only, with one drift arm per prior.

    `losses` limits the loss scenarios that are planned.
    """
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    pool = study.endpoint_shots(n) + REGISTER
    scenarios: dict[str, dict[str, Any]] = {}
    for loss in losses or (["base"] if priors else stress.LOSSES):
        fam = stress.simulate(state, system, family, loss)
        model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
        design = study.Design(model, sector, bank.words)
        target, const = bank.target(fam["v"], fam["shift"])
        old, new = (study.Groups(bank, model, g, fam["endpoint_loss"])
                    for g in (study.existing_groups(bank, model), library))
        start = study.uniform(study.endpoint_shots(n), len(old.groups))
        inputs = (new, design, sector, fam, target, pool, hf)
        plans = {"current/1": (old, *study.refit(old, sector, fam, target, const, start, 3), REGISTER),
                 "loss/1": (new, *LossPlanner(*inputs).plan(REGISTER)[:3]),
                 "separate": (new, *LossPlanner(*inputs, separate=True).plan(None)[:3])}
        for name, prior in ({f"drift_{x:g}": x for x in priors} if priors else {"drift": DRIFT}).items():
            plans[name] = (new, *DriftPlanner(*inputs, prior).plan(None)[:3])
        for scenario, (source, _, _) in DRIFTS.items():
            if source != loss:
                continue
            arms = {}
            for arm, (groups, weights, counts, shots) in plans.items():
                assert counts.sum() + shots == pool
                error, shot = study.evaluate(groups, finish(fam, n, shots, scenario), weights, counts, const, bank.root)
                arms[arm] = dict(error=error, shot=shot, calibration=shots)
            scenarios[scenario] = arms
    return dict(system=system, family=family, scenarios=scenarios)


def report(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {s: summarize([dict(arms=r["scenarios"][s]) for r in rows]) for s in rows[0]["scenarios"]}
    for s, arms in out.items():
        for arm, values in arms.items():
            values["calibration"] = float(np.mean([r["scenarios"][s][arm]["calibration"] for r in rows]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=t.SYSTEMS, required=True)
    ap.add_argument("--family", type=int, nargs="+", required=True)
    ap.add_argument("--cache", type=Path, required=True, help="directory for the compiled bank")
    ap.add_argument("--output", type=Path, required=True, help="directory for one record per family")
    ap.add_argument("--priors", type=float, nargs="+", help="development only: compare these drift priors")
    args = ap.parse_args()
    library = [tuple(g) for g in json.loads(library_path(args.system).read_bytes())["groups"]]
    state, _ = load_bank_state(args.system, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    for family in args.family:
        row = run_family(state, args.system, family, library, args.priors)
        (args.output / f"{args.system}_{family}.json").write_text(json.dumps(row) + "\n")
        print(args.system, family, flush=True)


if __name__ == "__main__":
    main()
