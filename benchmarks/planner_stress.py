"""Exploratory stress test of the loss-aware planner. The planner is never told about these changes.

  base            same loss in calibration and at the endpoint, no drift
  cal_none        calibration states lose nothing
  cal_double      calibration states lose twice as much as the endpoint
  uneven          loss differs between orbitals (log-normal, sigma 1, same mean), alike in both stages
  high            five times the loss in both stages
  drift_random_3  every readout rate moves by a random 3% (sd) after calibration
  drift_random_10 the same with 10%
  drift_common_10 every readout rate rises by 10% after calibration
  combined        cal_none, uneven and drift_random_3 together

Arms: current/1, auto and loss as in loss_aware_planner, loss/1 without extra calibration, and `separate`,
which treats calibration and endpoint loss rates as independent unknowns. Simulation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import automatic_shot_split as split
from benchmarks import h2o_adaptive_groups as study
from benchmarks import mixed_channel as mc
from benchmarks import run_mixed_channel as t
from benchmarks.loss_aware_planner import LossPlanner
from benchmarks.readout_shot_split import REGISTER, library_path, summarize
from benchmarks.sccg_core import load_bank_state

# Scenario: calibration loss factor, endpoint loss factor, uneven orbitals.
LOSSES = dict(base=(1, 1, False), cal_none=(0, 1, False), cal_double=(2, 1, False), uneven=(1, 1, True),
              high=(5, 5, False), combined=(0, 1, True))
# Scenario: loss scenario it reuses, random drift, common drift.
DRIFTS = dict(base=("base", 0., 0.), cal_none=("cal_none", 0., 0.), cal_double=("cal_double", 0., 0.),
              uneven=("uneven", 0., 0.), high=("high", 0., 0.), drift_random_3=("base", .03, 0.),
              drift_random_10=("base", .1, 0.), drift_common_10=("base", 0., .1), combined=("combined", .03, 0.))


def register(truth: Any, n: int, loss: np.ndarray, rng: np.random.Generator, shots: int) -> np.ndarray:
    """Calibration counts with one loss rate per orbital."""
    x = mc.bits(n)
    states = np.diag(1 - x @ loss)
    i, q = np.nonzero(x)
    states[i, i ^ (1 << (n - 1 - q))] = loss[q]
    each, rest = divmod(shots, len(x))
    return np.array([rng.multinomial(each + int(k < rest), row) for k, row in enumerate(mc.apply(states, truth))])


def single_qubit_fit(hist: np.ndarray) -> Any:
    return t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in mc.calibration(hist)[0]]).T)


def simulate(state: tuple, system: str, family: int, scenario: str) -> dict[str, Any]:
    """study.simulate_family with separate, per-orbital loss rates. `base` draws the same data."""
    bank, sector, gates, _, masks, _, rate = state
    n = bank.n
    alpha, beta = t.device(n)
    key = family + 10000 * (1 + t.SYSTEMS.index(system))
    calibration, endpoint, uneven = LOSSES[scenario]
    shape = np.ones(n)
    if uneven:
        shape = np.random.default_rng([20261228, key]).lognormal(0., 1., n)
        shape /= shape.mean()
    before, after = rate * calibration * shape, rate * endpoint * shape
    rng = np.random.default_rng([20261214, key])
    perm = rng.permutation(n).tolist()
    sites = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
    truth = [(g, t.channel(alpha[g], beta[g], True)) for g in sites]
    rates = t.pattern(key, n)
    drift = float(rng.choice([.8, 1., 1.2]))
    occupied = mc.bits(n)[bank.b["record"]["hf_index"]]
    prepared = t.prepare_losses(bank, occupied * after).probs
    p = study.noisy(gates, prepared, dict(zip(t.locations(n), rates, strict=True)))
    p = t.apply(t.twirl_zz(p, masks), truth)
    hist = register(truth, n, before, rng, REGISTER)
    cal = single_qubit_fit(hist)
    early = t.fit_decay(cal.cal, t.probe(alpha, beta, rates, before[[0, 0]], rng, True))
    (h,), _ = t.pilot_data(bank, p, cal, key, 10, (t.PILOT,))
    v, shift = t.directions(bank, h, cal, sector)[-1]
    return dict(seed=family if system == "water" else key, truth=truth, rates=rates, drift=drift, hist=hist, cal=cal,
                early=early, v=v, shift=shift, loss=before[np.r_[0:n, 0:n:2]], calibration_loss=before,
                endpoint_loss=after)


def finish(fam: dict[str, Any], n: int, shots: int, random: float, common: float) -> dict[str, Any]:
    """Extra calibration, then the drift that the endpoint sees."""
    out = dict(fam)
    if shots > REGISTER:
        rng = np.random.default_rng([20261227, fam["seed"]])
        out["hist"] = fam["hist"] + register(fam["truth"], n, fam["calibration_loss"], rng, shots - REGISTER)
        out["cal"] = single_qubit_fit(out["hist"])
    if random or common:
        z = np.random.default_rng([20261229, fam["seed"]]).normal(size=(2, n))
        alpha, beta = np.array(t.device(n)) * (1 + common) * np.maximum(1 + random * z, 0.)
        out["truth"] = [(g, t.channel(alpha[g], beta[g], True)) for g, _ in fam["truth"]]
    return out


def run_family(state: tuple, system: str, family: int, library: list[study.Group]) -> dict[str, Any]:
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    pool = study.endpoint_shots(n) + REGISTER
    scenarios: dict[str, dict[str, Any]] = {}
    for loss in LOSSES:
        fam = simulate(state, system, family, loss)
        model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
        design = study.Design(model, sector, bank.words)
        target, const = bank.target(fam["v"], fam["shift"])
        old, new = (study.Groups(bank, model, g, fam["endpoint_loss"])
                    for g in (study.existing_groups(bank, model), library))
        start = study.uniform(study.endpoint_shots(n), len(old.groups))
        aware = LossPlanner(new, design, sector, fam, target, pool, hf)
        plans = {"current/1": (old, *study.refit(old, sector, fam, target, const, start, 3), REGISTER),
                 "auto": (new, *split.Planner(new, design, sector, fam, target, pool).plan(None)[:3]),
                 "loss": (new, *aware.plan(None)[:3]), "loss/1": (new, *aware.plan(REGISTER)[:3]),
                 "separate": (new, *LossPlanner(new, design, sector, fam, target, pool, hf, separate=True).plan(None)[:3])}
        for name, (source, random, common) in DRIFTS.items():
            if source != loss:
                continue
            arms = {}
            for arm, (groups, weights, counts, shots) in plans.items():
                assert counts.sum() + shots == pool
                error, shot = study.evaluate(groups, finish(fam, n, shots, random, common), weights, counts, const,
                                             bank.root)
                arms[arm] = dict(error=error, shot=shot, calibration=shots)
            scenarios[name] = arms
    return dict(system=system, family=family, scenarios=scenarios)


def report(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {s: summarize([dict(arms=r["scenarios"][s]) for r in rows]) for s in DRIFTS}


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
