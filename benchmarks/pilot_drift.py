"""Exploratory screen: the half-size new pilot under readout drift, on five systems.

In drift_aware_planner, readout drifts after the pilot, so no pilot sees it. Here it also drifts before
the pilot: the pilot and the endpoint then both use rates that differ from the calibrated ones. All
calibration shots, including the extra ones, are read before the drift, which is the unfavorable case.

  current/1  archived pilot, planner and split
  current    archived pilot, drift-aware planner
  new        efficient_pilot's `library/0.5`, drift-aware planner

Scenarios: `base` (no drift), and random 10% (sd), common +10% and one qubit doubled, each starting
`before` or `after` the pilot. The drift is the same in both cases.

Fixed before the screen: all methods, and families 8401-8424 for H4, LiH and BeH2 and 8401-8408 for the
two waters. No thresholds. Simulation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import drift_aware_planner as drift
from benchmarks import efficient_pilot as pilot
from benchmarks import equilibrium_water as equilibrium
from benchmarks import h2o_adaptive_groups as study
from benchmarks import planner_stress as stress
from benchmarks import run_mixed_channel as t
from benchmarks.readout_shot_split import REGISTER, library_path, summarize
from benchmarks.sccg_core import load_bank_state

EQUILIBRIUM = "equilibrium"
SYSTEMS = (*t.SYSTEMS, EQUILIBRIUM)
DRIFTS = ("drift_random_10", "drift_common_10", "drift_jump")
SCALE = .5


def archived_pilot(state: tuple, fam: dict[str, Any], key: int) -> tuple[np.ndarray, float]:
    """The pilot of planner_stress.simulate, with the readout in fam["truth"]."""
    bank, sector, gates, _, masks, _, _ = state
    n = bank.n
    occupied = t.bits(n)[bank.b["record"]["hf_index"]]
    prepared = t.prepare_losses(bank, occupied * fam["endpoint_loss"]).probs
    p = study.noisy(gates, prepared, dict(zip(t.locations(n), fam["rates"], strict=True)))
    p = t.apply(t.twirl_zz(p, masks), fam["truth"])
    (h,), _ = t.pilot_data(bank, p, fam["cal"], key, 10, (t.PILOT,))
    return t.directions(bank, h, fam["cal"], sector)[-1]


def run_family(state: tuple, system: str, family: int, library: list[study.Group],
               drifts: tuple[str, ...] = DRIFTS) -> dict[str, Any]:
    name = "water" if system == EQUILIBRIUM else system  # the same simulated device
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    fam = stress.simulate(state, name, family, "base")
    key = family + 10000 * (1 + t.SYSTEMS.index(name))
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    design = study.Design(model, sector, bank.words)
    old, new = (study.Groups(bank, model, g, fam["endpoint_loss"])
                for g in (study.existing_groups(bank, model), library))
    size = study.endpoint_shots(n)
    start = study.uniform(size, len(old.groups))
    saved = t.PILOT - int(SCALE * t.PILOT)
    scenarios: dict[str, dict[str, Any]] = {}
    for seen in (None, *drifts):
        # The pilot sees the drifted readout; calibration does not.
        shown = fam if seen is None else fam | dict(truth=drift.finish(fam, n, REGISTER, seen)["truth"])
        v, shift = archived_pilot(state, shown, key)
        better = pilot.Pilot(bank, new, design, fam).run(
            pilot.observed(new, shown), int(SCALE * t.PILOT), fam["seed"])
        plans = {}
        for arm, (a, b), extra in (("current", (v, shift), 0), ("new", better, saved)):
            this, pool = fam | dict(v=a, shift=b), size + REGISTER + extra
            target, const = bank.target(a, b)
            if arm == "current":
                plans["current/1"] = (old, this, const, *study.refit(old, sector, this, target, const, start, 3), REGISTER)
            plans[arm] = (new, this, const, *drift.DriftPlanner(new, design, sector, this, target, pool, hf).plan(None)[:3])
            assert plans[arm][4].sum() + plans[arm][5] == pool
        names = {"base": "base", **{f"after/{d}": d for d in drifts}} if seen is None else {f"before/{seen}": seen}
        for label, scenario in names.items():
            arms = {}
            for arm, (groups, this, const, weights, counts, shots) in plans.items():
                error, shot = study.evaluate(groups, drift.finish(this, n, shots, scenario), weights, counts, const,
                                             bank.root)
                arms[arm] = dict(error=error, shot=shot, calibration=int(shots),
                                 direction=1000 * float(bank.exact(this["v"]) - bank.root))
            scenarios[label] = arms
    return dict(system=system, family=family, scenarios=scenarios)


def report(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summary against `current/1`, plus `pilot_ratio`: `new` against `current`, the effect of the pilot alone."""
    out = {}
    for s in rows[0]["scenarios"]:
        arms = [r["scenarios"][s] for r in rows]
        out[s] = summarize([dict(arms=a) for a in arms])
        for arm, values in out[s].items():
            values["direction"] = float(np.mean([a[arm]["direction"] for a in arms]))
        alone = summarize([dict(arms={"current/1": a["current"], "new": a["new"]}) for a in arms])["new"]
        out[s]["new"] |= dict(pilot_ratio=alone["ratio"], pilot_interval=alone["ratio_interval"],
                              pilot_better=alone["better"])
    return out


def load(system: str, cache: Path) -> tuple[tuple, list[study.Group]]:
    path = equilibrium.LIBRARY if system == EQUILIBRIUM else library_path(system)
    state = equilibrium.load_state(cache) if system == EQUILIBRIUM else load_bank_state(system, cache)[0]
    return state, [tuple(g) for g in json.loads(path.read_bytes())["groups"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--family", type=int, nargs="+", required=True)
    ap.add_argument("--cache", type=Path, required=True, help="directory for the compiled bank")
    ap.add_argument("--output", type=Path, required=True, help="directory for one record per family")
    args = ap.parse_args()
    state, library = load(args.system, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    for family in args.family:
        row = run_family(state, args.system, family, library)
        (args.output / f"{args.system}_{family}.json").write_text(json.dumps(row) + "\n")
        print(args.system, family, flush=True)


if __name__ == "__main__":
    main()
