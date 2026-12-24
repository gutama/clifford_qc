"""Exploratory screen: the drift-aware planner and the new pilot on equilibrium water.

All earlier water results use O-H bonds stretched to twice their equilibrium length. This uses the
equilibrium geometry with the same orbitals, basis recipe, compiler and noise. A family number gives the
same simulated device as for stretched water.

  --choose-library   pick one fixed group library on family 8200
  --family ...       for each family, run the drift scenarios with the archived pilot
                     (drift_aware_planner arms) and the pilot comparison (efficient_pilot arms)

Fixed before the screen: families 8201-8216, methods unchanged from stretched water. No thresholds.
Simulation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any
from unittest import mock

from benchmarks import drift_aware_planner as drift
from benchmarks import efficient_pilot as pilot
from benchmarks import h2o_adaptive_groups as study
from benchmarks import h2o_pooled_design as pooled
from benchmarks import planner_stress as stress
from benchmarks import run_mixed_channel as t
from benchmarks.check_h2o_naive_baseline import exact_bank
from benchmarks.h2o_spatial_refresh import location_hits
from benchmarks.sector_pilot import blocks

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "configs/h2o_equilibrium_basis.json"
LIBRARY = HERE / "equilibrium_water_library.json"
SYSTEM = "h2o_qsci_equilibrium"
KEEP = ("settings", "words", "constants", "transform", "assigned", "layout", "S", "H", "record")


def compiled(cache: Path) -> dict[str, Any]:
    """The compiled bank. The cache is a pickle: only use a directory you wrote yourself."""
    path = cache / f"equilibrium_{hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    system = dict(pooled.DECL["system"], id=SYSTEM, source=str(SOURCE.relative_to(pooled.ROOT)))
    declaration = dict(pooled.DECL, system=system)
    declared = json.loads(SOURCE.read_bytes())["systems"][SYSTEM]
    info = pooled.old.compile_bank(declaration, declared, exact_bank(declaration))
    out = {k: info[k] for k in KEEP}
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def load_state(cache: Path) -> tuple:
    """Same tuple as run_mixed_channel.setup."""
    bank = pooled.Bank.__new__(pooled.Bank)
    # Every ten-qubit bank is otherwise required to have the size of the stretched one.
    with mock.patch.object(pooled, "N", 0):
        bank.initialize(compiled(cache))
    n = bank.n
    gates = [s.clifford.gates for s in bank.b["settings"]]
    loc = [location_hits(g, m, n) for g, m in zip(gates, bank.masks, strict=True)]
    sector = t.restrictions(bank.words, n, blocks(n)[:1])
    occupied = t.bits(n)[bank.b["record"]["hf_index"]]
    loss = .001 / occupied.sum()
    return bank, sector, gates, loc, [t.zz_masks(g, n) for g in gates], t.prepare_losses(bank, occupied * loss).probs, loss


def choose_library(state: tuple, family: int, rounds: int, processes: int) -> list[study.Group]:
    bank, sector = state[:2]
    fam = stress.simulate(state, "water", family, "base")
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    design = study.Design(model, sector, bank.words)
    start = study.existing_groups(bank, model)
    target = bank.target(fam["v"], fam["shift"])[0][:, 0]
    groups, trace = study.choose_groups(design, target, start, len(start), rounds, processes)
    print("planned variance by round", [1e6 * x / study.endpoint_shots(bank.n) for x in trace])
    return groups


def report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return dict(drift=drift.report([r["drift"] for r in rows]), pilot=pilot.report([r["pilot"] for r in rows]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--choose-library", action="store_true")
    ap.add_argument("--family", type=int, nargs="+", default=[])
    ap.add_argument("--processes", type=int, default=4, help="for --choose-library")
    ap.add_argument("--cache", type=Path, required=True, help="directory for the compiled bank")
    ap.add_argument("--output", type=Path, help="directory for one record per family")
    args = ap.parse_args()
    state = load_state(args.cache)
    if args.choose_library:
        groups = choose_library(state, 8200, 2, args.processes)
        LIBRARY.write_text(json.dumps(dict(system=SYSTEM, family=8200, groups=[[int(j) for j in g] for g in groups]),
                                      separators=(",", ":")) + "\n")
    if args.family:
        if not args.output:
            ap.error("--output is required")
        library = [tuple(g) for g in json.loads(LIBRARY.read_bytes())["groups"]]
        args.output.mkdir(parents=True, exist_ok=True)
    for family in args.family:
        row = dict(family=family, drift=drift.run_family(state, "water", family, library, losses=["base"]),
                   pilot=pilot.run_family(state, "water", family, library))
        (args.output / f"equilibrium_{family}.json").write_text(json.dumps(row) + "\n")
        print(family, flush=True)


if __name__ == "__main__":
    main()
