"""Exploratory screen: how many of 16M shots should go to readout calibration?

Each run now spends 320,000 shots on readout calibration. This multiplies them and takes the difference
from the endpoint, so the total stays at 16M. Arms use the current planner or a fixed group library
from the adaptive-groups screen. Families are new to both. Simulation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import h2o_adaptive_groups as study
from benchmarks.run_mixed_channel import SYSTEMS
from benchmarks.sccg_core import load_bank_state

FACTORS = (1, 2, 4, 8, 16)
REGISTER = 320000
HERE = Path(__file__).resolve().parent
ARMS = ("current", "library")


def library_path(system: str) -> Path:
    return HERE / ("h2o_adaptive_groups_library.json" if system == "water" else f"adaptive_groups_library_{system}.json")


def run_family(state: tuple, system: str, family: int, library: list[study.Group]) -> dict[str, Any]:
    bank, sector = state[:2]
    arms = {}
    for factor in FACTORS:
        fam, model, design, existing, target, const = study.prepare(state, system, family, factor)
        shots = study.endpoint_shots(bank.n) - (factor - 1) * REGISTER
        assert fam["hist"].sum() == factor * REGISTER
        for arm, pool in (("current", existing), ("library", library)):
            groups = study.Groups(bank, model, pool, fam["loss"])
            if arm == "current":
                start = study.uniform(shots, len(pool))
                weights, counts = study.refit(groups, sector, fam, target, const, start, 3)
            else:
                weights, counts, _ = study.converge(groups, design, sector, fam, target, const, shots)
            assert counts.sum() == shots
            error, shot = study.evaluate(groups, fam, weights, counts, const, bank.root)
            arms[f"{arm}/{factor}"] = dict(error=error, shot=shot)
    return dict(system=system, family=family, arms=arms)


def mean_square(rows: list[dict[str, Any]], arm: str) -> np.ndarray:
    return np.array([r["arms"][arm]["error"]**2 + r["arms"][arm]["shot"] for r in rows])


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Averages, and mean squared error relative to current/1 with a paired bootstrap interval."""
    base = mean_square(rows, "current/1")
    pick = np.random.default_rng(20261226).integers(0, len(rows), (20000, len(rows)))
    out = {}
    for arm in rows[0]["arms"]:
        error, shot = (np.array([r["arms"][arm][k] for r in rows]) for k in ("error", "shot"))
        ms = mean_square(rows, arm)
        low, high = np.quantile(ms[pick].mean(1) / base[pick].mean(1), [.025, .975])
        out[arm] = dict(shot=float(shot.mean()), bias=float(error.mean()), error_sd=float(error.std(ddof=1)),
                        rmse=float(np.sqrt(ms.mean())), ratio=float(ms.mean() / base.mean()),
                        ratio_interval=[float(low), float(high)], better=int((ms < base).sum()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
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
