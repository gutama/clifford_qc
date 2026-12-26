"""Exploratory screen: a more efficient pilot for the direction, at the same or lower cost.

The archived pilot reads the existing groups and averages repeated words by shot count. Its direction
error is most of the remaining bias on stretched water. The measured state is known in advance, so the
covariance of every group is known before the pilot. The new pilot uses it twice:

  1. half the shots are uniform; the other half follow the optimal shares for the first-order
     direction error, computed from the first half;
  2. all words are estimated together by generalized least squares under the spin-sector equations.

Pilot arms: `current` (archived), `old` (new pilot, existing groups), `library` (new pilot, fixed group
library), and `library/0.5` (the same with half the pilot shots, the rest going to the endpoint).
Every arm then uses the drift-aware planner and 16M shots in total.

Method and arms were fixed on families 6501-6508. The screen uses families 8001-8016 for water and
8001-8024 for H4, LiH and BeH2. Exploratory, no thresholds. Simulation only.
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
from benchmarks.drift_aware_planner import DriftPlanner
from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_gate_transfer import solve_words
from benchmarks.readout_shot_split import REGISTER, library_path, summarize
from benchmarks.run_h2o_direction_pilot import allocation_targets
from benchmarks.sccg_core import load_bank_state

GAP = .05  # floor on the excitation energy, as in the archived pilot
STEPS = 60
ARMS = {"old": ("old", 1.), "library": ("library", 1.), "library/0.5": ("library", .5)}


def observed(groups: study.Groups, fam: dict[str, Any]) -> np.ndarray:
    """Outcome distributions the pilot samples from."""
    rates = dict(zip(t.locations(groups.n), fam["rates"], strict=True))
    return t.apply(t.twirl_zz(study.noisy(groups.gates, groups.lossy, rates), groups.zz), fam["truth"])


def direction_targets(bank: Any, point: Any) -> np.ndarray:
    """Word weights of each first-order direction error, scaled so that their variances add up to energy."""
    coords, scales = allocation_targets(point, bank.layout, "direction", GAP)
    rows = (np.asarray(coords) * np.asarray(scales)[:, None]) @ bank.b["transform"]
    return rows[np.abs(rows).max(1) > 1e-12]


class Pilot:
    def __init__(self, bank: Any, groups: study.Groups, design: study.Design, fam: dict[str, Any]) -> None:
        self.bank, self.groups, self.design, self.cal = bank, groups, design, fam["cal"]
        self.size = len(groups.groups)
        design.load(groups.groups)
        self.key, self.value, self.left, self.right, self.owner = (
            design.key, design.value, design.left, design.right, design.owner)
        n, log = groups.n, fam["early"].log_inverse
        self.gain = [np.exp(np.column_stack([x[:, :n].sum(1), x[:, n:].sum(1)]) @ log) for x in groups.loc]
        self.start = np.cumsum(np.r_[0, groups.sizes[:-1]])
        self.words = np.concatenate(groups.idx)

    def normal(self, counts: np.ndarray) -> np.ndarray:
        d = self.design
        shape = (len(d.rows), d.width, d.width)
        info = np.bincount(self.key, self.value * counts[self.owner], np.prod(shape)).reshape(shape)
        return d.a @ info @ d.a.transpose(0, 2, 1) + d.pad * counts.sum()

    def solve(self, normal: np.ndarray, words: np.ndarray) -> np.ndarray:
        """Constrained least-squares map applied to one or more word vectors."""
        d = self.design
        u = np.zeros((len(d.rows), d.width, len(words)))
        u[d.flip, d.at] = words.T
        y = d.a.transpose(0, 2, 1) @ np.linalg.solve(normal, d.a @ u)
        return y[d.flip, d.at].T

    def shares(self, targets: np.ndarray) -> np.ndarray:
        """Shares that minimize the summed variance of the targets."""
        share = np.full(self.size, 1 / self.size)
        for _ in range(STEPS):
            dual = self.solve(self.normal(share), targets)
            price = np.bincount(self.owner, (dual[:, self.left] * dual[:, self.right]).sum(0) * self.value, self.size)
            share = np.maximum(share * np.sqrt(np.maximum(price, 0.)), 1e-12)
            share = np.maximum(share / share.sum(), 1e-9)
            share /= share.sum()
        return share

    def estimate(self, hist: np.ndarray) -> np.ndarray:
        """All word means from pooled counts."""
        counts = hist.sum(1)
        means = self.cal.means(np.maximum(hist, 0))
        y = np.concatenate([means[g, m] * s * k for g, (m, s, k) in
                            enumerate(zip(self.groups.masks, self.groups.sign, self.gain, strict=True))])
        # Each group's inverse covariance applied to its own means, summed by word.
        slot = np.full((self.size, len(self.bank.words)), -1, dtype=np.int32)
        slot[np.repeat(np.arange(self.size), self.groups.sizes), self.words] = np.arange(len(y))
        right = y[slot[self.owner, self.right]]
        total = np.bincount(self.left, self.value * counts[self.owner] * right, len(self.bank.words))
        return self.solve(self.normal(counts.astype(float)), total[None])[0]

    def run(self, probs: np.ndarray, shots: int, seed: int) -> tuple[np.ndarray, float]:
        rng = np.random.default_rng([20270101, seed])
        first = shots // 2
        counts = first // self.size + (np.arange(self.size) < first % self.size)
        hist = np.array([rng.multinomial(c, p) for c, p in zip(counts, probs, strict=True)])
        point = solve_words(self.bank, self.estimate(hist))[0]
        counts = proportional(self.shares(direction_targets(self.bank, point)), shots - first)
        hist += np.array([rng.multinomial(c, p) for c, p in zip(counts, probs, strict=True)])
        assert hist.sum() == shots
        return solve_words(self.bank, self.estimate(hist))[1:]


def run_family(state: tuple, system: str, family: int, library: list[study.Group],
               endpoint: bool = True) -> dict[str, Any]:
    """`endpoint=False` reports only the direction error."""
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    fam = stress.simulate(state, system, family, "base")
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    design = study.Design(model, sector, bank.words)
    groups = {k: study.Groups(bank, model, g, fam["endpoint_loss"])
              for k, g in (("old", study.existing_groups(bank, model)), ("library", library))}
    found = {"current": (fam["v"], fam["shift"], 1.)}
    for arm, (name, scale) in ARMS.items():
        pilot = Pilot(bank, groups[name], design, fam)
        found[arm] = (*pilot.run(observed(groups[name], fam), int(scale * t.PILOT), fam["seed"]), scale)
    arms = {}
    for arm, (v, shift, scale) in found.items():
        arms[arm] = dict(direction=1000 * float(bank.exact(v) - bank.root))
        if endpoint:
            pool = study.endpoint_shots(n) + REGISTER + t.PILOT - int(scale * t.PILOT)
            target, const = bank.target(v, shift)
            this = fam | dict(v=v, shift=shift)
            weights, counts, shots, _ = DriftPlanner(groups["library"], design, sector, this, target, pool, hf).plan(None)
            assert counts.sum() + shots == pool
            error, shot = study.evaluate(groups["library"], stress.finish(this, n, shots, 0., 0.), weights, counts,
                                         const, bank.root)
            arms[arm] |= dict(error=error, shot=shot, calibration=shots)
    return dict(system=system, family=family, arms=arms)


def report(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """`ratio` compares mean squared error with the archived pilot."""
    renamed = [dict(arms={("current/1" if k == "current" else k): v for k, v in r["arms"].items()}) for r in rows]
    out = summarize(renamed)
    out["current"] = out.pop("current/1")
    for arm, values in out.items():
        values["direction"] = float(np.mean([r["arms"][arm]["direction"] for r in rows]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=t.SYSTEMS, required=True)
    ap.add_argument("--family", type=int, nargs="+", required=True)
    ap.add_argument("--cache", type=Path, required=True, help="directory for the compiled bank")
    ap.add_argument("--output", type=Path, required=True, help="directory for one record per family")
    ap.add_argument("--direction-only", action="store_true", help="skip the endpoint")
    args = ap.parse_args()
    library = [tuple(g) for g in json.loads(library_path(args.system).read_bytes())["groups"]]
    state, _ = load_bank_state(args.system, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    for family in args.family:
        row = run_family(state, args.system, family, library, not args.direction_only)
        (args.output / f"{args.system}_{family}.json").write_text(json.dumps(row) + "\n")
        print(args.system, family, flush=True)


if __name__ == "__main__":
    main()
