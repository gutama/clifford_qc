"""Post-hoc diagnostic: does readout-pair detection explain the narrow Boston intervals?

mixed_channel.discover joins qubits whose flip covariance exceeds a fixed cutoff. Boston's weaker
correlations can fall below it, which leaves a readout bias that no interval contains. `scaled`
replaces the cutoff by CUTOFF standard errors of each pair's covariance. Coverage is averaged over
fresh endpoint draws per family. Archived code and records are not changed.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import combinations
import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from benchmarks import mixed_channel as mc
from benchmarks import run_mixed_channel as t
from benchmarks import sccg_zz_stress as study
from benchmarks.h2o_pooled_design import estimate
from benchmarks.sccg_core import device_profile
from paper_calibrated_subspace import covariance

CUTOFF = 6.0
DRAWS = 100
ARM = [f"{name}/{fix}" for fix in ("none", "edge", "joint", "oracle")
       for name in [c for c, f in study.ARMS if f == fix]].index("sector/joint")


def pair_statistics(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flip covariance of every qubit pair and its standard error."""
    p = hist / hist.sum(1, keepdims=True)
    x = mc.bits(len(p).bit_length() - 1)
    flip = mc.xor_law(p)
    centred = x - flip @ x
    cov = (centred.T * flip) @ centred
    second = ((centred.T**2) * flip) @ centred**2
    return cov, np.sqrt(np.maximum(second - cov**2, 0.0) / hist.sum())


def scaled_groups(hist: np.ndarray) -> tuple[list[list[int]], list[list[int]], np.ndarray]:
    """mixed_channel.discover with a cutoff of CUTOFF standard errors."""
    cov, error = pair_statistics(hist)
    n = len(cov)
    groups, edges = [{q} for q in range(n)], []
    for i, j in sorted(combinations(range(n), 2), key=lambda ij: -cov[ij]):
        if cov[i, j] <= CUTOFF * error[i, j]:
            continue
        g, h = [next(v for v in groups if q in v) for q in (i, j)]
        if g != h and len(g | h) <= 3:
            groups.remove(h)
            g.update(h)
            edges.append([i, j])
    return [sorted(g) for g in groups], edges, cov[np.triu_indices(n, 1)]


def scaled_calibration(hist: np.ndarray) -> tuple:
    p = hist / hist.sum(1, keepdims=True)
    groups, edges, cov = scaled_groups(hist)
    return (mc.columns(p, [[q] for q in range(len(hist).bit_length() - 1)]), mc.columns(p, groups), edges, cov,
            mc.walsh(mc.xor_law(p)[None])[0])


def detection(profile: str, trials: int, seed: int = 3) -> dict[str, Any]:
    """Wrong groupings over fresh registers, and how well real pairs separate from unrelated ones."""
    wrong = dict(fixed=0, scaled=0)
    real, unrelated = [], []
    with device_profile(profile):
        a, b = t.device(8)
        rng = np.random.default_rng(seed)
        for _ in range(trials):
            perm = rng.permutation(8).tolist()
            truth = [perm[:3], perm[3:6], perm[6:]]
            hist = mc.register([(g, t.channel(a[g], b[g], True)) for g in truth], 8, study.EPS / 4, rng)
            want = sorted(map(sorted, truth))
            wrong["fixed"] += sorted(mc.discover(hist / hist.sum(1, keepdims=True))[0]) != want
            wrong["scaled"] += sorted(scaled_groups(hist)[0]) != want
            cov, error = pair_statistics(hist)
            for i, j in combinations(range(8), 2):
                home = next(g for g in truth if i in g)
                if j not in home:
                    unrelated.append(cov[i, j] / error[i, j])
                elif abs(home.index(i) - home.index(j)) == 1:
                    real.append(cov[i, j] / error[i, j])
    return dict(trials=trials, wrong=wrong, weakest_real_pair_se=float(min(real)),
                strongest_unrelated_pair_se=float(max(unrelated)))


@contextmanager
def recorded(rule: str, out: list[dict[str, Any]], seed: int) -> Iterator[None]:
    """Use a detection rule and redraw the joint arm's endpoint DRAWS times per family."""
    original, calls, rng = study.evaluate_general, [0], np.random.default_rng([20261224, seed])

    def wrapped(est, w, masks, signs, loc, const, dirty, clean, counts, shift, root, exact, hist):
        ev = original(est, w, masks, signs, loc, const, dirty, clean, counts, shift, root, exact, hist)
        if calls[0] % len(study.ARMS) == ARM:
            draws = []
            for _ in range(DRAWS):
                h = np.array([rng.multinomial(int(c), p) for c, p in zip(counts, dirty, strict=True)])
                (r, d), _ = estimate(h, ev["tables"], const)
                draws.append(1000 * (shift + r / d - root))
            z = (np.array(draws) - ev["error"]) / np.sqrt(ev["shot"])
            out.append(dict(pop_error=ev["error"], cal=ev["cal"], shot_ratio=float(np.mean(z**2)),
                            coverage=float(np.mean(np.abs(draws) <= ev["half_width"])),
                            groups=sorted(sorted(g) for g, _ in est.blocks)))
        calls[0] += 1
        return ev

    rules = {"fixed": covariance.calibration, "scaled": scaled_calibration}
    with mock.patch.object(study, "evaluate_general", wrapped), \
            mock.patch.object(covariance, "calibration", rules[rule]):
        yield


def true_groups(family: int, n: int = 8) -> list[list[int]]:
    perm = np.random.default_rng([20261222, family + 80000]).permutation(n).tolist()
    return sorted(map(sorted, [perm[:3], perm[3:6], perm[6:]]))


def run(rule: str, profile: str, families: list[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with recorded(rule, out, families[0]):
        study.run_case("beh2_corr_q50", families, "combined", profile)
    for row, family in zip(out, families, strict=True):
        row["family"] = family
        row["groups_correct"] = row.pop("groups") == true_groups(family)
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    e, cal = np.array([r["pop_error"] for r in rows]), np.array([r["cal"] for r in rows])
    return dict(n=len(rows), wrong_groups=sum(not r["groups_correct"] for r in rows), bias=float(e.mean()),
                error_sd=float(e.std(ddof=1)), predicted_sd=float(np.sqrt(cal.mean())),
                shot_ratio=float(np.mean([r["shot_ratio"] for r in rows])),
                coverage=float(np.mean([r["coverage"] for r in rows])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detect", choices=("guadalupe", "boston"), help="detection only")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--rule", choices=("fixed", "scaled"), default="scaled")
    ap.add_argument("--profile", choices=("guadalupe", "boston"), default="boston")
    ap.add_argument("--start", type=int, default=4200)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.detect:
        result: Any = detection(args.detect, args.trials)
        print(args.detect, result)
    else:
        result = run(args.rule, args.profile, list(range(args.start, args.start + args.count)))
        print(args.rule, args.profile, args.start, summarize(result))
    if args.output:
        args.output.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
