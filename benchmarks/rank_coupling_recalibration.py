"""Post hoc control for RANK_COUPLING_STUDY.md: is it the fresh shots or the fresh calibration?

Replays declared families and adds `plugin/fresh`: no endpoint, every shot after calibration goes to
the pilot, and the pilot is analysed with the post-drift half of the calibration. It spends the same
total and sees the same registers and first-stage shots as the `fresh/*` arms. Not declared in advance.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import rank_coupling_study as rc
from benchmarks.summarize_rank_coupling import DRIFTED, contrast, load


def cell(d: rc.Design, budget: int, family: int) -> dict[str, Any]:
    n = d.n
    key = [20270101, rc.CASES.index(d.name), budget // 1_000_000, family]
    rng = np.random.default_rng(key)
    a0, b0 = rc.t.device(n)
    perm = rng.permutation(n).tolist()
    groups = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
    before = [(g, rc.t.channel(a0[g], b0[g], True)) for g in groups]
    cal_shots, pilot_shots = budget // 20, budget // 8
    split = rc.Calibration(rc.register(before, n, cal_shots // 2, rng))
    out = {}
    for si, label in enumerate(rc.SCENARIOS):
        seed = int(np.random.SeedSequence(key).generate_state(1)[0])
        after = rc.apply_readout_drift(a0, b0, before, label.split("/")[-1], seed)[2]
        law = rc.mc.apply(d.ideal, after)
        srng = np.random.default_rng([*key, si, 1])
        first = rc.draw(law, rc.spread(pilot_shots // 2, d.groups), srng)
        fresh = rc.Calibration(rc.register(after, n, cal_shots - cal_shots // 2, srng))
        g1 = rc.Gls(d, split, first, rc.DRIFT)
        target = rc.coupling_targets(*rc.matrices(d, g1.words()), d, g1)
        counts = g1.allocate(target, budget - cal_shots - int(first.sum()), prior=first.sum(1))
        hist = first + rc.draw(law, counts, np.random.default_rng([*key, si, 2]))
        gls = rc.Gls(d, fresh, hist, 0.0)
        cut = np.random.default_rng([*key, si, 4])
        half = np.array([cut.multivariate_hypergeometric(x, int(x.sum()) // 2, method="marginals") for x in hist])
        a, b = (rc.Gls(d, fresh, x, 0.0) for x in (half, hist - half))
        pick = rc.direction(d, gls, "full", *rc.matrices(d, 0.5 * (a.words(b.y) + b.words(a.y))))
        res = rc.plugin(d, gls, pick)
        res.update(rank=pick["rank"], selection=pick["selection"], half=float(res["half"]))
        assert cal_shots + int(hist.sum()) == budget
        out[label] = res
    return dict(family=family, scenarios=out)


_DESIGN: dict[str, rc.Design] = {}


def _work(task: tuple[str, str, int, int]) -> dict[str, Any]:
    case, cache, budget, family = task
    if case not in _DESIGN:
        _DESIGN[case] = rc.Design(case, Path(cache))
    return cell(_DESIGN[case], budget, family)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", type=Path, default=Path(__file__).with_name("rank_coupling_study.json.gz"))
    ap.add_argument("--cells", nargs="+", required=True, help="cells of the record, e.g. beh2_q20@16M")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    record = load(args.record)["cells"]
    cells = {}
    for name in args.cells:
        base = record[name]
        _DESIGN[base["case"]] = rc.Design(base["case"], args.cache)
        tasks = [(base["case"], str(args.cache), base["budget"], r["family"]) for r in base["rows"]]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(_work, tasks))
        joined = [dict(family=r["family"], scenarios={s: {**r["scenarios"][s], "plugin/fresh": x["scenarios"][s]}
                                                     for s in rc.SCENARIOS})
                  for r, x in zip(base["rows"], rows, strict=True)]
        pairs = {"endpoint given fresh calibration": ("fresh/full", "plugin/fresh", "square"),
                 "fresh calibration without endpoint": ("plugin/fresh", "plugin/full", "square"),
                 "fresh calibration with endpoint": ("fresh/full", "targeted/full", "square")}
        ratios = {k: contrast(joined, v, DRIFTED, 0.05) for k, v in pairs.items()}
        stats = {}
        for s in rc.SCENARIOS:
            e = np.array([r["scenarios"][s]["error"] for r in rows])
            h = np.array([r["scenarios"][s]["half"] for r in rows])
            stats[s] = dict(rmse=float(np.sqrt((e**2).mean())), bias=float(e.mean()), width=float(2 * h.mean()),
                            coverage=float((np.abs(e) <= h).mean()))
        cells[name] = dict(ratios=ratios, scenarios=stats, rows=rows)
        print(name, json.dumps(dict(ratios=ratios, scenarios=stats), indent=1))
    args.output.write_text(json.dumps(dict(schema="rank_coupling_recalibration.v1", evidence_role="post_hoc",
                                           cells=cells), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
