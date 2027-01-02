"""When should readout be recalibrated if its error rates never stop moving?

Follows rank_coupling_study.py, where drift was one step before the pilot. Here rates move through the
whole run. Time is the fraction of the shot budget spent, in order: 2.5% calibration, 12.5% pilot,
82.5% endpoint; a second 2.5% of calibration is placed by the arm. Everything else is shared: the
pilot, its direction, and the endpoint shots per setting, planned from the first calibration alone.

  before       at the start, pooled with the first half; weights and interval carry a 10% drift prior
  fresh        once, just before the endpoint
  fresh_prior  same data as fresh, with the 10% drift prior
  bracket      half just before and half just after the endpoint, pooled
  interleaved  in 16 equal parts, one before each endpoint segment, pooled
  interleaved_prior       same data as interleaved, with the 10% drift prior
  interleaved_sequential  same calibration, but settings are measured one after another in random order

Otherwise every setting's shots are spread evenly over the 16 endpoint segments.
See CONTINUOUS_DRIFT_STUDY.md. Simulation only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from benchmarks import rank_coupling_study as rc
from benchmarks.h2o_pooled_design import draw, estimate
from benchmarks.summarize_rank_coupling import compact, contrast, load
from benchmarks.sccg_rp08_confirmatory import clopper_pearson_ci95

SCHEMA = "continuous_drift_study.v1"
SEGMENTS = 16
START, ENDPOINT = 0.025, 0.15  # budget fractions at which the pilot and the endpoint begin
SCENARIOS = ("none", "walk", "ramp", "oscillation", "double_ramp", "double_jump")
DRIFTED = SCENARIOS[1:]
ARMS = {  # calibration timing, drift prior, settings measured sequentially
    "before": ("before", rc.DRIFT, False),
    "fresh": ("fresh", 0.0, False),
    "fresh_prior": ("fresh", rc.DRIFT, False),
    "bracket": ("bracket", 0.0, False),
    "interleaved": ("interleaved", 0.0, False),
    "interleaved_prior": ("interleaved", rc.DRIFT, False),
    "interleaved_sequential": ("interleaved", 0.0, True),
}
CONTRASTS = {
    "trust": ("fresh", "before", "risk"),  # recalibrate once and drop the drift prior
    "recalibrate": ("fresh_prior", "before", "risk"),  # recalibrate once and keep it
    "interleave": ("interleaved", "before", "risk"),
    "order": ("interleaved", "interleaved_sequential", "risk"),
}


class RatePath:
    """Multiplier of each readout rate (2 x n) at run time u in [0, 1]; 1 at u = 0."""

    def __init__(self, scenario: str, n: int, rng: np.random.Generator) -> None:
        self.scenario, self.n = scenario, n
        self.steps = rng.normal(scale=rc.DRIFT / np.sqrt(256), size=(256, 2, n))
        self.qubit = int(rng.integers(n))
        self.when = float(rng.uniform())
        self.phase = float(rng.uniform(0, 2 * np.pi))

    def __call__(self, u: float) -> np.ndarray:
        out = np.ones((2, self.n))
        if self.scenario == "walk":
            out += self.steps[: int(round(256 * u))].sum(0)
        elif self.scenario == "ramp":
            out += rc.DRIFT * u
        elif self.scenario == "oscillation":  # three periods over the run
            out += rc.DRIFT * (np.sin(6 * np.pi * u + self.phase) - np.sin(self.phase))
        elif self.scenario == "double_ramp":
            out[:, self.qubit] += u
        elif self.scenario == "double_jump":
            out[:, self.qubit] += u >= self.when
        return np.maximum(out, 0.0)


def channel_at(a: np.ndarray, b: np.ndarray, groups: list, path: RatePath, u: float) -> list:
    fa, fb = path(u)
    a1, b1 = np.clip(a * fa, 1e-6, 0.45), np.clip(b * fb, 1e-6, 0.45)
    return [(g, rc.t.channel(a1[g], b1[g], True)) for g in groups]


def in_segments(counts: np.ndarray, size: int, rng: np.random.Generator, sequential: bool) -> np.ndarray:
    """Shots per segment and setting (segments x settings); segments hold nearly equal shot totals."""
    if not sequential:
        base = counts // size
        extra = (np.arange(size)[:, None] + np.arange(len(counts))) % size < counts % size
        return base + extra
    order = rng.permutation(len(counts))
    stop = np.cumsum(counts[order])
    edge = np.linspace(0, stop[-1], size + 1).round().astype(np.int64)
    out = np.zeros((size, len(counts)), dtype=np.int64)
    for k in range(size):
        out[k, order] = np.maximum(np.minimum(stop, edge[k + 1]) - np.maximum(stop - counts[order], edge[k]), 0)
    return out


def measured(ideal: np.ndarray, plan: np.ndarray, channels: list, rng: np.random.Generator) -> tuple:
    """Pooled histogram and its expectation per shot when segment k sees channels[k]."""
    hist, mean = np.zeros(ideal.shape, dtype=np.int64), np.zeros(ideal.shape)
    for counts, ch in zip(plan, channels, strict=True):
        law = rc.mc.apply(ideal, ch)
        hist += draw(law, counts, rng)
        mean += counts[:, None] * law
    return hist, mean / plan.sum(0)[:, None]


def run_cell(d: rc.Design, budget: int, family: int) -> dict[str, Any]:
    n = d.n
    key = [20270102, rc.CASES.index(d.name), budget // 1_000_000, family]
    rng = np.random.default_rng(key)
    a0, b0 = rc.t.device(n)
    perm = rng.permutation(n).tolist()
    groups = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
    half, pilot_shots = budget // 40, budget // 8
    end_shots = budget - 2 * half - pilot_shots
    start = channel_at(a0, b0, groups, RatePath("none", n, rng), 0.0)
    first_cal = rc.register(start, n, half, rng)
    early = rc.register(start, n, half, rng)
    cal0 = rc.Calibration(first_cal)
    length = (1.0 - ENDPOINT) / SEGMENTS
    starts = ENDPOINT + length * np.arange(SEGMENTS)

    out: dict[str, Any] = {}
    for si, scenario in enumerate(SCENARIOS):
        path = RatePath(scenario, n, np.random.default_rng([*key, 9]))

        def at(u: float) -> list:
            return channel_at(a0, b0, groups, path, u)

        srng = np.random.default_rng([*key, si, 1])
        # Pilot: four segments, two per stage, settings spread over both segments of a stage.
        where = [at(START + (ENDPOINT - START) * (k + 0.5) / 4) for k in range(4)]
        c1 = rc.spread(pilot_shots // 2, d.groups)
        h1, _ = measured(d.ideal, in_segments(c1, 2, srng, False), where[:2], srng)
        g1 = rc.Gls(d, cal0, h1, rc.DRIFT)
        target = rc.coupling_targets(*rc.matrices(d, g1.words()), d, g1)
        c2 = g1.allocate(target, pilot_shots - int(h1.sum()), prior=h1.sum(1))
        h2, _ = measured(d.ideal, in_segments(c2, 2, srng, False), where[2:], srng)
        pilot = h1 + h2
        gls = rc.Gls(d, cal0, pilot, rc.DRIFT)
        words = rc.crossfit(gls, pilot, srng)
        pick = rc.direction(d, gls, "coupling", *rc.matrices(d, words))
        goal, const = d.bank.target(pick["v"], pick["energy"])
        counts = gls.allocate(goal[:, :1], end_shots)
        assert 2 * half + int(pilot.sum()) + int(counts.sum()) == budget

        channels = [at(u + length / 2) for u in starts]  # rates at each segment's middle
        ends = {seq: measured(d.ideal, in_segments(counts, SEGMENTS, srng, seq), channels, srng)
                for seq in (False, True)}
        parts = rc.spread(half, SEGMENTS)
        late = dict(
            before=first_cal + early,
            fresh=rc.register(at(ENDPOINT), n, half, srng),
            bracket=rc.register(at(ENDPOINT), n, half // 2, srng) + rc.register(at(1.0), n, half - half // 2, srng),
            interleaved=sum(rc.register(at(u), n, int(c), srng) for u, c in zip(starts, parts, strict=True)))
        cals = {k: rc.Calibration(v) for k, v in late.items()}
        arms: dict[str, Any] = {}
        for timing, prior in dict.fromkeys((t, p) for t, p, _ in ARMS.values()):  # one large fit alive at a time
            fit = rc.Gls(d, cals[timing], pilot, prior)
            fit.load(counts)
            w = fit.weights(goal)
            tables = fit.tables(w)
            for arm, (arm_timing, arm_prior, sequential) in ARMS.items():
                if (arm_timing, arm_prior) == (timing, prior):
                    arms[arm] = score(d, fit, w, tables, const, *ends[sequential], counts, pick)
            del fit, w, tables
        out[scenario] = arms
    return dict(family=family, scenarios=out)


def score(d: rc.Design, fit: rc.Gls, w: np.ndarray, tables: list, const: np.ndarray, hist: np.ndarray,
          law: np.ndarray, counts: np.ndarray, pick: dict[str, Any]) -> dict[str, Any]:
    (r0, d0), c0 = estimate(law, tables, const, population=True)
    (r, den), cov = estimate(hist, tables, const)
    if min(den, d0) <= rc.DEN_FLOOR:
        return dict(failed=True)
    base = 1e3 * (pick["energy"] - d.root)
    grad, g0 = np.array([1 / den, -r / den**2]), np.array([1 / d0, -r0 / d0**2])
    shared = float(np.sum((fit.jac.T @ (w @ grad)) ** 2))
    shot = float(grad @ cov.sum(2) @ grad)
    mean = base + 1e3 * r0 / d0
    true_shot = 1e6 * float(g0 @ (c0 / counts).sum(2) @ g0)
    error = base + 1e3 * r / den
    return dict(failed=False, error=error, half=1e3 * rc.Z95 * np.sqrt(shot + shared), mean=mean,
                shot=true_shot, mse=mean**2 + true_shot, selection=pick["selection"])


def summarize(rows: list) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for s in SCENARIOS:
        arms[s] = {}
        for a in ARMS:
            ok = [r["scenarios"][s][a] for r in rows if not r["scenarios"][s][a]["failed"]]
            hits = sum(abs(x["error"]) <= x["half"] for x in ok)
            arms[s][a] = dict(
                failed=len(rows) - len(ok), risk_rmse=float(np.sqrt(np.mean([x["mse"] for x in ok]))),
                rmse=float(np.sqrt(np.mean([x["error"] ** 2 for x in ok]))),
                offset_rms=float(np.sqrt(np.mean([x["mean"] ** 2 for x in ok]))),
                width=float(np.mean([2 * x["half"] for x in ok])), coverage=hits / len(rows),
                coverage_ci95=list(clopper_pearson_ci95(hits, len(rows))))
    return dict(arms=arms, declared={k: contrast(rows, v, DRIFTED, 0.05 / 4) for k, v in CONTRASTS.items()},
                by_scenario={s: {k: contrast(rows, v, (s,), 0.05) for k, v in CONTRASTS.items()} for s in SCENARIOS})


_DESIGN: dict[str, rc.Design] = {}


def _work(task: tuple[str, str, int, int, Path | None]) -> dict[str, Any]:
    case, cache, budget, family, folder = task
    saved = folder / f"{case}_{budget}_{family}.json" if folder else None
    if saved and saved.exists():
        return json.loads(saved.read_text())
    if case not in _DESIGN:
        _DESIGN[case] = rc.Design(case, Path(cache))
    row = compact(run_cell(_DESIGN[case], budget, family))
    if saved:
        saved.write_text(json.dumps(row))
    return row


def report(cells: dict[str, Any]) -> None:
    for name, cell in cells.items():
        s = cell["summary"]
        print("==", name, len(cell["rows"]))
        for label, block in [("declared", s["declared"]), *s["by_scenario"].items()]:
            print(f"  {label:12s}", "  ".join(f"{k} {c['ratio']:.3f} [{c['low']:.3f}, {c['high']:.3f}]" for k, c in block.items()))
        for sc, arms in s["arms"].items():
            print(f"  {sc:12s}", "  ".join(f"{k} {a['risk_rmse']:.2f} ({100 * a['coverage']:.0f}%)" for k, a in arms.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="+", required=True, metavar="CASE:BUDGET_M:START:COUNT")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--cache", type=Path, required=True, help="H2O circuit cache (created on first use)")
    ap.add_argument("--output", type=Path, required=True, help=".json.gz record; existing cells are kept")
    ap.add_argument("--checkpoint", type=Path, help="folder for finished families, so a stopped run can resume")
    args = ap.parse_args()
    if args.checkpoint:
        args.checkpoint.mkdir(parents=True, exist_ok=True)
    for spec in args.cells:
        case, millions, start, count = spec.split(":")
        began = time.monotonic()
        d = _DESIGN[case] = rc.Design(case, args.cache)
        budget = int(millions) * 1_000_000
        tasks = [(case, str(args.cache), budget, int(start) + i, args.checkpoint) for i in range(int(count))]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(_work, tasks))
        record = load(args.output) if args.output.exists() else dict(schema=SCHEMA, cells={})
        assert record["schema"] == SCHEMA
        cell = dict(case=case, budget=budget, root=d.root, rows=rows, summary=summarize(rows))
        record["cells"][f"{case}@{millions}M"] = cell
        text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        args.output.write_bytes(gzip.compress(text.encode(), mtime=0))
        report({f"{case}@{millions}M": cell})
        print(round(time.monotonic() - began, 1), "s", flush=True)


if __name__ == "__main__":
    main()
