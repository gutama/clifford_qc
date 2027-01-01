"""Merge rank_coupling_study.py cells into one record and compute the declared contrasts.

python -m benchmarks.summarize_rank_coupling PART.json ... --output benchmarks/rank_coupling_study.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.rank_coupling_study import ARMS, SCENARIOS, SCHEMA
from benchmarks.sccg_rp08_confirmatory import clopper_pearson_ci95

DRIFTED = tuple(s for s in SCENARIOS if s != "base")
RESAMPLES = 20000
LEVEL = 0.05 / 4  # Bonferroni over the four declared contrasts of a cohort
# name: (candidate, comparator, per-family quantity)
CONTRASTS = {
    "pilot": ("targeted/full", "uniform/full", "selection"),
    "rank": ("targeted/coupling", "targeted/full", "risk"),
    "fresh": ("fresh/coupling", "targeted/coupling", "risk"),
    "validation": ("fresh/coupling", "plugin/coupling", "square"),
}
DESCRIPTIVE = {
    "rank_selection": ("targeted/coupling", "targeted/full", "selection"),
    "overlap_selection": ("targeted/coupling", "targeted/overlap", "selection"),
    "combined": ("fresh/coupling", "uniform/full", "risk"),
    "fresh_full": ("fresh/full", "targeted/full", "risk"),
    "fresh_rank": ("fresh/coupling", "fresh/full", "risk"),
    "shared_validation": ("targeted/coupling", "plugin/coupling", "square"),
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(gzip.decompress(path.read_bytes()))


def compact(x: Any) -> Any:
    """Six significant digits for family rows; the selection trace stays in the raw parts."""
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items() if k != "log"}
    return float(f"{x:.6g}") if isinstance(x, float) else x


def value(arm: dict[str, Any], what: str) -> float:
    """Energies in mHa. `risk` averages over endpoint shot noise; `square` is one sampled error squared."""
    if what == "selection":
        return arm["selection"]
    return arm["mse"] if what == "risk" else arm["error"] ** 2


def contrast(rows: list, pair: tuple[str, str, str], scenarios: tuple[str, ...], level: float) -> dict[str, Any] | None:
    """Ratio of family means (scenarios averaged within a family) with a paired bootstrap interval.

    Families where either arm had no usable endpoint denominator are left out and counted in `dropped`.
    """
    a, b, what = pair
    used = [r["scenarios"] for r in rows if not any(r["scenarios"][s][k]["failed"] for s in scenarios for k in (a, b))]
    if len(used) < 2:
        return None
    x, y = (np.array([np.mean([value(sc[s][k], what) for s in scenarios]) for sc in used]) for k in (a, b))
    pick = np.random.default_rng(20270101).integers(len(x), size=(RESAMPLES, len(x)))
    lo, hi = np.quantile(x[pick].mean(1) / y[pick].mean(1), [level / 2, 1 - level / 2])
    return dict(ratio=float(x.mean() / y.mean()), low=float(lo), high=float(hi), level=1 - level,
                better=int((x < y).sum()), worse=int((x > y).sum()), families=len(x),
                dropped=len(rows) - len(x))


def arm_summary(rows: list, arm: str, scenario: str) -> dict[str, Any]:
    every = [r["scenarios"][scenario][arm] for r in rows]
    ok = [r for r in every if not r["failed"]]
    sel = np.array([r["selection"] for r in every])
    err = np.array([r["error"] for r in ok])
    hits = sum(abs(r["error"]) <= r["half"] for r in ok)
    out = dict(n=len(every), failed=len(every) - len(ok), rank=float(np.mean([r["rank"] for r in every])),
               selection_mean=float(sel.mean()), selection_median=float(np.median(sel)), selection_max=float(sel.max()),
               rmse=float(np.sqrt((err**2).mean())), bias=float(err.mean()), bias_se=float(err.std(ddof=1) / len(err)**0.5),
               width=float(np.mean([2 * r["half"] for r in ok])), hits_root=hits,
               coverage_root=hits / len(every), coverage_root_ci95=list(clopper_pearson_ci95(hits, len(every))),
               coverage_direction=sum(abs(r["own"]) <= r["half"] for r in ok) / len(every))
    if all("mse" in r for r in ok):
        out.update(risk_rmse=float(np.sqrt(np.mean([r["mse"] for r in ok]))),
                   shot_rms=float(np.sqrt(np.mean([r["shot"] for r in ok]))))
    return out


def summarize(rows: list) -> dict[str, Any]:
    return dict(
        arms={s: {a: arm_summary(rows, a, s) for a in ARMS} for s in SCENARIOS},
        declared={k: contrast(rows, v, DRIFTED, LEVEL) for k, v in CONTRASTS.items()},
        descriptive={k: contrast(rows, v, DRIFTED, 0.05) for k, v in DESCRIPTIVE.items()}
        | {f"base_{k}": contrast(rows, v, ("base",), 0.05) for k, v in CONTRASTS.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parts", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cells: dict[str, Any] = {}
    for path in args.parts:
        part = json.loads(path.read_text())
        assert part["schema"] == SCHEMA
        name = f"{part['case']}@{part['budget'] // 1_000_000}M"
        if name in cells:
            assert all(part[k] == cells[name][k] for k in ("settings", "words"))
            cells[name]["rows"] += part["rows"]
        else:
            cells[name] = part
    for cell in cells.values():
        fams = [r["family"] for r in cell["rows"]]
        assert len(set(fams)) == len(fams)
        cell["rows"] = sorted((compact(r) for r in cell["rows"]), key=lambda r: r["family"])
        cell["families"] = [min(fams), max(fams) + 1]
        cell["summary"] = summarize(cell["rows"])
    out = dict(schema=SCHEMA, evidence_role="exploratory_simulation", cells=dict(sorted(cells.items())))
    text = json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    args.output.write_bytes(gzip.compress(text.encode(), mtime=0))
    for name, cell in out["cells"].items():
        print(f"== {name} families {cell['families']}")
        for kind in ("declared", "descriptive"):
            for k, c in cell["summary"][kind].items():
                print(f"  {k:20s}", "failed arm" if c is None else
                      f"{c['ratio']:.3f} [{c['low']:.3f}, {c['high']:.3f}] better/worse {c['better']}/{c['worse']} dropped {c['dropped']}")
        for s, arms in cell["summary"]["arms"].items():
            print(" ", s)
            for k, a in arms.items():
                print(f"    {k:18s} rank {a['rank']:.2f} sel {a['selection_mean']:8.3f} (max {a['selection_max']:8.2f}) "
                      f"rmse {a['rmse']:8.3f} bias {a['bias']:8.3f}±{a['bias_se']:.3f} width {a['width']:8.2f} "
                      f"cov {a['coverage_root']:.2f}/{a['coverage_direction']:.2f} failed {a['failed']}")


if __name__ == "__main__":
    main()
