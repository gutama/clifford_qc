"""Audit the ordinary sequence and recompute family-level comparisons."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_finite_shot_validation import numeric_equal
from benchmarks.check_h2o_pooled_contrast import close, exact, exact_bank, git
from benchmarks.check_sector_pilot import SIZES, calibration, encoded
from benchmarks.h2o_endpoint_variance import seed
from benchmarks.h2o_pooled_design import DATA, DECL
from benchmarks.run_diagonal_budget import site
from benchmarks.run_ordinary_confirmation import BUDGETS, PROTOCOL, decision, loss
from benchmarks.run_ordinary_followup import CENSUS, CONFIRM, identify, paired_calibration
from benchmarks.sector_pilot import SYSTEMS, lih

BASE = "c6aaa4188f94c3a0531fdb1ef130fa50681869c7"
FOLLOW = "1e6d1494babc783e3b814000132c6d4d8f33c654"
REPAIR = "11414eb578cc404d127e3b18206c2c8557e8f7b8"
LABELS = {1: ("large", "small"), 2: ("ordinary", "ordinary_census", "guard", "guard_census"),
          3: ("raw", "conventional", "repeated", "relaxed"), 4: ("ordinary", "blend", "model")}
PAIRS = {2: (("guard_census", "ordinary_census"), ("guard", "ordinary"),
             ("ordinary_census", "ordinary"), ("guard_census", "guard")),
         3: (("repeated", "raw"), ("repeated", "conventional"), ("relaxed", "raw")),
         4: (("blend", "ordinary"), ("model", "ordinary"))}


def provenance():
    commits = [BASE, PROTOCOL, CONFIRM, FOLLOW, REPAIR]
    for parent, child in zip(commits, commits[1:]):
        assert git("rev-parse", child+"^").decode().strip() == parent
    for sha, path in ((PROTOCOL, "docs/restart/ORDINARY_SEQUENCE_PROTOCOL.md"),
                      (CONFIRM, "benchmarks/run_ordinary_confirmation.py"),
                      (FOLLOW, "docs/restart/ORDINARY_FOLLOWUP_DESIGN.md"),
                      (REPAIR, "docs/restart/ORDINARY_STREAM_CORRECTION.md"),
                      (REPAIR, "benchmarks/run_ordinary_followup.py")):
        assert (ROOT/path).read_bytes() == git("show", f"{sha}:{path}")
    return dict(protocol=PROTOCOL, confirmation=CONFIRM, followup=FOLLOW, repair=REPAIR)


def hashes(*values):
    assert all(len(bytes.fromhex(x)) == 32 for x in values)


def verify_fit(arm, stage, shift, total, pi=None):
    cert = arm["cert"]
    assert 0 <= cert["matrix"] < 1e-8 and len(cert["steps"]) == 3
    for count, weight, defect, shots, minimum in cert["steps"]:
        hashes(count, weight)
        assert 0 <= defect < 1e-8 and shots == total and minimum >= 2
    if stage > 1:
        hashes(arm["counts"])
        assert arm["total"] == total-(CENSUS if pi is not None else 0)
        if pi is None:
            assert arm["counts"] == cert["steps"][-1][0]
    assert len(arm["observations"]) == 3
    for obs in arm["observations"]:
        hashes(obs["hist"])
        assert 0 <= obs["oracle"] < 1e-8 and obs["variance"] > 0 and obs["shot"] > 0
        if stage != 3:
            assert obs["cal"] >= 0
        r, d = obs["mean"]
        assert d > .05
        close(obs["estimate"], shift+r/d)
        if stage > 1:
            if pi is not None:
                r, d = np.array([r, d])-pi @ np.array(arm["diag"])[1:]
            assert d > .05
            close(obs["corrected"], shift+r/d)
        if stage == 2:
            assert obs["total_variance"] > 0
            if pi is None:
                close(obs["total_variance"], obs["shot"]+obs["cal"])


def corrections(row, stage, level, i, k, n):
    rng = np.random.default_rng(seed(i, 400+level))
    f = (.001, .01)[level]
    c = row["census"]
    if stage == 2:
        prob = np.zeros(n+1)
        prob[site(n, k)], prob[-1] = f, 1-f
        sample = rng.multinomial(CENSUS, prob)[:-1]
        assert c == dict(toggles=sample.tolist())
        return {key: sample/CENSUS for key in ("ordinary_census", "guard_census")}
    if stage == 3:
        m = n-4
        assert c == paired_calibration(n, m, f/m, rng)
        _, _, _, naive, separate = identify(c)
        return dict(conventional=naive, repeated=separate, relaxed=identify(c, True)[4])
    assert c == {}
    return {}


def verify(row, name, stage, k, level, bank, pilot, seen, original=False):
    s, h, root = bank[:3]
    n = SIZES[name][0]
    b = SYSTEMS.index(name)
    i = 56+32*b+k if stage == 1 else 152+24*(stage-2)+8*b+k
    info = row["info"].copy()
    close(info.pop("root"), root)
    expected = dict(name=name, family=i, level=level)
    if stage == 1:
        expected.update(site=site(n, k % 8), commit=CONFIRM)
        calibration(dict(family=i, calibration=row["calibration"]), n)
    else:
        expected.update(stage=stage, pilot=pilot, commit=REPAIR if stage == 3 and not original else FOLLOW)
    assert info == expected and "failure" not in row
    budgets = BUDGETS if stage == 1 else (pilot,)
    assert len(row["halves"]) == 2
    for half in row["halves"]:
        for (first, counts, last, size), budget in zip(half, budgets, strict=True):
            hashes(first, counts, last)
            assert size == budget//4
    fits = row["fits"] if stage == 1 else [row]
    for fit, budget in zip(fits, budgets, strict=True):
        hashes(fit["pooled"])
        assert fit["pooled"] not in seen
        seen.add(fit["pooled"])
        close(fit["ideal"], exact(fit["vector"], s, h))
        assert fit["ideal"] >= root-1e-9
        total = 16000000-400000-60000*n-budget
        if stage == 1:
            assert fit["pilot"] == budget
            if level == 0:
                close(fit["effective"], fit["ideal"])
            verify_fit(fit, stage, fit["shift"], total)
            continue
        arms = row["arms"]
        assert set(arms) == set(LABELS[stage])
        pi = corrections(row, stage, level, i, k, n)
        for key, arm in arms.items():
            diag = np.array(arm["diag"])
            assert diag.shape == (n+1, 2) and np.isfinite(diag).all()
            close(fit["ideal"], fit["shift"]+diag[0, 0]/diag[0, 1])
            verify_fit(arm, stage, fit["shift"], total, pi.get(key))
            if key in pi:
                control = arms["raw" if stage == 3 else key.removesuffix("_census")]
                assert arm["cert"] == control["cert"] and arm["diag"] == control["diag"]
                if stage == 3:
                    other = arms["conventional"]
                    assert arm["counts"] == other["counts"]
                    assert [o["hist"] for o in arm["observations"]] == [o["hist"] for o in other["observations"]]


def compare(x, y, ratios=None):
    wins = int(np.sum(x < y))
    passed = wins >= 6 and x.mean() < y.mean()
    if ratios is not None:
        passed = passed and np.all(ratios <= .90)
    return dict(wins=wins, ratio=float(x.mean()/y.mean()), passed=bool(passed))


def metrics(rows, stage, level):
    root = np.array([r["info"]["root"] for r in rows])
    arms, losses, variance = {}, {}, {}
    for j, key in enumerate(LABELS[stage]):
        fits = [r["fits"][j] if stage == 1 else r["arms"][key] for r in rows]

        def values(field):
            return np.array([[o[field] for o in fit["observations"]] for fit in fits])

        error = (values("estimate" if stage == 1 else "corrected")-root[:, None])*1000
        realized = np.mean(error**2, axis=1)
        losses[key] = (np.array([loss(fit, e) for fit, e in zip(fits, root, strict=True)])
                       if stage in (1, 4) else realized)
        variance[key] = values("variance")*1e6
        data = dict(hits=(np.abs(error) <= 1.6).sum(0).tolist(),
                    rmse=float(np.sqrt(realized.mean())), mean_loss=float(losses[key].mean()),
                    bias=float(error.mean()), shot_se=np.median(np.sqrt(variance[key]), axis=0).tolist())
        if stage != 3:
            data["cal_se"] = np.median(np.sqrt(values("cal"))*1000, axis=0).tolist()
        if stage == 2:
            data["total_var"] = np.median(values("total_variance")*1e6, axis=0).tolist()
        if stage == 3 and key != "raw":
            rates = np.array([identify(r["census"], key == "relaxed")[3 if key == "conventional" else 4].sum()
                              for r in rows])
            delta = rates-(.001, .01)[level]
            data.update(loss_rate=float(rates.mean()), rate_bias=float(delta.mean()),
                        rate_mae=float(np.abs(delta).mean()))
        arms[key] = data
    tests = {}
    for candidate, control in PAIRS.get(stage, ()):
        ratios = np.median(variance[candidate]/variance[control], axis=0) if stage == 4 else None
        test = compare(losses[candidate], losses[control], ratios)
        if stage == 4:
            test["variance_ratio"] = ratios.tolist()
        tests[candidate+"_vs_"+control] = test
    return dict(arms=arms, tests=tests)


def audit(name, groups):
    bank = (lih()[1] if name == "lih" else exact_bank(DECL if name == "water" else
            dict(DECL, system=dict(DECL["system"], id="h4_stretched"))))
    seen = set()
    result = {}
    pilot = None
    original = groups["original"]
    groups = {k: v for k, v in groups.items() if k != "original"}
    assert set(groups) == ({"1", "2", "3", "4"} if name == "water" else {"1", "2", "3"})
    for stage in range(1, len(groups)+1):
        levels = groups[str(stage)]
        assert len(levels) == 2
        for level, rows in enumerate(levels):
            assert len(rows) == (32 if stage == 1 else 8)
            for k, row in enumerate(rows):
                verify(row, name, stage, k, level, bank, pilot, seen)
        result[str(stage)] = [metrics(rows, stage, l) for l, rows in enumerate(levels)]
        if stage == 1:
            result["decision"] = decision(levels)
            pilot = result["decision"]["pilot"]
    assert len(original) == 2
    paired = set()
    for level, rows in enumerate(original):
        assert len(rows) == 8
        for k, row in enumerate(rows):
            verify(row, name, 3, k, level, bank, pilot, paired, original=True)
            replay = groups["3"][level][k]
            for field in ("census", "pooled", "halves", "vector", "shift", "ideal"):
                assert row[field] == replay[field]
    result["original"] = [metrics(rows, 3, level) for level, rows in enumerate(original)]
    result["guard"] = all(x["tests"]["guard_census_vs_ordinary_census"]["passed"] for x in result["2"])
    for stage in ("3", "original"):
        result["repeated" if stage == "3" else "original_repeated"] = all(
            x["tests"]["repeated_vs_"+control]["passed"] for x in result[stage]
            for control in ("raw", "conventional"))
    if name == "water":
        for key in ("blend", "model"):
            result[key] = all(level["tests"][key+"_vs_ordinary"]["passed"] for level in result["4"])
    return result


def check(name, dest=DATA, assemble=None, repair=None):
    assert __debug__
    path = dest/f"ordinary_sequence_{name}.json.gz"
    source = provenance()
    if assemble:
        groups = {}
        for stage in range(1, 5 if name == "water" else 4):
            prefix = "confirm" if stage == 1 else f"stage{stage}"
            groups[str(stage)] = [[json.loads((assemble/f"{prefix}_{name}_{k}_{l}.json").read_bytes())
                                   for k in range(32 if stage == 1 else 8)] for l in range(2)]
        groups["original"] = groups["3"]
        groups["3"] = [[json.loads((repair/f"stage3_{name}_{k}_{l}.json").read_bytes())
                        for k in range(8)] for l in range(2)]
    else:
        record = json.loads(gzip.decompress(path.read_bytes()))
        groups = record["groups"]
    summary = audit(name, groups)
    expected = dict(schema="clifford_qc.ordinary_sequence.v1", name=name, source=source,
                    digest=hashlib.sha256(encoded(groups)).hexdigest(), groups=groups, summary=summary)
    if assemble:
        dest.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(encoded(expected), mtime=0))
    else:
        assert numeric_equal(expected, record)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", type=Path)
    parser.add_argument("--repair", type=Path)
    parser.add_argument("--dest", type=Path, default=DATA)
    parser.add_argument("--system", choices=SYSTEMS)
    args = parser.parse_args()
    if bool(args.assemble) != bool(args.repair):
        parser.error("supply --assemble and --repair together")
    for name in ([args.system] if args.system else SYSTEMS):
        summary = check(name, args.dest, args.assemble, args.repair)
        print(name, json.dumps({k: v for k, v in summary.items() if not k.isdigit() and k != "original"}))
