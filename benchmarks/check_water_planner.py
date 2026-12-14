"""Verify receipts and recompute the paired water planning decisions."""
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
from benchmarks.check_h2o_gate_mitigation import check_observation
from benchmarks.check_h2o_pooled_contrast import close, counts, exact, exact_bank, git
from benchmarks.check_sector_pilot import encoded
from benchmarks.h2o_endpoint_variance import pattern, seed
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL, digest
from benchmarks.run_ordinary_followup import prepare_losses, probes
from benchmarks.run_sampled_ratio import JointShotSimulator
from benchmarks.run_water_planner import ARMS, CASES, PILOT, PROTOCOL
from benchmarks.sector_pilot import prepare

BASE = "95282368fc8885b9cf67c4c437c4bd2ff5a17b04"
PRODUCER = "5af9faa64c734e9cfbfa3824a307d03d6b3802d0"
SCHEMA = "clifford_qc.water_planner.v1"
ENDPOINT = 11080000


def provenance():
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    for commit, file in ((PROTOCOL, "docs/restart/WATER_PLANNER_PROTOCOL.md"),
                         (PRODUCER, "benchmarks/run_water_planner.py")):
        assert (ROOT/file).read_bytes() == git("show", f"{commit}:{file}")
    return dict(protocol=PROTOCOL, producer=PRODUCER, base=BASE,
                tree=git("rev-parse", PRODUCER+"^{tree}").decode().strip())


def hashes(*values):
    assert all(len(bytes.fromhex(x)) == 32 for x in values)


def calibration(row, i, rate):
    # Replay the shared assignment preparation and the two independent gate epochs.
    rng = np.random.default_rng(seed(i, 1))
    zero = rng.binomial(160000, ALPHA[:10])
    losses = rng.multinomial(160000, [rate]*10+[1-10*rate])[:-1]
    one = rng.binomial(losses, 1-ALPHA[:10])+rng.binomial(160000-losses, BETA[:10])
    assert row["assignment"] == [zero.tolist(), one.tolist()]
    p = np.r_[zero, one]/160000
    rates = pattern(i, 10)
    assert row["early"] == probes(i, 5, rates, rate)[[0, 10]].tolist()
    result = []
    for j, (drift, e) in enumerate(zip(DRIFT, row["refresh"], strict=True), 1):
        assert e == probes(i, j, rates*drift, rate).tolist()
        g = np.array(e).ravel()/20000
        result.append(np.r_[p*(1-p)/160000, g*(1-g)/20000])
    return result


def verify(row, case, i, bank):
    info = row["info"].copy()
    root = info.pop("root")
    close(root, bank[2])
    assert info == dict(case=case, family=i, commit=PRODUCER)
    assert "failure" not in row, "unresolved record blocks confirmation"
    total, rate = CASES[case]
    verify_measurements(row, bank, total, calibration(row, i, rate), "oracle_error")


def verify_measurements(row, bank, total, variances, oracle_key):
    """Check the common 3.92M pilot and both fitted 11.08M endpoint receipts."""
    root = row["info"]["root"]
    close(row["ideal"], exact(row["vector"], *bank[:2]))
    assert row["ideal"] >= root-1e-9
    assert len(row["halves"]) == 2
    for (stage,) in row["halves"]:
        first, alloc, second, size = stage
        hashes(first, alloc, second)
        assert size == PILOT//4 == 980000
    assert set(row["arms"]) == set(ARMS)
    assert 320000+80000+600000+PILOT+ENDPOINT == 16000000
    for arm in row["arms"].values():
        cert = arm["cert"]
        assert 0 <= cert["matrix"] < 1e-8 and len(cert["steps"]) == 3
        for allocation, weights, defect, shots, minimum in cert["steps"]:
            hashes(allocation, weights)
            assert 0 <= defect < 1e-8 and shots == ENDPOINT and minimum >= 2
        counts(arm["counts"], ENDPOINT)
        assert cert["steps"][-1][0] == digest(np.asarray(arm["counts"], dtype=np.int64))
        assert cert["steps"][-1][-1] == min(arm["counts"])
        hashes(arm["inputs"])
        diagonal = np.asarray(arm["diagonal"])
        assert diagonal.shape == (11, 2) and np.isfinite(diagonal).all()
        close(row["ideal"], row["shift"]+diagonal[0, 0]/diagonal[0, 1])
        r, d = (1-total)*diagonal[0]+total*diagonal[1:7].mean(0)
        assert d > .05
        close(arm["effective"], row["shift"]+r/d)
        for obs, var in zip(arm["observations"], variances, strict=True):
            hashes(obs["hist"])
            assert 0 <= obs[oracle_key] < 1e-8 and obs["estimate"] is not None
            check_observation(obs, row["shift"], var)
            check_observation(obs["population"], row["shift"])
            assert obs["population"]["delta_var"] > 0 and obs["calibration_var"] >= 0
    assert row["arms"]["model"]["inputs"] != row["arms"]["empirical"]["inputs"]


def dense_check(work):
    """Rebuild all six one-electron losses with direct statevector gates."""
    bank = prepare("water", work)
    hf = bank.b["record"]["hf_index"]
    assert hf == 0b1111110000
    direct = .999*bank.probs
    for q in range(6):
        state = np.zeros(1024, complex)
        state[hf ^ (1 << (9-q))] = 1.
        simulator = JointShotSimulator(state, 10)
        for j, setting in enumerate(bank.b["settings"]):
            direct[j] += (.001/6)*simulator.probabilities(setting)
    mixed = prepare_losses(bank, np.r_[np.full(6, .001/6), np.zeros(4)])
    error = float(np.max(np.abs(mixed.probs-direct)))
    assert error < 1e-12
    return len(direct), error


def decisions(empirical, model, variance_ratio, hits):
    """Resample whole paired families. The three drift channels stay together."""
    x, y = np.asarray(empirical), np.asarray(model)
    assert x.shape == y.shape == (32,) and np.all(x > 0) and np.all(y > 0)
    ratio = float(y.mean()/x.mean())
    indices = np.random.default_rng(22132).integers(32, size=(20000, 32))
    boot = y[indices].mean(1)/x[indices].mean(1)
    interval = np.quantile(boot, [.025, .975]).tolist()
    wins = int((y < x).sum())
    assert len(variance_ratio) == len(hits) == 3
    precision = ratio < 1 and wins >= 24 and interval[1] < 1 and max(variance_ratio) <= .90
    accuracy = min(hits) >= 24
    return dict(wins=wins, loss_ratio=ratio, interval=interval,
                precision=bool(precision), accuracy=bool(accuracy), passed=bool(precision and accuracy))


def arm_metrics(rows, key):
    """All error metrics are in mHa or mHa squared. Offsets include calibration."""
    roots = np.array([r["info"]["root"] for r in rows])[:, None]
    obs = [r["arms"][key]["observations"] for r in rows]

    def values(field, population=False):
        return np.array([[(o["population"] if population else o)[field] for o in family] for family in obs])

    variance = values("delta_var", True)*1e6
    offset = (values("estimate", True)-roots)*1000
    err = (values("estimate")-roots)*1000
    hit = np.abs(err) <= 1.6
    shot = variance.mean(1)
    squared = (offset**2).mean(1)
    loss = shot+squared
    assert err.shape == variance.shape == (32, 3) and np.isfinite(loss).all()
    data = dict(hits=hit.sum(0).tolist(), rmse=float(np.sqrt(np.mean(err**2))),
                bias=float(err.mean()), mean_loss=float(loss.mean()),
                channel_rmse=np.sqrt(np.mean(err**2, axis=0)).tolist(),
                channel_bias=err.mean(0).tolist(),
                shot_se=np.median(np.sqrt(variance), axis=0).tolist(),
                calibration_se=np.median(np.sqrt(values("calibration_var"))*1000, axis=0).tolist(),
                family_shot_variance=shot.tolist(), family_squared_offset=squared.tolist(),
                family_loss=loss.tolist())
    return data, variance, hit, loss


def summarize(rows):
    emp, v, h, x = arm_metrics(rows, "empirical")
    model, w, k, y = arm_metrics(rows, "model")
    ratios = np.median(w/v, axis=0).tolist()
    result = decisions(x, y, ratios, model["hits"])
    return dict(empirical=emp, model=model, variance_ratio=ratios, decision=result,
                gains=(k & ~h).sum(0).tolist(), losses=(h & ~k).sum(0).tolist())


def audit(rows, case, bank):
    assert len(rows) == 32
    for i, row in enumerate(rows, 208):
        verify(row, case, i, bank)
    assert len({row["arms"]["empirical"]["inputs"] for row in rows}) == 32
    assert len({obs["hist"] for row in rows for arm in row["arms"].values()
                for obs in arm["observations"]}) == 32*2*3
    return summarize(rows)


def check(dest=DATA, assemble=None):
    assert __debug__
    source = provenance()
    bank = exact_bank(DECL)
    records = {}
    for case in CASES:
        path = dest/f"water_planner_{case}.json.gz"
        if assemble:
            rows = [json.loads((assemble/f"water_{i}_{case}.json").read_bytes()) for i in range(208, 240)]
        else:
            record = json.loads(gzip.decompress(path.read_bytes()))
            rows = record["rows"]
        summary = audit(rows, case, bank)
        expected = dict(schema=SCHEMA, case=case, source=source, sha256=hashlib.sha256(encoded(rows)).hexdigest(),
                        rows=rows, summary=summary)
        if not assemble:
            assert numeric_equal(expected, record)
        records[case] = expected
    for clean, shared, stress in zip(*(records[c]["rows"] for c in CASES), strict=True):
        assert clean["assignment"][0] == shared["assignment"][0] == stress["assignment"][0]
        for j in range(2):
            # Same HF under shared and mismatched calibration, before adaptive allocation.
            assert shared["halves"][j][0][0] == stress["halves"][j][0][0]
    if assemble:
        dest.mkdir(parents=True, exist_ok=True)
        for case, result in records.items():
            path = dest/f"water_planner_{case}.json.gz"
            path.write_bytes(gzip.compress(encoded(result), mtime=0))
    return {k: v["summary"] for k, v in records.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DATA)
    parser.add_argument("--assemble", type=Path)
    parser.add_argument("--statevectors", type=Path, metavar="WORK")
    args = parser.parse_args()
    summaries = check(args.dest, args.assemble)
    if args.statevectors:
        print("direct setting count and maximum probability error", dense_check(args.statevectors))
    for case, summary in summaries.items():
        print(case, summary["decision"], summary["variance_ratio"], summary["model"]["hits"])
    print("confirmed across cases", all(s["decision"]["passed"] for s in summaries.values()))
