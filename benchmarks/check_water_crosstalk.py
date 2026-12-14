"""Verify the crossed channel experiment and reproduce paired decisions."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_finite_shot_validation import numeric_equal
from benchmarks.check_h2o_gate_mitigation import check_observation
from benchmarks.check_h2o_pooled_contrast import close, exact_bank, git
from benchmarks.check_sector_pilot import encoded
from benchmarks.check_water_planner import hashes, summarize, verify_measurements
from benchmarks.h2o_endpoint_variance import pattern, seed
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL
from benchmarks.run_ordinary_followup import probes
from benchmarks.run_sampled_ratio import JointShotSimulator
from benchmarks.run_water_crosstalk import ARMS, CASES, EXCESS, PROTOCOL, RATE, SPECTATOR, readout, spectator_masks
from benchmarks.sector_pilot import prepare

BASE = "d805afe4f913ebc77830dc12b2e4678671f24013"
PRODUCER = "acbcb0ba07cb0a92dcf65a8296c020663b85e34e"
SCHEMA = "clifford_qc.water_crosstalk.v1"
BITS = (np.arange(1024)[:, None] >> np.arange(9, -1, -1)) & 1


def provenance():
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    for commit, file in ((PROTOCOL, "docs/restart/WATER_CROSSTALK_PROTOCOL.md"),
                         (PRODUCER, "benchmarks/run_water_crosstalk.py")):
        assert (ROOT/file).read_bytes() == git("show", f"{commit}:{file}")
    assert (RATE, EXCESS, SPECTATOR) == (.001/6, .002, .001)
    assert CASES == ("control", "readout", "gate", "both")
    return dict(protocol=PROTOCOL, producer=PRODUCER, base=BASE,
                tree=git("rev-parse", PRODUCER+"^{tree}").decode().strip())


def register_law(bits, excess):
    """Enumerate each reported register by conditioning on the true bits."""
    flips = BITS != bits
    rates = np.where(bits, BETA, ALPHA)
    independent = np.where(flips, rates, 1-rates)
    same = flips[:, ::2] == flips[:, 1::2]
    return np.prod(independent[:, ::2]*independent[:, 1::2]+np.where(same, excess, -excess), axis=1)


def calibration_law(excess):
    zero = register_law(BITS[0], excess)
    one = (1-10*RATE)*register_law(BITS[-1], excess)
    for q in range(10):
        one += RATE*register_law(BITS[1023 ^ (1 << q)], excess)
    law = np.stack([zero, one])
    close(law.sum(1), 1.)
    return law/law.sum(1)[:, None]


def calibration(row, i, law):
    rng = np.random.default_rng(seed(i, 1))
    hist = np.stack([rng.multinomial(160000, p) for p in law])
    assert hist.tolist() == row["assignment_hist"]
    errors = np.stack([hist[0] @ BITS, hist[1] @ (1-BITS)])
    assert errors.tolist() == row["assignment"]
    p = errors.ravel()/160000
    rates = pattern(i, 10)
    assert row["early"] == probes(i, 5, rates, RATE)[[0, 10]].tolist()
    variances = []
    for j, (drift, e) in enumerate(zip(DRIFT, row["refresh"], strict=True), 1):
        assert e == probes(i, j, rates*drift, RATE).tolist()
        g = np.array(e).ravel()/20000
        variances.append(np.r_[p*(1-p)/160000, g*(1-g)/20000])
    return variances


def verify(row, case, i, bank, law):
    info = row["info"].copy()
    close(info.pop("root"), bank[2])
    assert info == dict(case=case, family=i, commit=PRODUCER)
    assert "failure" not in row, "unresolved estimate counts as a miss and blocks confirmation"
    assert len(set(row["distributions"])) == 3
    hashes(*row["distributions"])
    verify_measurements(row, bank, .001, calibration(row, i, law), "control_oracle_error")
    for arm in row["arms"].values():
        for o in arm["observations"]:
            check_observation(o["counterfactual"], row["shift"])
            if case == "control":
                assert numeric_equal(o["counterfactual"], o["population"])


def direct_check(work):
    """Insert X = H S S H on each spectator and compare full output probabilities."""
    bank = prepare("water", work)
    state = np.zeros(1024, complex)
    state[bank.b["record"]["hf_index"]] = 1.
    count = active = 0
    largest = 0.
    for ideal, setting in zip(bank.probs, bank.b["settings"], strict=True):
        gates = list(setting.clifford.gates)
        positions = [i for i, (name, _) in enumerate(gates) if name == "CZ"]
        for k, mask in zip(positions, spectator_masks(gates, 10), strict=True):
            q = (min(gates[k][1])+2) % 10
            inserted = [(name, (q,)) for name in ("H", "S", "S", "H")]
            circuit = SimpleNamespace(identity="forced", gates=gates[:k+1]+inserted+gates[k+1:])
            actual = JointShotSimulator(state, 10).probabilities(SimpleNamespace(clifford=circuit))
            largest = max(largest, float(np.max(np.abs(actual-ideal[np.arange(1024) ^ mask]))))
            count += 1
            active += int(mask != 0)
    assert count > 0 and largest < 1e-12
    return dict(settings=len(bank.probs), events=count, nonzero_masks=active, max_error=largest)


def assignment_check():
    # Independent reference for the full 1024-by-1024 assignment matrix.
    reference = np.array([register_law(bits, EXCESS) for bits in BITS])
    maximum = float(np.max(np.abs(readout(np.eye(1024), EXCESS)-reference)))
    assert maximum < 1e-12
    return maximum


def diagnostics(rows):
    result = summarize(rows)
    for key in ARMS:
        obs = [r["arms"][key]["observations"] for r in rows]
        delta = np.array([[(o["population"]["estimate"]-o["counterfactual"]["estimate"])*1000
                           for o in triple] for triple in obs])
        result[key].update(endpoint_shift=delta.mean(0).tolist(),
                           endpoint_shift_rms=float(np.sqrt(np.mean(delta**2))))
    # The all-zero calibration is free of preparation loss. Its disjoint
    # pair covariance measures marginal-preserving readout dependence.
    covariances = []
    for r in rows:
        freq = np.array(r["assignment_hist"][0])/160000
        p = freq @ BITS
        joint = freq @ (BITS[:, ::2]*BITS[:, 1::2])
        covariances.append(joint-p[::2]*p[1::2])
    result["zero_covariance"] = float(np.mean(covariances))
    return result


def paired(records):
    for group in zip(*(records[c]["rows"] for c in CASES), strict=True):
        control, readout_only, gate, both = group
        assert control["assignment_hist"] == gate["assignment_hist"]
        assert readout_only["assignment_hist"] == both["assignment_hist"]
        assert all(r["early"] == control["early"] and r["refresh"] == control["refresh"] for r in group)
        assert len({h for r in group for h in r["distributions"]}) == 12


def check(dest=DATA, assemble=None):
    assert __debug__
    source = provenance()
    bank = exact_bank(DECL)
    records = {}
    for case in CASES:
        path = dest/f"water_crosstalk_{case}.json.gz"
        if assemble:
            rows = [json.loads((assemble/f"cross_{i}_{case}.json").read_bytes()) for i in range(240, 272)]
        else:
            record = json.loads(gzip.decompress(path.read_bytes()))
            rows = record["rows"]
        assert len(rows) == 32
        law = calibration_law(EXCESS if case in ("readout", "both") else 0.)
        for i, row in enumerate(rows, 240):
            verify(row, case, i, bank, law)
        assert len({row["arms"]["empirical"]["inputs"] for row in rows}) == 32
        assert len({obs["hist"] for row in rows for arm in row["arms"].values()
                    for obs in arm["observations"]}) == 192
        result = dict(schema=SCHEMA, case=case, source=source, sha256=hashlib.sha256(encoded(rows)).hexdigest(),
                      rows=rows, summary=diagnostics(rows))
        if not assemble:
            assert numeric_equal(result, record)
        records[case] = result
    paired(records)
    if assemble:
        dest.mkdir(parents=True, exist_ok=True)
        for case, result in records.items():
            path = dest/f"water_crosstalk_{case}.json.gz"
            path.write_bytes(gzip.compress(encoded(result), mtime=0))
    return {k: v["summary"] for k, v in records.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DATA)
    parser.add_argument("--assemble", type=Path)
    parser.add_argument("--direct", type=Path, metavar="WORK")
    args = parser.parse_args()
    summaries = check(args.dest, args.assemble)
    if args.direct:
        print("assignment maximum error", assignment_check())
        print("forced spectator checks", direct_check(args.direct))
    for case, summary in summaries.items():
        print(case, summary["decision"], summary["variance_ratio"], summary["model"]["hits"])
    print("confirmed across cases", all(s["decision"]["passed"] for s in summaries.values()))
