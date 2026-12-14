"""Audit concurrent probe counts, joint score uncertainties and paired decisions."""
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
from benchmarks.check_h2o_pooled_contrast import close, exact_bank, git
from benchmarks.check_sector_pilot import encoded
from benchmarks.check_water_crosstalk import BITS, calibration, calibration_law, paired
from benchmarks.check_water_planner import hashes, summarize, verify_measurements
from benchmarks.h2o_endpoint_variance import seed
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA, DATA, DECL
from benchmarks.run_water_crosstalk import ARMS, CASES, EXCESS, SPECTATOR
from benchmarks.run_water_joint import PROTOCOL
from benchmarks.water_joint import pair_statistics

BASE = "f1e19fe8b5fec5d53de86324cb697bcc8f1ea9ae"
PRODUCER = "4a130c0b148e1a5c1eb4e172a1cc9bd71a20538c"
SCHEMA = "clifford_qc.water_joint.v1"
PAIRS = [(i, i+1) for i in range(0, 10, 2)]


def provenance():
    assert git("rev-parse", PRODUCER+"^").decode().strip() == PROTOCOL
    assert git("rev-parse", PROTOCOL+"^").decode().strip() == BASE
    for commit, file in ((PROTOCOL, "docs/restart/WATER_JOINT_PROTOCOL.md"),
                         (PRODUCER, "benchmarks/run_water_joint.py"),
                         (PRODUCER, "benchmarks/water_joint.py")):
        assert (ROOT/file).read_bytes() == git("show", f"{commit}:{file}")
    return dict(protocol=PROTOCOL, producer=PRODUCER, base=BASE,
                tree=git("rev-parse", PRODUCER+"^{tree}").decode().strip())


def pair_summary(rows):
    zero = np.stack([r["assignment_hist"][0] for r in rows])
    assert zero.shape == (32, 1024) and np.all(zero.sum(1) == 160000)
    freq = zero/160000
    means = freq @ BITS
    variance = means*(1-means)
    result = []
    for a in range(10):
        for b in range(a+1, 10):
            joint = freq @ (BITS[:, a]*BITS[:, b])
            x = joint-means[:, a]*means[:, b]
            rho = x/np.sqrt(variance[:, a]*variance[:, b])
            result.append(dict(pair=[a, b], covariance=float(x.mean()), pearson=float(rho.mean()),
                               family_sd=float(x.std(ddof=1)), mean_se=float(x.std(ddof=1)/np.sqrt(32))))
    return result


def archive():
    groups, hashes_by_case = {}, {}
    for case in CASES:
        path = DATA/f"water_crosstalk_{case}.json.gz"
        data = path.read_bytes()
        assert data == git("show", f"{BASE}:{path.relative_to(ROOT)}")
        hashes_by_case[case] = hashlib.sha256(data).hexdigest()
        groups[case] = json.loads(gzip.decompress(data))["rows"]
    for original, duplicate in (("control", "gate"), ("readout", "both")):
        for i, (x, y) in enumerate(zip(groups[original], groups[duplicate], strict=True), 240):
            assert x["info"]["family"] == y["info"]["family"] == i
            assert x["assignment_hist"] == y["assignment_hist"]
    return dict(parent=BASE, inputs=hashes_by_case, families=32, shots_per_zero_register=160000,
                control=pair_summary(groups["control"]), readout=pair_summary(groups["readout"]))


def assignment_covariance(hist):
    """Differentiate raw moments of the two whole-register multinomials."""
    p, q = np.asarray(hist)/160000
    z = np.column_stack([BITS, BITS[:, ::2]*BITS[:, 1::2]])
    mu = p @ z
    transform = np.eye(15)
    for j, (a, b) in enumerate(PAIRS):
        transform[10+j, a] = -mu[b]
        transform[10+j, b] = -mu[a]
    excess = mu[10:]-mu[:10:2]*mu[1:10:2]
    close(pair_statistics(hist[0])[0], excess)
    zero = transform @ ((z.T*p) @ z-np.outer(mu, mu)) @ transform.T
    beta = q @ (1-BITS)
    one = ((1-BITS).T*q) @ (1-BITS)-np.outer(beta, beta)
    cov = np.zeros((60, 60))
    indices = list(range(10))+list(range(50, 55))
    cov[np.ix_(indices, indices)] = zero/160000
    cov[10:20, 10:20] = one/160000
    return cov


def verify(row, case, i, bank, law):
    info = row["info"].copy()
    close(info.pop("root"), bank[2])
    assert info == dict(case=case, family=i, commit=PRODUCER)
    assert "failure" not in row, "unresolved estimate counts as a miss and blocks confirmation"
    hashes(*row["distributions"])
    assert len(set(row["distributions"])) == len(row["distributions"]) == 3
    diagonal = calibration(row, i, law)
    cov = assignment_covariance(row["assignment_hist"])
    matrices = []
    sites = [2, 4, 6, 8, 0]
    for j, (d, idle, var) in enumerate(zip(DRIFT, row["idle"], diagonal, strict=True), 1):
        fault = SPECTATOR*d if case in ("gate", "both") else 0.
        flip = .5*(1-(1-2*fault)**64)
        probability = ALPHA[sites]+(1-ALPHA[sites]-BETA[sites])*flip
        rng = np.random.default_rng(seed(i, 600+j))
        assert idle == rng.binomial(40000, probability).tolist()
        p = np.asarray(idle)/40000
        current = cov.copy()
        current[20:50, 20:50] = np.diag(var[20:])
        current[55:, 55:] = np.diag(p*(1-p)/40000)
        close(current.diagonal()[:50], var)
        matrices.append(current)
    verify_measurements(row, bank, .001, matrices, "oracle_error")
    for arm in row["arms"].values():
        for obs in arm["observations"]:
            assert set(obs["ablations"]) == {"product", "pairs"}
            for pair in obs["ablations"].values():
                assert len(pair) == 2 and np.isfinite(pair).all() and pair[1] > .05


def diagnostics(rows):
    result = summarize(rows)
    for arm in ARMS:
        for stage in ("product", "pairs"):
            errors = []
            for row in rows:
                residual, denominator = np.asarray([o["ablations"][stage]
                                                   for o in row["arms"][arm]["observations"]]).T
                errors.append(1000*(row["shift"]+residual/denominator-row["info"]["root"]))
            e = np.array(errors)
            result[arm][stage] = dict(rmse=float(np.sqrt(np.mean(e**2))), bias=float(e.mean()),
                                      hits=(np.abs(e) <= 1.6).sum(0).tolist())
    selected = [v for v in pair_summary(rows) if tuple(v["pair"]) in PAIRS]
    result["pairs"] = selected
    fault_rates = []
    for row in rows:
        a, b = np.asarray(row["assignment"])/160000
        q = np.asarray(row["idle"])/40000
        idx = [2, 4, 6, 8, 0]
        flip = (q-a[idx])/(1-a[idx]-b[idx])
        fault_rates.append(.5*(1-(1-2*flip)**(1/64)))
    result["spectator_rate"] = np.mean(fault_rates, axis=(0, 2)).tolist()
    return result


def check(dest=DATA, assemble=None):
    assert __debug__
    source = provenance()
    earlier = archive()
    path = dest/"water_joint_prior.json"
    if not assemble:
        assert numeric_equal(earlier, json.loads(path.read_bytes()))
    bank = exact_bank(DECL)
    records = {}
    for case in CASES:
        file = dest/f"water_joint_{case}.json.gz"
        if assemble:
            rows = [json.loads((assemble/f"joint_{i}_{case}.json").read_bytes()) for i in range(272, 304)]
        else:
            doc = json.loads(gzip.decompress(file.read_bytes()))
            rows = doc["rows"]
        assert len(rows) == 32
        law = calibration_law(EXCESS if case in ("readout", "both") else 0.)
        for i, row in enumerate(rows, 272):
            verify(row, case, i, bank, law)
        assert len({r["arms"]["empirical"]["inputs"] for r in rows}) == 32
        assert len({o["hist"] for r in rows for arm in r["arms"].values()
                    for o in arm["observations"]}) == 192
        record = dict(schema=SCHEMA, case=case, source=source, rows=rows, summary=diagnostics(rows),
                      sha256=hashlib.sha256(encoded(rows)).hexdigest())
        if not assemble:
            assert numeric_equal(record, doc)
        records[case] = record
    paired(records)
    for a, b in (("control", "readout"), ("gate", "both")):
        assert [r["idle"] for r in records[a]["rows"]] == [r["idle"] for r in records[b]["rows"]]
    if assemble:
        dest.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(earlier, indent=2, allow_nan=False)+"\n")
        for case, record in records.items():
            file = dest/f"water_joint_{case}.json.gz"
            file.write_bytes(gzip.compress(encoded(record), mtime=0))
    return {k: v["summary"] for k, v in records.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DATA)
    parser.add_argument("--assemble", type=Path)
    args = parser.parse_args()
    results = check(args.dest, args.assemble)
    for case, summary in results.items():
        print(case, summary["decision"], summary["variance_ratio"], summary["model"]["hits"])
    print("confirmed across cases", all(s["decision"]["passed"] for s in results.values()))
