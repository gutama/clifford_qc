"""Audit the preregistered H2O direction-pilot record."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_h2o_direction_pilot as pilot
from benchmarks.check_finite_shot_validation import numeric_equal, verify_source
from benchmarks.check_h2o_naive_baseline import decode, exact_bank


def check_point(record, entries, labels, d, S, H, root):
    point = pilot.solve(entries, labels, d["solver"])
    if point is None:
        assert record is None
        return
    assert record is not None and record["rank"] == point.effective_rank
    assert np.isclose(record["sampled_root"], point.ground_energy, atol=1e-9, rtol=0)
    vector = decode(record["coefficients"])
    assert vector.shape == (len(labels),) and np.all(np.isfinite(vector))
    expected = point.ritz_vector()
    # Phase is arbitrary across LAPACK versions.
    pivot = int(np.argmax(abs(expected)))
    phase = vector[pivot] / expected[pivot]
    assert np.isclose(abs(phase), 1, atol=1e-8, rtol=0)
    assert np.allclose(vector, phase * expected, atol=1e-8, rtol=0)
    exact_q = float(np.vdot(vector, H @ vector).real / np.vdot(vector, S @ vector).real)
    assert exact_q >= root - 1e-9
    assert np.isclose(record["error_mHa"], 1000 * (exact_q - root), atol=1e-6, rtol=0)


def check(path, registered):
    record = pilot.baseline.framework.load_record(path)
    d = pilot.declaration()
    assert record["schema"] == pilot.SCHEMA and record["declaration"] == d
    source = record["source"]
    assert source["commit"] == registered and source["environment"] == d["environment"]
    declaration_sha = hashlib.sha256((ROOT / pilot.DECL).read_bytes()).hexdigest()
    assert source["sha256"][pilot.DECL] == declaration_sha
    verify_source(source)
    S, H, root, ground, hf = exact_bank(d)
    saved = record["system"]
    exact_entries = np.r_[pilot.hermitian_parameters(S), pilot.hermitian_parameters(H)]
    assert np.allclose(saved["exact_entries"], exact_entries, atol=1e-8, rtol=0)
    assert hf == saved["hf_index"] and saved["directions"] == len(S)
    assert abs(root - saved["exact_bank_root"]) < 1e-8 and abs(ground - saved["exact_ground"]) < 1e-8
    assert saved["providers"]["current"]["settings"] == d["system"]["settings"]
    labels = saved["labels"]
    rows = record["rows"]
    assert [row["replica"] for row in rows] == list(range(d["replicas"]))
    n = d["system"]["settings"]
    stage_shots, minimum = d["shots_per_stage"], d["allocation"]["minimum"]
    count, remainder = divmod(stage_shots, n)
    uniform = [count + (i < remainder) for i in range(n)]
    seen_seeds, seen_observations = set(), set()
    for row in rows:
        seeds = {arm: pilot.baseline.seed(d, row["replica"], stream) for arm, stream in d["streams"].items()}
        assert row["seeds"] == seeds
        assert len(set(seeds.values())) == len(seeds) and not seen_seeds.intersection(seeds.values())
        seen_seeds.update(seeds.values())
        assert row["shared_observation"] not in seen_observations
        seen_observations.add(row["shared_observation"])
        first = np.asarray(row["shared_entries"])
        assert first.shape == exact_entries.shape and np.all(np.isfinite(first))
        check_point(row["shared"], first, labels, d, S, H, root)
        assert set(row["arms"]) == set(d["arms"])
        for name, arm in row["arms"].items():
            counts = arm["counts"]
            assert len(counts) == n and sum(counts) == stage_shots
            assert all(type(x) is int and x >= minimum for x in counts)
            if name == "uniform" or arm["fallback"] is not None:
                assert counts == uniform
            entries = np.asarray(arm["entries"])
            assert entries.shape == first.shape and np.all(np.isfinite(entries))
            assert arm["observation"] not in seen_observations
            seen_observations.add(arm["observation"])
            check_point(arm["combined"], (first + entries) / 2., labels, d, S, H, root)
        check_point(row["uniform_second"], np.asarray(row["arms"]["uniform"]["entries"]),
                    labels, d, S, H, root)
    assert len(seen_observations) == len(rows) * len(d["streams"])
    summary = pilot.summarize(rows, d)
    assert numeric_equal(summary, record["summary"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--registered-commit", required=True)
    args = parser.parse_args()
    summary = check(args.record, args.registered_commit)
    print(f"Verified {summary['families']} families and {summary['distinct_shots']:,} physical shots")
