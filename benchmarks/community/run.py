"""Reproduce the community shot-budget screen. See docs/community.md."""

import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

from .compare import Draws, acase, acase_count, costs, prepare, trial
from .instances import clusters, diatomics, hamlib_h2

BUDGETS = tuple(10**p for p in range(7, 16))
SEEDS = 32
TARGETS = (1.6, 0.16)


def thresholds(rows):
    """First tested total where the empirical absolute-error quantile is on target."""
    return {
        str(t): {
            stat: next((r["shots"] for r in rows if r[stat] <= t), None)
            for stat in ("median_mha", "p90_mha")
        }
        for t in TARGETS
    }


def benchmark(x):
    space, h, ref, norm, audit = prepare(x)
    d = len(h)
    m = {20: 16, 35: 32, 105: 80, 175: 120}[d]
    # The EN path is independent of the stopping dimension. Also retain a
    # control under every observed determinant cap, including noisy selections.
    path = acase(h, d, norm, Draws(acase_count(d, d), 0, None), sci=True)
    sci = path[:m]
    support = np.logical_or.accumulate(abs(space.csfs[:, path]) > 1e-10, axis=1).sum(axis=0)
    curve = {}
    for i, count in enumerate(support, 1):
        if i < d and support[i] == count:
            continue
        idx = path[:i]
        error = 1000 * (np.linalg.eigvalsh(h[np.ix_(idx, idx)])[0] - ref)
        curve[int(count)] = [i, round(float(error), 10)]
    sci_error = 1000 * (np.linalg.eigvalsh(h[np.ix_(sci, sci)])[0] - ref)
    result = dict(
        name=x.name,
        qubits=x.operator.n,
        electrons=x.electrons,
        spin=x.spin,
        source=x.metadata,
        source_ha=x.reference,
        **audit,
        dimension=d,
        nominal_m=m,
        sd_generators=len(space.rotations),
        pauli_l1_no_identity=norm,
        sci=dict(
            shots=0,
            determinant_curve=curve,
            error_mha=float(sci_error),
            determinants=int(np.any(abs(space.csfs[:, sci]) > 1e-10, axis=1).sum()),
        ),
    )
    for arm in ("acase", "gcim"):
        exact, det = trial(space, h, m, norm, arm)
        rows = []
        for budget in BUDGETS:
            runs = [trial(space, h, m, norm, arm, budget, seed) for seed in range(SEEDS)]
            errors = np.array([1000 * (e - ref) for e, _ in runs])
            median, p90 = np.quantile(abs(errors), [0.5, 0.9], method="inverted_cdf")
            rows.append(
                dict(
                    shots=budget,
                    selection_shots=budget // 2,
                    final_shots=budget - budget // 2,
                    median_mha=float(median),
                    p90_mha=float(p90),
                    signed_errors_mha=[round(float(v), 9) for v in errors],
                    determinants=[count for _, count in runs],
                )
            )
        sel, final = costs(space, m, arm)
        result[arm] = dict(
            selection_entries=sel,
            final_entries=final,
            exact_error_mha=1000 * (exact - ref),
            exact_determinants=det,
            shots_to_target=thresholds(rows),
            grid=rows,
        )
    print(x.name, "complete", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Benchmark-QC directory")
    parser.add_argument("fcidump", type=Path, help="Li and Chan fe2s2")
    parser.add_argument("h2", type=Path, help="HamLib H2.hdf5")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("community.json"))
    args = parser.parse_args()
    record = dict(
        python=sys.version.split()[0],
        versions={name: version(name) for name in ("numpy", "scipy", "pyscf", "pennylane", "h5py")},
        seeds=list(range(SEEDS)),
        budgets=BUDGETS,
        targets_mha=TARGETS,
        hamlib=hamlib_h2(args.h2),
    )
    inputs = [*diatomics(args.root), *clusters(args.fcidump)]
    with ProcessPoolExecutor(args.jobs) as pool:
        record["instances"] = list(pool.map(benchmark, inputs))
    payload = (json.dumps(record, allow_nan=False, indent=1) + "\n").encode()
    args.out.write_bytes(gzip.compress(payload, mtime=0) if args.out.suffix == ".gz" else payload)


if __name__ == "__main__":
    main()
