"""Run the joint accuracy, fidelity, conditioning, measurement, and classical-cost benchmark.

Self-contained molecular suite (equilibrium and stretched geometries) exercising:
- Priority 1: adaptive orbital selection (canonical / Foster--Boys / natural)
- Priority 2: operator-space tail bound ``Delta r_M <= E_Ritz - E_0 <= Lambda r_M``
- Priority 3: joint accuracy (1.6 / 0.16 mHa), ground-state fidelity, retained
  subspace rank & conditioning, unique Pauli words & settings, total shots
  (selection + calibration + final), and end-to-end classical cost.

Run from repository root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python -m benchmarks.joint_accuracy.run
"""

from __future__ import annotations

import argparse
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from clifford_qc.evidence import declare_evidence

from .metrics import (
    JOINT_BENCHMARK_SCHEMA,
    TARGETS_MHA,
    JointInstance,
    ReadoutNoiseSpec,
    evaluate_instance,
)

DEFAULT_OUT = Path(__file__).with_name("results.json.gz")
DEFAULT_REPORT = Path(__file__).with_name("results.md")

INSTANCES: tuple[JointInstance, ...] = (
    JointInstance(
        name="H4-eq-0.90A",
        label="H₄ chain (0.90 Å, eq)",
        regime="equilibrium",
        atom="H 0 0 0; H 0 0 0.90; H 0 0 1.80; H 0 0 2.70",
        nominal_m=12,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
    JointInstance(
        name="H4-stretch-2.00A",
        label="H₄ chain (2.00 Å, stretched)",
        regime="stretched",
        atom="H 0 0 0; H 0 0 2.00; H 0 0 4.00; H 0 0 6.00",
        nominal_m=12,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
    JointInstance(
        name="H4-dimer-1.40_4.00A",
        label="H₂···H₂ dimers (1.40 / 4.00 Å)",
        regime="stretched",
        atom="H 0 0 0; H 0 0 1.40; H 0 0 5.40; H 0 0 6.80",
        nominal_m=12,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
    JointInstance(
        name="LiH-eq-1.595A-cas4e4o",
        label="LiH CAS(4e,4o) (1.595 Å, eq)",
        regime="equilibrium",
        atom="Li 0 0 0; H 0 0 1.595",
        occupied_indices=(0,),
        active_indices=(1, 2, 3, 4),
        nominal_m=12,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
    JointInstance(
        name="LiH-stretch-3.00A-cas4e4o",
        label="LiH CAS(4e,4o) (3.00 Å, stretched)",
        regime="stretched",
        atom="Li 0 0 0; H 0 0 3.00",
        occupied_indices=(0,),
        active_indices=(1, 2, 3, 4),
        nominal_m=12,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
    JointInstance(
        name="BeH2-eq-1.326A-cas4e4o",
        label="BeH₂ CAS(4e,4o) (1.326 Å, eq)",
        regime="equilibrium",
        atom="Be 0 0 0; H 0 0 1.326; H 0 0 -1.326",
        occupied_indices=(0,),
        active_indices=(1, 2, 3, 4),
        nominal_m=12,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
    JointInstance(
        name="BeH2-stretch-2.652A-cas4e4o",
        label="BeH₂ CAS(4e,4o) (2.652 Å, stretched)",
        regime="stretched",
        atom="Be 0 0 0; H 0 0 2.652; H 0 0 -2.652",
        occupied_indices=(0,),
        active_indices=(1, 2, 3, 4),
        nominal_m=12,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
    JointInstance(
        name="H2O-stretch-1.915A-cas6e5o",
        label="H₂O CAS(6e,5o) (1.915 Å, stretched)",
        regime="stretched",
        atom="O 0 0 0.2346; H 0 1.5144 -0.9384; H 0 -1.5144 -0.9384",
        occupied_indices=(0, 1),
        active_indices=(2, 3, 4, 5, 6),
        nominal_m=16,
        nonorthogonal_m=8,
        pilot_size=6,
    ),
)

EVIDENCE_DECLARATIONS = {
    "noiseless_energy_and_fidelity": {
        "tier": "exact_small_sector_simulation",
        "scope": "exact spin-projected sector diagonalization and subspace Ritz solves on 8-10 qubit molecular active spaces",
    },
    "operator_tail_bound": {
        "tier": "exact_small_sector_simulation",
        "scope": "exact ground-state oracle diagnostic r_M = 1 - g^dagger S^+ g and Delta r_M <= E_Ritz - E_0 <= Lambda r_M",
    },
    "orbital_selection_pilot": {
        "tier": "exact_numerical_simulation",
        "scope": "oracle-free variational pilots and QWC sorted-insertion shot proxies over canonical, Foster-Boys, and pilot-CI natural orbitals",
    },
    "unique_pauli_words_and_settings": {
        "tier": "exact_algebra",
        "scope": "exact Pauli word universe of retained MatrixElementBank and QWC / 2-qubit block-commuting groupings",
    },
    "total_shots_selection_and_calibration": {
        "tier": "asymptotic_bound",
        "scope": "readout-inflated Neyman shot estimates with two-circuit asymmetric ReadoutCalibration variance propagation and Hadamard-test selection accounting",
    },
    "empirical_finite_shot_trials": {
        "tier": "finite_sample_empirical",
        "scope": "multi-seed binomial readout-calibration and noisy matrix-element pencil simulations conditional on the fixed preselected subspace (does not resample noisy subspace selection; selection shots are accounted for separately in the asymptotic budget)",
    },
    "classical_computational_cost": {
        "tier": "classical_process_measurement",
        "scope": "wall-clock perf_counter stage breakdown, Pauli product counts, stored bank coefficients, and process RSS on the execution host",
    },
}


def run_suite(
    instances: tuple[JointInstance, ...] = INSTANCES,
    *,
    readout: ReadoutNoiseSpec | None = None,
) -> dict:
    cfg = ReadoutNoiseSpec() if readout is None else readout
    records = []
    for idx, inst in enumerate(instances):
        print(f"[{idx + 1}/{len(instances)}] Running {inst.name}...", flush=True)
        row = evaluate_instance(inst, readout=cfg, seed_base=idx * 20)
        sel_name = row["orbital_selection"]["selected_name"]
        ac_can = row["arms"]["acase_canonical"]
        ac_opt = row["arms"]["acase_adaptive_orbital"]
        ac_non = row["arms"]["acase_nonorthogonal"]
        print(
            f"    selected={sel_name} | err(can/opt/nonorth)="
            f"{ac_can['noiseless_error_mha']:.3f}/{ac_opt['noiseless_error_mha']:.3f}/"
            f"{ac_non['noiseless_error_mha']:.3f} mHa | "
            f"nonorth cond={ac_non['condition_number']:.2f}, "
            f"r_M={ac_non['tail_bound']['residual_weight']:.3e}, "
            f"bounds_ok={ac_non['tail_bound']['bounds_satisfied']}",
            flush=True,
        )
        records.append(row)

    versions = {}
    for pkg in ("numpy", "scipy", "pyscf"):
        try:
            versions[pkg] = version(pkg)
        except Exception:
            versions[pkg] = None

    raw = {
        "schema": JOINT_BENCHMARK_SCHEMA,
        "python": platform.python_version(),
        "versions": versions,
        "targets_mha": list(TARGETS_MHA),
        "readout_model": cfg.as_dict(),
        "instances": records,
    }
    return declare_evidence(raw, EVIDENCE_DECLARATIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--budget", type=int, default=2_000_000)
    args = parser.parse_args()

    readout = ReadoutNoiseSpec(empirical_seeds=args.seeds, empirical_budget=args.budget)
    record = run_suite(INSTANCES, readout=readout)
    payload = (json.dumps(record, allow_nan=False, indent=1) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".gz":
        args.out.write_bytes(gzip.compress(payload, mtime=0))
    else:
        args.out.write_bytes(payload)

    from .report import render

    args.report.write_text(render(record), encoding="utf-8")
    print(f"Wrote {args.out} and {args.report}", flush=True)


if __name__ == "__main__":
    main()
