"""Render the archived shot thresholds without optional dependencies."""

import argparse
import gzip
import json
from pathlib import Path


def render(record):
    lines = [
        "# Shots to target by instance",
        "",
        "The entries give the first total simulated shots reaching the indicated absolute error. "
        "Each pair is **median / 90th percentile** over 32 seeds. A dash means the arm missed "
        "the target at every budget through 1e15. The last three rows repeat the cluster "
        "calculation after RHF convergence. See the [protocol](../../docs/community.md).",
        "",
        "SCI uses zero shots. The three error columns give the signed, noiseless errors "
        "in mHa at the same nominal basis size M. Bond lengths are in Å.",
        "",
        "| System | M | SCI | A-CASE | GCIM | A-CASE 1.6 | A-CASE 0.16 | GCIM 1.6 | GCIM 0.16 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pair(arm, target):
        stats = arm["shots_to_target"][target]
        return " / ".join(
            f"{n:.0e}".replace("e+0", "e").replace("e+", "e") if n else "—"
            for n in (stats["median_mha"], stats["p90_mha"])
        )

    for x in record["instances"]:
        values = [
            x["sci"]["error_mha"],
            x["acase"]["exact_error_mha"],
            x["gcim"]["exact_error_mha"],
        ]
        row = [x["name"], str(x["nominal_m"])]
        row.extend(f"{v:.4f}" if abs(v) >= 5e-5 else "≈0" for v in values)
        row.extend(pair(x[k], t) for k in ("acase", "gcim") for t in ("1.6", "0.16"))
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        [
            "",
            "## Classical selected CI under determinant caps",
            "",
            "The first two columns give the smallest determinant support on the complete "
            "Epstein–Nesbet path meeting each target. Each remaining pair gives a noiseless "
            "arm’s determinant count and the signed error (mHa) of classical SCI with "
            "at most that many determinants. The classical arm takes zero shots. "
            "Its CSF count can differ from M when matching determinant support.",
            "",
            "| System | SCI 1.6 | SCI 0.16 | A-CASE cap / SCI error | GCIM cap / SCI error |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for x in record["instances"]:
        curve = {int(k): v[1] for k, v in x["sci"]["determinant_curve"].items()}
        cells = [x["name"]]
        for target in (1.6, 0.16):
            cells.append(str(min((k for k, v in curve.items() if abs(v) <= target), default="—")))
        for arm in ("acase", "gcim"):
            cap = x[arm]["exact_determinants"]
            err = curve[max(k for k in curve if k <= cap)]
            cells.append(f"{cap} / " + (f"{err:.4f}" if abs(err) >= 5e-5 else "≈0"))
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Spin audit",
            "",
            "These fixed-magnetization ground states fall below the "
            "requested spin sector. The gap is the target energy minus the lower energy.",
            "",
            "| System | Target S | Lowest ⟨S²⟩ | Gap (mHa) |",
            "|---|---:|---:|---:|",
        ]
    )
    for x in record["instances"]:
        if x["ms_minus_target_mha"] < -1e-5:
            lines.append(
                f"| {x['name']} | {x['spin']} | {x['ms_ground_s2']:.4f} | "
                f"{-x['ms_minus_target_mha']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## HamLib v1.1",
            "",
            "All entries come from "
            "`chemistry/electronic/standard/H2.hdf5`. Counts exclude identity from grouping only.",
            "",
            "| Key | Encoding | Terms | QWC settings | Full-space minimum (Ha) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for x in record["hamlib"]:
        lines.append(
            f"| `{x['key']}` | {x['encoding']} | {x['terms']} | {x['qwc']} | "
            f"{x['full_space_min_ha']:.10f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "record", type=Path, nargs="?", default=Path(__file__).with_name("screen.json.gz")
    )
    args = parser.parse_args()
    opener = gzip.open if args.record.suffix == ".gz" else open
    with opener(args.record, "rt", encoding="utf-8") as f:
        print(render(json.load(f)), end="")
