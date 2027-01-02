"""Render the joint accuracy & measurement benchmark archive to Markdown (stdlib-only)."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

ARM_ORDER = (
    ("sci_canonical", "SCI (canonical)"),
    ("acase_canonical", "A-CASE (canonical)"),
    ("acase_adaptive_orbital", "A-CASE (adaptive orb)"),
    ("acase_nonorthogonal", "A-CASE (nonorth)"),
    ("adapt_gcim", "ADAPT-GCIM"),
)


def _fmt_shots(value) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "0"
    if value >= 1_000_000_000:
        return f"{value / 1e9:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1e6:.2f}M"
    if value >= 1_000:
        return f"{value / 1e3:.1f}k"
    return str(value)


def _fmt_err(val: float) -> str:
    if abs(val) < 5e-4:
        return "≈0"
    return f"{val:.3f}"


def _fmt_opt_int(val) -> str:
    return "—" if val is None else str(val)


def render(record: dict) -> str:
    rm = record["readout_model"]
    lines = [
        "# Joint accuracy, fidelity, conditioning, measurement, and classical-cost benchmark",
        "",
        "Generated from [`results.json.gz`](results.json.gz) under evidence contract "
        f"`{record['evidence_schema']}`. Every quantum arm prices asymmetric single-qubit "
        f"readout noise ($\\alpha = {rm['alpha']:.3f}$, $\\beta = {rm['beta']:.3f}$, "
        f"$d = {rm['determinant']:.3f}$) with explicit two-circuit readout calibration shots, "
        "selection shots, and final estimation shots. Classical Selected CI (SCI) uses zero "
        "quantum shots.",
        "",
        "## 1. Adaptive orbital selection preprocessing (Priority 1)",
        "",
        "| System | Regime | Selected | Canonical E_p err / shots | Boys E_p err / shots | Natural E_p err / shots | Preproc (s) | Invariance (Ha) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for inst in record["instances"]:
        e0 = inst["exact_ground_energy_ha"]
        osel = inst["orbital_selection"]
        by_name = {ev["name"]: ev for ev in osel["evaluations"]}
        cells = [inst["label"], inst["regime"], f"`{osel['selected_name']}`"]
        for cand in ("canonical", "boys", "natural"):
            ev = by_name.get(cand)
            if ev is None:
                cells.append("—")
            else:
                err_mha = (ev["pilot_energy"] - e0) * 1e3
                cells.append(f"{_fmt_err(err_mha)} mHa / {_fmt_shots(ev['predicted_total_shots'])}")
        total_pre = inst["orbital_candidate_generation_seconds"] + osel["total_preprocessing_seconds"]
        cells.append(f"{total_pre:.2f}")
        cells.append(f"{inst['orbital_invariance_error_ha']:.1e}")
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 2. Joint accuracy (1.6 / 0.16 mHa), ground-state fidelity, rank, and conditioning",
        "",
        "| System | Arm | Basis | M | Err (mHa) | M₁.₆ / M₀.₁₆ | Fidelity | Rank (ret/num) | κ(S̄) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for inst in record["instances"]:
        for key, title in ARM_ORDER:
            arm = inst["arms"][key]
            m16 = _fmt_opt_int(arm["basis_size_for_1_6_mha"])
            m016 = _fmt_opt_int(arm["basis_size_for_0_16_mha"])
            fid = arm["ground_state_fidelity"]
            fid_s = f"{fid:.6f}" if fid is not None else "—"
            lines.append(
                f"| {inst['name']} | {title} | `{arm['orbital_basis']}` | "
                f"{arm['nominal_basis_size']} | {_fmt_err(arm['noiseless_error_mha'])} | "
                f"{m16} / {m016} | {fid_s} | {arm['retained_rank']}/{arm['numerical_rank']} | "
                f"{arm['condition_number']:.2f} |"
            )

    lines.extend([
        "",
        "## 3. Operator-space tail bound diagnostic (Priority 2)",
        "",
        "Exact ground-state oracle diagnostic verifying "
        "$\\Delta r_M \\le E_{\\mathrm{Ritz}} - E_0 \\le \\Lambda r_M$ with "
        "$r_M = 1 - g^\\dagger S^+ g$ across orthogonal and non-orthogonal subspaces.",
        "",
        "| System | Arm | r_M | Δ·r_M (mHa) | E_Ritz − E₀ (mHa) | Λ·r_M (mHa) | E_eff (Ha) | Trunc. loss | Bracket OK |",
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for inst in record["instances"]:
        for key, title in ARM_ORDER:
            tb = inst["arms"][key]["tail_bound"]
            eff = "—" if tb["effective_excitation_energy"] is None else f"{tb['effective_excitation_energy']:.3f}"
            ok = "yes" if tb["bounds_satisfied"] else "NO"
            lines.append(
                f"| {inst['name']} | {title} | {tb['residual_weight']:.3e} | "
                f"{tb['lower_bound'] * 1e3:.3f} | {tb['energy_error'] * 1e3:.3f} | "
                f"{tb['upper_bound'] * 1e3:.2f} | {eff} | "
                f"{tb['truncation_weight_loss']:.2e} | {ok} |"
            )

    lines.extend([
        "",
        "## 4. Pauli words, measurement settings, total shots (selection + calibration + final), and classical cost",
        "",
        "Asymptotic `Shots@1.6 mHa` and `Shots@0.16 mHa` budgets jointly allocate calibration and final estimation shots so that the achieved RMSE (including noiseless truncation bias) stays at or below target after rounding, plus explicit selection shots. "
        "The empirical finite-shot column (`Emp. med err / fid (fixed sel.)`) evaluates multi-seed readout-calibrated pencil estimation **conditional on the fixed preselected subspace** (`selection_shots = 0`; it does not resample noisy subspace-selection decisions).",
        "",
        "| System | Arm | H words | Bank words | QWC / B2 settings | Shots@1.6 mHa (sel + cal + fin = tot) | Shots@0.16 mHa (tot) | Emp. med err / fid (fixed sel.) | Classical (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for inst in record["instances"]:
        for key, title in ARM_ORDER:
            arm = inst["arms"][key]
            m = arm["measurement"]
            b2 = _fmt_opt_int(m.get("block2_settings"))
            s16 = arm["shots_1_6_mha"]
            s016 = arm["shots_0_16_mha"]
            if key == "sci_canonical":
                s16_str = "0"
                s016_str = "0"
            elif s16["reachable"]:
                s16_str = (
                    f"{_fmt_shots(s16['selection_shots'])} + "
                    f"{_fmt_shots(s16['calibration_shots'])} + "
                    f"{_fmt_shots(s16['final_estimation_shots'])} = "
                    f"**{_fmt_shots(s16['total_shots'])}**"
                )
                s016_str = _fmt_shots(s016["total_shots"]) if s016["reachable"] else "—"
            else:
                s16_str = "—"
                s016_str = "—"
            emp = arm["empirical_finite_shot"]
            if emp is None or emp["median_error_mha"] is None:
                emp_str = "—"
            else:
                emp_str = f"{emp['median_error_mha']:.2f} mHa / {emp['median_fidelity']:.4f}"
            cls_s = arm["classical_cost"]["total_classical_seconds"]
            lines.append(
                f"| {inst['name']} | {title} | {arm['hamiltonian_pauli_words']} | "
                f"{m['bank_unique_pauli_words']} | {m['qwc_settings']} / {b2} | "
                f"{s16_str} | {s016_str} | {emp_str} | {cls_s:.3f} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "record",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("results.json.gz"),
    )
    args = parser.parse_args()
    opener = gzip.open if args.record.suffix == ".gz" else open
    with opener(args.record, "rt", encoding="utf-8") as stream:
        print(render(json.load(stream)), end="")


if __name__ == "__main__":
    main()
