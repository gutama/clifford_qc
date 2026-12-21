"""Generate publication-quality matplotlib figures for the SCCG research report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.h2o_pooled_design import ridge
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_reader_aggregation,
    load_bank_state,
    loss_diagonal_matrix,
    moments_for_readers,
    pad_target,
    simulate_family,
)
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    }
)


def _diagonal_shell_rms() -> dict[str, dict[str, float]]:
    """Compute exact BeH2 family 2000 diagonal operator RMS by computational-basis shell."""
    st, eb = load_bank_state("beh2")
    bank = st[0]
    fam = simulate_family(st, "beh2", 2000, profile="guadalupe")
    a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    a2, ns2, nl2 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)
    tpad = pad_target(fam["target"], len(eb.all_words))
    r1 = ambient_rhs(a1, ns1, nl1, tpad, fam["const"])
    r2 = ambient_rhs(a2, ns2, nl2, tpad, fam["const"])
    prob = fam["h_full"] / fam["h_full"].sum(1)[:, None]
    pen = ridge(bank.sizes, fam["h_full"].sum(1))

    hf = int(eb.hf)
    states = np.arange(1 << eb.n)
    ham = np.array([int(x ^ hf).bit_count() for x in states])
    ne = np.array([int(x).bit_count() for x in states])
    sec = np.zeros(1 << eb.n, dtype=bool)
    sec[eb.basis] = True
    l_all = loss_diagonal_matrix(eb.n, states.tolist(), eb.all_words)

    out: dict[str, dict[str, float]] = {}
    for label, pname, h2l in (
        ("E_both", "target", False),
        ("F_purez (1-loss)", "pure_z", False),
        ("F_purez_hard2l", "pure_z", True),
    ):
        idx_g, m_g, s_g, l_g, _ = select_pool_readers(eb, pname)
        c_p, j_p, w_p = moments_for_readers(fam["est"], prob, fam["factor"], m_g, s_g, l_g, fam["h_full"].sum(1))
        p_mat = build_reader_aggregation(idx_g, len(eb.all_words))
        st_qp = build_qp_state(c_p, w_p, pen, fam["counts"], j_p, ((a2 if h2l else a1) @ p_mat).tocsr(), r2 if h2l else r1, cal_weight=1.0)
        w_words = p_mat @ st_qp.w0[:, 0]
        diag_r = 1000.0 * (l_all @ w_words + float(fam["const"][0]))
        out[label] = {
            "HF |F>": float(abs(diag_r[hf])),
            "1-loss\n(Ne=3)": float(np.sqrt(np.mean(diag_r[(ham == 1) & (ne == 3)] ** 2))),
            "1-gain\n(Ne=5)": float(np.sqrt(np.mean(diag_r[(ham == 1) & (ne == 5)] ** 2))),
            "2-loss\n(Ne=2)": float(np.sqrt(np.mean(diag_r[(ham == 2) & (ne == 2)] ** 2))),
            "2-gain\n(Ne=6)": float(np.sqrt(np.mean(diag_r[(ham == 2) & (ne == 6)] ** 2))),
            "1l+1g\n(out-sec)": float(np.sqrt(np.mean(diag_r[(ham == 2) & (~sec) & (ne == 4)] ** 2))),
        }
    return out


def make_fig1_mechanism_pareto(out_dir: Path) -> None:
    rp02 = json.loads(Path("benchmarks/sccg_rp01_rp02.json").read_text())["rp02"]["beh2_guadalupe"]["summary"]
    shells = _diagonal_shell_rms()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: RP-02 exact Pareto frontier w(tau)
    styles = [
        ("target", "Target only (Arm E, 669)", "#333333", "-", "o"),
        ("pt0", "Pt=0 contrasts (5,365)", "#8c564b", "--", "s"),
        ("pure_z", "Off-list pure-Z (1,067)", "#1f77b4", "-", "^"),
        ("coherence_safe", "Coherence-safe (6,709)", "#2ca02c", "-.", "D"),
        ("full", "Full non-dead (7,976)", "#d62728", ":", "v"),
    ]
    for pool, lbl, col, ls, mk in styles:
        s = rp02[pool]["finite"]
        vs = np.array(s["v_shot_curve_mean"])
        vc = np.maximum(np.array(s["v_cal_curve_mean"]), 1e-6)
        ax1.plot(vs, vc, linestyle=ls, color=col, linewidth=1.8, label=lbl, alpha=0.9)
        # Mark protected operating point tau=1 (index 4 in taus=[0,0.1,0.25,0.5,1,2,4,10,50,200,1000])
        ax1.scatter([vs[4]], [vc[4]], color=col, marker=mk, s=55, zorder=5, edgecolor="white", linewidth=0.7)

    # Annotate tau=1 shift from Arm E to pure_z
    e_s, e_c = rp02["target"]["finite"]["v_shot_curve_mean"][4], rp02["target"]["finite"]["v_cal_curve_mean"][4]
    z_s, z_c = rp02["pure_z"]["finite"]["v_shot_curve_mean"][4], rp02["pure_z"]["finite"]["v_cal_curve_mean"][4]
    ax1.annotate(
        "pure-Z (tau=1)\n9x shot, 57x cal",
        xy=(z_s, z_c),
        xytext=(z_s * 1.9, z_c * 3.8),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
        fontsize=8.5,
        color="#1f77b4",
        fontweight="bold",
    )
    ax1.annotate("Arm E (tau=1)", xy=(e_s, e_c), xytext=(e_s * 0.25, e_c * 0.45), fontsize=8.5, color="#333333")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Counting variance $V_{\mathrm{shot}}(\tau)$ ($\mathrm{mHa}^2$)")
    ax1.set_ylabel(r"Calibration variance $V_{\mathrm{cal}}(\tau)$ ($\mathrm{mHa}^2$)")
    ax1.set_title("A. Exact RP-02 Pareto Frontier (BeH₂ Guadalupe)")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Diagonal operator cliff flattening by Hamming shell
    keys = ["1-loss\n(Ne=3)", "1-gain\n(Ne=5)", "2-loss\n(Ne=2)", "2-gain\n(Ne=6)", "1l+1g\n(out-sec)"]
    x = np.arange(len(keys))
    w = 0.26
    colors = ["#444444", "#ff7f0e", "#1f77b4"]
    for i, (lbl, col) in enumerate(zip(["E_both", "F_purez (1-loss)", "F_purez_hard2l"], colors, strict=True)):
        vals = [shells[lbl][k] for k in keys]
        bars = ax2.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
        if i in (0, 2):
            for bi, v in enumerate(vals):
                if bi in (1, 2):
                    ax2.text(
                        x[bi] + (i - 1) * w,
                        v + 28,
                        f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=col,
                        fontweight="bold",
                    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(keys)
    ax2.set_ylabel(r"Diagonal operator RMS $|O_R(x)|$ (mHa)")
    ax2.set_title("B. Physical Mechanism: Out-of-Sector Cliff Flattening")
    ax2.set_ylim(0, 1550)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "sccg_mechanism_pareto.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_ablations_stresses(out_dir: Path) -> None:
    rp03 = json.loads(Path("benchmarks/sccg_rp03_rp04.json").read_text())
    rp06_g = json.loads(Path("benchmarks/sccg_rp06_beh2_guadalupe.json").read_text())["beh2_guadalupe"]["summary"]
    rp06_b = json.loads(Path("benchmarks/sccg_rp06_beh2_boston.json").read_text())["beh2_boston"]["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Panel A: RP-06 Sparsity path (SCCG vs grad_only vs random_feasible vs Arm E & Oracle F)
    caps = [0, 20, 40, 60, 120]
    for prof_lbl, rp06, ls, alpha in (("Guadalupe", rp06_g, "-", 1.0), ("Boston", rp06_b, "--", 0.85)):
        e_rmse = rp06["E_both_full"]["sampled_rmse"]
        f_rmse = rp06["F_purez_hard2l_full"]["sampled_rmse"]
        sccg_y = [e_rmse] + [rp06[f"G_sccg_pz_split_c{c}"]["sampled_rmse"] for c in (20, 40, 60, 120)]
        grad_y = [e_rmse] + [rp06[f"G_grad_pz_split_c{c}"]["sampled_rmse"] for c in (20, 40, 60, 120)]
        rand_y = [e_rmse] + [rp06[f"G_rand_pz_split_c{c}"]["sampled_rmse"] for c in (20, 40, 60, 120)]
        ax1.plot(caps, sccg_y, marker="o", linestyle=ls, color="#1f77b4", lw=2.0, alpha=alpha, label=f"SCCG ({prof_lbl})")
        ax1.plot(caps, grad_y, marker="^", linestyle=ls, color="#2ca02c", lw=1.4, alpha=alpha * 0.85, label=f"Grad-only W_C ({prof_lbl})")
        ax1.plot(caps, rand_y, marker="s", linestyle=ls, color="#d62728", lw=1.5, alpha=alpha * 0.85, label=f"Random W_C ({prof_lbl})")
        ax1.axhline(f_rmse, color="#1f77b4", linestyle=":", lw=1.1, alpha=0.55)
    ax1.set_yscale("log")
    ax1.set_xlabel("Added off-list pure-Z readers (split-pilot 1.96M/1.96M)")
    ax1.set_ylabel("Sampled bank-root RMSE (mHa)")
    ax1.set_title("A. RP-06 Sparsity Path & Fair W_C G-Controls (BeH₂)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True)

    # Panel B: RP-03/04 Stress controls on BeH2 Boston (highlighting 2-loss bomb & coherent phase safety!)
    st_b = rp03["boston"]["summary"]
    arms = [
        ("E_both", "Arm E\n(target)", "#444444"),
        ("F_purez_fin", "F_purez\n(no 2-loss!)", "#ff7f0e"),
        ("F_purez_hard2l_fin", "F_purez\n+ hard 2-loss", "#1f77b4"),
        ("F_safe_hard2l_fin", "F_safe\n+ hard 2-loss", "#2ca02c"),
        ("F_full_hard2l_fin", "F_full\n+ hard 2-loss", "#d62728"),
    ]
    st_keys = [
        ("nominal", "Nominal"),
        ("triple", "Triple\n1-loss"),
        ("double", "2-loss\nmix"),
        ("pair_coh_0", "Pair coh\n(0)"),
        ("pair_coh_pi", "Pair coh\n(pi)"),
        ("vac_mix", "Vacuum\n(unseen)"),
    ]
    x = np.arange(len(st_keys))
    w = 0.16
    for i, (akey, albl, col) in enumerate(arms):
        s = st_b[akey]
        vals = [s["pred_rmse"] if sk == "nominal" else s["stresses"][sk]["rmse"] for sk, _ in st_keys]
        ax2.bar(x + (i - 2) * w, vals, width=w, color=col, label=albl, alpha=0.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in st_keys], fontsize=8.5)
    ax2.set_ylabel("Predicted RMSE under stress (mHa)")
    ax2.set_title("B. RP-03/04 Leakage & Coherent Stresses (BeH₂ Boston)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.015, 2.5)
    ax2.grid(True, which="both", axis="y", alpha=0.25)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "sccg_ablations_stresses.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_confirmatory_kingston(out_dir: Path) -> None:
    rp08 = json.loads(Path("benchmarks/sccg_rp08_confirmatory.json").read_text())
    king = json.loads(Path("benchmarks/sccg_kingston.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Panel A: RP-08 Untouched Confirmatory Cohort RMSE & Interval Width comparison
    cohorts = [
        ("BeH₂ Guadalupe\n(Primary, N=80)", rp08["primary_result"]["arms"]),
        ("BeH₂ Boston\n(S2, N=80)", rp08["secondary_results"]["S2_beh2_boston_16M"]["arms"]),
        ("LiH Guadalupe\n(S3, N=40)", rp08["secondary_results"]["S3_lih_guadalupe_16M"]["arms"]),
    ]
    x = np.arange(len(cohorts))
    w = 0.25
    for i, (arm_k, lbl, col) in enumerate(
        (
            ("E_both_full", "Arm E (target, full pilot)", "#444444"),
            ("G_sccg_frozen", "G_sccg frozen (split pilot)", "#1f77b4"),
            ("F_purez_hard2l", "F_purez_hard2l (full pilot)", "#2ca02c"),
        )
    ):
        rmses = [c[1][arm_k]["bank_root_rmse"] for c in cohorts]
        ax1.bar(x + (i - 1) * w, rmses, width=w, color=col, label=lbl, alpha=0.92)
        for ci, val in enumerate(rmses):
            cov = c_cov = cohorts[ci][1][arm_k]["root_coverage"]
            ax1.text(
                x[ci] + (i - 1) * w,
                val + 0.008,
                f"{val:.3f}\n({100*cov:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=col,
                fontweight="bold" if i == 1 else "normal",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cohorts])
    ax1.set_ylabel("Untouched sampled bank-root RMSE (mHa)")
    ax1.set_title("A. RP-08 Untouched Confirmatory Results (Families 3000–3079)")
    ax1.set_ylim(0, 0.36)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Offline IBM Kingston Hardware Diagnostic
    k_cases = [
        ("epoch1_adjacent__single", "Epoch 1 Adj.\n(single-depth)"),
        ("epoch2_disjoint__single", "Epoch 2 Disj.\n(single-depth)"),
        ("epoch2_disjoint__eff1", "Epoch 2 Disj.\n(eff-1 depth)"),
    ]
    k_arms = [
        ("original_hardware", "Original HW", "#888888"),
        ("E_both", "Arm E (target)", "#333333"),
        ("F_purez", "F_purez", "#ff7f0e"),
        ("F_purez_hard2l", "F_purez_hard2l", "#1f77b4"),
        ("F_safe", "F_safe", "#2ca02c"),
    ]
    xk = np.arange(len(k_cases))
    wk = 0.15
    for i, (ak, albl, col) in enumerate(k_arms):
        errs = [abs(king[ck]["arms"][ak]["err_root_mha"]) for ck, _ in k_cases]
        hw95 = [1.96 * king[ck]["arms"][ak]["total_se_mha"] for ck, _ in k_cases]
        ax2.bar(xk + (i - 2) * wk, errs, width=wk, yerr=hw95, capsize=2.5, color=col, label=albl, alpha=0.9)
    ax2.set_xticks(xk)
    ax2.set_xticklabels([lbl for _, lbl in k_cases])
    ax2.set_ylabel(r"|Error vs bank root| $\pm 1.96\,\mathrm{SE}$ (mHa)")
    ax2.set_title("B. Offline IBM Kingston QPU Diagnostic (Not Confirmatory)")
    ax2.set_ylim(0, 7.2)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "sccg_confirmatory_kingston.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_budget_transfer(out_dir: Path) -> None:
    rp07 = json.loads(Path("benchmarks/sccg_rp07.json").read_text())["rp07"]
    lih_g = json.loads(Path("benchmarks/sccg_rp09_lih_guad.json").read_text())["rp09_lih_guadalupe"]["summary"]
    lih_b = json.loads(Path("benchmarks/sccg_rp09_lih_bost.json").read_text())["rp09_lih_boston"]["summary"]
    h4_g = json.loads(Path("benchmarks/sccg_rp09_h4.json").read_text())["rp09_h4_guadalupe"]["summary"]
    corr = json.loads(Path("benchmarks/sccg_rp09_correlated.json").read_text())["rp09_correlated"]
    rp08 = json.loads(Path("benchmarks/sccg_rp08_confirmatory.json").read_text())

    water_path = Path("benchmarks/sccg_rp09_water.json")
    water = json.loads(water_path.read_text())["rp09_water"]["summary"] if water_path.exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Panel A: RP-07 Actual Budget Curves (6M..64M)
    buds = [6, 8, 12, 16, 24, 32, 64]
    for prof, col_e, col_f, mk in (("guadalupe", "#333333", "#1f77b4", "o"), ("boston", "#888888", "#2ca02c", "s")):
        bc = rp07[prof]["budget_curves"]
        e_y = [bc[str(b)]["E_both"]["pred_rmse"] for b in buds]
        f_y = [bc[str(b)]["F_purez_hard2l"]["pred_rmse"] for b in buds]
        ax1.plot(buds, e_y, marker=mk, linestyle="--", color=col_e, lw=1.8, label=f"Arm E ({prof.title()})")
        ax1.plot(buds, f_y, marker=mk, linestyle="-", color=col_f, lw=2.2, label=f"F_purez_hard2l ({prof.title()})")
    ax1.axhline(rp07["guadalupe"]["budget_curves"]["64"]["E_both"]["pred_rmse"], color="#333333", ls=":", alpha=0.45)
    ax1.annotate(
        "F_purez_hard2l at 6M\nbeats Arm E at 64M!",
        xy=(6, rp07["guadalupe"]["budget_curves"]["6"]["F_purez_hard2l"]["pred_rmse"]),
        xytext=(10.5, 0.088),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
        fontsize=8.5,
        color="#1f77b4",
        fontweight="bold",
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(buds)
    ax1.set_xticklabels([f"{b}M" for b in buds])
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("Total shot budget (including fixed 4.80M pilot + cal)")
    ax1.set_ylabel("Predicted RMSE vs bank root (mHa)")
    ax1.set_title("A. RP-07 Actual Budget Curves: Fixed Calibration Floors")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Cross-system transfer & variance-regime map
    systems = [
        ("BeH₂\nGuad.", rp08["primary_result"]["arms"]["E_both_full"], rp08["primary_result"]["arms"]["F_purez_hard2l"]),
        ("BeH₂\nBoston", rp08["secondary_results"]["S2_beh2_boston_16M"]["arms"]["E_both_full"], rp08["secondary_results"]["S2_beh2_boston_16M"]["arms"]["F_purez_hard2l"]),
        ("LiH\nGuad.", lih_g["E_both"], lih_g["F_purez_hard2l"]),
        ("LiH\nBoston", lih_b["E_both"], lih_b["F_purez_hard2l"]),
        ("H₄\nGuad.", h4_g["E_both"], h4_g["F_purez_hard2l"]),
        ("BeH₂\nq=50%", corr["beh2_corr_q50"]["summary"]["E_both"], corr["beh2_corr_q50"]["summary"]["F_purez_hard2l"]),
        ("Hubbard4\n(safe)", corr["hubbard4_mott_sector_only"]["summary"]["E_both"], corr["hubbard4_mott_sector_only"]["summary"]["F_safe_hard2l"]),
    ]
    if water is not None:
        systems.insert(5, ("H₂O\nGuad.", water["E_both_full"], water["F_purez_hard2l_full"]))

    labels = [s[0] for s in systems]
    cal_red = [100.0 * (1.0 - s[2]["cal_ep2_var"] / max(s[1]["cal_ep2_var"], 1e-12)) for s in systems]
    mse_red = []
    for _, e_s, f_s in systems:
        e_m = e_s["bank_root_mse"] if "bank_root_mse" in e_s else e_s["sampled_rmse"] ** 2
        f_m = f_s["bank_root_mse"] if "bank_root_mse" in f_s else f_s["sampled_rmse"] ** 2
        mse_red.append(100.0 * (1.0 - f_m / max(e_m, 1e-12)))

    xs = np.arange(len(labels))
    wb = 0.36
    ax2.bar(xs - wb / 2, cal_red, width=wb, color="#1f77b4", label="Epoch-2 cal. var. reduction (%)", alpha=0.92)
    ax2.bar(xs + wb / 2, mse_red, width=wb, color="#2ca02c", label="Total sampled MSE reduction (%)", alpha=0.92)
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Reduction vs Arm E (%)")
    ax2.set_title("B. RP-09 Transfer Across Molecules & Correlated Systems")
    ax2.set_ylim(-5, 118)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "sccg_budget_transfer.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_mechanism_pareto(args.out_dir)
    make_fig2_ablations_stresses(args.out_dir)
    make_fig3_confirmatory_kingston(args.out_dir)
    make_fig4_budget_transfer(args.out_dir)
    print(f"Generated 4 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
