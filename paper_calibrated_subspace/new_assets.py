"""Typeset the two-target table and draw the post hoc diagnostics."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
labels = [r"H$_2$O", r"H$_4$", "LiH", r"BeH$_2$"]
meta = {"CreationDate": None, "ModDate": None}


def read(file):
    with (HERE / file).open() as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def main():
    records = read("targets.csv")
    valid = read("validation.csv")
    comp = [r for r in read("intervals.csv") if r["arm"] == "learned" and r["budget_M"] == "16"]
    rows = [r for r in records if r["budget_M"] == "16"]
    assert [r["bank"] for r in rows] == [r["bank"] for r in comp] == [r["bank"] for r in valid]
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "text.color": "#142C3A",
            "axes.edgecolor": "#94a6ae",
        }
    )
    table = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Bank & 6M & 8M & 12M & 16M & 24M & 32M & 64M \\",
        r"\midrule",
    ]
    for label, r in zip(labels, rows, strict=True):
        data = [a for a in records if a["bank"] == r["bank"]]
        table.append(
            label + " & " + " & ".join(a["root_hits"] + "/" + a["endpoint_hits"] for a in data) + r" \\"
        )
    (HERE / "two_targets.tex").write_text("\n".join([*table, r"\bottomrule", r"\end{tabular}"]) + "\n")
    x = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.28))
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9eb", lw=0.6)
        ax.set_xticks(x, labels)
        ax.tick_params(length=0, pad=4)
    ax = axes[0]
    ax.bar(
        x - 0.18,
        values(rows, "selection"),
        0.36,
        label="Selection",
        color="#365cad",
        yerr=values(rows, "selection_sd") / np.sqrt(40),
        error_kw=dict(elinewidth=0.95, capsize=2),
    )
    ax.bar(
        x + 0.18,
        values(rows, "endpoint"),
        0.36,
        label="Endpoint",
        color="#b35619",
        yerr=values(rows, "endpoint_se"),
        error_kw=dict(elinewidth=0.95, capsize=2),
    )
    ax.set_ylim(-0.18, 0.56)
    ax.set_title("Mean signed error (mHa)", loc="left", fontsize=10, weight="bold")
    ax.axhline(0, color="#263c45", lw=0.65)
    ax = axes[1]
    ax.bar(x - 0.18, values(comp, "shot_rms_se"), 0.36, label="Counting", color="#006956")
    cal = np.hypot(values(comp, "register_rms_se"), values(comp, "refresh_rms_se"))
    ax.bar(x + 0.18, cal, 0.36, label="Calibration", color="#886293")
    ax.set_title("RMS standard error (mHa)", loc="left", fontsize=10, weight="bold")
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=2)
    fig.subplots_adjust(left=0.064, right=0.987, bottom=0.29, top=0.85, wspace=0.26)
    fig.savefig(HERE / "components.pdf", metadata=meta)
    fig, ax = plt.subplots(figsize=(7.25, 2.05))
    left = np.zeros(4)
    for key, name, color in zip(
        ("pilot", "assignment", "refresh", "endpoint"),
        ("Pilot", "Assignment", "Refresh", "Endpoint"),
        ("#365cad", "#b35619", "#886293", "#006956"),
        strict=True,
    ):
        v = values(valid, key) / 1e6
        ax.barh(x, v, 0.62, left=left, color=color, label=name)
        for i, z in enumerate(v):
            if z > 0.90:
                ax.text(
                    left[i] + z / 2, i, f"{z:.2f}", ha="center", va="center", color="white", fontsize=8.5
                )
        left += v
    np.testing.assert_allclose(left, 15.92)
    ax.set_yticks(x, labels)
    ax.set_xticks(range(0, 17, 2))
    ax.set_xlim(0, 16)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Millions of shots  (0.08M early probes excluded from bars)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.78, bottom=0.25)
    fig.savefig(HERE / "budgets.pdf", metadata=meta)
    draw_kingston_hardware()


def draw_kingston_hardware():
    """Draw the hardware figure for IBM Kingston two-epoch comparison and Epoch 2 2-depth ablation."""
    import sys

    root = HERE.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from paper_calibrated_subspace.check_hardware import Z95, check

    ep1, ep2 = check(write=False)

    # Drawn at its printed width (0.96 of a 6.3 in text block) so no text shrinks below 7 pt.
    fig, axes = plt.subplots(1, 2, figsize=(6.05, 2.35), gridspec_kw={"width_ratios": [1.18, 1.0]})
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9eb", lw=0.6)
        ax.tick_params(length=0, pad=4, labelsize=8)

    # Left panel: Epoch 1 (adjacent) vs Epoch 2 (disjoint) 4 distinct arms vs bank_root
    ax = axes[0]
    arms = ("raw", "no_gate", "product", "trex")
    arm_names = ("Raw", "No gate", "Product /\nlearned", "TREX")
    x = np.arange(len(arms))
    y1 = [ep1["arms"][a]["err_root_mha"] for a in arms]
    e1 = [Z95 * ep1["arms"][a]["total_se_mha"] for a in arms]
    common = {**ep2["arms"], **ep2["ablation"]["measured:single"]}
    y2 = [common[a]["err_root_mha"] for a in arms]
    e2 = [Z95 * common[a]["total_se_mha"] for a in arms]

    # Neutral epoch colours: orange and green already mean assignment and endpoint shots.
    ax.axhspan(-1.6, 1.6, color="#6B6B6B", alpha=0.08, zorder=0)
    ax.axhline(1.6, color="#6B6B6B", lw=0.7, ls="--", alpha=0.8)
    ax.axhline(-1.6, color="#6B6B6B", lw=0.7, ls="--", alpha=0.8)
    ax.axhline(0.0, color="#263c45", lw=0.65)
    ax.bar(
        x - 0.18, y1, 0.34, color="#34424a", label="Epoch 1 (adjacent)",
        yerr=e1, error_kw=dict(elinewidth=0.9, capsize=2, ecolor="#142C3A"),
    )
    ax.bar(
        x + 0.18, y2, 0.34, color="#8d989e", edgecolor="white", hatch="////", linewidth=0,
        label="Epoch 2 (separated)",
        yerr=e2, error_kw=dict(elinewidth=0.9, capsize=2, ecolor="#142C3A"),
    )
    ax.set_xticks(x, arm_names)
    ax.set_ylabel("Error vs. bank root (mHa)")
    ax.set_ylim(-2.4, 15.6)
    ax.set_yticks(range(0, 16, 5))
    ax.set_title("A. Single-depth fit in both epochs", loc="left", fontsize=9, weight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)

    # Right panel: Epoch 2 2-depth probe model ablation (as measured vs q1 median sensitivity)
    ax = axes[1]
    ab = ep2["ablation"]
    models = ("single", "slope", "eff1")
    m_names = ("Single\n(d=64)", "2-depth\nslope", "2-depth\ndepth-1")
    xm = np.arange(len(models))
    ax.axhspan(-1.6, 1.6, color="#6B6B6B", alpha=0.08, zorder=0)
    ax.axhline(1.6, color="#6B6B6B", lw=0.7, ls="--", alpha=0.8)
    ax.axhline(-1.6, color="#6B6B6B", lw=0.7, ls="--", alpha=0.8)
    ax.axhline(0.0, color="#263c45", lw=0.65)

    series = [
        ("measured", "product", -0.21, "#365cad", "o", "Product (meas.)"),
        ("measured", "trex", -0.07, "#886293", "s", "TREX (meas.)"),
        ("q1_median", "product", +0.07, "#365cad", "o", "Product (q1 med.)"),
        ("q1_median", "trex", +0.21, "#886293", "s", "TREX (q1 med.)"),
    ]
    for tag, arm, dx, color, marker, lbl in series:
        ys = [ab[f"{tag}:{m}"][arm]["err_root_mha"] for m in models]
        es = [Z95 * ab[f"{tag}:{m}"][arm]["total_se_mha"] for m in models]
        mfc = color if tag == "measured" else "white"
        ax.errorbar(
            xm + dx, ys, yerr=es, fmt=marker, color=color, mfc=mfc,
            ms=4.8, mew=1.1, elinewidth=1.0, capsize=2.2, label=lbl,
        )
    ax.set_xticks(xm, m_names)
    ax.set_ylim(-1.75, 4.15)
    ax.set_title("B. Epoch 2 under three gate fits", loc="left", fontsize=9, weight="bold")
    # Above the data and the shaded band, not on them.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.0),
        frameon=False,
        fontsize=7.0,
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.55,
        borderaxespad=0.2,
    )

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.22, top=0.88, wspace=0.24)
    fig.savefig(HERE / "kingston_hardware.pdf", metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    main()
