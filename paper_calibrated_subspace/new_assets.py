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


if __name__ == "__main__":
    main()
