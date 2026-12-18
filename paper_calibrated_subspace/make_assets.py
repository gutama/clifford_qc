"""Regenerate the shot-cost figure and tables from the four trial archives."""
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "docs" / "restart"
NAMES = {"water": r"H$_2$O", "h4": r"H$_4$", "lih": "LiH", "beh2": r"BeH$_2$"}
LINES = [
    ("learned", "Learned blocks", "#006956", "o", "-"),
    ("trex", "Random masks", "#3257ad", "s", "--"),
    ("product", "Product", "#b15619", "^", "-."),
    ("no_gate", "Blocks without gate correction", "#775d79", "D", ":"),
]


def write_table(name, rows, heading):
    align = "lrrrrrcccc" if name == "costs.tex" else "l" + "r"*(len(heading)-1)
    text = [r"\begin{tabular}{" + align + "}", r"\toprule",
            " & ".join(heading)+r" \\", r"\midrule"]
    text.extend(" & ".join(row)+r" \\" for row in rows)
    text.extend([r"\bottomrule", r"\end{tabular}"])
    (HERE/name).write_text("\n".join(text)+"\n")


def interval_assets():
    """Show the coverage of three intervals on the same learned-block draws."""
    with (HERE/"intervals.csv").open() as f:
        records = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.9), sharex=True, sharey=True)
    series = [("shot", "Shot only", "#b15619", "o", "--"),
              ("cov", "Shot + calibration covariance", "#006956", "s", "-"),
              ("split", "Split conformal", "#3257ad", "^", ":")]
    table = []
    for (key, name), ax in zip(NAMES.items(), axes.flat, strict=True):
        vals = [r for r in records if r["bank"] == key and r["arm"] == "learned"]
        x = [int(row["budget_M"]) for row in vals]
        assert x == [6, 8, 12, 16, 24, 32, 64]
        at = vals[3]
        row = [name]
        ax.axhline(38, color="#54626a", linewidth=.8, ls=(0, (3, 3)))
        for k, label, color, marker, ls in series:
            y = [int(r[k+"_hits"]) for r in vals]
            ax.plot(x, y, marker=marker, color=color, lw=1.45, ms=3.5, ls=ls, label=label)
            row.extend([str(y[3]), f"{float(at[k+'_width']):.3f}"])
        row.append("%.1f--%.1f" % (100*float(at["cov_lower"]), 100*float(at["cov_upper"])))
        table.append(row)
        ax.set_title(name, fontsize=9.5, loc="left", fontweight="bold", pad=2)
        ax.set_xscale("log")
        ax.set_xticks(x, x)
        ax.set_yticks([0, 10, 20, 30, 40])
        ax.set_ylim(-1, 42)
        ax.grid(axis="y", color="#ebedef", lw=.6)
        ax.minorticks_off()
        ax.spines[["left", "bottom"]].set_color("#9da7aa")
        ax.tick_params(length=2, pad=3)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               columnspacing=1.6, frameon=False, fontsize=8.5)
    fig.subplots_adjust(top=.85, bottom=.14, left=.095, right=.985, wspace=.09, hspace=.32)
    fig.text(.01, .49, "Covered families (of 40)", rotation=90, va="center", fontsize=9)
    fig.text(.54, .012, "Total shots (millions)", ha="center", fontsize=9)
    fig.savefig(HERE/"intervals.pdf", metadata={"CreationDate": None, "ModDate": None})
    write_table("coverage.tex", table, ["Bank", "Shot", "Width", "Cov.", "Width",
                                        "Split", "Width", r"Cov. CI (\%)"])


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.55))
    costs, contrasts = [], []
    for ax, (key, name) in zip(axes.flat, NAMES.items(), strict=True):
        doc = json.loads(gzip.decompress((DATA/f"mixed_channel_{key}.json.gz").read_bytes()))
        rows, s = doc["rows"], doc["summary"]
        assert [r["family"] for r in rows] == list(range(304, 383))
        cell, first = [], []
        ax.axhline(1.6, color="#66747b", linewidth=.9, ls=(0, (3, 4)))
        for arm, label, color, marker, ls in LINES:
            curve = s["curves"][arm]
            xs = [o["budget"] for o in curve]
            ys = [o["rms"] for o in curve]
            e = np.array([[o[arm][0] for o in r["results"]] for r in rows])
            np.testing.assert_allclose(ys, np.sqrt(np.mean(e[39:]**2, 0)))
            cost = next((x for x, y in zip(xs, ys, strict=True) if y <= 1.6), None)
            assert s["costs"][arm]["first"] == cost
            first.append(str(cost or "---"))
            cell.append(f"{ys[3]:.3f}")
            ax.plot(xs, ys, color=color, marker=marker, ms=3.6, lw=1.6, ls=ls, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(.15, 10)
        ax.set_xticks(xs, xs)
        ax.set_yticks([.2, .5, 1.6, 4, 8], ["0.2", "0.5", "1.6", "4", "8"])
        ax.minorticks_off()
        ax.set_title(name, loc="left", fontsize=10, fontweight="bold", pad=4)
        ax.spines[["left", "bottom"]].set_color("#9da7aa")
        ax.tick_params(length=2, pad=3)
        ax.grid(axis="y", color="#ebedef", linewidth=.55)
        a = s["curves"]["learned"][3]
        costs.append([name]+cell+[str(a["hits"]), *first])
        q = s["contrasts"]["trex"]
        l, h = q["interval"]
        contrasts.append([name, f"${q['mean_mse_diff']:+.3f}$", f"$[{l:.3f}, {h:.3f}]$",
                          f"{s['curves']['no_zz'][0]['rms']:.3f}",
                          f"{s['curves']['device'][0]['rms']:.3f}"])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4,
               columnspacing=1.3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(top=.86, bottom=.12, left=.105, right=.985, wspace=.22, hspace=.43)
    fig.text(.008, .49, "RMS error (mHa)", rotation=90, va="center", fontsize=10)
    fig.text(.52, .012, "Total shots (millions)", ha="center", fontsize=10)
    fig.savefig(HERE/"curves.pdf", metadata={"CreationDate": None, "ModDate": None})
    write_table("costs.tex", costs, ["Bank", "Blocks", "Masks", "Product", "No gate", "Within 1.6", "B", "M", "P", "N"])
    interval_assets()
    write_table("contrasts.tex", contrasts, ["Bank", r"$\Delta\,\mathrm{MSE}$", r"95\% interval", "ZZ off", "Marginal only"])


if __name__ == "__main__":
    main()
