"""Draw the measurement pipeline schematic (Figure 1) as pipeline.pdf."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
INK = "#142C3A"
ARROW = "#42545e"
# Shot resources share the colours of the allocation figure; classical steps use grey.
LANES = [
    ("Classical, no shots", "#6B6B6B"),
    ("Pilot", "#365cad"),
    ("Endpoint", "#006956"),
    ("Calibration", "#b35619"),
]
REFRESH = "#886293"
WIDTH, ROW, BOX_W, BOX_H, TOP = 6.3, 0.76, 1.5, 0.56, 0.38
# (lane, row, colour, title, body)
BOXES = {
    "bank": (0, 0, None, "Bank (S1)", "trial vectors $G_j|F\\rangle$;\n$H$, $S$ as Pauli words"),
    "settings": (0, 1, None, "Settings (S4)", "Clifford circuits; readers\nmap words to parities"),
    "calibration": (3, 1, None, "Before the pilot", "assignment register 320k;\nearly gate probes 80k"),
    "pilot": (1, 2, None, "Pilot 3.92M", "uniform, then adaptive;\nthe fit freezes $v$ and $s$"),
    "plan": (2, 3, None, "Plan (Section 2)", "weights with $APw=Ac$,\npenalty $U$, counts $n_g$"),
    "endpoint": (2, 4, None, "Endpoint shots", "rest of the budget,\n11.1–11.2M at 16M"),
    "refresh": (3, 4, REFRESH, "Refresh 60k/qubit", "refits gate attenuation\nbefore scoring"),
    "estimate": (2, 5, None, "Estimate (Section 5)", "$\\widehat E=s+\\widehat R/\\widehat D$,\n$\\pm1.96\\sqrt{\\widehat V}$"),
    "score": (0, 5, None, "Score (simulation)", "against $E(v)$ and $E_*$\nfrom noiseless $H$, $S$"),
}
ARROWS = [
    ("bank", "settings", None),
    ("settings", "pilot", None),
    ("calibration", "pilot", None),
    ("pilot", "plan", "$v$, $s$"),
    ("calibration", "plan", None),
    ("plan", "endpoint", None),
    ("endpoint", "estimate", None),
    ("refresh", "estimate", None),
    ("estimate", "score", None),
]


def tint(color, amount):
    r, g, b = to_rgb(color)
    return (1 - amount * (1 - r), 1 - amount * (1 - g), 1 - amount * (1 - b))


def centre(name):
    lane, row = BOXES[name][:2]
    lane_w = WIDTH / len(LANES)
    return lane_w * (lane + 0.5), TOP + ROW * (row + 0.5)


def edge(name, toward):
    """Point where the segment from this box's centre toward another point leaves the box."""
    (x, y), (tx, ty) = centre(name), toward
    dx, dy = tx - x, ty - y
    scale = min(
        (BOX_W / 2) / abs(dx) if dx else float("inf"),
        (BOX_H / 2) / abs(dy) if dy else float("inf"),
    )
    return x + dx * scale, y + dy * scale


def draw(out):
    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "text.color": INK,
        }
    )
    height = TOP + ROW * 6
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)
    ax.axis("off")
    lane_w = WIDTH / len(LANES)
    for i, (name, color) in enumerate(LANES):
        ax.text(lane_w * (i + 0.5), 0.14, name, ha="center", va="center", fontsize=9, weight="bold", color=INK)
        ax.plot([lane_w * i + 0.06, lane_w * (i + 1) - 0.06], [0.27, 0.27], color=color, lw=1.6, solid_capstyle="butt")
        if i:
            ax.plot([lane_w * i] * 2, [0.33, height - 0.02], color="#d3dcdf", lw=0.6, ls=(0, (2, 2)))
    for key, (lane, row, color, title, body) in BOXES.items():
        color = color or LANES[lane][1]
        x, y = centre(key)
        ax.add_patch(
            FancyBboxPatch(
                (x - BOX_W / 2, y - BOX_H / 2),
                BOX_W,
                BOX_H,
                boxstyle="round,pad=0,rounding_size=0.05",
                facecolor=tint(color, 0.13),
                edgecolor=color,
                lw=1.1,
                ls="--" if key == "score" else "-",
            )
        )
        ax.text(x, y - 0.15, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x, y + 0.095, body, ha="center", va="center", fontsize=8, linespacing=1.25)
    for start, end, label in ARROWS:
        a = edge(start, centre(end))
        b = edge(end, centre(start))
        ax.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=ARROW, lw=0.9, shrinkA=2, shrinkB=2)
        )
        if label:
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            ax.text(mx + 0.06, my - 0.08, label, ha="left", va="center", fontsize=8)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    return fig


if __name__ == "__main__":
    plt.close(draw(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "pipeline.pdf"))
