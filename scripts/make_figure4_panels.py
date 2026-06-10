"""
make_figure4_panels.py
======================
Save each of the four ablation panels as an individual PNG with no title
and no (A)-(D) label inside the image. The panel labels go in the LaTeX
subfigure captions instead.

Outputs:
  figures/Figure4a_prominence.png
  figures/Figure4b_pairing.png
  figures/Figure4c_msw_spacing.png
  figures/Figure4d_filter_cutoff.png
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
SUMMARY = ROOT / "results" / "ablation_summary.csv"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10.5,
    "axes.linewidth": 0.9,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.0,
})

blue = "#1F3B5B"
orange = "#D55E00"
light_grey = "#BFC8D2"

df = pd.read_csv(SUMMARY)
A = df[df["key"].str.startswith("A")].reset_index(drop=True)
B = df[df["key"].str.startswith("B")].reset_index(drop=True)
C = df[df["key"].str.startswith("C")].reset_index(drop=True)
D = df[df["key"].str.startswith("D")].reset_index(drop=True)


def style(ax, ylabel="F1 score (HS, ±150 ms)"):
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.50, 0.62)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, color=light_grey)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#888888")


def save(fig, name):
    out = FIG_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", out)


# ---------------- Panel A: prominence
fig, ax = plt.subplots(figsize=(5.6, 4.4))
xs = np.arange(len(A))
f1 = A["HS_f1"].values
A_x_labels = ["Adaptive\n0.30×IQR", "Fixed\n0.5 rad/s",
              "Fixed\n1.0 rad/s", "Fixed\n2.0 rad/s"]
A_default = 0
ax.plot(xs, f1, color=blue, linewidth=1.8, marker="o",
        markersize=9, markerfacecolor="white", markeredgewidth=1.7,
        markeredgecolor=blue, zorder=3)
ax.plot(xs[A_default], f1[A_default], marker="D", markersize=12,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None", label="default")
ax.set_xticks(xs)
ax.set_xticklabels(A_x_labels)
ax.set_xlabel("Prominence mode")
style(ax)
ax.legend(loc="lower left", frameon=False)
save(fig, "Figure4a_prominence.png")


# ---------------- Panel B: pairing (twin axes: F1 + recall)
fig, ax = plt.subplots(figsize=(5.6, 4.4))
xs = np.arange(len(B))
f1 = B["HS_f1"].values
B_x_labels = ["With", "Without"]
B_default = 0
ax.plot(xs, f1, color=blue, linewidth=1.8, marker="o",
        markersize=9, markerfacecolor="white", markeredgewidth=1.7,
        markeredgecolor=blue, zorder=3, label="F1")
ax.plot(xs[B_default], f1[B_default], marker="D", markersize=12,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None")
ax2 = ax.twinx()
ax2.plot(xs, B["HS_recall"].values, color=orange, linewidth=1.6,
         marker="s", markersize=7, alpha=0.65, linestyle="--", label="recall")
ax2.set_ylim(0.50, 0.90)
ax2.set_ylabel("Recall (HS, ±150 ms)", color=orange)
ax2.tick_params(axis="y", colors=orange)
for spine in ("top", "left"):
    ax2.spines[spine].set_visible(False)
ax2.spines["right"].set_color(orange)
ax.set_xticks(xs)
ax.set_xticklabels(B_x_labels)
ax.set_xlabel("Per-stride pairing")
style(ax)
ax.legend(loc="upper left", frameon=False)
ax2.legend(loc="upper right", frameon=False)
save(fig, "Figure4b_pairing.png")


# ---------------- Panel C: MSW spacing
fig, ax = plt.subplots(figsize=(5.6, 4.4))
C_x = [300, 450, 600, 800]
f1 = C["HS_f1"].values
C_default = 1
ax.plot(C_x, f1, color=blue, linewidth=1.8, marker="o",
        markersize=9, markerfacecolor="white", markeredgewidth=1.7,
        markeredgecolor=blue, zorder=3)
ax.plot(C_x[C_default], f1[C_default], marker="D", markersize=12,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None")
ax.axvspan(300, 600, color=orange, alpha=0.07, zorder=1)
ax.text(450, 0.605, "plateau 300–600 ms", fontsize=10, color=orange,
        ha="center", va="top", style="italic")
ax.set_xticks(C_x)
ax.set_xlabel("Mid-swing minimum spacing (ms)")
style(ax)
save(fig, "Figure4c_msw_spacing.png")


# ---------------- Panel D: filter cutoff
fig, ax = plt.subplots(figsize=(5.6, 4.4))
D_x = [5, 10, 15, 20, 30]
f1 = D["HS_f1"].values
D_default = 2
ax.plot(D_x, f1, color=blue, linewidth=1.8, marker="o",
        markersize=9, markerfacecolor="white", markeredgewidth=1.7,
        markeredgecolor=blue, zorder=3)
ax.plot(D_x[D_default], f1[D_default], marker="D", markersize=12,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None")
ax.set_xticks(D_x)
ax.set_xlabel("Low-pass cutoff (Hz)")
style(ax)
save(fig, "Figure4d_filter_cutoff.png")
