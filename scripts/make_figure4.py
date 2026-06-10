"""
make_figure4.py
===============
Figure 4: 2x2 ablation panel grid for the peak-anchored detector.
Each panel plots HS F1 at +/-150 ms tolerance against one swept parameter,
with the default value highlighted by a filled diamond marker.
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
SUMMARY = ROOT / "results" / "ablation_summary.csv"

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["axes.linewidth"] = 0.9

blue = "#1F3B5B"
orange = "#D55E00"
light_grey = "#BFC8D2"

df = pd.read_csv(SUMMARY)

# Build per-axis sub-frames
A = df[df["key"].str.startswith("A")].reset_index(drop=True)
B = df[df["key"].str.startswith("B")].reset_index(drop=True)
C = df[df["key"].str.startswith("C")].reset_index(drop=True)
D = df[df["key"].str.startswith("D")].reset_index(drop=True)

A_x_labels = ["Adaptive\n0.30×IQR", "Fixed\n0.5 rad/s",
              "Fixed\n1.0 rad/s", "Fixed\n2.0 rad/s"]
A_default = 0
B_x_labels = ["With", "Without"]
B_default = 0
C_x = [300, 450, 600, 800]
C_default = 1   # index of 450 in C_x
D_x = [5, 10, 15, 20, 30]
D_default = 2   # index of 15 in D_x

fig, axes = plt.subplots(2, 2, figsize=(11, 7.0))

def style(ax, title, ylabel="F1 score (HS, ±150 ms)"):
    ax.set_title(title, fontsize=12, color=blue, pad=8, fontweight="bold",
                 loc="left")
    ax.set_ylabel(ylabel, fontsize=10, color="#222222")
    ax.set_ylim(0.50, 0.62)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, color=light_grey)
    ax.tick_params(axis="both", labelsize=9, color="#888888")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#888888")

# ---------------- Panel A: prominence
ax = axes[0, 0]
xs = np.arange(len(A))
f1 = A["HS_f1"].values
ax.plot(xs, f1, color=blue, linewidth=1.6, marker="o",
        markersize=8, markerfacecolor="white", markeredgewidth=1.6,
        markeredgecolor=blue, zorder=3)
ax.plot(xs[A_default], f1[A_default], marker="D", markersize=11,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None", label="default")
ax.set_xticks(xs)
ax.set_xticklabels(A_x_labels, fontsize=8.5)
ax.set_xlabel("Prominence mode", fontsize=10, color="#222222")
style(ax, "(A) Prominence mode")
ax.legend(loc="lower left", frameon=False, fontsize=9)

# ---------------- Panel B: pairing
ax = axes[0, 1]
xs = np.arange(len(B))
f1 = B["HS_f1"].values
ax.plot(xs, f1, color=blue, linewidth=1.6, marker="o",
        markersize=8, markerfacecolor="white", markeredgewidth=1.6,
        markeredgecolor=blue, zorder=3)
ax.plot(xs[B_default], f1[B_default], marker="D", markersize=11,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None")
# also annotate recall (since pairing trades recall for precision)
ax2 = ax.twinx()
ax2.plot(xs, B["HS_recall"].values, color=orange, linewidth=1.3,
         marker="s", markersize=6, alpha=0.55, linestyle="--", label="recall")
ax2.set_ylim(0.50, 0.90)
ax2.set_ylabel("Recall (HS, ±150 ms)", fontsize=10, color=orange)
ax2.tick_params(axis="y", labelsize=9, colors=orange)
for spine in ("top", "left"):
    ax2.spines[spine].set_visible(False)
ax2.spines["right"].set_color(orange)
ax.set_xticks(xs)
ax.set_xticklabels(B_x_labels, fontsize=9.5)
ax.set_xlabel("Per-stride pairing", fontsize=10, color="#222222")
style(ax, "(B) Per-stride pairing")
ax.legend(loc="upper left", frameon=False, fontsize=9, labels=["F1"])
ax2.legend(loc="upper right", frameon=False, fontsize=9)

# ---------------- Panel C: MSW spacing
ax = axes[1, 0]
f1 = C["HS_f1"].values
ax.plot(C_x, f1, color=blue, linewidth=1.6, marker="o",
        markersize=8, markerfacecolor="white", markeredgewidth=1.6,
        markeredgecolor=blue, zorder=3)
ax.plot(C_x[C_default], f1[C_default], marker="D", markersize=11,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None")
# shade the plateau
ax.axvspan(300, 600, color=orange, alpha=0.07, zorder=1)
ax.text(450, 0.605, "plateau 300–600 ms", fontsize=8.5, color=orange,
        ha="center", va="top", style="italic")
ax.set_xticks(C_x)
ax.set_xlabel("Mid-swing minimum spacing (ms)", fontsize=10, color="#222222")
style(ax, "(C) Mid-swing minimum spacing")

# ---------------- Panel D: filter cutoff
ax = axes[1, 1]
f1 = D["HS_f1"].values
ax.plot(D_x, f1, color=blue, linewidth=1.6, marker="o",
        markersize=8, markerfacecolor="white", markeredgewidth=1.6,
        markeredgecolor=blue, zorder=3)
ax.plot(D_x[D_default], f1[D_default], marker="D", markersize=11,
        markerfacecolor=orange, markeredgecolor=orange, zorder=4,
        linestyle="None")
ax.set_xticks(D_x)
ax.set_xlabel("Low-pass cutoff (Hz)", fontsize=10, color="#222222")
style(ax, "(D) Low-pass cutoff")

plt.tight_layout(pad=1.2, w_pad=2.5, h_pad=2.5)
out = FIG_DIR / "Figure4_ablation.png"
plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("Wrote", out)
