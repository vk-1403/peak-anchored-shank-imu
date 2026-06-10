"""
step12_more_figures.py
======================
Three more clean figures to round out the set:
  Fig_07_camargo_terrain.png       Camargo cross-dataset per-terrain
  Fig_08_LR_asymmetry.png          Left vs right shank
  Fig_09_walking_speed.png         Walking-speed sensitivity (Camargo)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"
F = ROOT / "paper_v2_outputs" / "figures"

rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11, "axes.titlesize": 12,
    "axes.titleweight": "regular",
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.0, "lines.linewidth": 1.6,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_HS = "#C0392B"
C_TO = "#2980B9"
C_GOOD = "#27AE60"


# ===========================================================================
# Fig 07  -- Camargo per-terrain results
# ===========================================================================
def fig_07_terrain():
    d = pd.read_csv(T / "table9_camargo_cross_dataset.csv")
    # Use terrain_v2 column
    terrains = ["level", "ramp_other", "stair_other"]
    terrain_labels = ["Level\nground", "Ramp\n(asc + desc)", "Stair\n(asc + desc)"]
    x = np.arange(len(terrains))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    # Left: HS + TO recall side-by-side
    ax = axes[0]
    width = 0.36
    for i, (ev, color) in enumerate([("HS", C_HS), ("TO", C_TO)]):
        recalls = []
        for terr in terrains:
            row = d[(d["terrain_v2"] == terr) & (d["event"] == ev)]
            recalls.append(row["recall_at_150ms"].iloc[0] if not row.empty else 0)
        bars = ax.bar(x + (i - 0.5) * width, recalls, width=width,
                        color=color, label=ev, alpha=0.92, edgecolor="white",
                        lw=0.7)
        for xi, v in zip(x + (i - 0.5) * width, recalls):
            ax.text(xi, v + 0.012, f"{v*100:.1f}%", ha="center",
                      fontsize=8, color=color)
    ax.set_xticks(x); ax.set_xticklabels(terrain_labels)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("Recall @ +/-150 ms")
    ax.set_title("(a) Recall against force-plate ground truth",
                   loc="left", pad=8)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    # Right: matched MAE
    ax = axes[1]
    for i, (ev, color) in enumerate([("HS", C_HS), ("TO", C_TO)]):
        maes = []
        for terr in terrains:
            row = d[(d["terrain_v2"] == terr) & (d["event"] == ev)]
            maes.append(row["matched_MAE_ms"].iloc[0] if not row.empty else 0)
        ax.bar(x + (i - 0.5) * width, maes, width=width,
                 color=color, label=ev, alpha=0.92, edgecolor="white", lw=0.7)
        for xi, v in zip(x + (i - 0.5) * width, maes):
            ax.text(xi, v + 2, f"{v:.0f}", ha="center",
                      fontsize=8, color=color)
    ax.set_xticks(x); ax.set_xticklabels(terrain_labels)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Matched-event MAE (ms)")
    ax.set_title("(b) Timing accuracy on matched events",
                   loc="left", pad=8)
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    fig.suptitle("Camargo cross-dataset zero-shot evaluation "
                  "(22 subjects, 2,990 trials, no retuning)",
                  fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(F / "Fig_07_camargo_terrain.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_07_camargo_terrain.png")


# ===========================================================================
# Fig 08  -- Left vs Right shank asymmetry
# ===========================================================================
def fig_08_lr():
    d = pd.read_csv(T / "table7a_LR_asymmetry.csv")
    sides = ["lshank", "rshank"]
    side_labels = ["Left shank", "Right shank"]
    x = np.arange(2)
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for i, (ev, color) in enumerate([("HS", C_HS), ("TO", C_TO)]):
        f1s = []
        for s in sides:
            row = d[(d["side"] == s) & (d["event"] == ev)
                    & (d["tol_ms"] == 150)]
            f1s.append(row["f1"].iloc[0] if not row.empty else 0)
        ax.bar(x + (i - 0.5) * width, f1s, width=width,
                 color=color, label=ev, alpha=0.92, edgecolor="white", lw=0.7)
        for xi, v in zip(x + (i - 0.5) * width, f1s):
            ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=9,
                      color=color)
    ax.set_xticks(x); ax.set_xticklabels(side_labels)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("F1 score @ +/-150 ms")
    ax.set_title("Bilateral symmetry of detector performance "
                   "(Pacini, 27 trials per side)",
                   loc="left", pad=10)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(F / "Fig_08_LR_asymmetry.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_08_LR_asymmetry.png")


# ===========================================================================
# Fig 09  -- Walking-speed sensitivity (Camargo)
# ===========================================================================
def fig_09_speed():
    d = pd.read_csv(T / "table7c_walking_speed_camargo.csv")
    speeds = ["slow", "normal", "fast"]
    speed_labels = ["Slow", "Normal", "Fast"]
    x = np.arange(3)
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    # Left: F1
    ax = axes[0]
    for i, (ev, color) in enumerate([("HS", C_HS), ("TO", C_TO)]):
        f1s = []
        for s in speeds:
            r = d[(d["speed"] == s) & (d["event"] == ev) & (d["tol_ms"] == 150)]
            f1s.append(r["f1"].iloc[0] if not r.empty else 0)
        ax.bar(x + (i - 0.5) * width, f1s, width=width,
                 color=color, label=ev, alpha=0.92, edgecolor="white", lw=0.7)
        for xi, v in zip(x + (i - 0.5) * width, f1s):
            ax.text(xi, v + 0.006, f"{v:.2f}", ha="center", fontsize=8,
                      color=color)
    ax.set_xticks(x); ax.set_xticklabels(speed_labels)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("F1 score @ +/-150 ms")
    ax.set_title("(a) F1 vs walking speed", loc="left", pad=8)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    # Right: MAE with CI
    ax = axes[1]
    for i, (ev, color) in enumerate([("HS", C_HS), ("TO", C_TO)]):
        maes, los, his = [], [], []
        for s in speeds:
            r = d[(d["speed"] == s) & (d["event"] == ev) & (d["tol_ms"] == 150)]
            if not r.empty:
                maes.append(r["mae_ms"].iloc[0])
                los.append(r["mae_ci_lo"].iloc[0])
                his.append(r["mae_ci_hi"].iloc[0])
            else:
                maes.append(0); los.append(0); his.append(0)
        ax.errorbar(x + (i - 0.5) * 0.12, maes,
                      yerr=[np.array(maes)-np.array(los),
                            np.array(his)-np.array(maes)],
                      fmt="o", markersize=9, color=color,
                      ecolor=color, capsize=4, lw=0,
                      label=ev)
    ax.set_xticks(x); ax.set_xticklabels(speed_labels)
    ax.set_ylim(0, 140)
    ax.set_ylabel("Matched MAE (ms, 95% CI)")
    ax.set_title("(b) Timing error vs walking speed", loc="left", pad=8)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    fig.suptitle("Walking-speed sensitivity on Camargo level-ground "
                  "(slow / normal / fast cadence)",
                  fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(F / "Fig_09_walking_speed.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_09_walking_speed.png")


def main():
    fig_07_terrain()
    fig_08_lr()
    fig_09_speed()


if __name__ == "__main__":
    main()
