"""
step9_cnn_figure.py
===================
Build the updated ML-baseline comparison figure including the temporal CNN.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"
F = ROOT / "paper_v2_outputs" / "figures"

df = pd.read_csv(T / "table8_ml_baseline_with_cnn.csv")
methods = ["peak_anchored", "hgb", "temporal_cnn"]
labels  = {"peak_anchored": "Peak-anchored\n(rule-based)",
            "hgb": "HGB\n(gradient boosting)",
            "temporal_cnn": "Temporal CNN\n(this work)"}
colors = {"peak_anchored": "#1f77b4", "hgb": "#ff7f0e",
           "temporal_cnn": "#2ca02c"}

# 4 panels: HS / TO  x  F1 / MAE
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
tols = sorted(df["tol_ms"].unique())
x = np.arange(len(tols))
w = 0.27

for row, ev in enumerate(("HS", "TO")):
    for col, (metric, ylabel, ylim) in enumerate([
        ("f1", "F1 score", (0, 1.0)),
        ("mae_ms", "Matched MAE (ms)", (0, 150)),
    ]):
        ax = axes[row, col]
        for i, m in enumerate(methods):
            vals = []
            for t in tols:
                r = df[(df["model"] == m) & (df["event"] == ev)
                       & (df["tol_ms"] == t)]
                vals.append(r[metric].iloc[0] if not r.empty else np.nan)
            ax.bar(x + (i - 1) * w, vals, width=w,
                   label=labels[m], color=colors[m], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(t)} ms" for t in tols])
        ax.set_ylim(ylim)
        ax.set_xlabel("Tolerance")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ev} -- {metric.upper().replace('_MS','')}")
        ax.grid(axis="y", alpha=0.3)
        if row == 0 and col == 0:
            ax.legend(loc="upper left", fontsize=8)

fig.suptitle("ML baselines vs peak-anchored detector (LOTO, Pacini)")
fig.tight_layout()
fig.savefig(F / "Figure17_ml_baselines_with_cnn.png", dpi=300, bbox_inches="tight")
fig.savefig(F / "Figure17_ml_baselines_with_cnn.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved Figure17_ml_baselines_with_cnn.png")
