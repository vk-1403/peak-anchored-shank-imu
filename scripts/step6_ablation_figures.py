"""
step6_ablation_figures.py
=========================
Build matching figures for the four NEW ablation axes Prof. Piran
requested in comment #10:
  - walking-speed sensitivity (Camargo)
  - subject-level variability (Camargo)
  - L/R asymmetry (Pacini)
  - stride-duration variability (Pacini)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"
F = ROOT / "paper_v2_outputs" / "figures"
F.mkdir(parents=True, exist_ok=True)


def fig13_walking_speed():
    d = pd.read_csv(T / "table7c_walking_speed_camargo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    speeds = ["slow", "normal", "fast"]
    x = np.arange(len(speeds))
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = d[(d["event"] == ev) & (d["tol_ms"] == 150)]
        f1 = [sub[sub["speed"] == s]["f1"].iloc[0] for s in speeds]
        mae = [sub[sub["speed"] == s]["mae_ms"].iloc[0] for s in speeds]
        mae_lo = [sub[sub["speed"] == s]["mae_ci_lo"].iloc[0] for s in speeds]
        mae_hi = [sub[sub["speed"] == s]["mae_ci_hi"].iloc[0] for s in speeds]
        ax2 = ax.twinx()
        ax.bar(x - 0.2, f1, width=0.4, label="F1", color="#1f77b4", alpha=0.85)
        ax2.errorbar(x + 0.2, mae,
                      yerr=[np.array(mae) - np.array(mae_lo),
                            np.array(mae_hi) - np.array(mae)],
                      fmt="s", color="#d62728", markersize=8, capsize=4,
                      label="MAE")
        ax.set_xticks(x)
        ax.set_xticklabels(speeds)
        ax.set_ylim(0, 0.6)
        ax2.set_ylim(0, 150)
        ax.set_ylabel("F1 @ +/-150 ms", color="#1f77b4")
        ax2.set_ylabel("Matched MAE (ms) [95% CI]", color="#d62728")
        ax.set_title(f"{ev} -- walking-speed sensitivity (Camargo)")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(F / "Figure13_walking_speed.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure13_walking_speed.png saved")


def fig14_subject_variability():
    d = pd.read_csv(T / "table7d_subject_variability_camargo.csv")
    sub_hs = (d[(d["event"] == "HS") & (d["tol_ms"] == 150)]
              .sort_values("f1", ascending=False))
    sub_to = (d[(d["event"] == "TO") & (d["tol_ms"] == 150)]
              .sort_values("f1", ascending=False))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    for ax, sub, ev, color in ((axes[0], sub_hs, "HS", "#1f77b4"),
                                (axes[1], sub_to, "TO", "#d62728")):
        x = np.arange(len(sub))
        ax.bar(x, sub["f1"], color=color, alpha=0.85)
        ax.axhline(sub["f1"].mean(), color="black", ls="--", lw=1.2,
                    label=f"mean = {sub['f1'].mean():.3f}")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["subject"], rotation=60, fontsize=8)
        ax.set_ylim(0, 0.6)
        ax.set_ylabel(f"{ev} F1 @ +/-150 ms")
        ax.set_title(f"{ev} subject variability (Camargo, 22 subjects)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(F / "Figure14_subject_variability.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure14_subject_variability.png saved")


def fig15_LR_asymmetry():
    d = pd.read_csv(T / "table7a_LR_asymmetry.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sides = ["lshank", "rshank"]
    x = np.arange(len(sides))
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = d[(d["event"] == ev) & (d["tol_ms"] == 150)]
        prec = [sub[sub["side"] == s]["precision"].iloc[0] for s in sides]
        rec = [sub[sub["side"] == s]["recall"].iloc[0] for s in sides]
        f1 = [sub[sub["side"] == s]["f1"].iloc[0] for s in sides]
        w = 0.25
        ax.bar(x - w, prec, width=w, label="Precision", color="#1f77b4", alpha=0.85)
        ax.bar(x, rec, width=w, label="Recall", color="#2ca02c", alpha=0.85)
        ax.bar(x + w, f1, width=w, label="F1", color="#d62728", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(["Left shank", "Right shank"])
        ax.set_ylim(0, 0.9)
        ax.set_ylabel("Score @ +/-150 ms")
        ax.set_title(f"{ev} -- L/R asymmetry (Pacini)")
        ax.grid(axis="y", alpha=0.3)
        if ev == "HS":
            ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(F / "Figure15_LR_asymmetry.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure15_LR_asymmetry.png saved")


def fig16_stride_variability():
    d = pd.read_csv(T / "table7b_stride_duration_variability.csv")
    d = d.dropna(subset=["stride_bin"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    bins = ["Q1 (fast)", "Q2", "Q3", "Q4 (slow)"]
    x = np.arange(len(bins))
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = d[(d["event"] == ev) & (d["tol_ms"] == 150)]
        f1 = [sub[sub["stride_bin"] == b]["f1"].iloc[0] for b in bins]
        mae = [sub[sub["stride_bin"] == b]["mae_ms"].iloc[0] for b in bins]
        mae_lo = [sub[sub["stride_bin"] == b]["mae_ci_lo"].iloc[0] for b in bins]
        mae_hi = [sub[sub["stride_bin"] == b]["mae_ci_hi"].iloc[0] for b in bins]
        ax2 = ax.twinx()
        ax.bar(x - 0.2, f1, width=0.4, label="F1", color="#1f77b4", alpha=0.85)
        ax2.errorbar(x + 0.2, mae,
                      yerr=[np.array(mae) - np.array(mae_lo),
                            np.array(mae_hi) - np.array(mae)],
                      fmt="s", color="#d62728", markersize=8, capsize=4,
                      label="MAE")
        ax.set_xticks(x); ax.set_xticklabels(bins)
        ax.set_ylim(0, 0.8)
        ax2.set_ylim(0, 120)
        ax.set_ylabel("F1 @ +/-150 ms", color="#1f77b4")
        ax2.set_ylabel("Matched MAE (ms) [95% CI]", color="#d62728")
        ax.set_title(f"{ev} -- stride-duration variability (Pacini)")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(F / "Figure16_stride_variability.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure16_stride_variability.png saved")


if __name__ == "__main__":
    print("Building figures for the 4 new ablation axes...")
    fig13_walking_speed()
    fig14_subject_variability()
    fig15_LR_asymmetry()
    fig16_stride_variability()
    print()
    print("DONE. New figures in:", F)
