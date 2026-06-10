"""
step3_build_figures.py
======================
Generate updated figures for the paper-v2 revision.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"
F = ROOT / "paper_v2_outputs" / "figures"
F.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 6: Method comparison bar chart (replacing the bad Table-6 figure)
# ---------------------------------------------------------------------------
def fig6_method_comparison():
    df = pd.read_csv(T / "table6_method_comparison_fixed.csv")
    df = df[df["tol_ms"] == 150]
    methods_order = ["anchored", "anchored_nopair", "fsm", "fixed"]
    labels_map = {"anchored": "Peak-anchored\n(with pairing)",
                  "anchored_nopair": "Without pairing",
                  "fsm": "Four-state FSM",
                  "fixed": "Fixed threshold"}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for ax, ev in zip(axes, ("HS", "TO")):
        sub = df[df["event"] == ev]
        x = np.arange(3)
        for i, m in enumerate(methods_order):
            row = sub[sub["method"] == m]
            if row.empty:
                continue
            vals = [row["precision"].iloc[0], row["recall"].iloc[0],
                    row["f1"].iloc[0]]
            ax.bar(x + i*0.2 - 0.3, vals, width=0.18,
                   label=labels_map[m], color=colors[i])
        ax.set_xticks(x)
        ax.set_xticklabels(["Precision", "Recall", "F1"])
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{ev} @ +/-150 ms")
        ax.grid(axis="y", alpha=0.3)
        if ev == "HS":
            ax.legend(loc="upper left", fontsize=8, ncol=2)
        ax.set_ylabel("score")
    fig.tight_layout()
    fig.savefig(F / "Figure6_method_comparison.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(F / "Figure6_method_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Figure6_method_comparison.png saved")


# ---------------------------------------------------------------------------
# Figure 7: Pairing ablation (recall vs precision trade-off)
# ---------------------------------------------------------------------------
def fig7_pairing_tradeoff():
    df = pd.read_csv(T / "table6_method_comparison_fixed.csv")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for m, color, marker in (("anchored", "#1f77b4", "o"),
                              ("anchored_nopair", "#ff7f0e", "s"),
                              ("fsm", "#2ca02c", "^"),
                              ("fixed", "#d62728", "v")):
        for ev, mfc in (("HS", color), ("TO", "white")):
            sub = df[(df["method"] == m) & (df["event"] == ev)]
            ax.plot(sub["recall"], sub["precision"], marker=marker,
                    color=color, mfc=mfc, mec=color, markersize=10,
                    linestyle="-", lw=1.2,
                    label=f"{m} ({ev})" if ev == "HS" else None)
    ax.set_xlim(0.3, 1.0); ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall trade-off across detectors\n(filled = HS, hollow = TO)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "Figure7_pairing_tradeoff.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure7_pairing_tradeoff.png saved")


# ---------------------------------------------------------------------------
# Figure 8: Stride-duration variability
# ---------------------------------------------------------------------------
def fig8_stride_variability():
    df = pd.read_csv(T / "table7b_stride_duration_variability.csv")
    df = df[df["tol_ms"] == 150].dropna(subset=["stride_bin"])
    if df.empty:
        print("  Figure 8: no data, skipping")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = df["stride_bin"].unique()
    x = np.arange(len(bins))
    for i, ev in enumerate(("HS", "TO")):
        sub = df[df["event"] == ev]
        if sub.empty:
            continue
        ax.bar(x + i*0.3 - 0.15, sub["f1"], width=0.3,
               label=ev, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(bins)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Stride duration bin")
    ax.set_ylabel("F1 @ +/-150 ms")
    ax.set_title("Detector F1 vs stride-duration variability")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(F / "Figure8_stride_variability.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure8_stride_variability.png saved")


# ---------------------------------------------------------------------------
# Figure 9: L/R asymmetry
# ---------------------------------------------------------------------------
def fig9_LR_asymmetry():
    df = pd.read_csv(T / "table7a_LR_asymmetry.csv")
    df = df[df["tol_ms"] == 150]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    events = ["HS", "TO"]
    x = np.arange(len(events))
    for i, side in enumerate(("lshank", "rshank")):
        sub = df[df["side"] == side]
        vals = [sub[sub["event"] == ev]["f1"].iloc[0] for ev in events]
        ax.bar(x + i*0.3 - 0.15, vals, width=0.3,
               label=side, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(events)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Event"); ax.set_ylabel("F1 @ +/-150 ms")
    ax.set_title("Left vs Right shank asymmetry")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(F / "Figure9_LR_asymmetry.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure9_LR_asymmetry.png saved")


# ---------------------------------------------------------------------------
# Figure 10: ML baseline comparison
# ---------------------------------------------------------------------------
def fig10_ml_baseline():
    df = pd.read_csv(T / "table8_ml_baseline_comparison.csv")
    df_100 = df[df["tol_ms"] == 100]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    models = df_100["model"].unique()
    x = np.arange(len(models))
    for i, ev in enumerate(("HS", "TO")):
        vals = [df_100[(df_100["model"] == m) & (df_100["event"] == ev)]["f1"].iloc[0]
                if not df_100[(df_100["model"] == m) & (df_100["event"] == ev)].empty else 0
                for m in models]
        ax.bar(x + i*0.3 - 0.15, vals, width=0.3, label=ev, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Method")
    ax.set_ylabel("F1 @ +/-100 ms (LOTO)")
    ax.set_title("ML baseline (HGB) vs peak-anchored detector")
    ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(F / "Figure10_ml_baseline.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure10_ml_baseline.png saved")


# ---------------------------------------------------------------------------
# Figure 11: Camargo per-terrain results
# ---------------------------------------------------------------------------
def fig11_camargo_terrain():
    df = pd.read_csv(T / "table9_camargo_cross_dataset.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    terrains = ["level", "ramp_other", "stair_other"]
    terrain_labels = ["Level", "Ramp", "Stair"]
    x = np.arange(len(terrains))
    metrics_to_plot = [("recall_at_150ms", "Recall", axes[0], 0, 0.6),
                        ("matched_MAE_ms", "Matched MAE (ms)", axes[1], 0, 120)]
    for col, label, ax, ylo, yhi in metrics_to_plot:
        for i, ev in enumerate(("HS", "TO")):
            vals = []
            for t in terrains:
                row = df[(df["terrain_v2"] == t) & (df["event"] == ev)]
                vals.append(row[col].iloc[0] if not row.empty else 0)
            ax.bar(x + i*0.3 - 0.15, vals, width=0.3, label=ev, alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(terrain_labels)
        ax.set_ylabel(label); ax.set_xlabel("Terrain")
        ax.set_ylim(ylo, yhi)
        ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.suptitle("Camargo cross-dataset zero-shot performance")
    fig.tight_layout()
    fig.savefig(F / "Figure11_camargo_per_terrain.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure11_camargo_per_terrain.png saved")


# ---------------------------------------------------------------------------
# Figure 12: Per-event uncertainty distribution (CRB + bootstrap)
# ---------------------------------------------------------------------------
def fig12_uncertainty_dist():
    unc = pd.read_csv(ROOT / "results" / "uncertainty_analytical.csv")
    bs = pd.read_csv(ROOT / "results" / "uncertainty_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    bins = np.linspace(0, 20, 60)
    for ax, ev, color in zip(axes, ("HS", "TO"), ("#1f77b4", "#d62728")):
        s_an = unc[unc["event"] == ev]["sigma_t_ms"]
        s_an = s_an[np.isfinite(s_an)]
        s_bs = bs[bs["event"] == ev]["ci_width_ms"] / (2 * 1.96)
        s_bs = s_bs[np.isfinite(s_bs)]
        ax.hist(s_an, bins=bins, alpha=0.65, label=f"CRB (analytical)",
                color=color, edgecolor="white", lw=0.4)
        ax.hist(s_bs, bins=bins, alpha=0.4, label=f"Bootstrap (sigma equiv)",
                color="black", histtype="step", lw=1.6)
        ax.axvline(float(np.median(s_an)), color=color, lw=1.2, ls="--",
                   label=f"CRB median = {float(np.median(s_an)):.2f} ms")
        ax.set_xlabel("Per-event timing uncertainty sigma_t (ms)")
        ax.set_ylabel("count")
        ax.set_title(f"{ev}  (n = {len(s_an)})")
        ax.set_xlim(0, 15)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Per-event localization uncertainty distribution")
    fig.tight_layout()
    fig.savefig(F / "Figure12_uncertainty_distribution.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("  Figure12_uncertainty_distribution.png saved")


def main():
    print("Building figures...", flush=True)
    fig6_method_comparison()
    fig7_pairing_tradeoff()
    fig8_stride_variability()
    fig9_LR_asymmetry()
    fig10_ml_baseline()
    fig11_camargo_terrain()
    fig12_uncertainty_dist()
    print()
    print("All figures in:", F)
    for p in sorted(F.glob("*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
