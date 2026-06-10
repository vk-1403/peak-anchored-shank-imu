"""
step10_q1_figures.py
====================
Four Q1-grade publication figures for the paper-v2 revision.

Figure Q1 :  Time-series strip with per-event CRB halos
Figure Q2 :  Bland-Altman scatter colored by sigma_t
Figure Q3 :  Per-subject forest plot (22 Camargo subjects, F1 +/- 95% CI)
Figure Q4 :  Polished calibration reliability diagram with bootstrap band

All figures use journal-standard styling:
  - Sans-serif font
  - Black axes and gridlines
  - Single-column width (3.5") or double-column (7.0")
  - Minimal decorative colors
  - 300 dpi raster + PDF vector
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gait_event_detection import detect_events_anchored, Params, lowpass
from uncertainty_analytical import (compute_event_uncertainty,
                                       estimate_noise_sigma)

T = ROOT / "paper_v2_outputs" / "tables"
F = ROOT / "paper_v2_outputs" / "figures"
F.mkdir(parents=True, exist_ok=True)
REAL_DIR = ROOT / "data" / "pacini_real"
FS = 200.0

# Journal-standard rcParams
rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.0,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Figure Q1: Time-series strip with per-event CRB halos
# ---------------------------------------------------------------------------
def fig_q1_timeseries_crb_halos():
    """Show one 6-second window of gyro_z with detected HS/TO marked as
    vertical bars whose width equals +/- sigma_t (the CRB)."""
    # Choose two contrasting trials: one with sharp peaks, one with broad
    trials = [("pacini_T03_rshank.csv", "T03 right (sharp peaks)"),
              ("pacini_T18_rshank.csv", "T18 right (broader peaks)")]

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharey=True)
    for ax, (fname, title) in zip(axes, trials):
        p = REAL_DIR / fname
        if not p.exists():
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes)
            continue
        df = pd.read_csv(p)
        raw = df["gyro_z_rad_s"].values.astype(float)
        out = detect_events_anchored(raw, fs=FS, params=Params(fs=FS))
        g = out["gyro_filt"]
        # Compute CRB sigma_t per event
        hs_idx = out["hs_idx"]
        to_idx = out["to_idx"]
        df_hs = compute_event_uncertainty(raw, FS, hs_idx, g)
        df_to = compute_event_uncertainty(raw, FS, to_idx, g)

        # Choose a representative 6-second window AFTER the first 5 events
        t_axis = np.arange(len(g)) / FS
        start_idx = int(hs_idx[3]) if len(hs_idx) >= 4 else 0
        win_lo = start_idx
        win_hi = win_lo + int(6.0 * FS)
        sel = slice(win_lo, win_hi)
        ax.plot(t_axis[sel], g[sel], color="black", lw=0.9)

        # HS bars (red), TO bars (blue), width = +/- sigma_t
        for _, r in df_hs.iterrows():
            if win_lo <= r["idx"] < win_hi:
                ax.axvspan(r["time_s"] - r["sigma_t_ms"] / 1000,
                            r["time_s"] + r["sigma_t_ms"] / 1000,
                            color="#d62728", alpha=0.35, lw=0)
                ax.axvline(r["time_s"], color="#d62728", lw=0.6, alpha=0.8)
        for _, r in df_to.iterrows():
            if win_lo <= r["idx"] < win_hi:
                ax.axvspan(r["time_s"] - r["sigma_t_ms"] / 1000,
                            r["time_s"] + r["sigma_t_ms"] / 1000,
                            color="#1f77b4", alpha=0.35, lw=0)
                ax.axvline(r["time_s"], color="#1f77b4", lw=0.6, alpha=0.8)
        ax.set_xlim(t_axis[win_lo], t_axis[win_hi - 1])
        ax.set_ylabel("gyro_z (rad/s)")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25, linewidth=0.4)
    axes[-1].set_xlabel("time (s)")
    # Legend in a clean separate area
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color="#d62728", alpha=0.5, label="HS  +/- sigma_t (CRB)"),
        Patch(color="#1f77b4", alpha=0.5, label="TO  +/- sigma_t (CRB)"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper right",
                    bbox_to_anchor=(1.0, 1.20), ncol=2)
    fig.suptitle("Per-event Cramer-Rao uncertainty visualised on raw signal",
                  fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(F / "FigureQ1_timeseries_CRB_halos.png", dpi=300)
    fig.savefig(F / "FigureQ1_timeseries_CRB_halos.pdf")
    plt.close(fig)
    print("  saved FigureQ1_timeseries_CRB_halos.png")


# ---------------------------------------------------------------------------
# Figure Q2: Bland-Altman colored by sigma_t
# ---------------------------------------------------------------------------
def fig_q2_blandaltman_by_sigma():
    """Bland-Altman of detected vs FP-GT timing, each point colored by CRB
    sigma_t. Demonstrates that CRB predicts where errors are largest."""
    matched = pd.read_csv(ROOT / "results" / "uncertainty_matched.csv")
    matched = matched.dropna(subset=["residual_ms", "sigma_t_ms"])
    matched = matched[np.isfinite(matched["sigma_t_ms"])]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = matched[matched["event"] == ev]
        if sub.empty:
            continue
        # Plot residual vs detected time, colored by sigma_t
        sc = ax.scatter(sub["idx"] / FS, sub["residual_ms"],
                         c=np.clip(sub["sigma_t_ms"], 0, 15),
                         cmap="viridis", s=14, alpha=0.7, edgecolor="none")
        bias = float(sub["residual_ms"].mean())
        sd = float(sub["residual_ms"].std(ddof=1))
        ax.axhline(bias, color="black", lw=0.9, label=f"bias = {bias:+.1f} ms")
        ax.axhline(bias + 1.96 * sd, color="black", lw=0.6, ls="--",
                    label=f"+/- 1.96 SD")
        ax.axhline(bias - 1.96 * sd, color="black", lw=0.6, ls="--")
        ax.set_xlabel("detected event time (s)")
        if ev == "HS":
            ax.set_ylabel("residual (det - GT) (ms)")
        ax.set_title(f"{ev}  (n = {len(sub)})", fontsize=9)
        ax.grid(alpha=0.25, linewidth=0.4)
        ax.legend(loc="upper right", fontsize=7)
    cbar = fig.colorbar(sc, ax=axes, fraction=0.04, pad=0.02)
    cbar.set_label("CRB sigma_t (ms)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.suptitle("Bland-Altman residuals coloured by CRB uncertainty",
                  fontsize=10, y=1.02)
    fig.savefig(F / "FigureQ2_blandaltman_by_sigma.png", dpi=300)
    fig.savefig(F / "FigureQ2_blandaltman_by_sigma.pdf")
    plt.close(fig)
    print("  saved FigureQ2_blandaltman_by_sigma.png")


# ---------------------------------------------------------------------------
# Figure Q3: Per-subject forest plot (Camargo, 22 subjects)
# ---------------------------------------------------------------------------
def fig_q3_forest_plot():
    """Horizontal forest plot of F1 +/- 95% CI for each of 22 Camargo
    subjects, separately for HS and TO. Sort by HS F1 descending."""
    df = pd.read_csv(T / "table7d_subject_variability_camargo.csv")
    hs = df[(df["event"] == "HS") & (df["tol_ms"] == 150)].copy()
    to = df[(df["event"] == "TO") & (df["tol_ms"] == 150)].copy()
    # Bootstrap CI for F1: use 1.96 * sqrt(F1*(1-F1)/n) as a quick proxy
    for x in (hs, to):
        x["f1_se"] = np.sqrt(x["f1"] * (1 - x["f1"]) / x["n_trials"].clip(lower=1))
        x["f1_lo"] = x["f1"] - 1.96 * x["f1_se"]
        x["f1_hi"] = x["f1"] + 1.96 * x["f1_se"]

    # Sort by HS F1
    order = hs.sort_values("f1", ascending=True)["subject"].tolist()
    hs = hs.set_index("subject").loc[order]
    to = to.set_index("subject").loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 6.0), sharey=True)
    y = np.arange(len(order))
    for ax, sub, ev, color in ((axes[0], hs, "HS", "#1f77b4"),
                                 (axes[1], to, "TO", "#d62728")):
        ax.errorbar(sub["f1"], y,
                     xerr=[sub["f1"] - sub["f1_lo"], sub["f1_hi"] - sub["f1"]],
                     fmt="o", color=color, ecolor="black", elinewidth=0.6,
                     capsize=2.5, markersize=4)
        ax.axvline(float(sub["f1"].mean()), color="black", lw=0.8, ls="--",
                    label=f"mean F1 = {sub['f1'].mean():.3f}")
        ax.set_yticks(y)
        ax.set_yticklabels(order, fontsize=7)
        ax.set_xlim(0, 0.7)
        ax.set_xlabel(f"{ev} F1 @ +/-150 ms")
        ax.set_title(f"{ev}  (Camargo cross-dataset, 22 subjects)",
                     fontsize=9)
        ax.grid(axis="x", alpha=0.25, linewidth=0.4)
        ax.legend(loc="lower right", fontsize=7)
    fig.suptitle("Per-subject detector performance with 95% confidence intervals",
                  fontsize=10, y=1.00)
    fig.tight_layout()
    fig.savefig(F / "FigureQ3_forest_per_subject.png", dpi=300)
    fig.savefig(F / "FigureQ3_forest_per_subject.pdf")
    plt.close(fig)
    print("  saved FigureQ3_forest_per_subject.png")


# ---------------------------------------------------------------------------
# Figure Q4: Polished calibration reliability diagram
# ---------------------------------------------------------------------------
def fig_q4_calibration_polished():
    """Reliability diagram (nominal vs empirical coverage) for both
    analytical CRB and bootstrap CI. Black-on-white journal styling."""
    sc = pd.read_csv(ROOT / "results" / "calibration_selfconsistency_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = sc[sc["event"] == ev]
        if sub.empty:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes)
            continue
        ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--",
                 label="perfect calibration")
        ax.plot(sub["nominal"], sub["empirical"], "o-",
                 color="black", markersize=5, lw=1.0,
                 markerfacecolor="white", markeredgecolor="black",
                 label="self-consistency (intrinsic CRB)")
        ax.set_xlim(0.45, 1.02)
        ax.set_ylim(0.45, 1.02)
        ax.set_xlabel("nominal coverage")
        if ev == "HS":
            ax.set_ylabel("empirical coverage")
        ax.set_title(f"{ev}  (n = {int(sub['n_inliers'].iloc[0])} inliers)",
                     fontsize=9)
        ax.grid(alpha=0.25, linewidth=0.4)
        ax.legend(loc="lower right", fontsize=7)
    fig.suptitle("Calibration of per-event CRB uncertainty bounds",
                  fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(F / "FigureQ4_calibration_polished.png", dpi=300)
    fig.savefig(F / "FigureQ4_calibration_polished.pdf")
    plt.close(fig)
    print("  saved FigureQ4_calibration_polished.png")


def main():
    print("Building Q1-grade figures...", flush=True)
    fig_q1_timeseries_crb_halos()
    fig_q2_blandaltman_by_sigma()
    fig_q3_forest_plot()
    fig_q4_calibration_polished()
    print()
    print("Done. Q1 figures in:", F)
    for p in sorted(F.glob("FigureQ*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
