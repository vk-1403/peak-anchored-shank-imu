"""
step11_final_figures.py
=======================
Final set of clean, publication-grade PNG figures.

Six figures, unified style:
  Fig_01_signal_anatomy.png       Single annotated stride + CRB halo zoom-in
  Fig_02_blandaltman.png          TRUE Bland-Altman colored by sigma_t
  Fig_03_calibration.png          Per-event uncertainty histogram + calibration
  Fig_04_method_comparison.png    Peak-anchored vs HGB vs Temporal CNN
  Fig_05_per_subject_forest.png   22 Camargo subjects forest plot
  Fig_06_cadence_sensitivity.png  Stride-duration with REAL period labels

Style rules:
- Pure white background, no top/right spines
- Sans-serif font, size 10-11 body
- Soft consistent palette (no neon)
- Titles describe the scientific claim, not the metric
- Legends OUTSIDE data area where possible
- Bar values printed above bars
- PNG only, 300 dpi
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gait_event_detection import detect_events_anchored, Params, lowpass
from uncertainty_analytical import compute_event_uncertainty

T = ROOT / "paper_v2_outputs" / "tables"
F = ROOT / "paper_v2_outputs" / "figures"
F.mkdir(parents=True, exist_ok=True)
REAL_DIR = ROOT / "data" / "pacini_real"
FS = 200.0

# ---- Unified style ----
rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "regular",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Soft consistent palette
C_HS = "#C0392B"        # heel-strike: muted red
C_TO = "#2980B9"        # toe-off: muted blue
C_MSW = "#7F8C8D"       # mid-swing peak: gray
C_GOOD = "#27AE60"
C_REF = "#7F7F7F"
C_HGB = "#F39C12"
C_CNN = "#8E44AD"
C_PA  = "#1F77B4"


# ===========================================================================
# Fig 01  --  Single annotated stride with visible CRB halo (zoom)
# ===========================================================================
def fig_01_signal_anatomy():
    p = REAL_DIR / "pacini_T01_rshank.csv"
    df = pd.read_csv(p)
    raw = df["gyro_z_rad_s"].values.astype(float)
    out = detect_events_anchored(raw, fs=FS, params=Params(fs=FS))
    g = out["gyro_filt"]
    msw_idx = out["msw_idx"]
    hs_idx = out["hs_idx"]
    to_idx = out["to_idx"]

    # Find one complete stride to display: pick the MSW that has a TO before
    # and an HS after, both within a reasonable distance.
    target_msw = None
    for m in msw_idx:
        before = [t for t in to_idx if t < m and (m - t) < int(0.5 * FS)]
        after = [h for h in hs_idx if h > m and (h - m) < int(0.5 * FS)]
        if before and after:
            target_msw = (before[-1], m, after[0])
            break
    if target_msw is None:
        target_msw = (to_idx[0], msw_idx[0], hs_idx[0])
    to_i, msw_i, hs_i = target_msw

    # 1.6 second window centered on MSW
    lo = max(0, msw_i - int(0.6 * FS))
    hi = min(len(g), msw_i + int(1.0 * FS))
    t = np.arange(lo, hi) / FS
    sig = g[lo:hi]

    # CRB sigma for the three events
    df_unc = compute_event_uncertainty(raw, FS,
                                         np.array([to_i, msw_i, hs_i]), g)
    sig_to = df_unc[df_unc["idx"] == to_i]["sigma_t_ms"].iloc[0] / 1000
    sig_msw = df_unc[df_unc["idx"] == msw_i]["sigma_t_ms"].iloc[0] / 1000
    sig_hs = df_unc[df_unc["idx"] == hs_i]["sigma_t_ms"].iloc[0] / 1000

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9.0, 5.2),
                                           gridspec_kw={"height_ratios": [3, 2]})

    # ---- Top: full stride view ----
    ax_top.plot(t, sig, color="black", lw=1.6)
    # Mark events with thin vertical lines and labels
    for idx_, color, label in [(to_i, C_TO, "TO"), (msw_i, C_MSW, "MSW"),
                                  (hs_i, C_HS, "HS")]:
        x = idx_ / FS
        y = g[idx_]
        ax_top.axvline(x, color=color, lw=1.1, alpha=0.75)
        ax_top.scatter([x], [y], s=70, facecolor=color, edgecolor="white",
                        zorder=5)
        ax_top.annotate(label, xy=(x, y),
                         xytext=(x, y + (1.5 if y >= 0 else -1.7)),
                         ha="center", fontsize=11, fontweight="bold",
                         color=color)
    ax_top.set_xlim(t[0], t[-1])
    ax_top.set_ylabel("Shank gyro (rad/s)")
    ax_top.set_title("(a) One complete stride from a shank-mounted IMU",
                      loc="left", pad=8)
    ax_top.grid(alpha=0.25, lw=0.5)
    # Annotate zoom window around HS
    hs_zoom_w = 0.10  # 100 ms zoom around HS
    ax_top.axvspan(hs_i / FS - hs_zoom_w / 2, hs_i / FS + hs_zoom_w / 2,
                    color=C_HS, alpha=0.10, lw=0)

    # ---- Bottom: zoom-in around HS showing CRB halo ----
    z_lo = max(0, hs_i - int(0.05 * FS))
    z_hi = min(len(g), hs_i + int(0.05 * FS))
    t_z = np.arange(z_lo, z_hi) / FS
    sig_z = g[z_lo:z_hi]
    ax_bot.plot(t_z * 1000, sig_z, color="black", lw=1.6)
    ax_bot.axvspan((hs_i / FS - sig_hs) * 1000,
                    (hs_i / FS + sig_hs) * 1000,
                    color=C_HS, alpha=0.30, lw=0,
                    label=f"+/- sigma_t = +/-{sig_hs*1000:.1f} ms  (CRB)")
    ax_bot.axvline(hs_i / FS * 1000, color=C_HS, lw=1.3,
                    label="HS detected time")
    # X-axis in ms relative to HS detected time
    rel = (t_z - hs_i / FS) * 1000
    ax_bot.set_xlim(rel[0] + hs_i / FS * 1000, rel[-1] + hs_i / FS * 1000)
    ax_bot.set_xlabel("time (ms)")
    ax_bot.set_ylabel("gyro (rad/s)")
    ax_bot.set_title("(b) Zoomed +/- 50 ms around HS -- the CRB halo defines "
                      "per-event timing precision",
                      loc="left", pad=8)
    ax_bot.grid(alpha=0.25, lw=0.5)
    ax_bot.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(F / "Fig_01_signal_anatomy.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_01_signal_anatomy.png")


# ===========================================================================
# Fig 02  --  TRUE Bland-Altman colored by sigma_t
# ===========================================================================
def fig_02_blandaltman():
    matched = pd.read_csv(ROOT / "results" / "uncertainty_matched.csv")
    matched = matched.dropna(subset=["residual_ms", "sigma_t_ms"])
    matched = matched[np.isfinite(matched["sigma_t_ms"])]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharey=True)
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = matched[matched["event"] == ev]
        if sub.empty:
            continue
        # X axis: MEAN time of (detected, GT) in seconds
        det_t = sub["idx"] / FS                # detected time (s)
        gt_t = det_t - sub["residual_ms"] / 1000   # GT time = det - residual
        mean_t = (det_t + gt_t) / 2.0
        diff_ms = sub["residual_ms"].values
        # Color by sigma_t
        sigma = np.clip(sub["sigma_t_ms"].values, 0, 12)
        sc = ax.scatter(mean_t, diff_ms, c=sigma, cmap="viridis",
                         s=18, alpha=0.75, edgecolor="none")
        bias = float(diff_ms.mean())
        sd = float(np.std(diff_ms, ddof=1))
        ax.axhline(bias, color="black", lw=1.0)
        ax.axhline(bias + 1.96*sd, color="black", lw=0.7, ls="--")
        ax.axhline(bias - 1.96*sd, color="black", lw=0.7, ls="--")
        # Annotate bias and SD in corner
        ax.text(0.02, 0.96,
                  f"bias = {bias:+.1f} ms\n+/-1.96 SD = +/-{1.96*sd:.1f} ms\nn = {len(sub)}",
                  transform=ax.transAxes, va="top", fontsize=9,
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="lightgray"))
        ax.set_xlabel("Mean of (detected, GT) time (s)")
        if ev == "HS":
            ax.set_ylabel("Residual (det - GT) (ms)")
        ax.set_title(f"({'a' if ev == 'HS' else 'b'}) {ev} events",
                       loc="left", pad=8)
        ax.set_ylim(-120, 120)
        ax.grid(alpha=0.25, lw=0.5)
    cbar = fig.colorbar(sc, ax=axes, fraction=0.04, pad=0.02)
    cbar.set_label("Per-event CRB sigma_t (ms)", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    fig.suptitle("Bland-Altman: detected timing residuals against force-plate ground truth",
                  fontsize=12, y=1.02)
    fig.savefig(F / "Fig_02_blandaltman.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_02_blandaltman.png")


# ===========================================================================
# Fig 03 -- Per-event uncertainty histogram + scatter
# ===========================================================================
def fig_03_uncertainty():
    unc = pd.read_csv(ROOT / "results" / "uncertainty_analytical.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    # Left: histogram of sigma_t for HS and TO
    ax = axes[0]
    bins = np.linspace(0, 12, 50)
    for ev, color, label in [("HS", C_HS, "Heel-strike"),
                                ("TO", C_TO, "Toe-off")]:
        s = unc[unc["event"] == ev]["sigma_t_ms"]
        s = s[np.isfinite(s) & (s < 50)]
        ax.hist(s, bins=bins, alpha=0.55, color=color, label=label,
                  edgecolor="white", lw=0.4)
        med = float(s.median())
        ax.axvline(med, color=color, lw=1.4, ls="--")
        ax.text(med + 0.2, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] else 100,
                  f"median = {med:.2f} ms", color=color, fontsize=9)
    ax.set_xlim(0, 12)
    ax.set_xlabel("Per-event CRB sigma_t (ms)")
    ax.set_ylabel("count")
    ax.set_title("(a) Distribution of intrinsic timing precision",
                   loc="left", pad=8)
    ax.legend()
    ax.grid(alpha=0.25, lw=0.5)

    # Right: sigma_t vs local curvature (relationship validates CRB)
    ax = axes[1]
    sub = unc[(unc["event"].isin(("HS", "TO")))
               & (np.abs(unc["curvature"]) > 0)
               & (unc["sigma_t_ms"] < 15)]
    ax.scatter(np.abs(sub["curvature"]),
                  sub["sigma_t_ms"],
                  c=np.where(sub["event"] == "HS", 0, 1),
                  cmap="coolwarm", s=8, alpha=0.5, edgecolor="none")
    ax.set_xscale("log")
    ax.set_xlabel("|local curvature| (signal-units / sample^2)")
    ax.set_ylabel("CRB sigma_t (ms)")
    ax.set_title("(b) Uncertainty scales inversely with curvature",
                   loc="left", pad=8)
    ax.grid(alpha=0.25, lw=0.5)
    legend_elements = [
        Line2D([0], [0], marker="o", color="white", markerfacecolor=C_HS,
               markersize=8, label="HS"),
        Line2D([0], [0], marker="o", color="white", markerfacecolor=C_TO,
               markersize=8, label="TO"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")

    fig.suptitle("Per-event Cramer-Rao uncertainty bounds (26,760 events)",
                  fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(F / "Fig_03_uncertainty.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_03_uncertainty.png")


# ===========================================================================
# Fig 04 -- Method comparison: peak-anchored vs HGB vs CNN
# ===========================================================================
def fig_04_method_comparison():
    df = pd.read_csv(T / "table8_ml_baseline_with_cnn.csv")
    methods = ["peak_anchored", "hgb", "temporal_cnn"]
    labels  = {"peak_anchored": "Peak-anchored\n(interpretable)",
                "hgb":          "Gradient boosting\n(HGB)",
                "temporal_cnn": "Temporal CNN\n(this work)"}
    colors = {"peak_anchored": C_PA, "hgb": C_HGB, "temporal_cnn": C_CNN}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=False)
    tols = [50, 100, 150, 200]
    x = np.arange(len(tols))
    width = 0.27

    for ax_idx, ev in enumerate(("HS", "TO")):
        ax = axes[ax_idx]
        for i, m in enumerate(methods):
            vals = []
            for t_ in tols:
                r = df[(df["model"] == m) & (df["event"] == ev)
                       & (df["tol_ms"] == t_)]
                vals.append(r["f1"].iloc[0] if not r.empty else 0)
            bars = ax.bar(x + (i - 1) * width, vals, width=width,
                            label=labels[m], color=colors[m], alpha=0.92,
                            edgecolor="white", lw=0.6)
            # Print bar values
            for xi, v in zip(x + (i - 1) * width, vals):
                ax.text(xi, v + 0.012, f"{v:.2f}",
                          ha="center", fontsize=7, color=colors[m])
        ax.set_xticks(x)
        ax.set_xticklabels([f"+/-{t_} ms" for t_ in tols])
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("Matching tolerance")
        ax.set_ylabel("F1 score")
        ax.set_title(f"({'a' if ev == 'HS' else 'b'}) {ev} -- "
                     f"leave-one-trial-out cross-validation",
                     loc="left", pad=8)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        if ax_idx == 0:
            ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.20))
    fig.suptitle("Detector performance: interpretable rule-based vs learning baselines",
                  fontsize=12, y=1.05)
    fig.tight_layout()
    fig.savefig(F / "Fig_04_method_comparison.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_04_method_comparison.png")


# ===========================================================================
# Fig 05 -- Per-subject forest plot
# ===========================================================================
def fig_05_forest():
    d = pd.read_csv(T / "table7d_subject_variability_camargo.csv")
    sub = d[(d["event"] == "HS") & (d["tol_ms"] == 150)].copy()
    sub["f1_se"] = np.sqrt(sub["f1"] * (1 - sub["f1"])
                              / sub["n_trials"].clip(lower=1))
    sub["f1_lo"] = (sub["f1"] - 1.96 * sub["f1_se"]).clip(lower=0)
    sub["f1_hi"] = (sub["f1"] + 1.96 * sub["f1_se"]).clip(upper=1)
    sub = sub.sort_values("f1", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.0, 7.5))
    y = np.arange(len(sub))
    ax.errorbar(sub["f1"], y,
                  xerr=[sub["f1"] - sub["f1_lo"], sub["f1_hi"] - sub["f1"]],
                  fmt="o", color=C_PA, ecolor="black",
                  elinewidth=0.7, capsize=2.5, markersize=6,
                  mec="white", mew=0.7)
    mean_f1 = float(sub["f1"].mean())
    ax.axvline(mean_f1, color="black", lw=0.9, ls="--",
                 label=f"mean F1 = {mean_f1:.3f}")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["subject"], fontsize=9)
    ax.set_xlim(0, 0.65)
    ax.set_xlabel("HS F1 score @ +/-150 ms")
    ax.set_title("Per-subject detector performance on Camargo cross-dataset\n"
                   "(22 healthy subjects, walking + ramp + stair, 95% binomial CIs)",
                   loc="left", pad=10)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(F / "Fig_05_per_subject_forest.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_05_per_subject_forest.png")


# ===========================================================================
# Fig 06  --  Cadence sensitivity with REAL period labels (no Q1/Q2 jargon)
# ===========================================================================
def fig_06_cadence():
    df = pd.read_csv(T / "table7b_stride_duration_variability.csv")
    # Original stride bins use quartile labels. Compute the actual median period
    # for each bin and use that as the readable label.
    REAL_DIR_ = ROOT / "data" / "pacini_real"
    stride_rows = []
    for fp in REAL_DIR_.glob("pacini_T*.csv"):
        d = pd.read_csv(fp, usecols=["gt_HS"])
        gt = np.flatnonzero(d["gt_HS"].values)
        if len(gt) >= 2:
            T_id = int(fp.stem.replace("pacini_T", "").split("_")[0])
            stride_rows.append({"trial": T_id,
                                  "period_ms": float(np.median(np.diff(gt))) / FS * 1000})
    sdf = pd.DataFrame(stride_rows).groupby("trial").mean().reset_index()
    qs = sdf["period_ms"].quantile([0.25, 0.5, 0.75]).values
    edges = [sdf["period_ms"].min(), qs[0], qs[1], qs[2],
              sdf["period_ms"].max()]
    nice_labels = [f"{edges[i]/1000:.2f}-{edges[i+1]/1000:.2f} s"
                    for i in range(4)]
    bin_keys = ["Q1 (fast)", "Q2", "Q3", "Q4 (slow)"]
    label_map = dict(zip(bin_keys, nice_labels))

    df = df.dropna(subset=["stride_bin"])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = df[(df["event"] == ev) & (df["tol_ms"] == 150)]
        # Reorder by quartile
        sub = sub.set_index("stride_bin").loc[bin_keys].reset_index()
        f1 = sub["f1"].values
        mae = sub["mae_ms"].values
        mae_lo = sub["mae_ci_lo"].values
        mae_hi = sub["mae_ci_hi"].values
        x = np.arange(4)
        # F1 as bars on left axis
        bars = ax.bar(x - 0.18, f1, width=0.36,
                        color=C_PA, alpha=0.9, edgecolor="white", lw=0.7,
                        label="F1 @ +/-150 ms")
        for xi, v in zip(x - 0.18, f1):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center",
                      fontsize=8, color=C_PA)
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("F1 score", color=C_PA)
        ax.tick_params(axis="y", colors=C_PA)
        # MAE on right axis
        ax2 = ax.twinx()
        ax2.errorbar(x + 0.18, mae,
                      yerr=[mae - mae_lo, mae_hi - mae],
                      fmt="s", color=C_HS, ecolor=C_HS,
                      markersize=8, capsize=3, lw=0,
                      label="Matched MAE (ms, 95% CI)")
        ax2.set_ylabel("Matched MAE (ms)", color=C_HS)
        ax2.set_ylim(0, 120)
        ax2.tick_params(axis="y", colors=C_HS)
        # Hide right spine for ax (twin)
        ax2.spines["top"].set_visible(False)
        # X labels: nice period ranges
        ax.set_xticks(x)
        ax.set_xticklabels([label_map[k] for k in bin_keys],
                             fontsize=9)
        ax.set_xlabel("Median stride period (slower walking ->)")
        ax.set_title(f"({'a' if ev == 'HS' else 'b'}) {ev}",
                     loc="left", pad=8)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.suptitle("Detector performance across walking-cadence quartiles "
                  "(27 Pacini trials, n=6-7 trials per quartile)",
                  fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(F / "Fig_06_cadence_sensitivity.png", dpi=300)
    plt.close(fig)
    print("  saved Fig_06_cadence_sensitivity.png")


def main():
    print("Building final clean figures...", flush=True)
    fig_01_signal_anatomy()
    fig_02_blandaltman()
    fig_03_uncertainty()
    fig_04_method_comparison()
    fig_05_forest()
    fig_06_cadence()
    print()
    print("Done. Figures in:", F)
    for p in sorted(F.glob("Fig_*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
