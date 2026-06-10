"""
step13_subfigures.py
====================
Rebuild every paper figure as INDIVIDUAL single-panel PNG files,
ready to drop into Overleaf with \subfloat / \subfigure.

Naming convention:
  Fig01a.png, Fig01b.png    -- signal anatomy (full stride, zoom)
  Fig02a.png, Fig02b.png    -- Bland-Altman (HS, TO)
  Fig02_cbar.png            -- shared colorbar
  Fig03a.png, Fig03b.png    -- uncertainty (histogram, scatter)
  Fig04a.png, Fig04b.png    -- method comparison (HS, TO)
  Fig05.png                 -- forest plot (single panel)
  Fig06a.png, Fig06b.png    -- cadence sensitivity (HS, TO)
  Fig07a.png, Fig07b.png    -- camargo terrain (recall, MAE)
  Fig08.png                 -- LR asymmetry (single panel)
  Fig09a.png, Fig09b.png    -- walking speed (F1, MAE)

Rules:
- No figure title
- No (a)/(b) annotations inside the panel
- No suptitle
- White background
- Sized for single-column journal width (~4.0 x 3.5 inches)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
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

rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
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
C_MSW = "#7F8C8D"
C_PA  = "#1F77B4"
C_HGB = "#F39C12"
C_CNN = "#8E44AD"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(F / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


# ===========================================================================
# Fig01a + Fig01b  --  Signal anatomy
# ===========================================================================
def fig01_signal():
    p = REAL_DIR / "pacini_T01_rshank.csv"
    df = pd.read_csv(p)
    raw = df["gyro_z_rad_s"].values.astype(float)
    out = detect_events_anchored(raw, fs=FS, params=Params(fs=FS))
    g = out["gyro_filt"]
    msw_idx = out["msw_idx"]; hs_idx = out["hs_idx"]; to_idx = out["to_idx"]
    target = None
    for m in msw_idx:
        before = [t for t in to_idx if t < m and (m - t) < int(0.5 * FS)]
        after = [h for h in hs_idx if h > m and (h - m) < int(0.5 * FS)]
        if before and after:
            target = (before[-1], m, after[0]); break
    to_i, msw_i, hs_i = target
    lo = max(0, msw_i - int(0.6 * FS))
    hi = min(len(g), msw_i + int(1.0 * FS))
    t = np.arange(lo, hi) / FS
    sig = g[lo:hi]
    df_unc = compute_event_uncertainty(raw, FS,
                                         np.array([to_i, msw_i, hs_i]), g)
    sig_hs = df_unc[df_unc["idx"] == hs_i]["sigma_t_ms"].iloc[0] / 1000

    # Fig 01a: full stride
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot(t, sig, color="black", lw=1.6)
    for idx_, color, label in [(to_i, C_TO, "TO"), (msw_i, C_MSW, "MSW"),
                                 (hs_i, C_HS, "HS")]:
        x = idx_ / FS; y = g[idx_]
        ax.axvline(x, color=color, lw=1.1, alpha=0.75)
        ax.scatter([x], [y], s=70, facecolor=color, edgecolor="white",
                     zorder=5)
        ax.annotate(label, xy=(x, y),
                      xytext=(x, y + (1.5 if y >= 0 else -1.7)),
                      ha="center", fontsize=11, fontweight="bold",
                      color=color)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("shank gyro_z (rad/s)")
    ax.grid(alpha=0.25, lw=0.5)
    save(fig, "Fig01a.png")

    # Fig 01b: zoom around HS with CRB halo
    z_lo = max(0, hs_i - int(0.05 * FS))
    z_hi = min(len(g), hs_i + int(0.05 * FS))
    t_z = np.arange(z_lo, z_hi) / FS
    sig_z = g[z_lo:z_hi]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot(t_z * 1000, sig_z, color="black", lw=1.6)
    hs_ms = hs_i / FS * 1000
    ax.axvspan(hs_ms - sig_hs*1000, hs_ms + sig_hs*1000,
                 color=C_HS, alpha=0.3, lw=0,
                 label=f"+/- sigma_t = +/-{sig_hs*1000:.1f} ms (CRB)")
    ax.axvline(hs_ms, color=C_HS, lw=1.3, label="HS detected time")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("shank gyro_z (rad/s)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25, lw=0.5)
    save(fig, "Fig01b.png")


# ===========================================================================
# Fig02a + Fig02b  --  Bland-Altman (HS, TO)
# ===========================================================================
def fig02_blandaltman():
    matched = pd.read_csv(ROOT / "results" / "uncertainty_matched.csv")
    matched = matched.dropna(subset=["residual_ms", "sigma_t_ms"])
    matched = matched[np.isfinite(matched["sigma_t_ms"])]
    for ev, fname in [("HS", "Fig02a.png"), ("TO", "Fig02b.png")]:
        sub = matched[matched["event"] == ev]
        det_t = sub["idx"] / FS
        gt_t = det_t - sub["residual_ms"] / 1000
        mean_t = (det_t + gt_t) / 2.0
        diff_ms = sub["residual_ms"].values
        sigma = np.clip(sub["sigma_t_ms"].values, 0, 12)
        fig, ax = plt.subplots(figsize=(5.0, 3.6))
        sc = ax.scatter(mean_t, diff_ms, c=sigma, cmap="viridis",
                          s=20, alpha=0.75, edgecolor="none")
        bias = float(diff_ms.mean())
        sd = float(np.std(diff_ms, ddof=1))
        ax.axhline(bias, color="black", lw=1.0)
        ax.axhline(bias + 1.96*sd, color="black", lw=0.7, ls="--")
        ax.axhline(bias - 1.96*sd, color="black", lw=0.7, ls="--")
        ax.text(0.02, 0.97,
                  f"bias = {bias:+.1f} ms\n+/-1.96 SD = +/-{1.96*sd:.1f} ms\nn = {len(sub)}",
                  transform=ax.transAxes, va="top", fontsize=9,
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="lightgray"))
        ax.set_xlabel("mean of (detected, GT) time (s)")
        ax.set_ylabel(f"{ev} residual (det - GT) (ms)")
        ax.set_ylim(-120, 120)
        cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
        cb.set_label("CRB sigma_t (ms)")
        ax.grid(alpha=0.25, lw=0.5)
        save(fig, fname)


# ===========================================================================
# Fig03a + Fig03b  --  Uncertainty distribution + curvature relationship
# ===========================================================================
def fig03_uncertainty():
    unc = pd.read_csv(ROOT / "results" / "uncertainty_analytical.csv")
    # Fig 03a: histogram
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    bins = np.linspace(0, 12, 50)
    for ev, color, label in [("HS", C_HS, "Heel-strike"),
                                ("TO", C_TO, "Toe-off")]:
        s = unc[unc["event"] == ev]["sigma_t_ms"]
        s = s[np.isfinite(s) & (s < 50)]
        ax.hist(s, bins=bins, alpha=0.55, color=color, label=label,
                  edgecolor="white", lw=0.4)
        med = float(s.median())
        ax.axvline(med, color=color, lw=1.4, ls="--")
    ax.set_xlim(0, 12)
    ax.set_xlabel("per-event CRB sigma_t (ms)")
    ax.set_ylabel("count")
    ax.legend()
    ax.grid(alpha=0.25, lw=0.5)
    save(fig, "Fig03a.png")

    # Fig 03b: sigma_t vs |curvature|
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    sub = unc[(unc["event"].isin(("HS", "TO")))
                & (np.abs(unc["curvature"]) > 0)
                & (unc["sigma_t_ms"] < 15)]
    for ev, color in [("HS", C_HS), ("TO", C_TO)]:
        e = sub[sub["event"] == ev]
        ax.scatter(np.abs(e["curvature"]), e["sigma_t_ms"],
                     color=color, s=6, alpha=0.4, edgecolor="none",
                     label=ev)
    ax.set_xscale("log")
    ax.set_xlabel("|local curvature| (signal units / sample^2)")
    ax.set_ylabel("CRB sigma_t (ms)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25, lw=0.5)
    save(fig, "Fig03b.png")


# ===========================================================================
# Fig04a + Fig04b  --  Method comparison (HS, TO)
# ===========================================================================
def fig04_methods():
    df = pd.read_csv(T / "table8_ml_baseline_with_cnn.csv")
    methods = ["peak_anchored", "hgb", "temporal_cnn"]
    labels  = {"peak_anchored": "Peak-anchored",
                "hgb":          "HGB",
                "temporal_cnn": "Temporal CNN"}
    colors = {"peak_anchored": C_PA, "hgb": C_HGB, "temporal_cnn": C_CNN}
    tols = [50, 100, 150, 200]
    x = np.arange(len(tols))
    width = 0.27
    for ev, fname in [("HS", "Fig04a.png"), ("TO", "Fig04b.png")]:
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        for i, m in enumerate(methods):
            vals = []
            for t_ in tols:
                r = df[(df["model"] == m) & (df["event"] == ev)
                        & (df["tol_ms"] == t_)]
                vals.append(r["f1"].iloc[0] if not r.empty else 0)
            ax.bar(x + (i - 1) * width, vals, width=width,
                     label=labels[m], color=colors[m], alpha=0.92,
                     edgecolor="white", lw=0.6)
            for xi, v in zip(x + (i - 1) * width, vals):
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center",
                          fontsize=7, color=colors[m])
        ax.set_xticks(x)
        ax.set_xticklabels([f"+/-{t_}" for t_ in tols])
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("matching tolerance (ms)")
        ax.set_ylabel(f"{ev} F1 score (LOTO)")
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.10))
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        save(fig, fname)


# ===========================================================================
# Fig05  --  Forest plot (single panel)
# ===========================================================================
def fig05_forest():
    d = pd.read_csv(T / "table7d_subject_variability_camargo.csv")
    sub = d[(d["event"] == "HS") & (d["tol_ms"] == 150)].copy()
    sub["f1_se"] = np.sqrt(sub["f1"] * (1 - sub["f1"])
                              / sub["n_trials"].clip(lower=1))
    sub["f1_lo"] = (sub["f1"] - 1.96 * sub["f1_se"]).clip(lower=0)
    sub["f1_hi"] = (sub["f1"] + 1.96 * sub["f1_se"]).clip(upper=1)
    sub = sub.sort_values("f1", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 7.0))
    y = np.arange(len(sub))
    ax.errorbar(sub["f1"], y,
                  xerr=[sub["f1"] - sub["f1_lo"], sub["f1_hi"] - sub["f1"]],
                  fmt="o", color=C_PA, ecolor="black",
                  elinewidth=0.7, capsize=2.5, markersize=6,
                  mec="white", mew=0.7)
    mean_f1 = float(sub["f1"].mean())
    ax.axvline(mean_f1, color="black", lw=0.9, ls="--",
                 label=f"mean F1 = {mean_f1:.3f}")
    ax.set_yticks(y); ax.set_yticklabels(sub["subject"], fontsize=9)
    ax.set_xlim(0, 0.65)
    ax.set_xlabel("HS F1 @ +/-150 ms")
    ax.set_ylabel("subject")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    save(fig, "Fig05.png")


# ===========================================================================
# Fig06a + Fig06b  --  Cadence sensitivity (HS, TO)
# ===========================================================================
def fig06_cadence():
    df = pd.read_csv(T / "table7b_stride_duration_variability.csv")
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

    for ev, fname in [("HS", "Fig06a.png"), ("TO", "Fig06b.png")]:
        sub = df[(df["event"] == ev) & (df["tol_ms"] == 150)]
        sub = sub.set_index("stride_bin").loc[bin_keys].reset_index()
        f1 = sub["f1"].values
        mae = sub["mae_ms"].values
        mae_lo = sub["mae_ci_lo"].values
        mae_hi = sub["mae_ci_hi"].values
        x = np.arange(4)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.bar(x - 0.18, f1, width=0.36, color=C_PA, alpha=0.9,
                 edgecolor="white", lw=0.7, label="F1 @ +/-150 ms")
        for xi, v in zip(x - 0.18, f1):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8,
                      color=C_PA)
        ax.set_ylim(0, 0.8)
        ax.set_ylabel(f"{ev} F1", color=C_PA)
        ax.tick_params(axis="y", colors=C_PA)
        ax2 = ax.twinx()
        ax2.errorbar(x + 0.18, mae,
                       yerr=[mae - mae_lo, mae_hi - mae],
                       fmt="s", color=C_HS, markersize=8, capsize=3, lw=0,
                       label="Matched MAE")
        ax2.set_ylabel(f"{ev} Matched MAE (ms)", color=C_HS)
        ax2.set_ylim(0, 120)
        ax2.tick_params(axis="y", colors=C_HS)
        ax2.spines["top"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([label_map[k] for k in bin_keys], fontsize=9)
        ax.set_xlabel("median stride period (s)")
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        save(fig, fname)


# ===========================================================================
# Fig07a + Fig07b  --  Camargo terrain (recall, MAE)
# ===========================================================================
def fig07_terrain():
    d = pd.read_csv(T / "table9_camargo_cross_dataset.csv")
    terrains = ["level", "ramp_other", "stair_other"]
    terrain_labels = ["Level\nground", "Ramp", "Stair"]
    x = np.arange(len(terrains))
    width = 0.36
    # Fig 07a: recall
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for i, (ev, color) in enumerate([("HS", C_HS), ("TO", C_TO)]):
        recalls = []
        for terr in terrains:
            row = d[(d["terrain_v2"] == terr) & (d["event"] == ev)]
            recalls.append(row["recall_at_150ms"].iloc[0] if not row.empty else 0)
        ax.bar(x + (i - 0.5) * width, recalls, width=width,
                 color=color, label=ev, alpha=0.92, edgecolor="white", lw=0.7)
        for xi, v in zip(x + (i - 0.5) * width, recalls):
            ax.text(xi, v + 0.012, f"{v*100:.1f}%", ha="center",
                      fontsize=8, color=color)
    ax.set_xticks(x); ax.set_xticklabels(terrain_labels)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("Recall @ +/-150 ms")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    save(fig, "Fig07a.png")

    # Fig 07b: matched MAE
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for i, (ev, color) in enumerate([("HS", C_HS), ("TO", C_TO)]):
        maes = []
        for terr in terrains:
            row = d[(d["terrain_v2"] == terr) & (d["event"] == ev)]
            maes.append(row["matched_MAE_ms"].iloc[0] if not row.empty else 0)
        ax.bar(x + (i - 0.5) * width, maes, width=width,
                 color=color, label=ev, alpha=0.92, edgecolor="white", lw=0.7)
        for xi, v in zip(x + (i - 0.5) * width, maes):
            ax.text(xi, v + 2, f"{v:.0f}", ha="center", fontsize=8,
                      color=color)
    ax.set_xticks(x); ax.set_xticklabels(terrain_labels)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Matched-event MAE (ms)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    save(fig, "Fig07b.png")


# ===========================================================================
# Fig08  --  L/R asymmetry (single panel)
# ===========================================================================
def fig08_lr():
    d = pd.read_csv(T / "table7a_LR_asymmetry.csv")
    sides = ["lshank", "rshank"]
    side_labels = ["Left shank", "Right shank"]
    x = np.arange(2)
    width = 0.36
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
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
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    save(fig, "Fig08.png")


# ===========================================================================
# Fig09a + Fig09b  --  Walking speed (F1, MAE)
# ===========================================================================
def fig09_speed():
    d = pd.read_csv(T / "table7c_walking_speed_camargo.csv")
    speeds = ["slow", "normal", "fast"]
    speed_labels = ["Slow", "Normal", "Fast"]
    x = np.arange(3)
    width = 0.36
    # Fig 09a: F1
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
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
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    save(fig, "Fig09a.png")

    # Fig 09b: MAE
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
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
                      ecolor=color, capsize=4, lw=0, label=ev)
    ax.set_xticks(x); ax.set_xticklabels(speed_labels)
    ax.set_ylim(0, 140)
    ax.set_ylabel("Matched MAE (ms, 95% CI)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    save(fig, "Fig09b.png")


def main():
    fig01_signal()
    fig02_blandaltman()
    fig03_uncertainty()
    fig04_methods()
    fig05_forest()
    fig06_cadence()
    fig07_terrain()
    fig08_lr()
    fig09_speed()
    print()
    print("All subfigures saved in:", F)


if __name__ == "__main__":
    main()
