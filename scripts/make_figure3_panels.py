"""
make_figure3_panels.py
======================
Save each of the six validation panels (Fig. 3) as an individual PNG with
no title and no panel letter inside the image. The (a)-(f) labels are
placed in the LaTeX subfigure captions instead.

Outputs:
  figures/Figure3a_bland_altman_HS.png
  figures/Figure3b_bland_altman_TO.png
  figures/Figure3c_per_trial_MAE.png
  figures/Figure3d_cumulative_error_CDF.png
  figures/Figure3e_sync_offset.png
  figures/Figure3f_benchmark_context.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

errs = pd.read_csv(RESULTS_DIR / "event_errors_real.csv")
trial_metrics = pd.read_csv(RESULTS_DIR / "trial_metrics_real.csv")

C_HS = "#D55E00"
C_TO = "#0072B2"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10.5,
    "axes.linewidth": 0.8,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    out = FIG_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", out)


# ============================================================================
# (a) and (b): Bland-Altman panels
# ============================================================================
def bland_altman_panel(event, color, fname):
    e = errs[errs["event"] == event]["error_ms"].values.astype(float)
    bias = float(np.mean(e)); sd = float(np.std(e, ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd

    fig, (ax, axh) = plt.subplots(
        1, 2, figsize=(6.6, 4.2),
        gridspec_kw=dict(width_ratios=[3.6, 1.0], wspace=0.05),
    )
    rng = np.random.default_rng(42)
    x = np.arange(len(e), dtype=float) + rng.uniform(-0.3, 0.3, size=len(e))
    ax.scatter(x, e, s=14, color=color, edgecolor="black",
               linewidth=0.25, alpha=0.55, zorder=3)
    ax.axhspan(lo, hi, color="0.88", alpha=0.6, zorder=0)
    ax.axhline(0, color="0.55", lw=0.6, ls=":")
    ax.axhline(bias, color="0.10", lw=1.1, label=f"bias = {bias:+.1f} ms")
    ax.axhline(hi, color="0.40", lw=0.9, ls="--",
               label=f"+1.96 SD = {hi:+.1f} ms")
    ax.axhline(lo, color="0.40", lw=0.9, ls="--",
               label=f"-1.96 SD = {lo:+.1f} ms")
    ax.set_xlim(-2, len(e) + 2); ax.set_ylim(-180, 180)
    ax.set_xlabel("Matched event index (jittered)")
    ax.set_ylabel("Detected - GT (ms)")
    ax.grid(True, axis="y", alpha=0.25, lw=0.4)
    ax.legend(loc="lower right", framealpha=0.85, fontsize=8.5)

    summary = (f"n = {len(e)}\n"
               f"MAE = {np.mean(np.abs(e)):.1f} ms\n"
               f"SD = {sd:.1f} ms")
    ax.text(0.985, 0.97, summary, transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7", pad=3))

    bins = np.linspace(-180, 180, 28)
    axh.hist(e, bins=bins, orientation="horizontal", color=color,
             alpha=0.7, edgecolor="black", linewidth=0.3)
    axh.axhspan(lo, hi, color="0.88", alpha=0.5, zorder=0)
    axh.axhline(bias, color="0.10", lw=1.0)
    axh.axhline(hi, color="0.40", lw=0.8, ls="--")
    axh.axhline(lo, color="0.40", lw=0.8, ls="--")
    axh.set_ylim(-180, 180); axh.set_yticks([])
    axh.set_xlabel("Count")
    axh.spines["left"].set_visible(False)
    save(fig, fname)


bland_altman_panel("HS", C_HS, "Figure3a_bland_altman_HS.png")
bland_altman_panel("TO", C_TO, "Figure3b_bland_altman_TO.png")


# ============================================================================
# (c) per-trial MAE distribution
# ============================================================================
fig, ax = plt.subplots(figsize=(5.0, 4.6))
data_box = [trial_metrics["mae_HS_ms"].dropna().values,
            trial_metrics["mae_TO_ms"].dropna().values]
bp = ax.boxplot(data_box, tick_labels=["HS", "TO"], widths=0.55,
                patch_artist=True,
                medianprops=dict(color="black", lw=1.2),
                flierprops=dict(marker="o", markersize=3.5, alpha=0.6))
for patch, c in zip(bp["boxes"], [C_HS, C_TO]):
    patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor("black")
rng = np.random.default_rng(11)
for i, vals in enumerate(data_box):
    x = np.full(len(vals), i + 1) + rng.uniform(-0.13, 0.13, size=len(vals))
    ax.scatter(x, vals, s=18, color=[C_HS, C_TO][i], edgecolor="black",
               linewidth=0.3, alpha=0.7, zorder=3)
ax.set_ylabel("Per-trial MAE (ms)")
ax.grid(True, axis="y", alpha=0.25, lw=0.4)
ax.set_ylim(0, 140)
for i, vals in enumerate(data_box):
    med = float(np.median(vals))
    ax.text(i + 1, 130, f"med = {med:.0f} ms", ha="center", fontsize=9,
            color="0.20",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.8", pad=1.5))
ax.text(0.98, 0.04, f"n = {len(trial_metrics)} trials",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7", pad=2))
save(fig, "Figure3c_per_trial_MAE.png")


# ============================================================================
# (d) cumulative |error| CDF
# ============================================================================
fig, ax = plt.subplots(figsize=(6.0, 4.6))
for ev, color in [("HS", C_HS), ("TO", C_TO)]:
    e = np.abs(errs[errs["event"] == ev]["error_ms"].values)
    e_s = np.sort(e)
    cdf = np.arange(1, len(e_s) + 1) / len(e_s)
    ax.plot(e_s, cdf, color=color, lw=1.9, label=ev)
    for q, ls in [(0.50, ":"), (0.75, "--"), (0.95, "-.")]:
        v = float(np.quantile(e_s, q))
        ax.plot([v, v], [0, q], color=color, lw=0.6, ls=ls, alpha=0.6)
        ax.plot([0, v], [q, q], color=color, lw=0.6, ls=ls, alpha=0.6)
ax.set_xlabel("|Detected - GT timing error| (ms)")
ax.set_ylabel("Empirical CDF")
ax.set_xlim(0, 180); ax.set_ylim(0, 1.02)
ax.grid(True, alpha=0.25, lw=0.4)
ax.legend(loc="upper left", title="Event", framealpha=0.85)
hs_q = np.quantile(np.abs(errs[errs["event"] == "HS"]["error_ms"]), [0.5, 0.75, 0.95])
to_q = np.quantile(np.abs(errs[errs["event"] == "TO"]["error_ms"]), [0.5, 0.75, 0.95])
ax.text(0.98, 0.04,
        f"50/75/95th |error| (ms)\n"
        f"  HS: {hs_q[0]:.0f} / {hs_q[1]:.0f} / {hs_q[2]:.0f}\n"
        f"  TO: {to_q[0]:.0f} / {to_q[1]:.0f} / {to_q[2]:.0f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
        bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7", pad=3))
save(fig, "Figure3d_cumulative_error_CDF.png")


# ============================================================================
# (e) sync offset histogram
# ============================================================================
fig, ax = plt.subplots(figsize=(6.0, 4.6))
off = trial_metrics["sync_offset_ms"].values / 1000.0
ax.hist(off, bins=14, color="#7F7F7F", edgecolor="black",
        linewidth=0.4, alpha=0.85)
ax.axvline(0, color="0.4", lw=0.8, ls=":")
ax.axvline(np.mean(off), color="C3", lw=1.4,
           label=f"mean = {np.mean(off):+.2f} s")
ax.set_xlabel("Per-trial sync offset (s)")
ax.set_ylabel("Trials")
ax.grid(True, axis="y", alpha=0.25, lw=0.4)
ax.legend(loc="upper right", framealpha=0.9)
ax.text(0.02, 0.98,
        f"range: [{np.min(off):+.2f}, {np.max(off):+.2f}] s\n"
        f"std:    {np.std(off, ddof=1):.2f} s",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
        bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7", pad=3))
save(fig, "Figure3e_sync_offset.png")


# ============================================================================
# (f) benchmark context vs Pacini Panebianco et al. (2018) reported range
# ============================================================================
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.fill_between([0, 2.5], 30, 100, color="#BDBDBD", alpha=0.45,
                label="Pacini Panebianco et al. (2018):\n17 published shank-IMU algorithms")
ax.axhline(30, color="0.45", lw=0.6, ls="--")
ax.axhline(100, color="0.45", lw=0.6, ls="--")
ax.text(2.45, 30, "30 ms", fontsize=8.5, color="0.30",
        ha="right", va="bottom", style="italic")
ax.text(2.45, 100, "100 ms", fontsize=8.5, color="0.30",
        ha="right", va="top", style="italic")
xs = np.array([0.7, 1.8])
ours = {"HS": 54.8, "TO": 55.5}
ax.scatter(xs, [ours["HS"], ours["TO"]],
           s=150, marker="D", color=[C_HS, C_TO],
           edgecolor="black", linewidth=0.7, zorder=5)
ev_names = ["HS", "TO"]
for x, ev, color in zip(xs, ev_names, [C_HS, C_TO]):
    ax.annotate(f"this study\n{ours[ev]:.1f} ms",
                xy=(x, ours[ev]),
                xytext=(x + 0.12, ours[ev] + 12),
                fontsize=9.5, fontweight="bold",
                color=color,
                arrowprops=dict(arrowstyle="-", color=color,
                                lw=0.6, alpha=0.7))
ax.set_xlim(0, 2.5); ax.set_ylim(0, 130)
ax.set_xticks(xs); ax.set_xticklabels(["Heel-strike", "Toe-off"])
ax.set_ylabel("Mean absolute error (ms)")
ax.grid(True, axis="y", alpha=0.25, lw=0.4)
ax.legend(loc="upper right", framealpha=0.9, fontsize=8.0)
save(fig, "Figure3f_benchmark_context.png")
