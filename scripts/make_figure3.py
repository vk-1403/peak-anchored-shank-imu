"""
make_figure3.py
===============
Figure 3 (master validation figure). Six-panel composite of rigorous
analyses on the Pacini Panebianco (2020) dataset, after per-trial
cross-correlation sync alignment, +/-100 ms tolerance.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
    "font.size": 9.5,
    "axes.linewidth": 0.8,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig = plt.figure(figsize=(13.0, 9.0))
gs = GridSpec(2, 3, figure=fig, hspace=0.85, wspace=0.55,
              left=0.06, right=0.97, top=0.94, bottom=0.10)


def bland_altman(gs_cell, errors, color, panel_letter, event_name):
    inner = gs_cell.subgridspec(1, 2, width_ratios=[3.6, 1.0], wspace=0.05)
    ax = fig.add_subplot(inner[0, 0])
    axh = fig.add_subplot(inner[0, 1], sharey=ax)
    e = errors.values.astype(float)
    bias = float(np.mean(e)); sd = float(np.std(e, ddof=1))
    lo, hi = bias - 1.96*sd, bias + 1.96*sd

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
    ax.set_title(f"{panel_letter}  Bland-Altman: {event_name}",
                 loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, lw=0.4)
    ax.legend(loc="lower right", framealpha=0.85, fontsize=7.5)

    summary = (f"n = {len(e)}\n"
               f"MAE = {np.mean(np.abs(e)):.1f} ms\n"
               f"SD = {sd:.1f} ms")
    ax.text(0.985, 0.97, summary, transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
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


# (a) HS Bland-Altman
bland_altman(gs[0, 0], errs[errs["event"] == "HS"]["error_ms"], C_HS,
             "(a)", "heel-strike")
# (b) TO Bland-Altman
bland_altman(gs[0, 1], errs[errs["event"] == "TO"]["error_ms"], C_TO,
             "(b)", "toe-off")

# (c) per-trial MAE boxplot
ax_c = fig.add_subplot(gs[0, 2])
data_box = [trial_metrics["mae_HS_ms"].dropna().values,
            trial_metrics["mae_TO_ms"].dropna().values]
bp = ax_c.boxplot(data_box, labels=["HS", "TO"], widths=0.55,
                  patch_artist=True,
                  medianprops=dict(color="black", lw=1.2),
                  flierprops=dict(marker="o", markersize=3.5, alpha=0.6))
for patch, c in zip(bp["boxes"], [C_HS, C_TO]):
    patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor("black")
rng = np.random.default_rng(11)
for i, vals in enumerate(data_box):
    x = np.full(len(vals), i + 1) + rng.uniform(-0.13, 0.13, size=len(vals))
    ax_c.scatter(x, vals, s=14, color=[C_HS, C_TO][i], edgecolor="black",
                 linewidth=0.3, alpha=0.7, zorder=3)
ax_c.set_ylabel("Per-trial MAE (ms)")
ax_c.set_title("(c)  Per-trial MAE distribution",
               loc="left", fontweight="bold")
ax_c.grid(True, axis="y", alpha=0.25, lw=0.4)
ax_c.set_ylim(0, 140)
for i, vals in enumerate(data_box):
    med = float(np.median(vals))
    ax_c.text(i + 1, 130, f"med = {med:.0f} ms", ha="center", fontsize=8,
              color="0.20",
              bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.8",
                        pad=1.5))
ax_c.text(0.02, 0.97, f"n = {len(trial_metrics)} trials",
          transform=ax_c.transAxes, ha="left", va="top", fontsize=8,
          bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7", pad=2))

# (d) cumulative |error| distribution
ax_d = fig.add_subplot(gs[1, 0])
for ev, color in [("HS", C_HS), ("TO", C_TO)]:
    e = np.abs(errs[errs["event"] == ev]["error_ms"].values)
    e_s = np.sort(e)
    cdf = np.arange(1, len(e_s) + 1) / len(e_s)
    ax_d.plot(e_s, cdf, color=color, lw=1.7, label=ev)
    for q, ls in [(0.50, ":"), (0.75, "--"), (0.95, "-.")]:
        v = float(np.quantile(e_s, q))
        ax_d.plot([v, v], [0, q], color=color, lw=0.6, ls=ls, alpha=0.6)
        ax_d.plot([0, v], [q, q], color=color, lw=0.6, ls=ls, alpha=0.6)
ax_d.set_xlabel("|Detected - GT timing error| (ms)")
ax_d.set_ylabel("Empirical CDF")
ax_d.set_xlim(0, 180); ax_d.set_ylim(0, 1.02)
ax_d.set_title("(d)  Cumulative |timing-error| distribution",
               loc="left", fontweight="bold")
ax_d.grid(True, alpha=0.25, lw=0.4)
ax_d.legend(loc="lower right", title="Event", framealpha=0.85)
hs_q = np.quantile(np.abs(errs[errs["event"] == "HS"]["error_ms"]), [0.5, 0.75, 0.95])
to_q = np.quantile(np.abs(errs[errs["event"] == "TO"]["error_ms"]), [0.5, 0.75, 0.95])
ax_d.text(0.98, 0.04,
          f"50/75/95th |error| (ms)\n"
          f"  HS: {hs_q[0]:.0f} / {hs_q[1]:.0f} / {hs_q[2]:.0f}\n"
          f"  TO: {to_q[0]:.0f} / {to_q[1]:.0f} / {to_q[2]:.0f}",
          transform=ax_d.transAxes, ha="right", va="bottom", fontsize=8,
          bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7", pad=3))

# (e) sync offset histogram
ax_e = fig.add_subplot(gs[1, 1])
off = trial_metrics["sync_offset_ms"].values / 1000.0
ax_e.hist(off, bins=14, color="#7F7F7F", edgecolor="black",
          linewidth=0.4, alpha=0.85)
ax_e.axvline(0, color="0.4", lw=0.8, ls=":")
ax_e.axvline(np.mean(off), color="C3", lw=1.2,
             label=f"mean = {np.mean(off):+.2f} s")
ax_e.set_xlabel("Per-trial sync offset (s)")
ax_e.set_ylabel("Trials")
ax_e.set_title("(e)  IMU-FP sync correction (declared)",
               loc="left", fontweight="bold")
ax_e.grid(True, axis="y", alpha=0.25, lw=0.4)
ax_e.legend(loc="upper right", framealpha=0.9)
ax_e.text(0.02, 0.98,
          f"range: [{np.min(off):+.2f}, {np.max(off):+.2f}] s\n"
          f"std:    {np.std(off, ddof=1):.2f} s",
          transform=ax_e.transAxes, ha="left", va="top", fontsize=8,
          bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7", pad=3))

# (f) benchmark vs Pacini 2018 reported range
ax_f = fig.add_subplot(gs[1, 2])
ax_f.fill_between([0, 2.5], 30, 100, color="#9CC2E5", alpha=0.55,
                  label="Literature range\n(17 published algorithms)")
ax_f.axhline(30, color="#5786B4", lw=0.6, ls="--")
ax_f.axhline(100, color="#5786B4", lw=0.6, ls="--")
xs = np.array([0.7, 1.8])
ours = {"HS": 54.8, "TO": 55.5}
ax_f.scatter(xs, [ours["HS"], ours["TO"]],
             s=130, marker="D", color=[C_HS, C_TO],
             edgecolor="black", linewidth=0.7, zorder=5,
             label="This work (sync-aligned)")
for x, ev in zip(xs, ["HS", "TO"]):
    ax_f.annotate(f"{ours[ev]:.1f} ms",
                  xy=(x, ours[ev]), xytext=(x + 0.08, ours[ev] + 5),
                  fontsize=9, fontweight="bold",
                  color=[C_HS, C_TO][["HS", "TO"].index(ev)])
ax_f.set_xlim(0, 2.5); ax_f.set_ylim(0, 130)
ax_f.set_xticks(xs); ax_f.set_xticklabels(["Heel-strike", "Toe-off"])
ax_f.set_ylabel("MAE (ms)")
ax_f.set_title("(f)  Benchmark context", loc="left", fontweight="bold")
ax_f.grid(True, axis="y", alpha=0.25, lw=0.4)
ax_f.legend(loc="upper right", framealpha=0.9, fontsize=7.5)

# no suptitle (figure caption carries that role)
fig.subplots_adjust(top=0.96, bottom=0.07, left=0.06, right=0.97,
                    hspace=0.85, wspace=0.55)

out = FIG_DIR / "Figure3_validation.png"
plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("Wrote", out)
