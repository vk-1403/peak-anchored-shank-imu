"""
step17_fix_blandaltman.py
=========================
Rebuild Fig02a and Fig02b as proper academic Bland-Altman plots:
  - Scatter + marginal histogram on the right (matches the existing
    Figure 3 style in the manuscript)
  - Bias / SD / n annotation in a clean text block ABOVE the plot,
    NOT overlapping data
  - Points colored by per-event CRB sigma_t
  - Wider aspect ratio (6.5 x 4 in)
  - White background, sans-serif, no titles inside the figure
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "paper_v2_outputs" / "figures"
FS = 200.0

rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.0, "lines.linewidth": 1.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_blandaltman(ev_name: str, out_file: str):
    matched = pd.read_csv(ROOT / "results" / "uncertainty_matched.csv")
    matched = matched.dropna(subset=["residual_ms", "sigma_t_ms"])
    matched = matched[np.isfinite(matched["sigma_t_ms"])]
    sub = matched[matched["event"] == ev_name]

    det_t = sub["idx"] / FS
    gt_t = det_t - sub["residual_ms"] / 1000.0
    mean_t = (det_t + gt_t) / 2.0
    diff_ms = sub["residual_ms"].values
    sigma = np.clip(sub["sigma_t_ms"].values, 0, 12)

    bias = float(np.mean(diff_ms))
    sd = float(np.std(diff_ms, ddof=1))
    loa_lo = bias - 1.96 * sd
    loa_hi = bias + 1.96 * sd
    mae = float(np.mean(np.abs(diff_ms)))
    n = len(sub)

    fig = plt.figure(figsize=(6.8, 4.2))
    gs = GridSpec(1, 5, figure=fig, wspace=0.05)
    ax_main = fig.add_subplot(gs[0, 0:4])
    ax_hist = fig.add_subplot(gs[0, 4], sharey=ax_main)

    # ---- Main scatter ----
    sc = ax_main.scatter(mean_t, diff_ms, c=sigma,
                          cmap="viridis", s=18, alpha=0.7,
                          edgecolor="none", vmin=0, vmax=12)
    ax_main.axhline(bias, color="black", lw=1.2, label=f"bias  = {bias:+.1f} ms")
    ax_main.axhline(loa_hi, color="black", lw=0.8, ls="--",
                     label=f"+1.96 SD  = {loa_hi:+.1f}")
    ax_main.axhline(loa_lo, color="black", lw=0.8, ls="--",
                     label=f"-1.96 SD  = {loa_lo:+.1f}")
    ax_main.set_xlabel("mean of (detected, GT) event time (s)")
    ax_main.set_ylabel(f"{ev_name} residual  (det - GT)  (ms)")
    ax_main.set_ylim(-150, 150)
    ax_main.grid(alpha=0.25, lw=0.5)

    # ---- Marginal histogram on the right ----
    bins = np.linspace(-150, 150, 41)
    color_hist = "#C0392B" if ev_name == "HS" else "#2980B9"
    ax_hist.hist(diff_ms, bins=bins, orientation="horizontal",
                   color=color_hist, alpha=0.55, edgecolor="white",
                   linewidth=0.5)
    ax_hist.axhline(bias, color="black", lw=1.0)
    ax_hist.axhline(loa_hi, color="black", lw=0.6, ls="--")
    ax_hist.axhline(loa_lo, color="black", lw=0.6, ls="--")
    ax_hist.set_xlabel("count", fontsize=9)
    plt.setp(ax_hist.get_yticklabels(), visible=False)
    ax_hist.spines["left"].set_visible(False)
    ax_hist.tick_params(axis="y", which="both", length=0)
    ax_hist.grid(axis="x", alpha=0.25, lw=0.5)

    # ---- Annotation block OUTSIDE the plot (top-right) ----
    annot_text = (f"n = {n}    MAE = {mae:.1f} ms    SD = {sd:.1f} ms"
                  f"    LoA = [{loa_lo:+.1f}, {loa_hi:+.1f}] ms")
    fig.text(0.5, 0.96, annot_text, ha="center", va="top",
              fontsize=10,
              bbox=dict(boxstyle="round,pad=0.4",
                          facecolor="white", edgecolor="lightgray",
                          linewidth=0.7))

    # ---- Colorbar at the very bottom horizontal ----
    cax = fig.add_axes([0.13, 0.10, 0.62, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("per-event CRB sigma_t (ms)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # Layout adjustments — make room for the annotation
    fig.subplots_adjust(top=0.88, bottom=0.25, left=0.10, right=0.97)

    # Adjust main axes legend OUTSIDE
    ax_main.legend(loc="lower left", fontsize=8,
                    frameon=True, facecolor="white",
                    edgecolor="lightgray", framealpha=0.95)
    fig.savefig(F / out_file, dpi=300)
    plt.close(fig)
    print(f"  saved {out_file}")


def main():
    print("Rebuilding Bland-Altman figures...")
    make_blandaltman("HS", "Fig02a.png")
    make_blandaltman("TO", "Fig02b.png")
    print("Done.")


if __name__ == "__main__":
    main()
