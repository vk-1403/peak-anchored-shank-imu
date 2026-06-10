"""
calibration_selfconsistency.py
==============================
Self-consistency calibration of the analytical Cramer-Rao bound.

Procedure:
  1. Lowpass the raw Pacini signal at 15 Hz to obtain a "clean" reference
     (matches the detector's own internal filter).
  2. Detect events on the clean signal -> reference event times t_clean.
  3. Estimate the high-frequency noise level sigma_n from the raw signal.
  4. Compute the analytical CRB sigma_t at each clean event.
  5. Add an independent Gaussian noise realisation of std sigma_n to the
     clean signal, re-run detection -> noisy event times t_noisy.
  6. Match noisy events to clean events within +/- 50 ms; residual = t_noisy - t_clean.
  7. For each alpha in {0.50, 0.68, 0.80, 0.90, 0.95, 0.99}, compute the
     empirical coverage Pr[|residual| <= z(alpha) * sigma_t].
  8. Plot reliability diagram and the residual histogram.

Output:
  results/calibration_selfconsistency.csv  - per-event (residual_ms, sigma_t_ms)
  results/calibration_selfconsistency_summary.csv
  figures/Figure5b_selfconsistency.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm

from gait_event_detection import detect_events_anchored, lowpass, Params
from uncertainty_analytical import compute_event_uncertainty

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "pacini_real"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
FS = 200.0
NOMINAL_LEVELS = [0.50, 0.68, 0.80, 0.90, 0.95, 0.99]
N_REPS = 3                          # Monte Carlo realisations per trial
OUTLIER_THRESH_MS = 25.0            # residuals larger than this are categorical fails
SEED = 20260522


def trial_numbers(real_dir):
    nums = set()
    for p in real_dir.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def main():
    rng = np.random.default_rng(SEED)
    trials = trial_numbers(REAL_DIR)
    rows = []

    for T in trials:
        for side in ("rshank", "lshank"):
            csv_path = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            raw = df["gyro_z_rad_s"].values.astype(float)
            clean = lowpass(raw, FS, 15.0, order=4)
            noise_sigma = float(np.std(raw - lowpass(raw, FS, 40.0, order=4),
                                        ddof=1))
            out_t = detect_events_anchored(clean, fs=FS, params=Params(fs=FS))

            for ev_name, idx_t in (("HS", out_t["hs_idx"]),
                                   ("TO", out_t["to_idx"])):
                if len(idx_t) == 0:
                    continue
                df_unc = compute_event_uncertainty(clean, FS, idx_t,
                                                    out_t["gyro_filt"])
                idx2sigma = dict(zip(df_unc["idx"].astype(int),
                                     df_unc["sigma_t_ms"]))

                for rep in range(N_REPS):
                    noisy = clean + rng.normal(0.0, noise_sigma,
                                                size=clean.shape)
                    out_n = detect_events_anchored(noisy, fs=FS,
                                                    params=Params(fs=FS))
                    idx_n = (out_n["hs_idx"] if ev_name == "HS"
                             else out_n["to_idx"])
                    tol = int(0.05 * FS)
                    used = np.zeros(len(idx_n), dtype=bool)
                    for kt in idx_t:
                        if len(idx_n) == 0:
                            continue
                        diffs = np.abs(idx_n - kt).astype(float)
                        diffs[used] = np.inf
                        j = int(np.argmin(diffs))
                        if diffs[j] <= tol:
                            res_ms = (int(idx_n[j]) - int(kt)) / FS * 1000.0
                            sigma_t = idx2sigma.get(int(kt), np.nan)
                            if np.isfinite(sigma_t):
                                rows.append({"trial": T, "side": side,
                                             "event": ev_name, "rep": rep,
                                             "idx_clean": int(kt),
                                             "residual_ms": res_ms,
                                             "sigma_t_ms": sigma_t})
                            used[j] = True
        print("  T%02d processed" % T, flush=True)

    sc_df = pd.DataFrame(rows)
    sc_df.to_csv(RESULTS_DIR / "calibration_selfconsistency.csv", index=False)
    print("  total events:", len(sc_df), flush=True)

    # ----- Coverage analysis on matched (non-outlier) events -----
    cov_rows = []
    for ev in ("HS", "TO"):
        sub = sc_df[sc_df["event"] == ev]
        if sub.empty:
            continue
        outlier_rate = float(np.mean(np.abs(sub["residual_ms"].values)
                                      > OUTLIER_THRESH_MS))
        sub_in = sub[np.abs(sub["residual_ms"]) <= OUTLIER_THRESH_MS]
        for alpha in NOMINAL_LEVELS:
            k = float(norm.ppf((1.0 + alpha) / 2.0))
            inside = (np.abs(sub_in["residual_ms"].values)
                      <= k * sub_in["sigma_t_ms"].values)
            cov_rows.append({"event": ev, "nominal": alpha,
                             "empirical": float(np.mean(inside)),
                             "outlier_rate": outlier_rate,
                             "n_inliers": int(len(sub_in)),
                             "n_total": int(len(sub))})
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(RESULTS_DIR / "calibration_selfconsistency_summary.csv",
                  index=False)

    print()
    print("=== Self-consistency calibration ===")
    print("  Outlier threshold:", OUTLIER_THRESH_MS, "ms")
    print()
    print("  Event   Nominal   Empirical (inliers)   Outlier rate   N_inliers   N_total")
    for _, r in cov_df.iterrows():
        print("  %-4s    %5.2f       %6.3f               %6.3f         %5d      %5d" % (
            r["event"], r["nominal"], r["empirical"],
            r["outlier_rate"], r["n_inliers"], r["n_total"]))

    # ----- Figure: reliability diagram + residual histogram -----
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.0))

    # Top row: reliability diagrams (one per event)
    for ax, ev in zip(axes[0], ("HS", "TO")):
        sub = cov_df[cov_df["event"] == ev]
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="ideal")
        if not sub.empty:
            ax.plot(sub["nominal"], sub["empirical"], "o-",
                    color="#2ca02c", lw=1.8, ms=7, label="empirical (inliers)")
            n_in = int(sub["n_inliers"].iloc[0])
            out_pct = float(sub["outlier_rate"].iloc[0]) * 100
        else:
            n_in, out_pct = 0, 0.0
        ax.set_xlim(0.4, 1.02)
        ax.set_ylim(0.4, 1.02)
        ax.set_xlabel("Nominal coverage")
        ax.set_ylabel("Empirical coverage")
        ax.set_title("(%s) %s reliability  n=%d  outliers=%.1f%%" %
                     ("a" if ev == "HS" else "b", ev, n_in, out_pct))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")

    # Bottom row: residual histograms (showing the bimodality)
    for ax, ev in zip(axes[1], ("HS", "TO")):
        r = sc_df[sc_df["event"] == ev]["residual_ms"].values
        if len(r) == 0:
            continue
        bins = np.linspace(-50, 50, 81)
        ax.hist(r, bins=bins, color="#1f77b4", alpha=0.75,
                edgecolor="white", linewidth=0.5)
        ax.axvline(OUTLIER_THRESH_MS, color="k", lw=1.0, ls="--", alpha=0.6)
        ax.axvline(-OUTLIER_THRESH_MS, color="k", lw=1.0, ls="--", alpha=0.6,
                   label=f"inlier window  +/-{OUTLIER_THRESH_MS:.0f} ms")
        ax.set_xlabel("Residual t_noisy - t_clean  (ms)")
        ax.set_ylabel("count")
        ax.set_title("(%s) %s residual distribution" %
                     ("c" if ev == "HS" else "d", ev))
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure5b_selfconsistency.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure5b_selfconsistency.pdf",
                bbox_inches="tight")
    plt.close(fig)
    print()
    print("  Figure saved: figures/Figure5b_selfconsistency.png")


if __name__ == "__main__":
    main()
