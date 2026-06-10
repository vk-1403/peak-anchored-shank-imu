"""
calibration.py
==============
Cross-modality calibration of the per-event uncertainty bands against the
Pacini Panebianco force-platform ground truth.

For each detected HS / TO that is matched to a GT event we have:
    residual_ms  = (t_detected - t_GT)
    sigma_t_ms   = analytical CRB std  (uncertainty_analytical.csv)
    ci_lo_ms,
    ci_hi_ms     = empirical bootstrap CI (uncertainty_bootstrap.csv)

We compute the empirical coverage of nominal alpha-level bands and
compare against the nominal coverage.  Note: this analysis measures the
cross-modality timing residual; it includes IMU-vs-FP definitional
offsets and is *not* a test of intrinsic IMU peak-localization precision.
For the intrinsic-CRB calibration, see calibration_selfconsistency.py.

Outputs (results/):
  uncertainty_matched.csv         - matched residuals + sigma_t + bootstrap CI
  calibration_summary.csv         - empirical vs nominal coverage table

Figure (figures/):
  Figure5a_crossmodality.png      - cross-modality reliability diagram
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm

from gait_event_detection import detect_events_anchored, Params

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "pacini_real"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

FS = 200.0
ALIGN_TOL_S = 0.20
MATCH_TOL_S = 0.10
NOMINAL_LEVELS = [0.50, 0.68, 0.80, 0.90, 0.95, 0.99]


def best_match_offset(det, gt, search_s=4.0, tol_s=ALIGN_TOL_S, fs=FS):
    if len(det) == 0 or len(gt) == 0:
        return 0
    half = int(search_s * fs)
    tol = int(tol_s * fs)
    span = int(max(np.max(det), np.max(gt) + half) + half + tol + 1)
    a = np.zeros(span, dtype=np.float32)
    b = np.zeros(span, dtype=np.float32)
    a[np.clip(det.astype(int), 0, span - 1)] = 1.0
    b[np.clip(gt.astype(int),  0, span - 1)] = 1.0
    if tol > 0:
        kernel = np.ones(2 * tol + 1, dtype=np.float32)
        b = np.convolve(b, kernel, mode="same")
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-(len(b) - 1), len(a))
    mask = (lags >= -half) & (lags <= half)
    if not mask.any():
        return 0
    return int(lags[mask][int(np.argmax(corr[mask]))])


def matched_residuals(det_idx, gt_idx, fs, tol_s):
    tol = int(tol_s * fs)
    used = np.zeros(len(det_idx), dtype=bool)
    det_matched, residuals = [], []
    for g in gt_idx:
        if len(det_idx) == 0:
            continue
        diffs = np.abs(det_idx - g).astype(float)
        diffs[used] = np.inf
        j = int(np.argmin(diffs))
        if diffs[j] <= tol:
            det_matched.append(int(det_idx[j]))
            residuals.append((int(det_idx[j]) - int(g)) / fs * 1000.0)
            used[j] = True
    return np.array(det_matched, dtype=int), np.array(residuals, dtype=float)


def trial_numbers(real_dir):
    nums = set()
    for p in real_dir.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def main():
    trials = trial_numbers(REAL_DIR)
    unc_an = pd.read_csv(RESULTS_DIR / "uncertainty_analytical.csv")
    unc_bs = pd.read_csv(RESULTS_DIR / "uncertainty_bootstrap.csv")
    key_cols = ["trial", "side", "event", "idx"]
    unc_an_lk = unc_an.set_index(key_cols)["sigma_t_ms"].to_dict()
    unc_bs_lk = unc_bs.set_index(key_cols).to_dict("index")

    rows = []
    for T in trials:
        rsh_csv = REAL_DIR / ("pacini_T%02d_rshank.csv" % T)
        lsh_csv = REAL_DIR / ("pacini_T%02d_lshank.csv" % T)
        if not (rsh_csv.exists() and lsh_csv.exists()):
            continue
        for side, csv_path in (("rshank", rsh_csv), ("lshank", lsh_csv)):
            df = pd.read_csv(csv_path)
            raw = df["gyro_z_rad_s"].values.astype(float)
            gt_hs_local = np.flatnonzero(df["gt_HS"].values)
            gt_to_local = np.flatnonzero(df["gt_TO"].values)
            out = detect_events_anchored(raw, fs=FS, params=Params(fs=FS))
            off_hs = best_match_offset(out["hs_idx"], gt_hs_local)
            off_to = best_match_offset(out["to_idx"], gt_to_local)
            gt_hs_a = gt_hs_local + off_hs
            gt_to_a = gt_to_local + off_to

            for event_name, det, gt_a in (
                ("HS", out["hs_idx"], gt_hs_a),
                ("TO", out["to_idx"], gt_to_a),
            ):
                if len(gt_a) == 0:
                    continue
                det_m, residuals = matched_residuals(det, gt_a, FS,
                                                     MATCH_TOL_S)
                for k, r in zip(det_m, residuals):
                    key = (T, side, event_name, int(k))
                    sigma_an = unc_an_lk.get(key, np.nan)
                    bs_row = unc_bs_lk.get(key)
                    if bs_row is not None:
                        ci_lo = bs_row.get("ci_lo_ms", np.nan)
                        ci_hi = bs_row.get("ci_hi_ms", np.nan)
                        med = bs_row.get("median_offset_ms", np.nan)
                    else:
                        ci_lo = ci_hi = med = np.nan
                    rows.append({"trial": T, "side": side,
                                 "event": event_name, "idx": int(k),
                                 "residual_ms": float(r),
                                 "sigma_t_ms": float(sigma_an),
                                 "bs_median_ms": med,
                                 "bs_lo_ms": ci_lo, "bs_hi_ms": ci_hi})

    matched = pd.DataFrame(rows)
    matched.to_csv(RESULTS_DIR / "uncertainty_matched.csv", index=False)

    cov_rows = []
    for event_name in ("HS", "TO"):
        sub = matched[matched["event"] == event_name]
        sub = sub.dropna(subset=["residual_ms", "sigma_t_ms"])
        sub = sub[np.isfinite(sub["sigma_t_ms"])]
        if sub.empty:
            continue
        for alpha in NOMINAL_LEVELS:
            k = float(norm.ppf((1.0 + alpha) / 2.0))
            inside_an = (np.abs(sub["residual_ms"].values)
                         <= k * sub["sigma_t_ms"].values)
            cov_an = float(np.mean(inside_an))
            half95 = (sub["bs_hi_ms"] - sub["bs_lo_ms"]).values / 2.0
            mask_bs = (np.isfinite(half95)
                       & (sub["bs_hi_ms"].values != sub["bs_lo_ms"].values))
            if mask_bs.any():
                k95 = float(norm.ppf(0.975))
                sigma_bs = half95[mask_bs] / k95
                resid_bs = sub["residual_ms"].values[mask_bs]
                inside_bs = np.abs(resid_bs) <= k * sigma_bs
                cov_bs = float(np.mean(inside_bs))
            else:
                cov_bs = float("nan")
            cov_rows.append({"event": event_name, "nominal": alpha,
                             "empirical_analytical": cov_an,
                             "empirical_bootstrap": cov_bs,
                             "n": int(len(sub))})
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(RESULTS_DIR / "calibration_summary.csv", index=False)

    print()
    print("=== Cross-modality calibration (IMU detector vs FP ground truth) ===")
    print("  Matched events  : HS =",
          int((matched["event"] == "HS").sum()),
          " TO =", int((matched["event"] == "TO").sum()))
    print()
    print("  Event  Nominal   Analytical-emp   Bootstrap-emp   N")
    for _, r in cov_df.iterrows():
        print("  %-4s   %5.2f      %6.3f           %6.3f         %d" % (
            r["event"], r["nominal"], r["empirical_analytical"],
            r["empirical_bootstrap"], r["n"]))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, ev in zip(axes, ("HS", "TO")):
        sub = cov_df[cov_df["event"] == ev]
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="ideal")
        if not sub.empty:
            ax.plot(sub["nominal"], sub["empirical_analytical"], "o-",
                    color="#1f77b4", lw=1.8, ms=7,
                    label="analytical (CRB)")
            ax.plot(sub["nominal"], sub["empirical_bootstrap"], "s--",
                    color="#d62728", lw=1.5, ms=6,
                    label="bootstrap (200)")
            n = int(sub["n"].iloc[0])
        else:
            n = 0
        ax.set_xlim(0.3, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Nominal coverage")
        ax.set_ylabel("Empirical coverage")
        ax.set_title("(%s) %s vs force plate  (n=%d)" %
                     ("a" if ev == "HS" else "b", ev, n))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure5a_crossmodality.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure5a_crossmodality.pdf", bbox_inches="tight")
    plt.close(fig)
    print()
    print("  Figure saved: figures/Figure5a_crossmodality.png")


if __name__ == "__main__":
    main()
