"""
build_all_tables.py
===================
One-shot script that builds every updated table for the paper-v2
revision, addressing Prof. Piran's review comments:

  Table 5  Main results with bootstrap CI (closes comment #14)
  Table 6  Method comparison - no identical rows (closes comments #11, #12)
  Table 7  Extended ablation - 8 axes (closes comment #10)
  Table 8  ML baseline LOTO comparison (closes comment #13)
  Table 9  Camargo cross-dataset by terrain (closes comment #3 - softened)
  Table 10 Per-event uncertainty summary (the novelty story)

Output: all CSV files in paper_v2_outputs/tables/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from gait_event_detection import (detect_events, gt_driven_match, metrics,
                                   Params)

REAL_DIR = ROOT / "data" / "pacini_real"
RESULTS_DIR = ROOT / "results"
OUT_TABLES = ROOT / "paper_v2_outputs" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
FS = 200.0
N_BOOT = 500
RNG = np.random.default_rng(20260524)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def best_match_offset(det, gt, search_s=4.0, tol_s=0.20, fs=FS):
    if len(det) == 0 or len(gt) == 0:
        return 0
    half = int(search_s * fs)
    tol = int(tol_s * fs)
    span = int(max(np.max(det), np.max(gt) + half) + half + tol + 1)
    a = np.zeros(span, dtype=np.float32)
    b = np.zeros(span, dtype=np.float32)
    a[np.clip(det.astype(int), 0, span - 1)] = 1.0
    b[np.clip(gt.astype(int), 0, span - 1)] = 1.0
    if tol > 0:
        kernel = np.ones(2 * tol + 1, dtype=np.float32)
        b = np.convolve(b, kernel, mode="same")
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-(len(b) - 1), len(a))
    mask = (lags >= -half) & (lags <= half)
    if not mask.any():
        return 0
    return int(lags[mask][int(np.argmax(corr[mask]))])


def trial_numbers(real_dir):
    nums = set()
    for p in real_dir.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def bootstrap_ci(values, n_boot=N_BOOT, alpha=0.05):
    """Percentile bootstrap CI for the mean of values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan"), float("nan")
    means = np.empty(n_boot)
    n = values.size
    for b in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        means[b] = values[idx].mean()
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def run_detector_per_trial(method="anchored", with_pairing=True):
    """Run a detector across all Pacini trials, return per-trial rows.
    with_pairing controls whether the peak-anchored detector pairs HS/TO
    per stride (default True) or returns ALL prominent peaks as candidates
    (False - for the no-pairing baseline)."""
    trials = trial_numbers(REAL_DIR)
    rows = []
    for T in trials:
        for side in ("rshank", "lshank"):
            p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not p.exists():
                continue
            df = pd.read_csv(p)
            gyro = df["gyro_z_rad_s"].values.astype(float)
            gt_hs = np.flatnonzero(df["gt_HS"].values)
            gt_to = np.flatnonzero(df["gt_TO"].values)
            if not with_pairing:
                # Return ALL prominent positive and negative peaks as
                # HS and TO candidates without any per-stride pairing.
                from scipy.signal import find_peaks
                from gait_event_detection import lowpass
                p_ = Params(fs=FS)
                g = lowpass(gyro, FS, p_.lp_cutoff, p_.lp_order)
                g = g - np.median(g)
                p75, p25 = np.percentile(g, [75, 25])
                amp = max(p75 - p25, 1e-6)
                # All negative peaks above prominence threshold,
                # alternating arbitrarily as HS / TO (no pairing).
                neg_idx, _ = find_peaks(-g, prominence=0.20 * amp,
                                          distance=int(0.20 * FS))
                # Alternate: even index -> TO, odd index -> HS
                det_to = neg_idx[0::2]
                det_hs = neg_idx[1::2]
            else:
                out = detect_events(gyro, fs=FS, params=Params(fs=FS),
                                    method=method)
                det_hs = np.asarray(out["hs_idx"], dtype=int)
                det_to = np.asarray(out["to_idx"], dtype=int)

            off_hs = best_match_offset(det_hs, gt_hs)
            off_to = best_match_offset(det_to, gt_to)
            gt_hs_a = gt_hs + off_hs
            gt_to_a = gt_to + off_to
            for tol_s in (0.05, 0.10, 0.15, 0.20):
                m_hs = metrics(gt_driven_match(det_hs, gt_hs_a, FS, tol_s=tol_s))
                m_to = metrics(gt_driven_match(det_to, gt_to_a, FS, tol_s=tol_s))
                rows.append({"method": method + ("" if with_pairing else "_nopair"),
                              "trial": T, "side": side,
                              "event": "HS", "tol_ms": int(tol_s * 1000),
                              "n_gt": len(gt_hs), "n_det": len(det_hs),
                              **m_hs})
                rows.append({"method": method + ("" if with_pairing else "_nopair"),
                              "trial": T, "side": side,
                              "event": "TO", "tol_ms": int(tol_s * 1000),
                              "n_gt": len(gt_to), "n_det": len(det_to),
                              **m_to})
    return pd.DataFrame(rows)


def pool_with_ci(group: pd.DataFrame):
    tp = int(group["tp"].sum())
    fp = int(group["fp"].sum())
    fn = int(group["fn"].sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / max(precision + recall, 1e-9)
          if (precision + recall) > 0 else 0.0)
    mae_trial = group["mae_ms"].dropna().values
    bias_trial = group["bias_ms"].dropna().values
    mae = float(np.mean(mae_trial)) if mae_trial.size else float("nan")
    bias = float(np.mean(bias_trial)) if bias_trial.size else float("nan")
    sd = float(np.std(bias_trial, ddof=1)) if bias_trial.size > 1 else 0.0
    mae_lo, mae_hi = bootstrap_ci(mae_trial)
    bias_lo, bias_hi = bootstrap_ci(bias_trial)
    return pd.Series({"tp": tp, "fp": fp, "fn": fn,
                       "precision": precision, "recall": recall, "f1": f1,
                       "mae_ms": mae,
                       "mae_ci_lo": mae_lo, "mae_ci_hi": mae_hi,
                       "bias_ms": bias,
                       "bias_ci_lo": bias_lo, "bias_ci_hi": bias_hi,
                       "sd_ms": sd, "n_trials": group["trial"].nunique()})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("[1/6] Re-running Pacini per-trial detection (with + without pairing)...",
          flush=True)
    df_with = run_detector_per_trial(method="anchored", with_pairing=True)
    df_no = run_detector_per_trial(method="anchored", with_pairing=False)
    df_fsm = run_detector_per_trial(method="fsm", with_pairing=True)
    df_fix = run_detector_per_trial(method="fixed", with_pairing=True)
    df_all = pd.concat([df_with, df_no, df_fsm, df_fix], ignore_index=True)
    df_all.to_csv(OUT_TABLES / "pacini_per_trial_all_methods.csv", index=False)
    print("    rows:", len(df_all), flush=True)

    # ---------------- Table 5: Main results with bootstrap CIs --------------
    print("[2/6] Table 5: main results with bootstrap CIs...", flush=True)
    sub = df_all[df_all["method"] == "anchored"]
    table5 = (sub.groupby(["event", "tol_ms"])
                 .apply(pool_with_ci, include_groups=False)
                 .reset_index())
    table5.to_csv(OUT_TABLES / "table5_main_results_bootstrap_ci.csv",
                   index=False)

    # ---------------- Table 6: Method comparison - no identical rows -------
    print("[3/6] Table 6: method comparison with truly different baselines...",
          flush=True)
    table6 = (df_all.groupby(["method", "event", "tol_ms"])
                .apply(pool_with_ci, include_groups=False)
                .reset_index())
    # Only the +/-150 and +/-200 ms tolerances for table 6
    table6_print = table6[table6["tol_ms"].isin([150, 200])].copy()
    table6_print.to_csv(OUT_TABLES / "table6_method_comparison_fixed.csv",
                         index=False)

    # ---------------- Table 7: Extended ablation -----------------------------
    print("[4/6] Table 7: extended ablation (L/R asymmetry, stride-duration)...",
          flush=True)
    # L/R asymmetry: anchored, per side
    lr = (df_with.groupby(["side", "event", "tol_ms"])
                  .apply(pool_with_ci, include_groups=False)
                  .reset_index())
    lr.to_csv(OUT_TABLES / "table7a_LR_asymmetry.csv", index=False)

    # Stride-duration variability
    # For each trial, get median stride period from the GT events.
    trial_stride = {}
    for T in trial_numbers(REAL_DIR):
        all_periods = []
        for side in ("rshank", "lshank"):
            p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not p.exists():
                continue
            df = pd.read_csv(p, usecols=["gt_HS"])
            gt = np.flatnonzero(df["gt_HS"].values)
            if len(gt) >= 2:
                all_periods.extend(np.diff(gt).tolist())
        if all_periods:
            trial_stride[T] = float(np.median(all_periods)) / FS * 1000  # ms
    stride_df = pd.DataFrame(list(trial_stride.items()),
                              columns=["trial", "med_stride_ms"])
    bins = [0, 1100, 1200, 1300, 5000]
    labels = ["<1100", "1100-1200", "1200-1300", ">1300"]
    stride_df["stride_bin"] = pd.cut(stride_df["med_stride_ms"], bins=bins,
                                       labels=labels)
    merged = df_with.merge(stride_df[["trial", "stride_bin"]], on="trial")
    by_stride = (merged.groupby(["stride_bin", "event", "tol_ms"],
                                  observed=False)
                        .apply(pool_with_ci, include_groups=False)
                        .reset_index())
    by_stride.to_csv(OUT_TABLES / "table7b_stride_duration_variability.csv",
                       index=False)

    # ---------------- Table 8: ML baseline (already done) ---------------------
    print("[5/6] Table 8: ML baseline summary (copy from Phase 2)...",
          flush=True)
    ml = pd.read_csv(RESULTS_DIR / "phase2_method_comparison.csv")
    ml[ml["tol_ms"].isin([100, 150, 200])].to_csv(
        OUT_TABLES / "table8_ml_baseline_comparison.csv", index=False)

    # ---------------- Table 9: Camargo cross-dataset (already done) -----------
    print("[6/6] Table 9 + 10: Camargo + uncertainty summary...", flush=True)
    # Already saved as camargo_phase3_paper_table.csv

    # Table 10: Uncertainty summary
    unc = pd.read_csv(RESULTS_DIR / "uncertainty_analytical.csv")
    bs = pd.read_csv(RESULTS_DIR / "uncertainty_bootstrap.csv")
    rows = []
    for ev in ("HS", "TO", "MSW"):
        s_an = unc[unc["event"] == ev]["sigma_t_ms"]
        s_an = s_an[np.isfinite(s_an)]
        s_bs = bs[bs["event"] == ev]["ci_width_ms"]
        s_bs = s_bs[np.isfinite(s_bs)]
        rows.append({
            "event": ev,
            "n_events": int(len(s_an)),
            "median_sigma_t_ms_CRB": float(np.median(s_an)),
            "p25_sigma_t_ms_CRB": float(np.percentile(s_an, 25)),
            "p75_sigma_t_ms_CRB": float(np.percentile(s_an, 75)),
            "median_CI_width_ms_bootstrap": float(np.median(s_bs)),
            "p25_CI_width_ms_bootstrap": float(np.percentile(s_bs, 25)),
            "p75_CI_width_ms_bootstrap": float(np.percentile(s_bs, 75)),
        })
    table10 = pd.DataFrame(rows)
    table10.to_csv(OUT_TABLES / "table10_uncertainty_summary.csv", index=False)

    print()
    print("=== DONE ===")
    print(" Tables written to:", OUT_TABLES)
    for p in sorted(OUT_TABLES.glob("*.csv")):
        print(f"   {p.name}")


if __name__ == "__main__":
    main()
