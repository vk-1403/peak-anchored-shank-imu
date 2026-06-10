"""
run_evaluation_real.py
======================
Evaluate three IMU gait-event detectors against the Pacini Panebianco
force-platform ground truth, with per-trial cross-correlation sync correction.

Detectors compared:
  1. anchored : peak-anchored detector (recommended in this manuscript)
  2. fsm      : four-state finite-state-machine detector (legacy)
  3. fixed    : Greene-style fixed-threshold baseline
  4. peak     : bare scipy.signal.find_peaks baseline

Outputs (in JoB_VSI_IMU_Submission/results/):
  detection_summary_real.csv   - per-method summary at +/-100 ms
  multi_tolerance_summary.json - per-method, per-tolerance, per-event metrics
  method_comparison.csv        - flat table for the manuscript
  event_errors_real.csv        - per-event errors (recommended detector)
  trial_metrics_real.csv       - per-trial metrics (recommended detector)
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from gait_event_detection import (detect_events, gt_driven_match, metrics, Params)

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "pacini_real"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
FS = 200.0

METHODS    = ["anchored", "fsm", "fixed", "peak"]
TOLS_S     = [0.05, 0.10, 0.15, 0.20]
ALIGN_TOL_S = 0.20      # tolerance used to find the per-trial sync offset


# ---------------------------------------------------------------------------
def best_match_offset(det, gt, search_s=4.0, tol_s=ALIGN_TOL_S, fs=FS):
    """Find the integer sample offset in +/- search_s that maximises the
    number of matched events between det and gt at tolerance tol_s.
    Implemented by cross-correlating two binary pulse trains broadened by
    tol_s, which is O(N log N) instead of the naive O(N M K) loop."""
    if len(det) == 0 or len(gt) == 0:
        return 0
    half = int(search_s * fs)
    tol = int(tol_s * fs)
    span = int(max(np.max(det), np.max(gt) + half) + half + tol + 1)

    a = np.zeros(span, dtype=np.float32)
    b = np.zeros(span, dtype=np.float32)
    a[np.clip(det.astype(int), 0, span - 1)] = 1.0
    b[np.clip(gt.astype(int),  0, span - 1)] = 1.0

    # broaden b by +/- tol so that an offset that brings det within tol of gt
    # registers as overlap
    if tol > 0:
        kernel = np.ones(2 * tol + 1, dtype=np.float32)
        b = np.convolve(b, kernel, mode="same")

    # correlate; lag k means b shifted right by k aligns with a
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-(len(b) - 1), len(a))
    mask = (lags >= -half) & (lags <= half)
    if not mask.any():
        return 0
    best_lag = int(lags[mask][int(np.argmax(corr[mask]))])
    return best_lag


def trial_numbers():
    nums = set()
    for p in REAL_DIR.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


# ---------------------------------------------------------------------------
def main():
    trials = trial_numbers()
    # results[method][tol_s][event] -> dict with aggregated tp/fp/fn/errors
    results = {m: {t: {"HS": {"tp": 0, "fp": 0, "fn": 0, "errors": []},
                       "TO": {"tp": 0, "fp": 0, "fn": 0, "errors": []}}
                   for t in TOLS_S} for m in METHODS}

    n_gt_hs = n_gt_to = 0
    err_rows, trial_rows = [], []

    for T in trials:
        rsh_csv = REAL_DIR / ("pacini_T%02d_rshank.csv" % T)
        lsh_csv = REAL_DIR / ("pacini_T%02d_lshank.csv" % T)
        if not (rsh_csv.exists() and lsh_csv.exists()):
            continue
        rsh = pd.read_csv(rsh_csv)
        lsh = pd.read_csv(lsh_csv)
        gt_hs = np.union1d(np.flatnonzero(rsh["gt_HS"].values),
                           np.flatnonzero(lsh["gt_HS"].values))
        gt_to = np.union1d(np.flatnonzero(rsh["gt_TO"].values),
                           np.flatnonzero(lsh["gt_TO"].values))
        n_gt_hs += len(gt_hs)
        n_gt_to += len(gt_to)

        for method in METHODS:
            out_r = detect_events(rsh["gyro_z_rad_s"].values, fs=FS,
                                  params=Params(fs=FS), method=method)
            out_l = detect_events(lsh["gyro_z_rad_s"].values, fs=FS,
                                  params=Params(fs=FS), method=method)
            det_hs = np.sort(np.concatenate([out_r["hs_idx"], out_l["hs_idx"]]))
            det_to = np.sort(np.concatenate([out_r["to_idx"], out_l["to_idx"]]))

            # per-trial alignment at the loose tolerance (200 ms) so the search
            # finds the true sync offset; tighter tolerances reuse the same
            # offset but score more strictly.
            off_hs = best_match_offset(det_hs, gt_hs)
            off_to = best_match_offset(det_to, gt_to)
            gt_hs_a = gt_hs + off_hs
            gt_to_a = gt_to + off_to

            for tol_s in TOLS_S:
                m_hs = gt_driven_match(det_hs, gt_hs_a, FS, tol_s=tol_s)
                m_to = gt_driven_match(det_to, gt_to_a, FS, tol_s=tol_s)
                results[method][tol_s]["HS"]["tp"]     += m_hs["tp"]
                results[method][tol_s]["HS"]["fp"]     += m_hs["fp"]
                results[method][tol_s]["HS"]["fn"]     += m_hs["fn"]
                results[method][tol_s]["HS"]["errors"].extend(m_hs["errors_ms"].tolist())
                results[method][tol_s]["TO"]["tp"]     += m_to["tp"]
                results[method][tol_s]["TO"]["fp"]     += m_to["fp"]
                results[method][tol_s]["TO"]["fn"]     += m_to["fn"]
                results[method][tol_s]["TO"]["errors"].extend(m_to["errors_ms"].tolist())

            # detailed per-event log + per-trial summary for the recommended
            # method only; this drives the existing CSV files used by figures.
            if method == "anchored":
                m_hs100 = gt_driven_match(det_hs, gt_hs_a, FS, tol_s=0.10)
                m_to100 = gt_driven_match(det_to, gt_to_a, FS, tol_s=0.10)
                for e in m_hs100["errors_ms"]:
                    err_rows.append({"trial": T, "event": "HS",
                                     "error_ms": float(e),
                                     "sync_offset_ms": off_hs / FS * 1000})
                for e in m_to100["errors_ms"]:
                    err_rows.append({"trial": T, "event": "TO",
                                     "error_ms": float(e),
                                     "sync_offset_ms": off_to / FS * 1000})
                trial_rows.append({"trial": T,
                                   "sync_offset_ms": off_hs / FS * 1000,
                                   "n_gt_HS": len(gt_hs),
                                   "n_gt_TO": len(gt_to),
                                   "tp_HS": m_hs100["tp"],
                                   "tp_TO": m_to100["tp"],
                                   "mae_HS_ms": float(np.mean(np.abs(m_hs100["errors_ms"]))) if m_hs100["errors_ms"].size else None,
                                   "mae_TO_ms": float(np.mean(np.abs(m_to100["errors_ms"]))) if m_to100["errors_ms"].size else None})

    # ------------------------------------------------------------------
    # Aggregate and persist
    # ------------------------------------------------------------------
    pd.DataFrame(err_rows).to_csv(RESULTS_DIR / "event_errors_real.csv", index=False)
    pd.DataFrame(trial_rows).to_csv(RESULTS_DIR / "trial_metrics_real.csv", index=False)

    summary_json = {}
    flat_rows = []
    for method in METHODS:
        summary_json[method] = {}
        for tol_s in TOLS_S:
            tol_key = str(int(tol_s * 1000))
            summary_json[method][tol_key] = {}
            for ev in ["HS", "TO"]:
                bucket = results[method][tol_s][ev]
                m = metrics({"tp": bucket["tp"], "fp": bucket["fp"],
                             "fn": bucket["fn"],
                             "errors_ms": np.asarray(bucket["errors"], dtype=float)})
                summary_json[method][tol_key][ev] = m
                flat_rows.append({"method": method, "tol_ms": int(tol_s * 1000),
                                  "event": ev, **m})

    with open(RESULTS_DIR / "multi_tolerance_summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)
    pd.DataFrame(flat_rows).to_csv(RESULTS_DIR / "method_comparison.csv", index=False)

    rows = []
    for ev in ["HS", "TO"]:
        m = summary_json["anchored"]["100"][ev]
        rows.append({"event": ev, "n_gt": m["tp"] + m["fn"], **m})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "detection_summary_real.csv", index=False)

    print()
    print("=== Pacini Panebianco real-data evaluation ===")
    print("  Trials processed :", len(trials))
    print("  Total HS events  :", n_gt_hs, "  Total TO events:", n_gt_to)
    print()
    print("  Method   Tol(ms) Event Precision Recall   F1     MAE(ms) Bias(ms) SD(ms)")
    for method in METHODS:
        for tol_s in TOLS_S:
            tol_key = str(int(tol_s * 1000))
            for ev in ["HS", "TO"]:
                m = summary_json[method][tol_key][ev]
                print("  %-8s  %4d   %s    %6.3f   %6.3f  %5.3f  %6.1f  %+7.1f  %6.1f"
                      % (method, int(tol_s * 1000), ev,
                         m["precision"], m["recall"], m["f1"],
                         m["mae_ms"], m["bias_ms"], m["sd_ms"]))
        print()


if __name__ == "__main__":
    main()
