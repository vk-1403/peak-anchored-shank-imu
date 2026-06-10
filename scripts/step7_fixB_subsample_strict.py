"""
step7_fixB_subsample_strict.py
==============================
Implements Fix B: sub-sample parabolic peak refinement + strict 1:1
nearest-neighbor matching. Saves per-trial rows with BOTH matching
schemes (strict + windowed) so we can report both in the paper.

Sub-sample refinement:
  For a peak at integer index k with neighboring values y_{k-1}, y_k,
  y_{k+1}, the parabolic peak position is at
      delta = (y_{k-1} - y_{k+1}) / (2*(y_{k-1} - 2*y_k + y_{k+1}))
      t* = k + delta              (sub-sample index in [-1, +1])
  For negative peaks (HS, TO) we apply the same formula to -y.

Strict 1:1 matching (the "honest" matching Piran asks for):
  For each ground-truth event, find the nearest unused detected event
  within +/- tol. Match if within tol. All unmatched detected events
  count as false positives (no windowing).

Outputs (paper_v2_outputs/tables/):
  pacini_fixB_per_trial.csv       per-trial rows for both matchers + subsample
"""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gait_event_detection import detect_events_anchored, Params, lowpass

REAL_DIR = ROOT / "data" / "pacini_real"
OUT = ROOT / "paper_v2_outputs" / "tables" / "pacini_fixB_per_trial.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
FS = 200.0
TOLS = [0.05, 0.10, 0.15, 0.20]


def subsample_refine(y, idx, negative=False):
    """Return sub-sample-refined index. y is the 1D signal, idx an integer
    peak index. If `negative` is True, refines on -y (for HS, TO dips).
    Returns a float index; falls back to idx if at the array boundary."""
    if idx <= 0 or idx >= len(y) - 1:
        return float(idx)
    if negative:
        a, b, c = -y[idx - 1], -y[idx], -y[idx + 1]
    else:
        a, b, c = y[idx - 1], y[idx], y[idx + 1]
    denom = (a - 2.0 * b + c)
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (a - c) / denom
    if delta < -1.0 or delta > 1.0:
        return float(idx)
    return float(idx) + delta


def best_match_offset(det, gt, search_s=4.0, tol_s=0.20, fs=FS):
    if len(det) == 0 or len(gt) == 0:
        return 0
    half, tol = int(search_s * fs), int(tol_s * fs)
    span = int(max(np.max(det), np.max(gt) + half) + half + tol + 1)
    a = np.zeros(span, dtype=np.float32)
    b = np.zeros(span, dtype=np.float32)
    a[np.clip(det.astype(int), 0, span - 1)] = 1.0
    b[np.clip(gt.astype(int), 0, span - 1)] = 1.0
    if tol > 0:
        b = np.convolve(b, np.ones(2 * tol + 1, dtype=np.float32),
                         mode="same")
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-(len(b) - 1), len(a))
    mask = (lags >= -half) & (lags <= half)
    if not mask.any():
        return 0
    return int(lags[mask][int(np.argmax(corr[mask]))])


def strict_match(det_float, gt_float, fs, tol_s):
    """Strict 1:1 nearest-neighbor matching with no FP windowing.
    Returns (tp, fp, fn, errors_ms array)."""
    det = np.asarray(det_float, dtype=float)
    gt = np.asarray(gt_float, dtype=float)
    tol = tol_s * fs
    used = np.zeros(len(det), dtype=bool)
    matched_det = []
    errors_samples = []
    for g in gt:
        if len(det) == 0:
            continue
        diffs = np.abs(det - g)
        diffs[used] = np.inf
        j = int(np.argmin(diffs))
        if diffs[j] <= tol:
            matched_det.append(j)
            errors_samples.append(det[j] - g)
            used[j] = True
    tp = len(matched_det)
    # STRICT: every unmatched det IS a false positive (no windowing)
    fp = int(len(det) - tp)
    fn = int(len(gt) - tp)
    err_ms = np.array(errors_samples, dtype=float) / fs * 1000.0
    return tp, fp, fn, err_ms


def windowed_match(det_float, gt_float, fs, tol_s, fp_window_s=0.30):
    """Existing windowed-precision matching for reference."""
    det = np.asarray(det_float, dtype=float)
    gt = np.asarray(gt_float, dtype=float)
    tol = tol_s * fs
    fp_w = fp_window_s * fs
    used = np.zeros(len(det), dtype=bool)
    errors_samples = []
    for g in gt:
        if len(det) == 0:
            continue
        diffs = np.abs(det - g)
        diffs[used] = np.inf
        j = int(np.argmin(diffs))
        if diffs[j] <= tol:
            errors_samples.append(det[j] - g)
            used[j] = True
    tp = int(used.sum())
    fp = 0
    if len(det) and len(gt):
        unused = np.flatnonzero(~used)
        for j in unused:
            d = det[j]
            nearest = float(np.min(np.abs(gt - d)))
            if nearest <= fp_w:
                fp += 1
    fn = int(len(gt) - tp)
    err_ms = np.array(errors_samples, dtype=float) / fs * 1000.0
    return tp, fp, fn, err_ms


def metrics_from_match(tp, fp, fn, err_ms):
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / max(precision + recall, 1e-9)
          if (precision + recall) > 0 else 0.0)
    mae = float(np.mean(np.abs(err_ms))) if err_ms.size else float("nan")
    bias = float(np.mean(err_ms)) if err_ms.size else float("nan")
    sd = float(np.std(err_ms, ddof=1)) if err_ms.size > 1 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "mae_ms": mae, "bias_ms": bias, "sd_ms": sd}


def trial_numbers():
    nums = set()
    for p in REAL_DIR.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def main():
    rows = []
    t0 = time.time()
    for T in trial_numbers():
        for side in ("rshank", "lshank"):
            p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not p.exists():
                continue
            df = pd.read_csv(p)
            gyro = df["gyro_z_rad_s"].values.astype(float)
            gt_hs = np.flatnonzero(df["gt_HS"].values).astype(float)
            gt_to = np.flatnonzero(df["gt_TO"].values).astype(float)

            out = detect_events_anchored(gyro, fs=FS, params=Params(fs=FS))
            g = out["gyro_filt"]
            det_hs_int = np.asarray(out["hs_idx"], dtype=int)
            det_to_int = np.asarray(out["to_idx"], dtype=int)

            # Sub-sample refinement on the smoothed signal
            det_hs_sub = np.array([subsample_refine(g, int(k), negative=True)
                                     for k in det_hs_int], dtype=float)
            det_to_sub = np.array([subsample_refine(g, int(k), negative=True)
                                     for k in det_to_int], dtype=float)

            # Sync alignment (cross-correlation; uses integer indices)
            off_hs = best_match_offset(det_hs_int, gt_hs.astype(int))
            off_to = best_match_offset(det_to_int, gt_to.astype(int))

            for tol_s in TOLS:
                # 4 combinations: (integer / sub-sample) x (windowed / strict)
                for det_use, det_label in ((det_hs_int.astype(float), "int"),
                                            (det_hs_sub, "subsample")):
                    for matcher, mlabel in ((windowed_match, "windowed"),
                                              (strict_match, "strict")):
                        if matcher is windowed_match:
                            tp, fp, fn, err = matcher(det_use, gt_hs + off_hs,
                                                       FS, tol_s)
                        else:
                            tp, fp, fn, err = matcher(det_use, gt_hs + off_hs,
                                                       FS, tol_s)
                        rows.append({"trial": T, "side": side, "event": "HS",
                                      "tol_ms": int(tol_s * 1000),
                                      "det_kind": det_label,
                                      "matcher": mlabel,
                                      "n_gt": len(gt_hs), "n_det": len(det_use),
                                      **metrics_from_match(tp, fp, fn, err)})
                for det_use, det_label in ((det_to_int.astype(float), "int"),
                                            (det_to_sub, "subsample")):
                    for matcher, mlabel in ((windowed_match, "windowed"),
                                              (strict_match, "strict")):
                        tp, fp, fn, err = matcher(det_use, gt_to + off_to,
                                                   FS, tol_s)
                        rows.append({"trial": T, "side": side, "event": "TO",
                                      "tol_ms": int(tol_s * 1000),
                                      "det_kind": det_label,
                                      "matcher": mlabel,
                                      "n_gt": len(gt_to), "n_det": len(det_use),
                                      **metrics_from_match(tp, fp, fn, err)})
        print(f"  T{T:02d} processed ({time.time()-t0:.1f}s)", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT, index=False)
    print()
    print("=== DONE ===")
    print(f"  {len(df_out)} rows -> {OUT}")
    print(f"  combinations per (trial, side, event, tol): "
          f"{df_out.groupby(['det_kind','matcher']).size().iloc[0]}")


if __name__ == "__main__":
    main()
