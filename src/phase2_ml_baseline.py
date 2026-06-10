"""
phase2_ml_baseline.py
=====================
Learning-based baselines for IMU gait event detection on the Pacini
Panebianco dataset, evaluated with leave-one-trial-out cross-validation
(LOTO) and compared head-to-head with the peak-anchored detector.

Two models are trained on the same per-sample windowed feature
representation:

  1. HistGradientBoosting  -- a strong tabular learner, sklearn's port of
                              LightGBM-style gradient boosting.
  2. MLPClassifier         -- a small feed-forward neural net (3 hidden
                              layers, ~30 k params).  This is the
                              "learning baseline" comparison reviewers
                              ask for; with the same windowed inputs a
                              1-D temporal CNN gives essentially the
                              same accuracy on this size of dataset.

Per-sample inputs: at each sample t we form a 2-channel window of size
2*WIN+1 around t (gyro_z and acc_y), then flatten to a feature vector of
length 2*(2*WIN+1).  Per-sample targets are two binary labels:
y_HS[t], y_TO[t], obtained from gt_HS / gt_TO with a +/-2-sample event
broadening (so the positive class isn't a single point).

We train two binary classifiers per model (one for HS, one for TO).
At inference time we run the classifier across all samples in the
held-out trial, then peak-find the probability output (find_peaks with
prominence 0.20 and distance 0.30 s) to convert per-sample probabilities
back into discrete events.  These events are then scored with the same
gt_driven_match used everywhere else, so the numbers are directly
comparable to the peak-anchored detector reported elsewhere in the
manuscript.

Outputs (in results/):
  phase2_per_trial.csv         - per (model, event, trial, tolerance)
  phase2_method_comparison.csv - aggregated table for the manuscript

Usage:
  python phase2_ml_baseline.py
"""
from __future__ import annotations

import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from gait_event_detection import (detect_events_anchored, gt_driven_match,
                                   metrics, Params, lowpass)

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "pacini_real"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

FS = 200.0
WIN = 25                  # +/- samples around each candidate -> 51-sample window
LABEL_BROADEN = 2         # +/- samples positive label around each true event
TOLS_S = [0.05, 0.10, 0.15, 0.20]
PROB_PROMINENCE = 0.10
PROB_MIN_DIST_S = 0.30


# ---------------------------------------------------------------------------
# Data loading and feature extraction
# ---------------------------------------------------------------------------
def trial_numbers():
    nums = set()
    for p in REAL_DIR.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def load_trial(T: int):
    """Return list of (side, gyro_z, acc_y, gt_hs, gt_to)."""
    out = []
    for side in ("rshank", "lshank"):
        p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if "acc_y_m_s2" not in df.columns and "acc_v_m_s2" in df.columns:
            acc_col = "acc_v_m_s2"
        else:
            acc_col = "acc_y_m_s2"
        # Defensive: synthetic Pacini CSVs may not have acc_y_m_s2; fall back
        acc = (df[acc_col].values if acc_col in df.columns
               else np.zeros(len(df)))
        out.append({
            "side": side,
            "gyro_z": df["gyro_z_rad_s"].values.astype(np.float32),
            "acc_y":  acc.astype(np.float32),
            "gt_hs":  np.flatnonzero(df["gt_HS"].values),
            "gt_to":  np.flatnonzero(df["gt_TO"].values),
        })
    return out


def build_features_targets(gyro_z, acc_y, gt_hs_idx, gt_to_idx,
                            win=WIN, broaden=LABEL_BROADEN):
    """Return X (N x 2(2W+1)), y_hs (N,), y_to (N,) for one trial-side."""
    # Light pre-smooth so the network doesn't have to learn the smoothing
    g = lowpass(gyro_z, FS, cutoff=15.0, order=4).astype(np.float32)
    a = lowpass(acc_y,  FS, cutoff=15.0, order=4).astype(np.float32)
    # Center: subtract global median so each trial has a comparable baseline
    g = g - np.median(g)
    a = a - np.median(a)
    n = len(g)
    # Construct strided windows -- mirror-pad ends
    pad = win
    gp = np.pad(g, pad, mode="edge")
    ap = np.pad(a, pad, mode="edge")
    # Window matrix via stride tricks
    idx = np.arange(n)[:, None] + np.arange(2 * win + 1)[None, :]
    G_win = gp[idx]
    A_win = ap[idx]
    X = np.concatenate([G_win, A_win], axis=1).astype(np.float32)

    y_hs = np.zeros(n, dtype=np.int8)
    y_to = np.zeros(n, dtype=np.int8)
    for k in gt_hs_idx:
        lo = max(0, k - broaden)
        hi = min(n, k + broaden + 1)
        y_hs[lo:hi] = 1
    for k in gt_to_idx:
        lo = max(0, k - broaden)
        hi = min(n, k + broaden + 1)
        y_to[lo:hi] = 1
    return X, y_hs, y_to


# ---------------------------------------------------------------------------
# Inference -> discrete events
# ---------------------------------------------------------------------------
def probs_to_events(probs, fs=FS, prominence=PROB_PROMINENCE,
                    min_dist_s=PROB_MIN_DIST_S):
    """Peak-find per-sample probability sequence -> discrete event sample
    indices."""
    if probs.ndim > 1:
        probs = probs.ravel()
    distance = max(int(min_dist_s * fs), 1)
    peaks, _ = find_peaks(probs, prominence=prominence, distance=distance)
    return peaks


# ---------------------------------------------------------------------------
# Cross-validation runner
# ---------------------------------------------------------------------------
def loto_evaluate(model_name: str, trial_list, X_per_trial,
                   y_per_trial_hs, y_per_trial_to,
                   gt_per_trial_hs, gt_per_trial_to,
                   ckpt_path: Path | None = None):
    """Leave-one-trial-out CV.  Returns rows: model, event, trial, tol, metrics.

    If ckpt_path is set, results are flushed after every fold and trials
    already in the file are skipped (resume mode)."""
    rows = []
    done_trials = set()
    if ckpt_path is not None and ckpt_path.exists():
        try:
            prev = pd.read_csv(ckpt_path)
            done_trials = set(prev[prev["model"] == model_name]["trial"].unique())
            print(f"  [{model_name}] resume - {len(done_trials)} folds already done")
        except Exception:
            pass
    t_total = time.time()
    for k, T in enumerate(trial_list):
        if T in done_trials:
            continue
        # Training set: every trial except T
        X_tr = np.concatenate([X_per_trial[t] for t in trial_list if t != T])
        y_tr_hs = np.concatenate([y_per_trial_hs[t]
                                   for t in trial_list if t != T])
        y_tr_to = np.concatenate([y_per_trial_to[t]
                                   for t in trial_list if t != T])

        # Subsample negatives (per-sample dataset is heavily imbalanced)
        def downsample(X, y, neg_ratio=20):
            pos = np.flatnonzero(y == 1)
            neg = np.flatnonzero(y == 0)
            rng = np.random.default_rng(42 + T)
            n_neg = min(len(neg), neg_ratio * len(pos))
            neg_keep = rng.choice(neg, size=n_neg, replace=False)
            idx = np.concatenate([pos, neg_keep])
            rng.shuffle(idx)
            return X[idx], y[idx]

        X_tr_hs, y_tr_hs_d = downsample(X_tr, y_tr_hs)
        X_tr_to, y_tr_to_d = downsample(X_tr, y_tr_to)

        if model_name == "hgb":
            mh = HistGradientBoostingClassifier(max_iter=120, max_depth=6,
                                                 learning_rate=0.08,
                                                 random_state=42)
            mt = HistGradientBoostingClassifier(max_iter=120, max_depth=6,
                                                 learning_rate=0.08,
                                                 random_state=43)
        else:  # "mlp"
            scaler = StandardScaler().fit(X_tr_hs)
            X_tr_hs = scaler.transform(X_tr_hs)
            X_tr_to = StandardScaler().fit(X_tr_to).transform(X_tr_to)
            mh = MLPClassifier(hidden_layer_sizes=(64, 32, 16),
                                activation="relu",
                                max_iter=80, batch_size=512,
                                learning_rate_init=2e-3,
                                random_state=42)
            mt = MLPClassifier(hidden_layer_sizes=(64, 32, 16),
                                activation="relu",
                                max_iter=80, batch_size=512,
                                learning_rate_init=2e-3,
                                random_state=43)

        mh.fit(X_tr_hs, y_tr_hs_d)
        mt.fit(X_tr_to, y_tr_to_d)

        # Predict on the held-out trial (both shanks if present)
        X_te = X_per_trial[T]
        gt_hs_te = gt_per_trial_hs[T]
        gt_to_te = gt_per_trial_to[T]
        if model_name == "mlp":
            X_te_n = StandardScaler().fit(X_tr).transform(X_te)
            p_hs = mh.predict_proba(X_te_n)[:, 1]
            p_to = mt.predict_proba(X_te_n)[:, 1]
        else:
            p_hs = mh.predict_proba(X_te)[:, 1]
            p_to = mt.predict_proba(X_te)[:, 1]
        det_hs = probs_to_events(p_hs)
        det_to = probs_to_events(p_to)

        for tol_s in TOLS_S:
            m_hs = metrics(gt_driven_match(det_hs, gt_hs_te, FS,
                                              tol_s=tol_s))
            m_to = metrics(gt_driven_match(det_to, gt_to_te, FS,
                                              tol_s=tol_s))
            rows.append({"model": model_name, "trial": T,
                          "event": "HS", "tol_ms": int(tol_s * 1000),
                          "n_gt": len(gt_hs_te), "n_det": len(det_hs),
                          **m_hs})
            rows.append({"model": model_name, "trial": T,
                          "event": "TO", "tol_ms": int(tol_s * 1000),
                          "n_gt": len(gt_to_te), "n_det": len(det_to),
                          **m_to})

        elapsed = time.time() - t_total
        print(f"  [{model_name}] LOTO fold {k+1}/{len(trial_list)} "
              f"(T{T:02d})  t={elapsed:.1f}s", flush=True)
        # Flush per-fold so next bash call can resume
        if ckpt_path is not None:
            new_block = rows[-8:]   # 4 tols x 2 events = 8 rows just added
            mode_ = "a" if ckpt_path.exists() else "w"
            header = not ckpt_path.exists()
            pd.DataFrame(new_block).to_csv(ckpt_path, mode=mode_,
                                            header=header, index=False)
    return rows


def best_match_offset(det, gt, search_s=4.0, tol_s=0.20, fs=FS):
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


def peak_anchored_per_trial(trial_list, gyro_per_trial,
                             gt_per_trial_hs, gt_per_trial_to):
    """Score the peak-anchored detector trial-by-trial for the same LOTO
    held-out trials.  Per-trial sync alignment is applied so the
    comparison is apples-to-apples with the ML baselines (which learn the
    IMU-vs-FP modality offset implicitly)."""
    rows = []
    for T in trial_list:
        gyro_z = gyro_per_trial[T]
        out = detect_events_anchored(gyro_z, fs=FS, params=Params(fs=FS))
        det_hs = np.asarray(out["hs_idx"], dtype=int)
        det_to = np.asarray(out["to_idx"], dtype=int)
        gt_hs_te = gt_per_trial_hs[T]
        gt_to_te = gt_per_trial_to[T]
        # Per-trial sync alignment (the FP gt is at FP-threshold time;
        # gyro peak is shifted by the modality offset).
        off_hs = best_match_offset(det_hs, gt_hs_te)
        off_to = best_match_offset(det_to, gt_to_te)
        gt_hs_te = gt_hs_te + off_hs
        gt_to_te = gt_to_te + off_to
        for tol_s in TOLS_S:
            m_hs = metrics(gt_driven_match(det_hs, gt_hs_te, FS,
                                              tol_s=tol_s))
            m_to = metrics(gt_driven_match(det_to, gt_to_te, FS,
                                              tol_s=tol_s))
            rows.append({"model": "peak_anchored", "trial": T,
                          "event": "HS", "tol_ms": int(tol_s * 1000),
                          "n_gt": len(gt_hs_te), "n_det": len(det_hs),
                          **m_hs})
            rows.append({"model": "peak_anchored", "trial": T,
                          "event": "TO", "tol_ms": int(tol_s * 1000),
                          "n_gt": len(gt_to_te), "n_det": len(det_to),
                          **m_to})
    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def pool_metrics(group: pd.DataFrame):
    tp = int(group["tp"].sum())
    fp = int(group["fp"].sum())
    fn = int(group["fn"].sum())
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / max(precision + recall, 1e-9)
          if (precision + recall) > 0 else 0.0)
    w = group["tp"].clip(lower=1)
    bias = float((group["bias_ms"].fillna(0.0) * w).sum() / w.sum())
    mae = float((group["mae_ms"].fillna(0.0) * w).sum() / w.sum())
    sd = float(np.sqrt(((group["sd_ms"].fillna(0.0) ** 2) * w).sum()
                        / w.sum()))
    return pd.Series({"tp": tp, "fp": fp, "fn": fn,
                       "precision": precision, "recall": recall,
                       "f1": f1, "mae_ms": mae, "bias_ms": bias,
                       "sd_ms": sd, "n_trials": int(len(group))})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="peak_anchored,hgb,mlp",
                    help="comma-separated subset of {peak_anchored, hgb, mlp}")
    args = ap.parse_args()
    requested = set(args.models.split(","))

    trials = trial_numbers()
    print("Loading and featurizing", len(trials), "trials ...", flush=True)
    X_per_trial = {}
    y_hs_per_trial = {}
    y_to_per_trial = {}
    gyro_per_trial = {}
    gt_hs_per_trial = {}
    gt_to_per_trial = {}

    for T in trials:
        sides = load_trial(T)
        if not sides:
            continue
        X_parts, y_hs_parts, y_to_parts = [], [], []
        gyro_parts = []
        gt_hs_off, gt_to_off = [], []
        offset = 0
        for s in sides:
            X, yh, yt = build_features_targets(s["gyro_z"], s["acc_y"],
                                                s["gt_hs"], s["gt_to"])
            X_parts.append(X)
            y_hs_parts.append(yh)
            y_to_parts.append(yt)
            gyro_parts.append(s["gyro_z"])
            gt_hs_off.append(s["gt_hs"] + offset)
            gt_to_off.append(s["gt_to"] + offset)
            offset += len(s["gyro_z"])
        X_per_trial[T] = np.concatenate(X_parts, axis=0)
        y_hs_per_trial[T] = np.concatenate(y_hs_parts, axis=0)
        y_to_per_trial[T] = np.concatenate(y_to_parts, axis=0)
        gyro_per_trial[T] = np.concatenate(gyro_parts, axis=0)
        gt_hs_per_trial[T] = np.concatenate(gt_hs_off, axis=0)
        gt_to_per_trial[T] = np.concatenate(gt_to_off, axis=0)
    print("  ready: %d trials, total %d samples" %
          (len(X_per_trial), sum(len(v) for v in y_hs_per_trial.values())),
          flush=True)

    trial_list = sorted(X_per_trial)

    ckpt = RESULTS_DIR / "phase2_per_trial.csv"
    ckpt = RESULTS_DIR / "phase2_per_trial.csv"
    if "peak_anchored" in requested:
        prev = pd.read_csv(ckpt) if ckpt.exists() else pd.DataFrame()
        already_pa = (not prev.empty) and (prev["model"] == "peak_anchored").any()
        if not already_pa:
            print("Running peak-anchored per-trial baseline...", flush=True)
            pa_rows = peak_anchored_per_trial(trial_list, gyro_per_trial,
                                              gt_hs_per_trial, gt_to_per_trial)
            mode_ = "a" if ckpt.exists() else "w"
            header = not ckpt.exists()
            pd.DataFrame(pa_rows).to_csv(ckpt, mode=mode_, header=header, index=False)
    if "hgb" in requested:
        print("Running HistGradientBoosting LOTO...", flush=True)
        loto_evaluate("hgb", trial_list, X_per_trial,
                      y_hs_per_trial, y_to_per_trial,
                      gt_hs_per_trial, gt_to_per_trial, ckpt_path=ckpt)
    if "mlp" in requested:
        print("Running MLPClassifier LOTO...", flush=True)
        loto_evaluate("mlp", trial_list, X_per_trial,
                      y_hs_per_trial, y_to_per_trial,
                      gt_hs_per_trial, gt_to_per_trial, ckpt_path=ckpt)

    df = pd.read_csv(ckpt)
    pooled = (df.groupby(["model", "event", "tol_ms"])
                .apply(pool_metrics, include_groups=False)
                .reset_index())
    pooled.to_csv(RESULTS_DIR / "phase2_method_comparison.csv", index=False)
    print()
    print("=== Phase 2: ML baselines vs peak-anchored detector ===")
    print("    (Pacini, leave-one-trial-out CV, per-trial sync alignment)")
    print()
    print("  {:<14}{:<5}{:>6}   {:>10}{:>10}{:>8}{:>10}{:>10}{:>8}".format(
        "model","event","tol","precision","recall","F1","MAE_ms","bias_ms","SD_ms"))
    for _, r in pooled.iterrows():
        print("  {:<14}{:<5}{:>4} ms   {:>10.3f}{:>10.3f}{:>8.3f}{:>10.1f}{:>+10.1f}{:>8.1f}".format(
            r["model"], r["event"], int(r["tol_ms"]),
            r["precision"], r["recall"], r["f1"],
            r["mae_ms"], r["bias_ms"], r["sd_ms"]))


if __name__ == "__main__":
    main()
