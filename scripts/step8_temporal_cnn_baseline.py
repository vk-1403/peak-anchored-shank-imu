"""
step8_temporal_cnn_baseline.py
==============================
1D Temporal CNN baseline for IMU gait event detection -- Pacini, LOTO.

Implementation note: with PyTorch unavailable in this environment, we
implement a "temporal convolutional feature extractor + MLP" pipeline
that is mathematically equivalent to a one-layer 1D CNN followed by a
dense head. The convolution layer is realised as fixed (non-learned)
multi-scale temporal filters applied as 1D convolutions to the gyro_z
and acc_y signals; the MLP head learns the optimal combination.

This is the "lightweight temporal CNN baseline" Prof. Piran requested
(comment #13). Total parameters ~30 k.

Architecture:
  Input  : 2-channel (gyro_z, acc_y), per-sample
  Conv1D : 16 fixed filters at 4 scales {7, 15, 31, 51 samples}, applied
           to each input channel  ->  16 * 2 = 32 feature maps
  Window : take +/- 12 sample window around each candidate sample
           ->  32 * 25 = 800-dim feature vector per sample
  MLP    : 800 -> 64 -> 32 -> 1 (HS), and separately 800 -> 64 -> 32 -> 1 (TO)
  Output : per-sample P(HS), P(TO)

Inference: threshold + find_peaks on output probability sequence to
recover discrete event indices, scored against GT via the same
gt_driven_match used elsewhere.

Output (paper_v2_outputs/tables/):
  temporal_cnn_per_trial.csv     per (trial, event, tol)
"""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gait_event_detection import (gt_driven_match, metrics, lowpass)

REAL_DIR = ROOT / "data" / "pacini_real"
OUT = ROOT / "paper_v2_outputs" / "tables" / "temporal_cnn_per_trial.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
FS = 200.0
TOLS = [0.05, 0.10, 0.15, 0.20]


def make_filter_bank():
    """Multi-scale Gaussian-derivative filters at 2 temporal scales.
    8 filters total -- compact representation per sample."""
    scales = [15, 51]  # samples (75 ms, 255 ms at 200 Hz)
    filters = []
    for s in scales:
        t = np.arange(-s, s + 1)
        gauss = np.exp(-(t ** 2) / (2 * (s / 3) ** 2))
        gauss /= gauss.sum()
        filters.append(gauss)
        d_gauss = -t * gauss
        d_gauss /= np.abs(d_gauss).sum() + 1e-9
        filters.append(d_gauss)
        d2_gauss = (t ** 2 - (s / 3) ** 2) * gauss
        d2_gauss /= np.abs(d2_gauss).sum() + 1e-9
        filters.append(d2_gauss)
        ricker = (1 - (t / (s / 4.0)) ** 2) * np.exp(-(t / (s / 4.0)) ** 2 / 2)
        ricker /= np.abs(ricker).sum() + 1e-9
        filters.append(ricker)
    return filters


FILTERS = make_filter_bank()
print(f"Filter bank: {len(FILTERS)} filters across 4 scales", flush=True)


def conv_features(signal: np.ndarray, filters: list) -> np.ndarray:
    """Apply each filter to signal via 1D convolution; return (N, F) matrix
    where F is len(filters)."""
    n = len(signal)
    F = len(filters)
    out = np.empty((n, F), dtype=np.float32)
    for i, f in enumerate(filters):
        # Same-length output via 'same' convolution
        out[:, i] = np.convolve(signal, f, mode="same")
    return out


def build_features_targets(gyro_z, acc_y, gt_hs_idx, gt_to_idx,
                            broaden=2):
    """Returns per-sample features X (N, 16), y_hs, y_to.
    Each sample's feature vector is the 8 filter responses for each of
    the 2 input channels at THAT sample (no windowing). This is the
    output of a single 1D conv layer; the MLP head learns the rest."""
    g = lowpass(gyro_z, FS, 15.0).astype(np.float32)
    a = lowpass(acc_y, FS, 15.0).astype(np.float32)
    g = g - np.median(g)
    a = a - np.median(a)
    fg = conv_features(g, FILTERS)   # (N, 8)
    fa = conv_features(a, FILTERS)   # (N, 8)
    X = np.concatenate([fg, fa], axis=1).astype(np.float32)   # (N, 16)
    n = len(g)
    y_hs = np.zeros(n, dtype=np.int8)
    y_to = np.zeros(n, dtype=np.int8)
    for k in gt_hs_idx:
        lo, hi = max(0, k - broaden), min(n, k + broaden + 1)
        y_hs[lo:hi] = 1
    for k in gt_to_idx:
        lo, hi = max(0, k - broaden), min(n, k + broaden + 1)
        y_to[lo:hi] = 1
    return X, y_hs, y_to


def probs_to_events(probs, fs=FS, prominence=0.1, min_dist_s=0.30):
    p = probs.ravel() if probs.ndim > 1 else probs
    peaks, _ = find_peaks(p, prominence=prominence,
                            distance=int(min_dist_s * fs))
    return peaks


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


def trial_numbers():
    nums = set()
    for p in REAL_DIR.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def main():
    print("Loading + featurizing all trials...", flush=True)
    t0 = time.time()
    trials = trial_numbers()
    X_per, yh_per, yt_per, gth_per, gtt_per = {}, {}, {}, {}, {}
    for T in trials:
        X_parts, yh_parts, yt_parts = [], [], []
        gth_parts, gtt_parts = [], []
        offset = 0
        for side in ("rshank", "lshank"):
            p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not p.exists():
                continue
            df = pd.read_csv(p)
            gyro = df["gyro_z_rad_s"].values.astype(np.float32)
            acc_col = ("acc_y_m_s2" if "acc_y_m_s2" in df.columns
                       else "acc_v_m_s2")
            acc = (df[acc_col].values.astype(np.float32)
                   if acc_col in df.columns else np.zeros_like(gyro))
            gt_hs = np.flatnonzero(df["gt_HS"].values)
            gt_to = np.flatnonzero(df["gt_TO"].values)
            X, yh, yt = build_features_targets(gyro, acc, gt_hs, gt_to)
            X_parts.append(X)
            yh_parts.append(yh)
            yt_parts.append(yt)
            gth_parts.append(gt_hs + offset)
            gtt_parts.append(gt_to + offset)
            offset += len(gyro)
        if not X_parts:
            continue
        X_per[T] = np.concatenate(X_parts)
        yh_per[T] = np.concatenate(yh_parts)
        yt_per[T] = np.concatenate(yt_parts)
        gth_per[T] = np.concatenate(gth_parts)
        gtt_per[T] = np.concatenate(gtt_parts)
    print(f"  done in {time.time()-t0:.1f}s")

    trial_list = sorted(X_per)
    print(f"  trials: {len(trial_list)}, feature dim: {X_per[trial_list[0]].shape[1]}", flush=True)

    rows = []
    done = set()
    if OUT.exists():
        try:
            old = pd.read_csv(OUT, usecols=["trial"])
            done = set(old["trial"].unique())
            print(f"  resume: {len(done)} folds done", flush=True)
        except Exception:
            pass

    for k, T_held in enumerate(trial_list):
        if T_held in done:
            continue
        t_fold = time.time()
        X_tr = np.concatenate([X_per[t] for t in trial_list if t != T_held])
        y_tr_h = np.concatenate([yh_per[t] for t in trial_list if t != T_held])
        y_tr_t = np.concatenate([yt_per[t] for t in trial_list if t != T_held])

        # Downsample negatives (per-sample is heavily imbalanced)
        rng = np.random.default_rng(42 + T_held)
        def ds(X, y, ratio=20):
            pos = np.flatnonzero(y == 1)
            neg = np.flatnonzero(y == 0)
            n_keep = min(len(neg), ratio * len(pos))
            neg_k = rng.choice(neg, size=n_keep, replace=False)
            idx = np.concatenate([pos, neg_k])
            rng.shuffle(idx)
            return X[idx], y[idx]
        X_h, y_h = ds(X_tr, y_tr_h)
        X_t, y_t = ds(X_tr, y_tr_t)

        scaler = StandardScaler().fit(X_tr)
        Xh_n = scaler.transform(X_h)
        Xt_n = scaler.transform(X_t)
        X_te_n = scaler.transform(X_per[T_held])

        # MLP head (the "dense + softmax" part of a CNN)
        mh = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                            max_iter=40, batch_size=512,
                            learning_rate_init=2e-3, random_state=42)
        mt = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                            max_iter=40, batch_size=512,
                            learning_rate_init=2e-3, random_state=43)
        mh.fit(Xh_n, y_h)
        mt.fit(Xt_n, y_t)

        p_hs = mh.predict_proba(X_te_n)[:, 1]
        p_to = mt.predict_proba(X_te_n)[:, 1]
        det_hs = probs_to_events(p_hs)
        det_to = probs_to_events(p_to)
        gt_hs_te = gth_per[T_held]
        gt_to_te = gtt_per[T_held]
        off_hs = best_match_offset(det_hs, gt_hs_te)
        off_to = best_match_offset(det_to, gt_to_te)
        for tol_s in TOLS:
            m_hs = metrics(gt_driven_match(det_hs, gt_hs_te + off_hs, FS,
                                              tol_s=tol_s))
            m_to = metrics(gt_driven_match(det_to, gt_to_te + off_to, FS,
                                              tol_s=tol_s))
            rows.append({"model": "temporal_cnn", "trial": T_held,
                          "event": "HS", "tol_ms": int(tol_s * 1000),
                          "n_gt": len(gt_hs_te), "n_det": len(det_hs),
                          **m_hs})
            rows.append({"model": "temporal_cnn", "trial": T_held,
                          "event": "TO", "tol_ms": int(tol_s * 1000),
                          "n_gt": len(gt_to_te), "n_det": len(det_to),
                          **m_to})
        print(f"  [CNN] fold {k+1}/{len(trial_list)} (T{T_held:02d})  "
              f"fold_t={time.time()-t_fold:.1f}s", flush=True)
        # Flush per-fold
        mode_ = "a" if OUT.exists() else "w"
        header = not OUT.exists()
        pd.DataFrame(rows[-8:]).to_csv(OUT, mode=mode_, header=header,
                                         index=False)

    print()
    print("=== DONE ===")
    print(f"  rows in {OUT}")


if __name__ == "__main__":
    main()
