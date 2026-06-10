"""
step15_random_forest.py
=======================
Random Forest LOTO baseline -- per Piran's specific ask (#13).
Uses the same windowed feature representation as Phase 2's HGB.

Resume-friendly: per-fold checkpointing.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gait_event_detection import (gt_driven_match, metrics, lowpass)

REAL_DIR = ROOT / "data" / "pacini_real"
OUT = ROOT / "paper_v2_outputs" / "tables" / "random_forest_per_trial.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
FS = 200.0
WIN = 12          # smaller window -> faster RF (feat dim 50 not 102)
LABEL_BROADEN = 2
TOLS_S = [0.05, 0.10, 0.15, 0.20]
N_TREES = 30      # small forest -> fast LOTO
MAX_DEPTH = 8


def trial_numbers():
    nums = set()
    for p in REAL_DIR.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def load_trial(T):
    out = []
    for side in ("rshank", "lshank"):
        p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
        if not p.exists():
            continue
        df = pd.read_csv(p)
        acc_col = ("acc_y_m_s2" if "acc_y_m_s2" in df.columns
                   else "acc_v_m_s2")
        acc = (df[acc_col].values.astype(np.float32)
               if acc_col in df.columns
               else np.zeros(len(df), dtype=np.float32))
        out.append({"side": side,
                     "gyro_z": df["gyro_z_rad_s"].values.astype(np.float32),
                     "acc_y": acc,
                     "gt_hs": np.flatnonzero(df["gt_HS"].values),
                     "gt_to": np.flatnonzero(df["gt_TO"].values)})
    return out


def build_features_targets(gyro_z, acc_y, gt_hs, gt_to, win=WIN,
                            broaden=LABEL_BROADEN):
    g = lowpass(gyro_z, FS, 15.0).astype(np.float32)
    a = lowpass(acc_y, FS, 15.0).astype(np.float32)
    g = g - np.median(g); a = a - np.median(a)
    n = len(g)
    pad = win
    gp = np.pad(g, pad, mode="edge")
    ap = np.pad(a, pad, mode="edge")
    idx = np.arange(n)[:, None] + np.arange(2*win+1)[None, :]
    G_win = gp[idx]; A_win = ap[idx]
    X = np.concatenate([G_win, A_win], axis=1).astype(np.float32)
    y_h = np.zeros(n, dtype=np.int8)
    y_t = np.zeros(n, dtype=np.int8)
    for k in gt_hs:
        lo, hi = max(0, k-broaden), min(n, k+broaden+1); y_h[lo:hi] = 1
    for k in gt_to:
        lo, hi = max(0, k-broaden), min(n, k+broaden+1); y_t[lo:hi] = 1
    return X, y_h, y_t


def probs_to_events(probs, fs=FS, prominence=0.1, min_dist_s=0.30):
    p = probs.ravel() if probs.ndim > 1 else probs
    peaks, _ = find_peaks(p, prominence=prominence,
                            distance=int(min_dist_s * fs))
    return peaks


def best_match_offset(det, gt, search_s=4.0, tol_s=0.20, fs=FS):
    if len(det) == 0 or len(gt) == 0:
        return 0
    half, tol = int(search_s*fs), int(tol_s*fs)
    span = int(max(np.max(det), np.max(gt)+half) + half + tol + 1)
    a = np.zeros(span, dtype=np.float32)
    b = np.zeros(span, dtype=np.float32)
    a[np.clip(det.astype(int), 0, span-1)] = 1.0
    b[np.clip(gt.astype(int), 0, span-1)] = 1.0
    if tol > 0:
        b = np.convolve(b, np.ones(2*tol+1, dtype=np.float32), mode="same")
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-(len(b)-1), len(a))
    mask = (lags >= -half) & (lags <= half)
    if not mask.any(): return 0
    return int(lags[mask][int(np.argmax(corr[mask]))])


def main():
    print("Loading + featurizing...", flush=True)
    trials = trial_numbers()
    X_per, yh_per, yt_per, gth_per, gtt_per = {},{},{},{},{}
    for T in trials:
        sides = load_trial(T)
        if not sides: continue
        Xs, yhs, yts, ghs, gts = [], [], [], [], []
        offset = 0
        for s in sides:
            X, yh, yt = build_features_targets(s["gyro_z"], s["acc_y"],
                                                  s["gt_hs"], s["gt_to"])
            Xs.append(X); yhs.append(yh); yts.append(yt)
            ghs.append(s["gt_hs"]+offset); gts.append(s["gt_to"]+offset)
            offset += len(s["gyro_z"])
        X_per[T] = np.concatenate(Xs)
        yh_per[T] = np.concatenate(yhs)
        yt_per[T] = np.concatenate(yts)
        gth_per[T] = np.concatenate(ghs)
        gtt_per[T] = np.concatenate(gts)
    trial_list = sorted(X_per)
    print(f"  done. trials={len(trial_list)}, feat dim={X_per[trial_list[0]].shape[1]}",
          flush=True)

    done = set()
    if OUT.exists():
        try:
            old = pd.read_csv(OUT, usecols=["trial"])
            done = set(old["trial"].unique())
            print(f"  resume: {len(done)} folds already done", flush=True)
        except Exception: pass

    for k, T_h in enumerate(trial_list):
        if T_h in done: continue
        t_fold = time.time()
        X_tr = np.concatenate([X_per[t] for t in trial_list if t != T_h])
        yh_tr = np.concatenate([yh_per[t] for t in trial_list if t != T_h])
        yt_tr = np.concatenate([yt_per[t] for t in trial_list if t != T_h])

        rng = np.random.default_rng(42 + T_h)
        def ds(X, y, ratio=20):
            pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
            n_k = min(len(neg), ratio * len(pos))
            keep = rng.choice(neg, size=n_k, replace=False)
            idx = np.concatenate([pos, keep]); rng.shuffle(idx)
            return X[idx], y[idx]
        Xh, yh = ds(X_tr, yh_tr); Xt, yt = ds(X_tr, yt_tr)

        # Random Forest: lightweight (30 trees, depth 8) for fast LOTO
        rf_h = RandomForestClassifier(n_estimators=N_TREES,
                                        max_depth=MAX_DEPTH,
                                        n_jobs=2, random_state=42)
        rf_t = RandomForestClassifier(n_estimators=N_TREES,
                                        max_depth=MAX_DEPTH,
                                        n_jobs=2, random_state=43)
        rf_h.fit(Xh, yh); rf_t.fit(Xt, yt)
        ph = rf_h.predict_proba(X_per[T_h])[:, 1]
        pt = rf_t.predict_proba(X_per[T_h])[:, 1]
        det_hs = probs_to_events(ph); det_to = probs_to_events(pt)
        gt_hs = gth_per[T_h]; gt_to = gtt_per[T_h]
        off_hs = best_match_offset(det_hs, gt_hs)
        off_to = best_match_offset(det_to, gt_to)
        new_rows = []
        for tol_s in TOLS_S:
            m_hs = metrics(gt_driven_match(det_hs, gt_hs+off_hs, FS, tol_s=tol_s))
            m_to = metrics(gt_driven_match(det_to, gt_to+off_to, FS, tol_s=tol_s))
            new_rows.append({"model":"random_forest","trial":T_h,
                              "event":"HS","tol_ms":int(tol_s*1000),
                              "n_gt":len(gt_hs),"n_det":len(det_hs), **m_hs})
            new_rows.append({"model":"random_forest","trial":T_h,
                              "event":"TO","tol_ms":int(tol_s*1000),
                              "n_gt":len(gt_to),"n_det":len(det_to), **m_to})
        elapsed = time.time() - t_fold
        print(f"  [RF] fold {k+1}/{len(trial_list)} (T{T_h:02d})  t={elapsed:.1f}s", flush=True)
        mode_ = "a" if OUT.exists() else "w"
        header = not OUT.exists()
        pd.DataFrame(new_rows).to_csv(OUT, mode=mode_, header=header, index=False)


if __name__ == "__main__":
    main()
