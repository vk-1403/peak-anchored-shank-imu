"""
step1_run_detectors.py
======================
Run each detector variant on Pacini, save per-trial rows. Resume-friendly:
runs only the methods not yet present in the checkpoint CSV.
"""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gait_event_detection import (detect_events, gt_driven_match, metrics,
                                   Params, lowpass)
from scipy.signal import find_peaks

REAL_DIR = ROOT / "data" / "pacini_real"
OUT = ROOT / "paper_v2_outputs" / "tables" / "pacini_per_trial_all_methods.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
FS = 200.0
TOLS = [0.05, 0.10, 0.15, 0.20]


def best_match_offset(det, gt, search_s=4.0, tol_s=0.20, fs=FS):
    if len(det) == 0 or len(gt) == 0:
        return 0
    half, tol = int(search_s*fs), int(tol_s*fs)
    span = int(max(np.max(det), np.max(gt)+half) + half + tol + 1)
    a, b = np.zeros(span, dtype=np.float32), np.zeros(span, dtype=np.float32)
    a[np.clip(det.astype(int), 0, span-1)] = 1.0
    b[np.clip(gt.astype(int), 0, span-1)] = 1.0
    if tol > 0:
        b = np.convolve(b, np.ones(2*tol+1, dtype=np.float32), mode="same")
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-(len(b)-1), len(a))
    mask = (lags >= -half) & (lags <= half)
    if not mask.any(): return 0
    return int(lags[mask][int(np.argmax(corr[mask]))])


def trial_numbers():
    nums = set()
    for p in REAL_DIR.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def detect_no_pairing(gyro):
    """Anchored detector body MINUS the per-stride pairing step.
    Returns all prominent negative peaks split alternately as TO/HS."""
    p = Params(fs=FS)
    g = lowpass(gyro, FS, p.lp_cutoff, p.lp_order)
    g = g - np.median(g)
    p75, p25 = np.percentile(g, [75, 25])
    amp = max(p75 - p25, 1e-6)
    neg_idx, _ = find_peaks(-g, prominence=0.20 * amp,
                              distance=int(0.20 * FS))
    return neg_idx[1::2], neg_idx[0::2]   # HS = odd, TO = even


def run_one_method(method_name):
    rows = []
    trials = trial_numbers()
    t0 = time.time()
    for T in trials:
        for side in ("rshank", "lshank"):
            p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not p.exists(): continue
            df = pd.read_csv(p)
            gyro = df["gyro_z_rad_s"].values.astype(float)
            gt_hs = np.flatnonzero(df["gt_HS"].values)
            gt_to = np.flatnonzero(df["gt_TO"].values)
            if method_name == "anchored_nopair":
                det_hs, det_to = detect_no_pairing(gyro)
            else:
                out = detect_events(gyro, fs=FS, params=Params(fs=FS),
                                    method=method_name)
                det_hs = np.asarray(out["hs_idx"], dtype=int)
                det_to = np.asarray(out["to_idx"], dtype=int)
            off_hs = best_match_offset(det_hs, gt_hs)
            off_to = best_match_offset(det_to, gt_to)
            for tol_s in TOLS:
                m_hs = metrics(gt_driven_match(det_hs, gt_hs + off_hs, FS, tol_s=tol_s))
                m_to = metrics(gt_driven_match(det_to, gt_to + off_to, FS, tol_s=tol_s))
                for ev, m, ngt, ndet in (("HS", m_hs, len(gt_hs), len(det_hs)),
                                         ("TO", m_to, len(gt_to), len(det_to))):
                    rows.append({"method": method_name, "trial": T, "side": side,
                                  "event": ev, "tol_ms": int(tol_s*1000),
                                  "n_gt": ngt, "n_det": ndet, **m})
    print(f"  {method_name}: {len(rows)} rows in {time.time()-t0:.1f}s",
          flush=True)
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="anchored,anchored_nopair,fsm,fixed")
    args = ap.parse_args()
    wanted = args.methods.split(",")

    done = set()
    if OUT.exists():
        try:
            old = pd.read_csv(OUT, usecols=["method"])
            done = set(old["method"].unique())
            print(f"  existing methods on disk: {done}", flush=True)
        except Exception: pass

    for m in wanted:
        if m in done:
            print(f"  skip {m} (already done)", flush=True)
            continue
        df = run_one_method(m)
        mode_ = "a" if OUT.exists() else "w"
        header = not OUT.exists()
        df.to_csv(OUT, mode=mode_, header=header, index=False)


if __name__ == "__main__":
    main()
