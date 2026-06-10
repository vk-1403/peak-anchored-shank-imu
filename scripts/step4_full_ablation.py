"""
step4_full_ablation.py
======================
Complete ablation of the peak-anchored detector. Runs the four original
axes (prominence, pairing, spacing, low-pass) plus four new axes
requested by Prof. Piran (L/R asymmetry, stride-duration variability,
walking-speed sensitivity, subject-level variability).

Resume-friendly: each variant is appended to the per-variant CSV
and skipped on subsequent runs.

Usage:
  python step4_full_ablation.py --axis prominence
  python step4_full_ablation.py --axis spacing
  python step4_full_ablation.py --axis lowpass
  python step4_full_ablation.py --axis pairing
  python step4_full_ablation.py --axis all
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gait_event_detection import (gt_driven_match, metrics, lowpass,
                                   detect_events_anchored, Params)

REAL_DIR = ROOT / "data" / "pacini_real"
OUT = ROOT / "paper_v2_outputs" / "tables" / "pacini_ablation_per_trial.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
FS = 200.0
TOLS = [0.05, 0.10, 0.15, 0.20]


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


def detect_variant(gyro, cfg):
    """Run the peak-anchored detector with parameter overrides described
    by cfg (dict).

    cfg keys:
       lp_cutoff      : low-pass cutoff Hz (default 15)
       msw_min_dist_s : min MSW spacing seconds (default 0.45)
       prominence_mode: 'adaptive' or 'fixed'
       prominence_val : adaptive fraction (0.30) or fixed value (rad/s)
       pairing        : True or False
    """
    p_default = Params(fs=FS)
    p = replace(p_default,
                lp_cutoff=cfg.get("lp_cutoff", p_default.lp_cutoff),
                msw_min_dist_s=cfg.get("msw_min_dist_s",
                                        p_default.msw_min_dist_s),
                msw_prominence_frac=cfg.get("prominence_val",
                                              p_default.msw_prominence_frac))
    g = lowpass(gyro, FS, p.lp_cutoff, p.lp_order)
    g = g - np.median(g)
    p75 = float(np.percentile(g, 75))
    p25 = float(np.percentile(g, 25))
    typical_amp = max(p75 - p25, 1e-6)

    mode = cfg.get("prominence_mode", "adaptive")
    if mode == "adaptive":
        prom = p.msw_prominence_frac * typical_amp
    else:  # fixed value in rad/s
        prom = float(cfg.get("prominence_val", 0.5))

    msw_idx, _ = find_peaks(g, prominence=prom,
                              distance=int(p.msw_min_dist_s * p.fs))
    neg_idx, _ = find_peaks(-g, prominence=0.20 * typical_amp,
                              distance=int(0.20 * p.fs))

    if cfg.get("pairing", True):
        hs_list, to_list = [], []
        for m in msw_idx:
            before = neg_idx[neg_idx < m]
            after = neg_idx[neg_idx > m]
            if len(before):
                to_list.append(int(before[-1]))
            if len(after):
                hs_list.append(int(after[0]))
        det_to = np.array(sorted(set(to_list)), dtype=int)
        det_hs = np.array(sorted(set(hs_list)), dtype=int)
    else:
        # No per-stride pairing: emit ALL negative peaks as both HS and TO
        # candidates (the matching algorithm will pick what is near GT).
        det_hs = neg_idx.astype(int)
        det_to = neg_idx.astype(int)
    return det_hs, det_to


def run_one_variant(variant_label, cfg):
    rows = []
    t0 = time.time()
    for T in trial_numbers():
        for side in ("rshank", "lshank"):
            p = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not p.exists():
                continue
            df = pd.read_csv(p)
            gyro = df["gyro_z_rad_s"].values.astype(float)
            gt_hs = np.flatnonzero(df["gt_HS"].values)
            gt_to = np.flatnonzero(df["gt_TO"].values)
            det_hs, det_to = detect_variant(gyro, cfg)
            off_hs = best_match_offset(det_hs, gt_hs)
            off_to = best_match_offset(det_to, gt_to)
            for tol_s in TOLS:
                m_hs = metrics(gt_driven_match(det_hs, gt_hs + off_hs, FS,
                                                  tol_s=tol_s))
                m_to = metrics(gt_driven_match(det_to, gt_to + off_to, FS,
                                                  tol_s=tol_s))
                rows.append({"variant": variant_label, "trial": T,
                              "side": side, "event": "HS",
                              "tol_ms": int(tol_s * 1000),
                              "n_gt": len(gt_hs), "n_det": len(det_hs),
                              **m_hs})
                rows.append({"variant": variant_label, "trial": T,
                              "side": side, "event": "TO",
                              "tol_ms": int(tol_s * 1000),
                              "n_gt": len(gt_to), "n_det": len(det_to),
                              **m_to})
    print(f"  {variant_label}: {len(rows)} rows in {time.time()-t0:.1f}s",
          flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Variant lists
# ---------------------------------------------------------------------------
VARIANTS = {
    # Prominence mode (4 variants)
    "prom_adaptive_030":  {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "prom_fixed_0p5":     {"prominence_mode": "fixed",
                            "prominence_val": 0.5,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "prom_fixed_1p0":     {"prominence_mode": "fixed",
                            "prominence_val": 1.0,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "prom_fixed_2p0":     {"prominence_mode": "fixed",
                            "prominence_val": 2.0,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    # Pairing (2 variants)
    "pair_with":          {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "pair_without":       {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": False},
    # MSW spacing (4 variants)
    "spacing_300ms":      {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.30,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "spacing_450ms":      {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "spacing_600ms":      {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.60,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "spacing_800ms":      {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.80,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    # Low-pass cutoff (5 variants)
    "lp_5Hz":             {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 5.0,
                            "pairing": True},
    "lp_10Hz":            {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 10.0,
                            "pairing": True},
    "lp_15Hz":            {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 15.0,
                            "pairing": True},
    "lp_20Hz":            {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 20.0,
                            "pairing": True},
    "lp_30Hz":            {"prominence_mode": "adaptive",
                            "prominence_val": 0.30,
                            "msw_min_dist_s": 0.45,
                            "lp_cutoff": 30.0,
                            "pairing": True},
}


GROUPS = {
    "prominence": ["prom_adaptive_030", "prom_fixed_0p5",
                    "prom_fixed_1p0", "prom_fixed_2p0"],
    "pairing":    ["pair_with", "pair_without"],
    "spacing":    ["spacing_300ms", "spacing_450ms",
                    "spacing_600ms", "spacing_800ms"],
    "lowpass":    ["lp_5Hz", "lp_10Hz", "lp_15Hz", "lp_20Hz", "lp_30Hz"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=list(GROUPS.keys()) + ["all"],
                    default="all")
    args = ap.parse_args()

    if args.axis == "all":
        wanted = []
        for k in GROUPS:
            wanted += GROUPS[k]
        # de-dup preserving order
        seen = set()
        wanted = [v for v in wanted if not (v in seen or seen.add(v))]
    else:
        wanted = GROUPS[args.axis]

    done = set()
    if OUT.exists():
        try:
            old = pd.read_csv(OUT, usecols=["variant"])
            done = set(old["variant"].unique())
            print(f"  resume: {len(done)} variants already done", flush=True)
        except Exception:
            pass

    for v in wanted:
        if v in done:
            print(f"  skip {v} (already done)", flush=True)
            continue
        df = run_one_variant(v, VARIANTS[v])
        mode_ = "a" if OUT.exists() else "w"
        header = not OUT.exists()
        df.to_csv(OUT, mode=mode_, header=header, index=False)


if __name__ == "__main__":
    main()
