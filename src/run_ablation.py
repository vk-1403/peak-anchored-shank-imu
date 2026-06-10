"""
run_ablation.py
===============
Four one-axis ablations of the peak-anchored detector, evaluated on the
Pacini Panebianco real data with per-trial cross-correlation alignment.

Axes:
  A. Prominence mode      : adaptive (default) vs fixed at 0.5 / 1.0 / 2.0 rad/s
  B. Per-stride pairing   : with (default) vs without
  C. MSW minimum spacing  : 300 / 450 (default) / 600 / 800 ms
  D. Low-pass cutoff      : 5 / 10 / 15 (default) / 20 / 30 Hz

For every variant we hold all other parameters at their defaults and run
the full pipeline. We report HS recall, precision, F1, MAE, bias at
+/-150 ms (literature-standard tolerance).
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
from gait_event_detection import (Params, lowpass, adaptive_thresholds,
                                  gt_driven_match, metrics)

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "pacini_real"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
FS = 200.0
TOL_S = 0.15
ALIGN_TOL_S = 0.20


# ---------------------------------------------------------------------------
def precondition(gyro_z, fs, lp_cutoff, lp_order=4):
    g = lowpass(gyro_z, fs, lp_cutoff, lp_order)
    return g - np.median(g)


def detect_variant(gyro_z, fs, lp_cutoff=15.0,
                   msw_min_dist_s=0.45,
                   prominence_mode="adaptive",
                   prominence_fixed=None,
                   pairing=True):
    """Run the peak-anchored detector with the requested parameter overrides."""
    g = precondition(gyro_z, fs, lp_cutoff)
    p75 = float(np.percentile(g, 75))
    p25 = float(np.percentile(g, 25))
    amp = max(p75 - p25, 1e-6)

    if prominence_mode == "adaptive":
        msw_prom = 0.30 * amp
        neg_prom = 0.20 * amp
    else:
        msw_prom = float(prominence_fixed)
        neg_prom = 0.66 * float(prominence_fixed)

    msw_idx, _ = find_peaks(g, prominence=msw_prom,
                            distance=int(msw_min_dist_s * fs))
    neg_idx, _ = find_peaks(-g, prominence=neg_prom,
                            distance=int(0.20 * fs))

    if pairing:
        hs_list, to_list = [], []
        for m in msw_idx:
            before = neg_idx[neg_idx < m]
            after = neg_idx[neg_idx > m]
            if len(before):
                to_list.append(int(before[-1]))
            if len(after):
                hs_list.append(int(after[0]))
        hs_idx = np.array(sorted(set(hs_list)), dtype=int)
        to_idx = np.array(sorted(set(to_list)), dtype=int)
    else:
        # no pairing: every prominent negative peak is both an HS candidate
        # and a TO candidate (the anchoring step is removed).
        hs_idx = np.asarray(neg_idx, dtype=int)
        to_idx = np.asarray(neg_idx, dtype=int)

    return hs_idx, to_idx


# ---------------------------------------------------------------------------
def best_match_offset(det, gt, search_s=4.0, tol_s=ALIGN_TOL_S, fs=FS):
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


def trial_numbers():
    nums = set()
    for p in REAL_DIR.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


_CACHE = None


def load_cache():
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    cache = []
    for T in trial_numbers():
        rsh = pd.read_csv(REAL_DIR / f"pacini_T{T:02d}_rshank.csv")
        lsh = pd.read_csv(REAL_DIR / f"pacini_T{T:02d}_lshank.csv")
        cache.append({
            "T": T,
            "gyro_r": rsh["gyro_z_rad_s"].values.astype(np.float64),
            "gyro_l": lsh["gyro_z_rad_s"].values.astype(np.float64),
            "gt_hs": np.union1d(np.flatnonzero(rsh["gt_HS"].values),
                                np.flatnonzero(lsh["gt_HS"].values)),
            "gt_to": np.union1d(np.flatnonzero(rsh["gt_TO"].values),
                                np.flatnonzero(lsh["gt_TO"].values)),
        })
    _CACHE = cache
    return cache


def run_variant(label, **overrides):
    cache = load_cache()
    bucket = {"HS": {"tp": 0, "fp": 0, "fn": 0, "errors": []},
              "TO": {"tp": 0, "fp": 0, "fn": 0, "errors": []}}
    for c in cache:
        gt_hs = c["gt_hs"]
        gt_to = c["gt_to"]
        hs_r, to_r = detect_variant(c["gyro_r"], FS, **overrides)
        hs_l, to_l = detect_variant(c["gyro_l"], FS, **overrides)
        det_hs = np.sort(np.concatenate([hs_r, hs_l]))
        det_to = np.sort(np.concatenate([to_r, to_l]))

        off_hs = best_match_offset(det_hs, gt_hs)
        off_to = best_match_offset(det_to, gt_to)
        m_hs = gt_driven_match(det_hs, gt_hs + off_hs, FS, tol_s=TOL_S)
        m_to = gt_driven_match(det_to, gt_to + off_to, FS, tol_s=TOL_S)

        for ev, m in (("HS", m_hs), ("TO", m_to)):
            bucket[ev]["tp"] += m["tp"]
            bucket[ev]["fp"] += m["fp"]
            bucket[ev]["fn"] += m["fn"]
            bucket[ev]["errors"].extend(m["errors_ms"].tolist())

    out = {"label": label}
    for ev in ("HS", "TO"):
        b = bucket[ev]
        m = metrics({"tp": b["tp"], "fp": b["fp"], "fn": b["fn"],
                     "errors_ms": np.asarray(b["errors"], dtype=float)})
        out[f"{ev}_recall"] = m["recall"]
        out[f"{ev}_precision"] = m["precision"]
        out[f"{ev}_f1"] = m["f1"]
        out[f"{ev}_mae"] = m["mae_ms"]
        out[f"{ev}_bias"] = m["bias_ms"]
    return out


def main():
    import sys
    PART = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # 0 = all, 1/2 = halves
    variants = []

    # AXIS A: prominence mode
    variants.append(("A1", "Adaptive 0.30 x (P75-P25)  [default]",
                     dict(prominence_mode="adaptive")))
    variants.append(("A2", "Fixed 0.5 rad/s",
                     dict(prominence_mode="fixed", prominence_fixed=0.5)))
    variants.append(("A3", "Fixed 1.0 rad/s",
                     dict(prominence_mode="fixed", prominence_fixed=1.0)))
    variants.append(("A4", "Fixed 2.0 rad/s",
                     dict(prominence_mode="fixed", prominence_fixed=2.0)))

    # AXIS B: per-stride pairing
    variants.append(("B1", "With pairing  [default]", dict(pairing=True)))
    variants.append(("B2", "Without pairing", dict(pairing=False)))

    # AXIS C: MSW min spacing
    for s_ms in (300, 450, 600, 800):
        tag = " [default]" if s_ms == 450 else ""
        variants.append((f"C{s_ms}", f"{s_ms} ms{tag}",
                         dict(msw_min_dist_s=s_ms / 1000.0)))

    # AXIS D: filter cutoff
    for hz in (5, 10, 15, 20, 30):
        tag = " [default]" if hz == 15 else ""
        variants.append((f"D{hz}", f"{hz} Hz{tag}",
                         dict(lp_cutoff=float(hz))))

    if PART:
        # batches of 4: PART=1 -> 0:4, PART=2 -> 4:8, PART=3 -> 8:12, PART=4 -> 12:end
        i0 = (PART - 1) * 4
        variants = variants[i0:i0 + 4]
    out_csv = RESULTS_DIR / f"ablation_part{PART}.csv" if PART else RESULTS_DIR / "ablation_summary.csv"
    rows = []
    for key, label, kw in variants:
        r = run_variant(label, **kw)
        r["key"] = key
        rows.append(r)
        # flush progressively so partial runs are kept
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"  {key:5s} {label:40s} "
              f"HS R={r['HS_recall']:.3f} P={r['HS_precision']:.3f} F1={r['HS_f1']:.3f} "
              f"MAE={r['HS_mae']:.1f} | TO F1={r['TO_f1']:.3f}", flush=True)

    print(f"Wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
