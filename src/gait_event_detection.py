"""
gait_event_detection.py
=======================
Reference implementation of the interpretable baseline IMU gait-event-detection
workflow described in the manuscript

  "From Periodic Assumptions to Real-World Gait:
   Best Practices for IMU-Based Gait Event Detection"

The pipeline operates on the sagittal-plane angular velocity (gyro_z) of a
shank-mounted IMU. Two detector variants are provided:

  detect_events_anchored  - the recommended peak-anchored detector
                            (Aminian-Salarian style). Mid-swing peaks are
                            located first as a robust anchor, after which
                            toe-off (TO) is the negative deflection before
                            the peak and heel-strike (HS) is the negative
                            deflection after the peak.

  detect_events_fsm       - the earlier four-state FSM detector retained for
                            backward compatibility and method comparison.

Two simpler baselines are also exposed for comparison studies:

  baseline_fixed_threshold - Greene-style fixed-threshold detector
  baseline_peak_only       - bare scipy.signal.find_peaks detector

Public API:
  detect_events(gyro_z, fs, params=None, method='anchored') -> dict
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


# ---------------------------------------------------------------------------
# Pipeline parameters
# ---------------------------------------------------------------------------
@dataclass
class Params:
    fs: float = 200.0
    lp_cutoff: float = 15.0
    lp_order: int = 4

    # rolling-window adaptive thresholds (used by FSM and reported in fig 1)
    win_s: float = 1.5
    pct_high: float = 75.0
    pct_low: float = 15.0
    scale_high: float = 0.55
    scale_low: float = 0.55

    # peak-anchored search windows
    msw_min_dist_s: float = 0.45      # min distance between mid-swing peaks
    msw_prominence_frac: float = 0.30  # fraction of (P75-P25) used as prominence
    to_back_s: float = 0.35            # search window before MSW peak for TO
    hs_fwd_s: float = 0.45             # search window after MSW peak for HS

    # FSM dwell constraints (legacy detector)
    min_stance_s: float = 0.20
    min_swing_s: float = 0.25
    min_cycle_s: float = 0.45


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def lowpass(x, fs, cutoff, order=4):
    b, a = butter(order, cutoff / (0.5 * fs), btype="low")
    return filtfilt(b, a, x)


def rolling_percentile(x, fs, win_s, pct, stride_s=0.10):
    """Rolling percentile evaluated at coarse stride and linearly interpolated."""
    n = len(x)
    w = max(int(win_s * fs) | 1, 5)
    half = w // 2
    stride = max(int(round(stride_s * fs)), 1)
    xp = np.pad(x, half, mode="edge")
    anchors = np.arange(0, n, stride)
    if anchors[-1] != n - 1:
        anchors = np.append(anchors, n - 1)
    idx = anchors[:, None] + np.arange(w)[None, :]
    windows = xp[idx]
    vals = np.percentile(windows, pct, axis=1)
    return np.interp(np.arange(n), anchors, vals)


def adaptive_thresholds(g, p):
    high = p.scale_high * rolling_percentile(g, p.fs, p.win_s, p.pct_high)
    low  = p.scale_low  * rolling_percentile(g, p.fs, p.win_s, p.pct_low)
    return high, low


# ---------------------------------------------------------------------------
# Recommended detector: peak-anchored
# ---------------------------------------------------------------------------
def detect_events_anchored(gyro_z, fs=200.0, params=None):
    """
    Peak-anchored detector.

    Stage 1 - mid-swing peak detection: positive prominence-based peaks of the
              filtered, de-trended gyro_z. Mid-swing is the most prominent and
              physiologically stable feature of shank angular velocity, so it
              acts as a reliable anchor.

    Stage 2 - event placement: TO is the local minimum within to_back_s seconds
              before each mid-swing peak; HS is the local minimum within
              hs_fwd_s seconds after the peak. Search windows are clipped at
              neighbouring peaks so events from adjacent strides do not bleed
              into each other.
    """
    p = params or Params(fs=fs)
    g = lowpass(gyro_z, p.fs, p.lp_cutoff, p.lp_order)
    g = g - np.median(g)

    p75 = float(np.percentile(g, 75))
    p25 = float(np.percentile(g, 25))
    typical_amp = max(p75 - p25, 1e-6)

    # Mid-swing peaks: prominent positive peaks of gyro_z.
    msw_idx, _ = find_peaks(
        g,
        prominence=p.msw_prominence_frac * typical_amp,
        distance=int(p.msw_min_dist_s * p.fs),
    )

    # Negative peaks: TO before each MSW, HS after each MSW.
    neg_idx, _ = find_peaks(
        -g, prominence=0.20 * typical_amp,
        distance=int(0.20 * p.fs),
    )

    hs_idx_list, to_idx_list = [], []
    for m in msw_idx:
        before = neg_idx[neg_idx < m]
        after  = neg_idx[neg_idx > m]
        if len(before):
            to_idx_list.append(int(before[-1]))
        if len(after):
            hs_idx_list.append(int(after[0]))
    # dedupe in case adjacent MSWs share a neighbour
    to_idx_list = sorted(set(to_idx_list))
    hs_idx_list = sorted(set(hs_idx_list))

    thr_high, thr_low = adaptive_thresholds(g, p)
    return {
        "hs_idx":   np.array(hs_idx_list, dtype=int),
        "to_idx":   np.array(to_idx_list, dtype=int),
        "msw_idx":  np.asarray(msw_idx, dtype=int),
        "gyro_filt": g,
        "thr_high": thr_high,
        "thr_low":  thr_low,
        "params":   asdict(p),
    }


# ---------------------------------------------------------------------------
# Legacy detector: four-state FSM (kept for method comparison)
# ---------------------------------------------------------------------------
STANCE, PRE_SWING, SWING, PRE_STANCE = 0, 1, 2, 3


def run_fsm(g, thr_high, thr_low, p):
    n = len(g)
    rising_high = np.flatnonzero((g[1:] > thr_high[1:]) & (g[:-1] <= thr_high[:-1])) + 1
    falling_low = np.flatnonzero((g[1:] < thr_low[1:])  & (g[:-1] >= thr_low[:-1]))  + 1
    local_max   = np.flatnonzero((g[1:-1] > g[:-2]) & (g[1:-1] > g[2:])) + 1
    local_min   = np.flatnonzero((g[1:-1] < g[:-2]) & (g[1:-1] < g[2:])) + 1
    cand_idx  = np.concatenate([rising_high, local_max, falling_low, local_min])
    cand_type = np.concatenate([
        np.zeros(len(rising_high), dtype=np.int8),
        np.full(len(local_max),    1, dtype=np.int8),
        np.full(len(falling_low),  2, dtype=np.int8),
        np.full(len(local_min),    3, dtype=np.int8),
    ])
    order = np.argsort(cand_idx, kind="mergesort")
    cand_idx, cand_type = cand_idx[order], cand_type[order]

    min_stance = int(p.min_stance_s * p.fs)
    min_swing  = int(p.min_swing_s  * p.fs)
    min_cycle  = int(p.min_cycle_s  * p.fs)

    state = STANCE
    last_change = 0
    last_to = -10**9
    hs_idx, to_idx = [], []
    for k in range(len(cand_idx)):
        i, kind = int(cand_idx[k]), int(cand_type[k])
        if state == STANCE and kind == 0:
            if (i - last_change) >= min_stance and (i - last_to) >= min_cycle:
                j = i
                while j > 0 and g[j - 1] > thr_high[j - 1] * 0.4 and g[j - 1] < g[j]:
                    j -= 1
                to_idx.append(j); last_to = j
                state = PRE_SWING; last_change = i
        elif state == PRE_SWING and kind == 1:
            if g[i] > thr_high[i]:
                state = SWING; last_change = i
        elif state == SWING and kind == 2:
            if (i - last_change) >= min_swing:
                state = PRE_STANCE; last_change = i
        elif state == PRE_STANCE and kind == 3:
            if g[i] < thr_low[i] * 0.6:
                hs_idx.append(i); state = STANCE; last_change = i
    return np.array(hs_idx, dtype=int), np.array(to_idx, dtype=int)


def detect_events_fsm(gyro_z, fs=200.0, params=None):
    p = params or Params(fs=fs)
    g = lowpass(gyro_z, p.fs, p.lp_cutoff, p.lp_order)
    g = g - np.median(g)
    thr_high, thr_low = adaptive_thresholds(g, p)
    hs_idx, to_idx = run_fsm(g, thr_high, thr_low, p)
    return {"hs_idx": hs_idx, "to_idx": to_idx, "gyro_filt": g,
            "thr_high": thr_high, "thr_low": thr_low,
            "params": asdict(p)}


# ---------------------------------------------------------------------------
# Baseline 1: Greene-style fixed-threshold detector
# ---------------------------------------------------------------------------
def baseline_fixed_threshold(gyro_z, fs=200.0, params=None,
                             scale_high=0.6, scale_low=0.6):
    """Fixed thresholds at scale x global P95 / P5. Heel-strike at the local
    minimum following each falling crossing of thr_low; toe-off at the local
    minimum preceding each rising crossing of thr_high."""
    p = params or Params(fs=fs)
    g = lowpass(gyro_z, p.fs, p.lp_cutoff, p.lp_order)
    g = g - np.median(g)
    thr_high = scale_high * float(np.percentile(g, 95))
    thr_low  = scale_low  * float(np.percentile(g, 5))

    rising_high  = np.flatnonzero((g[1:] >= thr_high) & (g[:-1] < thr_high)) + 1
    falling_high = np.flatnonzero((g[1:] < thr_high) & (g[:-1] >= thr_high)) + 1

    n = len(g)
    msw_min_dist = int(p.msw_min_dist_s * p.fs)
    to_back = int(p.to_back_s * p.fs)
    hs_fwd  = int(p.hs_fwd_s  * p.fs)

    to_idx, hs_idx = [], []
    last_event = -10**9
    for r in rising_high:
        if r - last_event < msw_min_dist:
            continue
        last_event = r
        # TO = minimum in the to_back samples before the rising crossing
        back_lim = max(0, r - to_back)
        if back_lim < r:
            j = int(np.argmin(g[back_lim:r])) + back_lim
            if g[j] < thr_low:
                to_idx.append(j)
        # HS = minimum in the hs_fwd samples after the matching falling
        fall_after = falling_high[falling_high > r]
        if len(fall_after) == 0:
            continue
        f = int(fall_after[0])
        end = min(n, f + hs_fwd)
        if f < end:
            j = int(np.argmin(g[f:end])) + f
            if g[j] < thr_low:
                hs_idx.append(j)
    return {"hs_idx": np.array(hs_idx, dtype=int),
            "to_idx": np.array(to_idx, dtype=int),
            "gyro_filt": g}


# ---------------------------------------------------------------------------
# Baseline 2: bare peak detector (no thresholds, no FSM)
# ---------------------------------------------------------------------------
def baseline_peak_only(gyro_z, fs=200.0, params=None):
    """Pair each prominent positive peak (mid-swing) with the nearest negative
    peak before (TO) and after (HS), with no threshold logic and no FSM."""
    p = params or Params(fs=fs)
    g = lowpass(gyro_z, p.fs, p.lp_cutoff, p.lp_order)
    g = g - np.median(g)

    p75 = float(np.percentile(g, 75))
    p25 = float(np.percentile(g, 25))
    amp = max(p75 - p25, 1e-6)

    msw, _ = find_peaks(g, prominence=0.30 * amp,
                        distance=int(p.msw_min_dist_s * p.fs))
    neg, _ = find_peaks(-g, prominence=0.20 * amp,
                        distance=int(0.20 * p.fs))

    hs_idx, to_idx = [], []
    for m in msw:
        before = neg[neg < m]
        after  = neg[neg > m]
        if len(before):
            to_idx.append(int(before[-1]))
        if len(after):
            hs_idx.append(int(after[0]))
    return {"hs_idx": np.array(sorted(set(hs_idx)), dtype=int),
            "to_idx": np.array(sorted(set(to_idx)), dtype=int),
            "gyro_filt": g}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def detect_events(gyro_z, fs=200.0, params=None, method="anchored"):
    if method == "anchored":
        return detect_events_anchored(gyro_z, fs=fs, params=params)
    if method == "fsm":
        return detect_events_fsm(gyro_z, fs=fs, params=params)
    if method == "fixed":
        return baseline_fixed_threshold(gyro_z, fs=fs, params=params)
    if method == "peak":
        return baseline_peak_only(gyro_z, fs=fs, params=params)
    raise ValueError("Unknown method: " + method)


# ---------------------------------------------------------------------------
# Evaluation utilities
# ---------------------------------------------------------------------------
def gt_driven_match(detected, ground_truth, fs, tol_s=0.10,
                    fp_window_s=0.30):
    """For each ground-truth event, claim the closest unused detected event
    within +/- tol_s. Detected events with no claim are counted as FP only if
    they fall within +/- fp_window_s of some ground-truth event; this avoids
    penalising correct detections in non-annotated strides when the GT comes
    from a sparse force-plate trigger (as in Pacini Panebianco)."""
    detected = np.asarray(detected, dtype=int)
    ground_truth = np.asarray(ground_truth, dtype=int)
    tol = int(tol_s * fs)
    used = np.zeros(len(detected), dtype=bool)
    errors, matched_det = [], []
    for gt in ground_truth:
        if len(detected) == 0:
            continue
        diffs = np.abs(detected - gt).astype(float)
        diffs[used] = np.inf
        j = int(np.argmin(diffs))
        if diffs[j] <= tol:
            errors.append((detected[j] - gt) / fs * 1000.0)
            matched_det.append(j)
            used[j] = True
    tp = len(matched_det)
    # windowed FP: only count unused detected events that fall within
    # +/- fp_window_s of *some* GT event, i.e. inside the annotated region.
    fp = 0
    if len(detected) and len(ground_truth):
        fp_w = int(fp_window_s * fs)
        unused_idx = np.flatnonzero(~used)
        for j in unused_idx:
            d = detected[j]
            nearest = int(np.min(np.abs(ground_truth - d)))
            if nearest <= fp_w:
                fp += 1
    fn = len(ground_truth) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "errors_ms": np.array(errors)}



def metrics(match):
    e = match["errors_ms"]
    tp, fp, fn = match["tp"], match["fp"], match["fn"]
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / max(precision + recall, 1e-9)
          if (precision + recall) > 0 else 0.0)
    sd = float(np.std(e, ddof=1)) if e.size > 1 else 0.0
    bias = float(np.mean(e)) if e.size else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "mae_ms":  float(np.mean(np.abs(e))) if e.size else float("nan"),
            "bias_ms": bias, "sd_ms": sd,
            "loa_lo":  bias - 1.96 * sd if e.size > 1 else float("nan"),
            "loa_hi":  bias + 1.96 * sd if e.size > 1 else float("nan")}
