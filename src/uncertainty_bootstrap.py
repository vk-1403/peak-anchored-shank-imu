"""
uncertainty_bootstrap.py
========================
Per-event localization uncertainty from a non-parametric bootstrap.

For each detected event (MSW, TO, HS), we resample the local high-
frequency residual N_BOOT times, add it back to the smoothed signal,
and re-run a vectorized 5-point parabolic peak fit on each replica.
The 2.5/97.5 percentiles of the resulting peak-time distribution give
an empirical 95% confidence interval.

Outputs (results/):
  uncertainty_bootstrap.csv - per-event empirical CI (ms)

Usage:
  python uncertainty_bootstrap.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from gait_event_detection import detect_events_anchored, lowpass, Params

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "pacini_real"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
FS = 200.0

N_BOOT = 200
PARABOLA_HALF_WIN = 2
NOISE_HF_CUTOFF = 40.0
RNG_SEED = 20260522


def estimate_residual(raw_gyro: np.ndarray, fs: float) -> np.ndarray:
    smooth = lowpass(raw_gyro, fs, NOISE_HF_CUTOFF, order=4)
    return raw_gyro - smooth


def vectorized_parabola_peak(Y: np.ndarray) -> np.ndarray:
    """Closed-form vectorized parabolic peak position for window size 5.
    Returns sub-sample offset in [-2, 2]. Y: (B, 5) array."""
    sum_y   = Y.sum(axis=1)
    sum_xy  = -2.0 * Y[:, 0] - Y[:, 1] + Y[:, 3] + 2.0 * Y[:, 4]
    sum_x2y =  4.0 * Y[:, 0] + Y[:, 1] + Y[:, 3] + 4.0 * Y[:, 4]
    c_fit = (sum_x2y - 2.0 * sum_y) / 14.0
    b_fit = sum_xy / 10.0
    with np.errstate(divide="ignore", invalid="ignore"):
        x_star = np.where(np.abs(c_fit) > 1e-9, -b_fit / (2.0 * c_fit), np.nan)
    return x_star


def bootstrap_event_ci(gyro_filt, residual, k, n_boot, rng, sign):
    W = PARABOLA_HALF_WIN
    lo, hi = k - W, k + W + 1
    if lo < 0 or hi > len(gyro_filt):
        return (float("nan"),) * 4
    base = sign * gyro_filt[lo:hi]
    resid_pool = np.concatenate([
        residual[max(0, k - 200): max(0, k - W - 2)],
        residual[k + W + 2: min(len(residual), k + 200)],
    ])
    if resid_pool.size < W * 4:
        resid_pool = residual
    n_pool = resid_pool.size

    idxs = rng.integers(0, n_pool, size=(n_boot, len(base)))
    noise_replicas = resid_pool[idxs] * sign
    Y = base[None, :] + noise_replicas
    offsets = vectorized_parabola_peak(Y)
    offsets = offsets[np.isfinite(offsets)]
    if offsets.size < n_boot // 2:
        return (float("nan"),) * 4
    offsets = offsets[(offsets >= -W) & (offsets <= W)]
    if offsets.size < n_boot // 2:
        return (float("nan"),) * 4

    median = float(np.median(offsets))
    lo95 = float(np.percentile(offsets, 2.5))
    hi95 = float(np.percentile(offsets, 97.5))
    dt_ms = 1000.0 / FS
    return (median * dt_ms, lo95 * dt_ms, hi95 * dt_ms, (hi95 - lo95) * dt_ms)


def trial_numbers(real_dir):
    nums = set()
    for p in real_dir.glob("pacini_T*_rshank.csv"):
        nums.add(int(p.stem.replace("pacini_T", "").split("_")[0]))
    return sorted(nums)


def main():
    rng = np.random.default_rng(RNG_SEED)
    trials = trial_numbers(REAL_DIR)
    rows = []

    for T in trials:
        for side in ("rshank", "lshank"):
            csv_path = REAL_DIR / ("pacini_T%02d_%s.csv" % (T, side))
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            raw = df["gyro_z_rad_s"].values.astype(float)
            out = detect_events_anchored(raw, fs=FS, params=Params(fs=FS))
            g = out["gyro_filt"]
            resid = estimate_residual(raw, FS)

            for event_name, idx_arr, sign in (
                ("MSW", out["msw_idx"], +1),
                ("HS",  out["hs_idx"],  -1),
                ("TO",  out["to_idx"],  -1),
            ):
                for k in idx_arr:
                    med, lo, hi, w = bootstrap_event_ci(
                        g, resid, int(k), N_BOOT, rng, sign)
                    rows.append({
                        "trial": T, "side": side, "event": event_name,
                        "idx": int(k), "time_s": int(k) / FS,
                        "median_offset_ms": med,
                        "ci_lo_ms": lo, "ci_hi_ms": hi,
                        "ci_width_ms": w, "n_boot": N_BOOT,
                    })

    out_df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "uncertainty_bootstrap.csv"
    out_df.to_csv(out_path, index=False)

    print()
    print("=== Bootstrap uncertainty: per-event 95 percent CI ===")
    print("  Trials processed :", len(trials))
    print("  Bootstrap replicas:", N_BOOT)
    print("  Output file      :", out_path)
    print()
    print("  Event   N       median width (ms)   P25-P75 (ms)         max (ms)")
    for ev in ("HS", "TO", "MSW"):
        s = out_df[out_df["event"] == ev]["ci_width_ms"]
        s = s[np.isfinite(s)]
        if len(s) == 0:
            continue
        line = "  %-5s  %5d     %6.2f             %6.2f - %6.2f    %6.2f" % (
            ev, len(s), float(np.median(s)),
            float(np.percentile(s, 25)), float(np.percentile(s, 75)),
            float(np.max(s)))
        print(line)


if __name__ == "__main__":
    main()
