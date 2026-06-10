"""
run_evaluation_camargo.py
=========================
Zero-shot cross-dataset evaluation of the peak-anchored IMU gait-event
detector on Camargo et al. 2021 - level-ground, ramp (ascent/descent at
multiple inclines) and stair (ascent/descent at multiple heights).

The detector is run with EXACTLY the same parameters that were tuned on
Pacini Panebianco (Params() default values).  No retraining, no
re-tuning, no per-condition adaptation.  This isolates the
generalization gap between healthy overground walking (Pacini) and
non-cyclic terrain (Camargo ramp + stair).

Per-trial pipeline (mirrors run_evaluation_real.py):
  1. Read camargo_<subject>_<mode>_<trial>.csv.
  2. Run detect_events_anchored on the gyro_z column.
  3. Cross-correlation sync against GT (matches FP <-> IMU timestamps,
     loosely tolerant at +/- 200 ms).
  4. Evaluate at +/- {50, 100, 150, 200} ms tolerance.
  5. Decode terrain bucket from the trial filename:
       levelground               -> 'level'
       ramp_*_ascend / _ai_      -> 'ramp_up'
       ramp_*_descend / _ad_     -> 'ramp_down'
       stair_*_ascend / _ai_     -> 'stair_up'
       stair_*_descend / _ad_    -> 'stair_down'

Outputs (in results/):
  camargo_per_trial.csv             - one row per (trial, event, tol)
  camargo_summary_by_terrain.csv    - aggregated by terrain bucket
  camargo_summary_overall.csv       - aggregated across all terrains
  camargo_summary_by_subject.csv    - aggregated by subject

Usage:
  python run_evaluation_camargo.py
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from pathlib import Path

from gait_event_detection import (detect_events, gt_driven_match, metrics,
                                   Params)

ROOT = Path(__file__).resolve().parent.parent
CAM_DIR = ROOT / "data" / "camargo_2021"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
FS = 200.0
TOLS_S = [0.05, 0.10, 0.15, 0.20]
ALIGN_TOL_S = 0.20


def best_match_offset(det, gt, search_s=4.0, tol_s=ALIGN_TOL_S, fs=FS):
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


# ---------------------------------------------------------------------------
# Terrain bucket inference from filename
# ---------------------------------------------------------------------------
TERRAIN_RE = [
    # (regex, terrain bucket)
    (re.compile(r"levelground", re.IGNORECASE), "level"),
    (re.compile(r"ramp_(?:ascend|asc|up|ai)|_ai_", re.IGNORECASE), "ramp_up"),
    (re.compile(r"ramp_(?:descend|desc|down|ad)|_ad_", re.IGNORECASE), "ramp_down"),
    (re.compile(r"stair_(?:ascend|asc|up|ai)|_ai_", re.IGNORECASE), "stair_up"),
    (re.compile(r"stair_(?:descend|desc|down|ad)|_ad_", re.IGNORECASE), "stair_down"),
]


def infer_terrain(stem: str, mode: str) -> str:
    """Map a trial filename to a terrain bucket."""
    # Camargo's naming uses ai/ad suffixes (ascent_initial/descent etc.)
    s = stem.lower()
    if mode == "levelground":
        return "level"
    if mode == "ramp":
        if re.search(r"_ai_|ramp_up|ramp_asc|ramp_ascend", s):
            return "ramp_up"
        if re.search(r"_ad_|ramp_down|ramp_desc|ramp_descend", s):
            return "ramp_down"
        return "ramp_other"
    if mode == "stair":
        if re.search(r"_ai_|stair_up|stair_asc|stair_ascend", s):
            return "stair_up"
        if re.search(r"_ad_|stair_down|stair_desc|stair_descend", s):
            return "stair_down"
        return "stair_other"
    return "unknown"


def parse_filename(csv_path: Path):
    """Return (subject, mode, terrain) from camargo_<subject>_<mode>_<trial>.csv."""
    stem = csv_path.stem            # camargo_AB06_levelground_levelground_ccw_normal_01_01
    parts = stem.split("_")
    subject = parts[1]
    mode = parts[2]
    terrain = infer_terrain("_".join(parts[3:]), mode)
    return subject, mode, terrain


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def main():
    files = sorted(CAM_DIR.glob("camargo_AB*.csv"))
    print(f"Discovered {len(files)} Camargo trials in {CAM_DIR}")
    if not files:
        return

    # Resume / checkpoint: if partial CSV exists, skip already-done trials.
    out_path = RESULTS_DIR / "camargo_per_trial.csv"
    done = set()
    if out_path.exists():
        try:
            old = pd.read_csv(out_path, usecols=["trial"])
            done = set(old["trial"].unique())
            print(f"  resuming - {len(done)} trials already done")
        except Exception:
            pass
    todo = [f for f in files if f.stem not in done]
    print(f"  {len(todo)} trials remaining")

    rows = []
    flush_every = 400
    import time
    t0 = time.time()
    for k, csv_path in enumerate(todo):
        subject, mode, terrain = parse_filename(csv_path)
        df = pd.read_csv(csv_path, usecols=["gyro_z_rad_s", "gt_HS", "gt_TO"])
        gyro_z = df["gyro_z_rad_s"].values.astype(float)
        gt_hs = np.flatnonzero(df["gt_HS"].values)
        gt_to = np.flatnonzero(df["gt_TO"].values)

        out = detect_events(gyro_z, fs=FS, params=Params(fs=FS),
                            method="anchored")
        det_hs = np.asarray(out["hs_idx"], dtype=int)
        det_to = np.asarray(out["to_idx"], dtype=int)

        # Camargo's gcRight and IMU are co-sampled at 200 Hz on a shared
        # clock, so no cross-correlation sync alignment is needed (it
        # actually hurts because the extra non-stride detector hits at the
        # trial edges throw off the cross-correlator).  Pass GT untouched.
        off_hs = 0
        off_to = 0
        gt_hs_a = gt_hs
        gt_to_a = gt_to

        for tol_s in TOLS_S:
            m_hs = metrics(gt_driven_match(det_hs, gt_hs_a, FS, tol_s=tol_s))
            m_to = metrics(gt_driven_match(det_to, gt_to_a, FS, tol_s=tol_s))
            base = {"subject": subject, "mode": mode, "terrain": terrain,
                    "trial": csv_path.stem,
                    "n_gt_hs": len(gt_hs), "n_gt_to": len(gt_to),
                    "n_det_hs": len(det_hs), "n_det_to": len(det_to),
                    "sync_off_hs_ms": off_hs / FS * 1000,
                    "sync_off_to_ms": off_to / FS * 1000,
                    "tol_ms": int(tol_s * 1000)}
            rows.append({**base, "event": "HS", **m_hs})
            rows.append({**base, "event": "TO", **m_to})

        # Periodic flush so progress is preserved across timeouts
        if (k + 1) % flush_every == 0 or (k + 1) == len(todo):
            mode_ = "a" if out_path.exists() else "w"
            header = not out_path.exists()
            pd.DataFrame(rows).to_csv(out_path, mode=mode_,
                                      header=header, index=False)
            rows = []
            elapsed = time.time() - t0
            rate = (k + 1) / max(elapsed, 0.01)
            print(f"  trial {k+1}/{len(todo)}  ({rate:.1f}/s)")

    # Re-load complete per-trial file for aggregation
    df_all = pd.read_csv(out_path)

    # ----- Aggregations -----
    def pool_metrics(group):
        """Pool tp/fp/fn across rows; pool errors via weighted reconstruction."""
        tp = int(group["tp"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())
        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)
        f1 = (2 * precision * recall / max(precision + recall, 1e-9)
              if (precision + recall) > 0 else 0.0)
        # MAE / bias / sd: per-trial averages weighted by tp (a fair pooled estimate)
        w = group["tp"].clip(lower=1)
        bias = float((group["bias_ms"] * w).sum() / w.sum())
        # variance pooling - within-trial only (overconservative for SD but cheap)
        sd = float(np.sqrt(((group["sd_ms"] ** 2) * w).sum() / w.sum()))
        mae = float((group["mae_ms"] * w).sum() / w.sum())
        return pd.Series({"tp": tp, "fp": fp, "fn": fn,
                          "precision": precision, "recall": recall,
                          "f1": f1, "mae_ms": mae, "bias_ms": bias,
                          "sd_ms": sd, "n_trials": len(group) // 2})

    # By terrain
    by_terr = (df_all.groupby(["terrain", "event", "tol_ms"])
                .apply(pool_metrics, include_groups=False)
                .reset_index())
    by_terr.to_csv(RESULTS_DIR / "camargo_summary_by_terrain.csv", index=False)

    # Overall (across all terrains)
    overall = (df_all.groupby(["event", "tol_ms"])
                .apply(pool_metrics, include_groups=False)
                .reset_index())
    overall.to_csv(RESULTS_DIR / "camargo_summary_overall.csv", index=False)

    # By subject
    by_subj = (df_all.groupby(["subject", "event", "tol_ms"])
                .apply(pool_metrics, include_groups=False)
                .reset_index())
    by_subj.to_csv(RESULTS_DIR / "camargo_summary_by_subject.csv", index=False)

    # ----- Print headline numbers -----
    print()
    print("=== Camargo zero-shot evaluation (peak-anchored, default params) ===")
    print()
    print("OVERALL (across all subjects and terrains):")
    hdr = "  {:<5}{:>6}   {:>10}{:>10}{:>8}{:>8}{:>10}{:>8}{:>10}".format(
        "event", "tol", "precision", "recall", "F1", "MAE", "bias", "SD", "trials")
    print(hdr)
    for _, r in overall.iterrows():
        print("  {:<5}{:>4} ms   {:>10.3f}{:>10.3f}{:>8.3f}{:>8.1f}{:>+10.1f}{:>8.1f}{:>10d}".format(
            r["event"], int(r["tol_ms"]), r["precision"], r["recall"], r["f1"],
            r["mae_ms"], r["bias_ms"], r["sd_ms"], int(r["n_trials"])))
    print()
    print("BY TERRAIN (at +/-100 ms tolerance):")
    hdr2 = "  {:<12}{:<5}{:>10}{:>10}{:>8}{:>8}{:>10}{:>8}{:>10}".format(
        "terrain", "event", "precision", "recall", "F1", "MAE", "bias", "SD", "trials")
    print(hdr2)
    sub = by_terr[by_terr["tol_ms"] == 100].sort_values(["terrain", "event"])
    for _, r in sub.iterrows():
        print("  {:<12}{:<5}{:>10.3f}{:>10.3f}{:>8.3f}{:>8.1f}{:>+10.1f}{:>8.1f}{:>10d}".format(
            r["terrain"], r["event"], r["precision"], r["recall"], r["f1"],
            r["mae_ms"], r["bias_ms"], r["sd_ms"], int(r["n_trials"])))


if __name__ == "__main__":
    main()
