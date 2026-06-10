"""
step5_aggregate_ablation.py
===========================
Aggregate the per-trial ablation runs from step4 into final tables with
bootstrap CIs, AND compute the two Camargo-side ablations
(walking-speed sensitivity, subject-level variability).

Outputs (paper_v2_outputs/tables/):
  table7_ablation_prominence.csv
  table7_ablation_pairing.csv
  table7_ablation_spacing.csv
  table7_ablation_lowpass.csv
  table7c_walking_speed_camargo.csv
  table7d_subject_variability_camargo.csv
"""
from __future__ import annotations
import sys, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"
N_BOOT = 500
RNG = np.random.default_rng(20260524)


def boot_ci(values, n_boot=N_BOOT, alpha=0.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan"), float("nan")
    means = np.empty(n_boot)
    n = values.size
    for b in range(n_boot):
        means[b] = values[RNG.integers(0, n, size=n)].mean()
    return (float(np.percentile(means, 100*alpha/2)),
            float(np.percentile(means, 100*(1-alpha/2))))


def pool_with_ci(group):
    tp, fp, fn = int(group["tp"].sum()), int(group["fp"].sum()), int(group["fn"].sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2*precision*recall/max(precision+recall, 1e-9) if (precision+recall)>0 else 0.0
    mae_v = group["mae_ms"].dropna().values
    bias_v = group["bias_ms"].dropna().values
    mae = float(np.mean(mae_v)) if mae_v.size else float("nan")
    bias = float(np.mean(bias_v)) if bias_v.size else float("nan")
    sd = float(np.std(bias_v, ddof=1)) if bias_v.size > 1 else 0.0
    mae_lo, mae_hi = boot_ci(mae_v)
    return pd.Series({
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "mae_ms": mae, "mae_ci_lo": mae_lo, "mae_ci_hi": mae_hi,
        "bias_ms": bias, "sd_ms": sd,
        "n_trials": group["trial"].nunique() if "trial" in group else len(group),
    })


def main():
    # ---- 1. Pacini ablation aggregation -----------------------------------
    print("Aggregating Pacini ablation...", flush=True)
    df = pd.read_csv(T / "pacini_ablation_per_trial.csv")
    print(f"  loaded {len(df)} rows, variants: {df.variant.nunique()}")

    GROUPS = {
        "table7_ablation_prominence.csv":
            ["prom_adaptive_030", "prom_fixed_0p5",
             "prom_fixed_1p0", "prom_fixed_2p0"],
        "table7_ablation_pairing.csv":
            ["pair_with", "pair_without"],
        "table7_ablation_spacing.csv":
            ["spacing_300ms", "spacing_450ms",
             "spacing_600ms", "spacing_800ms"],
        "table7_ablation_lowpass.csv":
            ["lp_5Hz", "lp_10Hz", "lp_15Hz", "lp_20Hz", "lp_30Hz"],
    }
    for fn, variants in GROUPS.items():
        sub = df[df["variant"].isin(variants)]
        agg = (sub.groupby(["variant", "event", "tol_ms"])
                  .apply(pool_with_ci, include_groups=False)
                  .reset_index())
        agg["variant"] = pd.Categorical(agg["variant"], variants, ordered=True)
        agg = agg.sort_values(["variant", "event", "tol_ms"])
        agg.to_csv(T / fn, index=False)
        print(f"  wrote {fn} ({len(agg)} rows)")

    # ---- 2. Camargo walking-speed sensitivity -----------------------------
    print("Camargo walking-speed sensitivity...", flush=True)
    cam = pd.read_csv(T / "camargo_per_trial.csv")
    # speed token in trial name: 'fast', 'normal', 'slow' (level-ground)
    def speed_of(t):
        t = t.lower()
        if "fast" in t: return "fast"
        if "normal" in t: return "normal"
        if "slow" in t: return "slow"
        return "other"
    cam["speed"] = cam["trial"].apply(speed_of)
    cam_lvl = cam[(cam["mode"] == "levelground") & (cam["speed"] != "other")]
    by_speed = (cam_lvl.groupby(["speed", "event", "tol_ms"])
                       .apply(pool_with_ci, include_groups=False)
                       .reset_index())
    by_speed.to_csv(T / "table7c_walking_speed_camargo.csv", index=False)
    print(f"  wrote table7c ({len(by_speed)} rows)")

    # ---- 3. Camargo subject-level variability -----------------------------
    print("Camargo subject-level variability...", flush=True)
    by_subj = (cam.groupby(["subject", "event", "tol_ms"])
                  .apply(pool_with_ci, include_groups=False)
                  .reset_index())
    by_subj.to_csv(T / "table7d_subject_variability_camargo.csv",
                     index=False)
    print(f"  wrote table7d ({len(by_subj)} rows, {by_subj.subject.nunique()} subjects)")

    print()
    print("=== DONE ===")
    for p in sorted(T.glob("table7*.csv")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
