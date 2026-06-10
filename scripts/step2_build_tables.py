"""
step2_build_tables.py
=====================
Read the per-trial CSV from step1 and produce all the final tables for
the paper-v2 revision with bootstrap CIs.

Outputs (paper_v2_outputs/tables/):
  table5_main_results_bootstrap_ci.csv
  table6_method_comparison_fixed.csv
  table7a_LR_asymmetry.csv
  table7b_stride_duration_variability.csv
  table8_ml_baseline_comparison.csv
  table9_camargo_per_terrain.csv
  table10_uncertainty_summary.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"
RESULTS_DIR = ROOT / "results"
REAL_DIR = ROOT / "data" / "pacini_real"
FS = 200.0
N_BOOT = 500
RNG = np.random.default_rng(20260524)


def bootstrap_mean_ci(values, n_boot=N_BOOT, alpha=0.05):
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
    mae_lo, mae_hi = bootstrap_mean_ci(mae_v)
    bias_lo, bias_hi = bootstrap_mean_ci(bias_v)
    return pd.Series({
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "mae_ms": mae, "mae_ci_lo": mae_lo, "mae_ci_hi": mae_hi,
        "bias_ms": bias, "bias_ci_lo": bias_lo, "bias_ci_hi": bias_hi,
        "sd_ms": sd, "n_trials": group["trial"].nunique(),
    })


def main():
    df = pd.read_csv(T / "pacini_per_trial_all_methods.csv")
    print("Loaded per-trial:", len(df), "rows,",
          df["method"].nunique(), "methods")

    # ------- Table 5: anchored main results with bootstrap CIs ----------------
    print("Table 5...", flush=True)
    sub = df[df["method"] == "anchored"]
    t5 = (sub.groupby(["event", "tol_ms"])
              .apply(pool_with_ci, include_groups=False).reset_index())
    t5.to_csv(T / "table5_main_results_bootstrap_ci.csv", index=False)

    # ------- Table 6: method comparison with no identical rows ----------------
    print("Table 6...", flush=True)
    t6 = (df.groupby(["method", "event", "tol_ms"])
            .apply(pool_with_ci, include_groups=False).reset_index())
    t6 = t6[t6["tol_ms"].isin([150, 200])]
    t6.to_csv(T / "table6_method_comparison_fixed.csv", index=False)

    # ------- Table 7a: L/R asymmetry ------------------------------------------
    print("Table 7a...", flush=True)
    sub = df[df["method"] == "anchored"]
    t7a = (sub.groupby(["side", "event", "tol_ms"])
                .apply(pool_with_ci, include_groups=False).reset_index())
    t7a.to_csv(T / "table7a_LR_asymmetry.csv", index=False)

    # ------- Table 7b: stride-duration variability ----------------------------
    print("Table 7b...", flush=True)
    # Compute median stride period per trial from gt_HS spacing
    stride_rows = []
    for fp in REAL_DIR.glob("pacini_T*.csv"):
        d = pd.read_csv(fp, usecols=["gt_HS"])
        gt = np.flatnonzero(d["gt_HS"].values)
        if len(gt) >= 2:
            T_id = int(fp.stem.replace("pacini_T", "").split("_")[0])
            stride_rows.append({"trial": T_id,
                                  "med_period_ms": float(np.median(np.diff(gt))) / FS * 1000})
    stride_df = pd.DataFrame(stride_rows).groupby("trial").mean().reset_index()
    # The Pacini FP-validated GT spacing is sparse (one event per FP hit,
    # not every stride). Periods are in seconds, not the ~1-s stride period.
    # We therefore bin by the empirical quartile of the per-trial median FP-gap,
    # which is a reasonable proxy for trial cadence / pace.
    qs = stride_df["med_period_ms"].quantile([0.25, 0.50, 0.75]).values
    bins = [0, qs[0], qs[1], qs[2], 1e9]
    labels = ["Q1 (fast)", "Q2", "Q3", "Q4 (slow)"]
    stride_df["stride_bin"] = pd.cut(stride_df["med_period_ms"], bins=bins, labels=labels)
    merged = sub.merge(stride_df[["trial", "stride_bin"]], on="trial")
    t7b = (merged.groupby(["stride_bin", "event", "tol_ms"], observed=False)
                  .apply(pool_with_ci, include_groups=False).reset_index())
    t7b.to_csv(T / "table7b_stride_duration_variability.csv", index=False)

    # ------- Table 8: ML baseline ---------------------------------------------
    print("Table 8...", flush=True)
    ml = pd.read_csv(RESULTS_DIR / "phase2_method_comparison.csv")
    ml = ml[ml["tol_ms"].isin([100, 150, 200])]
    ml.to_csv(T / "table8_ml_baseline_comparison.csv", index=False)

    # ------- Table 9: Camargo cross-dataset (already in tables/) --------------
    print("Table 9...", flush=True)
    cm = pd.read_csv(T / "camargo_phase3_paper_table.csv")
    cm.to_csv(T / "table9_camargo_cross_dataset.csv", index=False)

    # ------- Table 10: uncertainty summary ------------------------------------
    print("Table 10...", flush=True)
    unc = pd.read_csv(RESULTS_DIR / "uncertainty_analytical.csv")
    bs = pd.read_csv(RESULTS_DIR / "uncertainty_bootstrap.csv")
    rows = []
    for ev in ("HS", "TO", "MSW"):
        s_an = unc[unc["event"] == ev]["sigma_t_ms"]
        s_an = s_an[np.isfinite(s_an)]
        s_bs = bs[bs["event"] == ev]["ci_width_ms"]
        s_bs = s_bs[np.isfinite(s_bs)]
        rows.append({
            "event": ev, "n_events": int(len(s_an)),
            "CRB_median_ms": float(np.median(s_an)),
            "CRB_p25_ms": float(np.percentile(s_an, 25)),
            "CRB_p75_ms": float(np.percentile(s_an, 75)),
            "CRB_p95_ms": float(np.percentile(s_an, 95)),
            "bootstrap_CI_median_ms": float(np.median(s_bs)),
            "bootstrap_CI_p75_ms": float(np.percentile(s_bs, 75)),
        })
    pd.DataFrame(rows).to_csv(T / "table10_uncertainty_summary.csv", index=False)

    print()
    print("=== DONE ===")
    for p in sorted(T.glob("table*.csv")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
