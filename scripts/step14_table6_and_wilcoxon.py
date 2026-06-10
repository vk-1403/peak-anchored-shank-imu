"""
step14_table6_and_wilcoxon.py
=============================
Two tasks at once (both use existing per-trial data, no new runs):

  Task 1: Restore Table 6 with the original 4-baseline structure
          (Peak-anchored, Bare prominence peak, Four-state FSM, Fixed threshold)
          where "Bare prominence peak" is now TRULY distinct from
          Peak-anchored (no per-stride pairing).

  Task 2: Paired Wilcoxon signed-rank tests between every method pair,
          per event type, across the 27 Pacini trials. Outputs a
          significance table (p-values + which differences are
          significant at alpha = 0.05).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"


# ---------------------------------------------------------------------------
# Task 1: Table 6 with truly-distinct 4 baselines
# ---------------------------------------------------------------------------
def build_table6_final():
    """Load pacini_per_trial_all_methods.csv and produce a clean Table 6
    with the original 4-baseline structure renamed for paper use."""
    df = pd.read_csv(T / "pacini_per_trial_all_methods.csv")

    # Rename anchored_nopair -> Bare prominence peak (truly different from anchored)
    rename_map = {
        "anchored":         "Peak-anchored",
        "anchored_nopair":  "Bare prominence peak",
        "fsm":              "Four-state FSM",
        "fixed":            "Fixed threshold",
    }
    df["detector"] = df["method"].map(rename_map)
    # Compute pooled metrics + bootstrap CI per (detector, event, tol)
    rng = np.random.default_rng(20260601)
    def boot_ci(values, n_boot=500, alpha=0.05):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size < 2:
            return float("nan"), float("nan")
        means = np.empty(n_boot)
        for b in range(n_boot):
            means[b] = values[rng.integers(0, len(values), len(values))].mean()
        return float(np.percentile(means, 100*alpha/2)), float(np.percentile(means, 100*(1-alpha/2)))

    rows = []
    for det in ["Peak-anchored", "Bare prominence peak",
                 "Four-state FSM", "Fixed threshold"]:
        sub = df[df["detector"] == det]
        for ev in ("HS", "TO"):
            for tol_ms in (150, 200):
                s = sub[(sub["event"] == ev) & (sub["tol_ms"] == tol_ms)]
                tp = int(s["tp"].sum()); fp = int(s["fp"].sum()); fn = int(s["fn"].sum())
                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                f1 = 2*precision*recall/max(precision+recall, 1e-9) if (precision+recall)>0 else 0.0
                mae_v = s["mae_ms"].dropna().values
                bias_v = s["bias_ms"].dropna().values
                mae = float(np.mean(mae_v)) if mae_v.size else np.nan
                bias = float(np.mean(bias_v)) if bias_v.size else np.nan
                sd = float(np.std(bias_v, ddof=1)) if bias_v.size > 1 else 0.0
                mae_lo, mae_hi = boot_ci(mae_v)
                rows.append({"detector": det, "event": ev, "tol_ms": tol_ms,
                              "precision": precision, "recall": recall, "f1": f1,
                              "mae_ms": mae, "mae_ci_lo": mae_lo,
                              "mae_ci_hi": mae_hi,
                              "bias_ms": bias, "sd_ms": sd,
                              "n_trials": s["trial"].nunique()})
    out = pd.DataFrame(rows)
    out.to_csv(T / "table6_final_4baselines.csv", index=False)
    print("  saved table6_final_4baselines.csv")
    print()
    print("=== Table 6 (final, 4 baselines, truly distinct) ===")
    print(out[(out.tol_ms == 150)][["detector", "event", "precision",
                                       "recall", "f1", "mae_ms", "mae_ci_lo",
                                       "mae_ci_hi"]].to_string(index=False))


# ---------------------------------------------------------------------------
# Task 2: Paired Wilcoxon signed-rank between every method pair
# ---------------------------------------------------------------------------
def wilcoxon_significance():
    """For each pair of methods, run paired Wilcoxon signed-rank test on
    F1 across 27 Pacini trials. Output p-value + significance indicator."""
    # Pacini detectors
    df_p = pd.read_csv(T / "pacini_per_trial_all_methods.csv")
    rename_map = {"anchored": "Peak-anchored",
                   "anchored_nopair": "Bare prominence peak",
                   "fsm": "Four-state FSM",
                   "fixed": "Fixed threshold"}
    df_p["detector"] = df_p["method"].map(rename_map)
    # ML baselines + peak-anchored (from phase2)
    df_ml = pd.read_csv(T / "phase2_per_trial.csv")
    # CNN
    cnn_path = T / "temporal_cnn_per_trial.csv"
    df_cnn = pd.read_csv(cnn_path) if cnn_path.exists() else pd.DataFrame()

    # Combine into uniform schema: (method, trial, event, tol_ms, f1)
    parts = []
    for d, label in [("Peak-anchored", "Peak-anchored"),
                       ("Bare prominence peak", "Bare prominence peak"),
                       ("Four-state FSM", "Four-state FSM"),
                       ("Fixed threshold", "Fixed threshold")]:
        sub = df_p[df_p["detector"] == d]
        # average across both sides per trial
        agg = (sub.groupby(["trial", "event", "tol_ms"])["f1"]
                  .mean().reset_index())
        agg["method"] = label
        parts.append(agg[["method", "trial", "event", "tol_ms", "f1"]])
    if not df_ml.empty:
        for m, label in [("hgb", "HGB"), ("mlp", "MLP")]:
            sub = df_ml[df_ml["model"] == m]
            if sub.empty: continue
            agg = sub[["trial", "event", "tol_ms", "f1"]].copy()
            agg["method"] = label
            parts.append(agg[["method", "trial", "event", "tol_ms", "f1"]])
    if not df_cnn.empty:
        agg = df_cnn[["trial", "event", "tol_ms", "f1"]].copy()
        agg["method"] = "Temporal CNN"
        parts.append(agg[["method", "trial", "event", "tol_ms", "f1"]])
    combined = pd.concat(parts, ignore_index=True)

    # Wilcoxon paired tests at +/-150 ms
    methods_in_order = combined["method"].unique().tolist()
    rows = []
    for ev in ("HS", "TO"):
        ev_sub = combined[(combined["event"] == ev) & (combined["tol_ms"] == 150)]
        for i, m1 in enumerate(methods_in_order):
            for m2 in methods_in_order[i+1:]:
                p1 = ev_sub[ev_sub["method"] == m1].set_index("trial")["f1"]
                p2 = ev_sub[ev_sub["method"] == m2].set_index("trial")["f1"]
                common = p1.index.intersection(p2.index)
                if len(common) < 5: continue
                a = p1.loc[common].values
                b = p2.loc[common].values
                diff = a - b
                if np.all(diff == 0):
                    p_val = 1.0; stat = 0.0
                else:
                    stat, p_val = wilcoxon(a, b, zero_method="wilcox",
                                            alternative="two-sided")
                rows.append({
                    "event": ev,
                    "tol_ms": 150,
                    "method_A": m1,
                    "method_B": m2,
                    "n_trials": int(len(common)),
                    "median_F1_A": float(np.median(a)),
                    "median_F1_B": float(np.median(b)),
                    "median_diff": float(np.median(diff)),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(p_val),
                    "significant_005": bool(p_val < 0.05),
                    "significant_001": bool(p_val < 0.01),
                })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(T / "table_wilcoxon_significance.csv", index=False)
    print()
    print("  saved table_wilcoxon_significance.csv")
    print()
    print("=== Wilcoxon signed-rank tests between methods (Pacini, n=27 trials, +/-150 ms) ===")
    for ev in ("HS", "TO"):
        sub = df_out[df_out["event"] == ev]
        print(f"\n  Event = {ev}:")
        for _, r in sub.iterrows():
            sig = "***" if r["p_value"] < 0.001 else ("**" if r["p_value"] < 0.01
                   else ("*" if r["p_value"] < 0.05 else "n.s."))
            print(f"   {r['method_A']:<25s} vs {r['method_B']:<25s}  "
                  f"median dF1={r['median_diff']:+.3f}  "
                  f"p={r['p_value']:.4f}  {sig}")


def main():
    build_table6_final()
    wilcoxon_significance()


if __name__ == "__main__":
    main()
