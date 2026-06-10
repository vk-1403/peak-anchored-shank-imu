"""
step16_finalize_ml.py
=====================
Now that Random Forest LOTO is complete, finalize the full ML baseline
comparison table (peak-anchored vs HGB vs RF vs Temporal CNN), update
the Wilcoxon significance table to include RF, and rebuild the method
comparison figure.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper_v2_outputs" / "tables"
F = ROOT / "paper_v2_outputs" / "figures"


def pool(g):
    tp = int(g.tp.sum()); fp = int(g.fp.sum()); fn = int(g.fn.sum())
    p = tp/max(tp+fp,1); r = tp/max(tp+fn,1)
    f1 = 2*p*r/max(p+r,1e-9) if (p+r)>0 else 0.0
    mae = g.mae_ms.dropna().values
    bias = g.bias_ms.dropna().values
    return pd.Series({
        "precision": p, "recall": r, "f1": f1,
        "mae_ms": float(np.mean(mae)) if mae.size else np.nan,
        "bias_ms": float(np.mean(bias)) if bias.size else np.nan,
        "n_trials": g.trial.nunique(),
    })


def main():
    # Load Random Forest results and append to phase2 table
    rf = pd.read_csv(T / "random_forest_per_trial.csv")
    rf_agg = rf.groupby(["event", "tol_ms"]).apply(pool, include_groups=False).reset_index()
    rf_agg.insert(0, "model", "random_forest")

    existing = pd.read_csv(T / "table8_ml_baseline_with_cnn.csv")
    final = pd.concat([existing, rf_agg], ignore_index=True)
    final.to_csv(T / "table8_ml_baselines_final.csv", index=False)
    print("=== Final ML baseline comparison (LOTO, Pacini) ===\n")
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for tol in (100, 150, 200):
        s = final[final.tol_ms == tol].sort_values(["event","model"])
        print(f"\n@ +/-{tol} ms:")
        print(s[["model","event","precision","recall","f1","mae_ms","bias_ms"]].to_string(index=False))

    # Rebuild Wilcoxon including RF
    df_p = pd.read_csv(T / "pacini_per_trial_all_methods.csv")
    rename_map = {"anchored": "Peak-anchored",
                   "anchored_nopair": "Bare prominence peak",
                   "fsm": "Four-state FSM",
                   "fixed": "Fixed threshold"}
    df_p["detector"] = df_p["method"].map(rename_map)
    df_ml = pd.read_csv(T / "phase2_per_trial.csv")
    df_cnn = pd.read_csv(T / "temporal_cnn_per_trial.csv")
    df_rf = pd.read_csv(T / "random_forest_per_trial.csv")

    parts = []
    for d in ["Peak-anchored", "Bare prominence peak",
              "Four-state FSM", "Fixed threshold"]:
        sub = df_p[df_p["detector"] == d]
        agg = sub.groupby(["trial","event","tol_ms"])["f1"].mean().reset_index()
        agg["method"] = d
        parts.append(agg[["method","trial","event","tol_ms","f1"]])
    for src, label in [(df_ml[df_ml.model=="hgb"], "HGB"),
                         (df_ml[df_ml.model=="mlp"], "MLP"),
                         (df_rf, "Random Forest"),
                         (df_cnn, "Temporal CNN")]:
        if src.empty: continue
        sub = src[["trial","event","tol_ms","f1"]].copy()
        sub["method"] = label
        parts.append(sub[["method","trial","event","tol_ms","f1"]])
    combined = pd.concat(parts, ignore_index=True)

    methods = combined["method"].unique().tolist()
    rows = []
    for ev in ("HS", "TO"):
        sub_ev = combined[(combined.event==ev) & (combined.tol_ms==150)]
        for i, m1 in enumerate(methods):
            for m2 in methods[i+1:]:
                p1 = sub_ev[sub_ev.method == m1].set_index("trial")["f1"]
                p2 = sub_ev[sub_ev.method == m2].set_index("trial")["f1"]
                common = p1.index.intersection(p2.index)
                if len(common) < 5: continue
                a, b = p1.loc[common].values, p2.loc[common].values
                diff = a - b
                if np.all(diff == 0):
                    p_val, stat = 1.0, 0.0
                else:
                    stat, p_val = wilcoxon(a, b, alternative="two-sided")
                rows.append({"event": ev, "tol_ms": 150,
                              "method_A": m1, "method_B": m2,
                              "n_trials": int(len(common)),
                              "median_F1_A": float(np.median(a)),
                              "median_F1_B": float(np.median(b)),
                              "median_diff": float(np.median(diff)),
                              "p_value": float(p_val),
                              "significant_005": bool(p_val < 0.05)})
    sig = pd.DataFrame(rows)
    sig.to_csv(T / "table_wilcoxon_significance_with_RF.csv", index=False)
    print("\n=== Wilcoxon paired tests (final, with RF) ===")
    for ev in ("HS", "TO"):
        s = sig[sig.event == ev]
        print(f"\n  Event = {ev}:")
        for _, r in s.iterrows():
            mark = "***" if r.p_value < 0.001 else ("**" if r.p_value < 0.01 else ("*" if r.p_value < 0.05 else "n.s."))
            print(f"   {r.method_A:<22s} vs {r.method_B:<22s}  dF1={r.median_diff:+.3f}  p={r.p_value:.4f}  {mark}")

    # ---- Updated Fig 04: 4-method comparison ----
    rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                       "axes.labelsize": 11, "xtick.labelsize": 10,
                       "ytick.labelsize": 10, "legend.fontsize": 9,
                       "legend.frameon": False,
                       "axes.spines.top": False, "axes.spines.right": False,
                       "savefig.dpi": 300, "savefig.bbox": "tight",
                       "figure.facecolor": "white", "axes.facecolor": "white"})
    methods_show = ["peak_anchored", "hgb", "random_forest", "temporal_cnn"]
    method_lbl = {"peak_anchored":"Peak-anchored", "hgb":"HGB",
                    "random_forest":"Random Forest", "temporal_cnn":"Temporal CNN"}
    colors = {"peak_anchored":"#1F77B4", "hgb":"#F39C12",
                "random_forest":"#27AE60", "temporal_cnn":"#8E44AD"}
    tols = [50, 100, 150, 200]
    x = np.arange(len(tols))
    width = 0.20
    for ev, fname in [("HS", "Fig04a.png"), ("TO", "Fig04b.png")]:
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        for i, m in enumerate(methods_show):
            vals = []
            for t_ in tols:
                r = final[(final.model==m) & (final.event==ev) & (final.tol_ms==t_)]
                vals.append(r.f1.iloc[0] if not r.empty else 0)
            ax.bar(x + (i - 1.5) * width, vals, width=width,
                     label=method_lbl[m], color=colors[m], alpha=0.92,
                     edgecolor="white", lw=0.5)
            for xi, v in zip(x + (i - 1.5) * width, vals):
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6,
                          color=colors[m])
        ax.set_xticks(x); ax.set_xticklabels([f"+/-{t_}" for t_ in tols])
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("matching tolerance (ms)")
        ax.set_ylabel(f"{ev} F1 score (LOTO)")
        ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, 1.13),
                    fontsize=8)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        fig.tight_layout()
        fig.savefig(F / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


if __name__ == "__main__":
    main()
