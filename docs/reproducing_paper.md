# Reproducing the paper

This document gives the exact command sequence needed to regenerate every table and figure in the paper from the two raw datasets. A pre-computed copy of every output is committed under `results/`, so reviewers who only want to verify the published numbers do not need to run anything.

## 0. Prerequisites

- Python 3.10 or 3.11
- The two raw datasets downloaded and placed as described in the main `README.md` (Pacini Panebianco under `data/Foot Platform and Inertial Wearable Sensor Data Gait/` and Camargo under `data/camargo_2021_raw/`).
- Dependencies installed: `pip install -r requirements.txt`

All commands below assume the repository root as the working directory.

## 1. Harmonise the raw data

Pacini Panebianco MAT files into per-trial CSVs:

```bash
python src/load_pacini.py
```

Output: `data/pacini_real/pacini_T01_lshank.csv`, `pacini_T01_rshank.csv`, ..., one pair per trial. Three trials in the original release have no force-platform recording and are skipped automatically.

Camargo raw archives into per-trial CSVs:

```bash
python src/harmonize_camargo.py
```

Output: `data/camargo_2021/camargo_AB06_levelground_01.csv`, etc. Subjects AB23, AB29, AB30 are automatically skipped because their shank-IMU files are unusable in the public release. Treadmill trials are skipped because they have no counterpart in the Pacini validation set. The result is 2,990 usable level-ground, ramp, and stair trials across 22 subjects.

## 2. Detector evaluations

Run all four detectors (peak-anchored plus three rule-based baselines) on Pacini:

```bash
python scripts/step1_run_detectors.py
```

Output: `results/tables/pacini_per_trial_all_methods.csv` with per-trial precision, recall, F1, MAE, and bias at every matching tolerance for every method.

Sub-sample refinement and strict 1-to-1 matching evaluation:

```bash
python scripts/step7_fixB_subsample_strict.py
```

Output: `results/tables/pacini_fixB_per_trial.csv` and `table5_fixB_main_results.csv`.

## 3. Learning baselines (LOTO)

HGB and MLP:

```bash
python src/phase2_ml_baseline.py
```

Temporal CNN (multi-scale filter banks plus small dense head):

```bash
python scripts/step8_temporal_cnn_baseline.py
```

Random Forest (lightweight, 30 trees, depth 8 for fast LOTO):

```bash
python scripts/step15_random_forest.py
```

Output: `phase2_per_trial.csv`, `temporal_cnn_per_trial.csv`, `random_forest_per_trial.csv` in `results/tables/`.

Final combined ML baselines table plus updated Wilcoxon including RF:

```bash
python scripts/step16_finalize_ml.py
```

Output: `table8_ml_baselines_final.csv` and `table_wilcoxon_significance_with_RF.csv`.

## 4. Zero-shot cross-dataset evaluation on Camargo

```bash
python src/run_evaluation_camargo.py
```

Output: `camargo_per_trial.csv`, `table9_camargo_cross_dataset.csv`, plus per-subject and per-terrain stratifications under `table7c_walking_speed_camargo.csv` and `table7d_subject_variability_camargo.csv`.

## 5. Per-event timing uncertainty (Cramer-Rao)

Closed-form analytical bound on every detected event:

```bash
python src/uncertainty_analytical.py
```

Bootstrap confidence intervals via 500-resample local-noise resampling:

```bash
python src/uncertainty_bootstrap.py
```

Output: `uncertainty_analytical.csv`, `uncertainty_bootstrap.csv`, `table10_uncertainty_summary.csv`.

## 6. Statistical significance

Paired Wilcoxon signed-rank tests between every method pair, per event type, across the 27 Pacini trials:

```bash
python scripts/step14_table6_and_wilcoxon.py
```

Output: `table6_final_4baselines.csv`, `table_wilcoxon_significance.csv`.

## 7. Ablation studies

Hyper-parameter ablation (prominence mode, per-stride pairing, mid-swing spacing, low-pass cutoff):

```bash
python scripts/step4_full_ablation.py
python scripts/step5_aggregate_ablation.py
```

Output: `table7_ablation_{prominence,pairing,spacing,lowpass}.csv`.

Extended ablation (cadence quartiles, L/R asymmetry, walking speed, per-subject variability):

```bash
python src/run_ablation.py
```

Output: `table7a_LR_asymmetry.csv`, `table7b_stride_duration_variability.csv`, `table7c_walking_speed_camargo.csv`, `table7d_subject_variability_camargo.csv`.

## 8. Build paper tables

```bash
python scripts/step2_build_tables.py
python scripts/build_all_tables.py
```

Output: aggregated CSVs ready to convert into LaTeX, under `results/tables/`.

## 9. Build paper figures

Workflow diagram (Figure 1):

```bash
python scripts/make_figure1.py
```

Pipeline demonstration (Figure 2 a-d):

```bash
python scripts/make_figure2_panels.py
```

Validation (Figure 3 a-f) plus rebuilt Bland-Altman with marginal histogram:

```bash
python scripts/make_figure3_panels.py
python scripts/step17_fix_blandaltman.py
```

Hyperparameter ablation (Figure 4 a-d):

```bash
python scripts/make_figure4_panels.py
python scripts/step6_ablation_figures.py
```

Uncertainty (Figure 5 a-d), ML baselines (Figure 6 a-b), Camargo (Figure 7 a-c), extended ablation (Figure 8 a-e):

```bash
python scripts/step3_build_figures.py
python scripts/step9_cnn_figure.py
python scripts/step10_q1_figures.py
python scripts/step11_final_figures.py
python scripts/step12_more_figures.py
python scripts/step13_subfigures.py
```

Output: all figures in `results/figures/`, named to match the paper.

## Mapping from output CSV to paper table

| Paper table | Source CSV |
|---|---|
| Table 5 (main results, 4 tolerances) | `table5_main_results_bootstrap_ci.csv` |
| Table 6 (4 baselines comparison + MAE CI) | `table6_final_4baselines.csv` |
| Table 7 (ablation of design choices) | `table7_ablation_{prominence,pairing,spacing,lowpass}.csv` |
| Table 8 (ML baselines under LOTO) | `table8_ml_baselines_final.csv` |
| Table 9 (extended ablation: cadence, L/R, speed, subject) | `table7a_*.csv`, `table7b_*.csv`, `table7c_*.csv`, `table7d_*.csv` |
| Table 10 (Camargo zero-shot) | `table9_camargo_cross_dataset.csv` |
| Table 11 (per-event Cramer-Rao uncertainty) | `table10_uncertainty_summary.csv` |
| Table 12 (paired Wilcoxon between methods) | `table_wilcoxon_significance_with_RF.csv` |

## Mapping from output PNG to paper figure

| Paper figure | Source PNG(s) |
|---|---|
| Figure 1 (workflow diagram) | `Figure1_workflow.png` |
| Figure 2 (pipeline demonstration, 4 panels) | `Figure2a_multicycle_overview.png`, `Figure2b_annotated_cycle.png`, `Figure2c_adaptive_thresholds.png`, `Figure2d_cross_modality.png` |
| Figure 3 (validation, 6 panels) | `Figure3a_bland_altman_HS.png` ... `Figure3f_benchmark_context.png` |
| Figure 4 (ablation, 4 panels) | `Figure4a_prominence.png` ... `Figure4d_filter_cutoff.png` |
| Figure 5 (Cramer-Rao uncertainty, 4 panels) | `Figure5a.png` ... `Figure5d.png` |
| Figure 6 (ML baselines, 2 panels) | `Figure6a.png`, `Figure6b.png` |
| Figure 7 (Camargo cross-dataset, 3 panels) | `Figure7a.png`, `Figure7b.png`, `Figure7c.png` |
| Figure 8 (extended ablation, 5 panels) | `Figure8a.png` ... `Figure8e.png` |

## Notes on reproducibility

- Random Forest, HGB, MLP and Temporal CNN baselines use fixed random seeds (42, 43, 44). LOTO splits are deterministic.
- Bootstrap CIs use a fixed RNG seed (`np.random.default_rng(20260601)`).
- The Cramer-Rao bound is closed-form and deterministic.
- The peak-anchored detector is fully deterministic given the input signal.

Reproducing every paper number end-to-end on a single CPU core takes approximately 2 to 3 hours, dominated by the Random Forest LOTO loop (around 90 minutes for 27 folds) and the Temporal CNN LOTO loop (around 30 minutes). The detector evaluations themselves are sub-second per trial.
