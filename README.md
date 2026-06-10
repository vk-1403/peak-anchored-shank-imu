# Peak-Anchored Shank-IMU Gait Event Detection

Reference Python implementation for the paper:

> **An Interpretable Peak-Anchored Pipeline for Shank-IMU Gait Event Detection: Uncertainty Quantification and Cross-Dataset Benchmarking**
> Vidyapati Kumar, Dilip Kumar Pratihar, Md. Jalil Piran
> *Journal of Biomechanics* (under review), 2026.

## What this pipeline does

An interpretable, training-free gait event detector for shank-mounted inertial sensors. The detector combines:

- An adaptive prominence rule based on the local interquartile range of the gyroscope signal
- Mid-swing peak anchoring
- A stateless per-cycle pairing rule that recovers heel-strike and toe-off events with no minimum-dwell-time parameter
- A closed-form Cramer-Rao bound on per-event timing uncertainty

The detector is benchmarked against three rule-based baselines (fixed threshold, four-state finite-state machine, bare prominence peak) and three learning-based baselines (histogram-based gradient boosting, random forest, multi-scale temporal CNN) under leave-one-trial-out cross-validation, paired Wilcoxon signed-rank testing, and bootstrap confidence intervals. A zero-shot transfer to an independent biomechanics dataset confirms portability without retuning.

## Repository structure

```
imu-gait-detection/
  src/                        Canonical Python modules
    gait_event_detection.py   Peak-anchored detector + 3 rule-based baselines
    load_pacini.py            Pacini Panebianco dataset loader (.mat -> CSV)
    harmonize_camargo.py      Camargo dataset decoder + harmoniser
    uncertainty_analytical.py Closed-form Cramer-Rao bound per event
    uncertainty_bootstrap.py  Bootstrap confidence intervals per event
    phase2_ml_baseline.py     HGB + MLP feature-window ML baselines
    run_evaluation_real.py    LOTO evaluation on Pacini
    run_evaluation_camargo.py Zero-shot evaluation on Camargo
    run_ablation.py           Hyperparameter ablation sweeps
    calibration.py            Self-consistency calibration check

  scripts/                    Reproduction scripts
    step1_run_detectors.py        Run all 4 detectors on Pacini
    step2_build_tables.py         Build paper tables 5, 6, 7 from CSVs
    step3_build_figures.py        Build Figure 5 (uncertainty) panels
    step4_full_ablation.py        Full 4-axis ablation sweep
    step5_aggregate_ablation.py   Aggregate ablation CSV
    step6_ablation_figures.py     Render ablation figures
    step7_fixB_subsample_strict.py Sub-sample refinement + strict matching
    step8_temporal_cnn_baseline.py Temporal CNN baseline (LOTO)
    step9_cnn_figure.py           Render CNN baseline figure
    step10_q1_figures.py          Q1 publication figures
    step11_final_figures.py       Final polish on figures
    step12_more_figures.py        Extra ablation figures
    step13_subfigures.py          Split combined figures into subpanels
    step14_table6_and_wilcoxon.py Build Table 6 + Wilcoxon table
    step15_random_forest.py       Random Forest baseline (LOTO)
    step16_finalize_ml.py         Combine all ML baselines into Table 8
    step17_fix_blandaltman.py     Rebuild Bland-Altman figures
    build_all_tables.py           Aggregate every CSV into paper tables
    make_figure1.py               Workflow diagram (Figure 1)
    make_figure2_panels.py        Pipeline demonstration (Figure 2 a-d)
    make_figure3_panels.py        Validation (Figure 3 a-f)
    make_figure4_panels.py        Ablation (Figure 4 a-d)

  results/                    Outputs reproduced from the paper
    tables/                   30 CSVs (one per paper table or intermediate)
    figures/                  29 PNGs (every panel of Figures 1-8)

  docs/
    reproducing_paper.md      Step-by-step reproduction guide

  requirements.txt
  LICENSE
  .gitignore
```

## Setup

```bash
git clone https://github.com/vk-1403/imu-gait-detection.git
cd imu-gait-detection
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.10 and 3.11 on Windows and Linux.

## Data

The two datasets used in the paper are publicly distributed but are not bundled in this repository because they are too large and have their own licences. Download them yourself and place them as follows.

### Pacini Panebianco dataset

- Source: Mendeley Data, CC BY 4.0
- DOI: [10.17632/92xd6g4xpk.3](https://doi.org/10.17632/92xd6g4xpk.3)
- Citation: Pacini Panebianco, G. et al. *Foot platform and inertial wearable sensor data gait* (Mendeley Data, version 3, 2020).
- Place the extracted archive at:

```
data/Foot Platform and Inertial Wearable Sensor Data Gait/
    IMU data/Walking_1.mat ... Walking_35.mat
    Synchronized Force Platform Data/Walking_Plate_1.mat ... Walking_Plate_35.mat
```

Then run `python src/load_pacini.py` to produce the per-trial CSVs under `data/pacini_real/`.

### Camargo lower-limb biomechanics dataset

- Source: Open-source release accompanying Camargo et al. 2021.
- DOI: [10.1016/j.jbiomech.2021.110320](https://doi.org/10.1016/j.jbiomech.2021.110320)
- Citation: Camargo, J., Ramanathan, A., Flanagan, W., Young, A. *Journal of Biomechanics* 119, 110320 (2021).
- Place the extracted archive at:

```
data/camargo_2021_raw/
    Part1/...AB06.zip ... AB14.zip
    Part2/Subjects_Part2_AB15-AB24.zip
    Part 3/Subjects_Part3_AB25-AB30.zip
```

Then run `python src/harmonize_camargo.py` to decode the MATLAB MCOS table format and produce harmonised per-trial CSVs under `data/camargo_2021/`. Note that subjects AB23, AB29, AB30 have unusable shank-IMU recordings in the public release and are automatically skipped, leaving 22 usable subjects across 2,990 level-ground, ramp, and stair trials.

## Reproducing the paper

A pre-computed copy of every paper table and figure is committed under `results/` so reviewers can verify the published numbers without re-running anything. To regenerate them from scratch, see `docs/reproducing_paper.md` for the full step-by-step pipeline.

In short:

```bash
# 1. Run all four detectors on Pacini (peak-anchored + 3 rule-based baselines)
python scripts/step1_run_detectors.py

# 2. Run learning baselines (HGB, MLP, Random Forest, Temporal CNN) under LOTO
python scripts/step8_temporal_cnn_baseline.py
python scripts/step15_random_forest.py

# 3. Cross-dataset zero-shot on Camargo
python src/run_evaluation_camargo.py

# 4. Per-event Cramer-Rao uncertainty
python src/uncertainty_analytical.py
python src/uncertainty_bootstrap.py

# 5. Wilcoxon paired significance
python scripts/step14_table6_and_wilcoxon.py
python scripts/step16_finalize_ml.py

# 6. Ablation studies
python scripts/step4_full_ablation.py
python scripts/step5_aggregate_ablation.py

# 7. Build all paper tables and figures
python scripts/step2_build_tables.py
python scripts/step17_fix_blandaltman.py
python scripts/make_figure1.py
python scripts/make_figure2_panels.py
python scripts/make_figure3_panels.py
python scripts/make_figure4_panels.py
```

## Highlights of the empirical results

On the Pacini Panebianco dataset (27 trials, 826 force-plate-validated events) the peak-anchored detector reaches 88 and 86 percent recall for heel-strike and toe-off at the field-study tolerance of plus or minus 200 ms (F1 = 0.72, 0.69). Paired Wilcoxon signed-rank tests confirm that the differences between the peak-anchored detector and each of the three rule-based baselines are statistically significant at p less than 0.001 for every event-baseline pair, and that the peak-anchored detector is statistically indistinguishable from gradient boosting and random forest under leave-one-trial-out cross-validation. A zero-shot transfer to the Camargo dataset (22 subjects, 2,990 level-ground, ramp, and stair trials) confirms portability without retuning. The median per-event Cramer-Rao timing uncertainty across all 26,760 detected events stays below 3 ms, more than an order of magnitude smaller than the residual modality-bound timing offset.

## Citation

If you use this code, please cite the paper and both datasets.

```bibtex
@article{Kumar2026PeakAnchored,
  title   = {An Interpretable Peak-Anchored Pipeline for Shank-IMU Gait Event Detection: Uncertainty Quantification and Cross-Dataset Benchmarking},
  author  = {Kumar, Vidyapati and Pratihar, Dilip Kumar and Piran, Md. Jalil},
  journal = {Journal of Biomechanics},
  year    = {2026},
  note    = {under review}
}

@misc{PaciniDataset2020,
  title  = {Foot platform and inertial wearable sensor data gait},
  author = {Pacini Panebianco, G. and Bisi, M. C. and Stagni, R. and Fantozzi, S.},
  year   = {2020},
  howpublished = {Mendeley Data, V3},
  doi    = {10.17632/92xd6g4xpk.3}
}

@article{Camargo2021,
  title   = {A comprehensive, open-source dataset of lower limb biomechanics in multiple conditions of stairs, ramps, and level-ground ambulation and transitions},
  author  = {Camargo, J. and Ramanathan, A. and Flanagan, W. and Young, A.},
  journal = {Journal of Biomechanics},
  volume  = {119},
  pages   = {110320},
  year    = {2021},
  doi     = {10.1016/j.jbiomech.2021.110320}
}
```

## License

MIT License. See [LICENSE](LICENSE).

## Contact

Vidyapati Kumar (vidyapatikumar.me@gmail.com)
Department of Mechanical Engineering, Indian Institute of Technology Kharagpur
