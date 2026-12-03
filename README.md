# Interpretable Prediction of DaTSCAN Visual Reads with Explainable Boosting Machines

Code and results for a study that predicts the expert **visual read** of
[¹²³I]FP-CIT SPECT (DaTSCAN) scans, normal (0) or abnormal (1), from six regional
**striatal binding ratios (SBRs)**. The proposed model is an **Explainable Boosting
Machine (EBM)**, a glass-box additive model. It is benchmarked against ten widely
used classifiers under nested, repeated cross-validation.

## Study at a glance

- **Data:** 2,068 DaTSCAN scans from PPMI (1,537 abnormal, 531 normal) after removing one duplicate row.
- **Inputs:** SBRs of the right and left caudate, whole putamen and anterior putamen.
- **Feature sets:**
  - `raw`: the six SBRs.
  - `eng`: the six SBRs plus eight clinically motivated indices. These are the most-affected putamen and caudate (`PUT_MIN`, `CAU_MIN`), the bilateral means (`PUT_MEAN`, `CAU_MEAN`), the putamen-to-caudate ratio of the more affected side (`PC_RATIO_MIN`), the whole-to-anterior putamen ratio (`ANT_RATIO_MIN`) and the putamen and caudate asymmetry indices (`PUT_AI`, `CAU_AI`).
- **Models (11 × 2 feature sets = 22 configurations):** EBM, logistic regression, LDA, Gaussian naive Bayes, k-NN, RBF-SVM, decision tree, random forest, XGBoost, LightGBM and MLP.
- **Validation:** 5 × repeated stratified 10-fold nested cross-validation (50 outer folds, 3-fold inner grid search, seed 42), plus a stratified 80/20 hold-out split.
- **Statistics:** Nadeau–Bengio corrected resampled t-tests against the EBM with Holm correction, Friedman/Nemenyi tests, 2,000-sample stratified bootstrap 95% CIs, DeLong and McNemar tests on the hold-out set.

## Key results

| | AUC | Balanced accuracy | MCC |
|---|---|---|---|
| EBM (`eng`), nested CV (mean ± SD, 50 folds) | 0.985 ± 0.006 | 0.939 ± 0.017 | 0.865 ± 0.035 |
| EBM (`eng`), hold-out (n = 414, 95% CI) | 0.986 (0.977–0.993) | 0.941 | 0.880 |

- All 22 configurations reached a mean CV AUC between 0.957 and 0.986.
- After correction for multiple comparisons, no configuration was significantly better than the EBM on AUC, balanced accuracy or MCC.
- The EBM's most important term is `PC_RATIO_MIN`, followed by `CAU_AI`, `PUT_MIN` and `PUT_AI`.

## Repository structure

```
workspace/
├── code/
│   ├── run_cv.py               # Nested repeated CV benchmark (feature engineering, models, grids, metrics)
│   ├── analyze.py              # CV statistics, corrected tests, hold-out evaluation, EBM explanations, figures
│   ├── fig_architecture.py     # Draws the framework diagram
│   ├── verify_refs.py          # Checks references against Crossref/OpenAlex
│   ├── tex2pdf.py              # Lightweight LaTeX-subset to PDF renderer
│   ├── requirements_frozen.txt # Exact package versions (scikit-learn 1.9.1, interpret-core 0.7.8, XGBoost 3.4.1, LightGBM 4.7.0)
│   └── validation/             # Independent reproduction checks
│       ├── validate_stats.py         # Recomputes all reported statistics from the raw files
│       ├── repro_cv.py               # Re-fits a subset of CV folds and compares with cv_results.csv
│       ├── repro_cv_compare.csv      # Output of repro_cv.py
│       ├── cmp_holdout.py            # Compares a hold-out re-run with the original results
│       ├── holdout_results_rerun.csv # Hold-out re-run output
│       └── fix_figs.py               # Regenerates figures
└── results/
    ├── cv_results.csv          # Per-fold metrics for all 22 configurations (1,100 rows)
    ├── cv_summary.csv          # Mean and SD per configuration
    ├── cv_summary_table.txt    # Run log and formatted summary table
    ├── cv_tests_vs_ebm.csv     # Corrected t-tests, EBM (eng) vs every other configuration
    ├── holdout_results.csv     # Hold-out metrics with bootstrap CIs, DeLong and McNemar tests
    ├── ebm_importance.csv      # EBM term importances (mean |logit contribution|)
    ├── analysis_log.json       # Full statistical analysis log
    └── figures/
        ├── fig_cv_boxplots.png        # CV AUC and balanced accuracy per configuration
        ├── fig_feature_ablation.png   # Raw vs engineered features, mean CV AUC per model
        ├── fig_roc_calibration.png    # Hold-out ROC and calibration curves, EBM vs top baselines
        ├── fig_ebm_explanations.png   # EBM global importance and top shape functions
        └── fig_distributions.png      # Class-conditional distributions of PC_RATIO_MIN and CAU_AI
```

## Figures

| | |
|---|---|
| ![CV box plots](workspace/results/figures/fig_cv_boxplots.png) | ![Feature ablation](workspace/results/figures/fig_feature_ablation.png) |
| ![ROC and calibration](workspace/results/figures/fig_roc_calibration.png) | ![EBM explanations](workspace/results/figures/fig_ebm_explanations.png) |
| ![Distributions](workspace/results/figures/fig_distributions.png) | |

Metrics reported throughout: ROC-AUC, PR-AUC, accuracy, balanced accuracy, F1, sensitivity, specificity, MCC and Brier score. Abnormal is the positive class and the threshold is 0.5.

## Reproducing the results

```bash
pip install -r workspace/code/requirements_frozen.txt
cd workspace
python code/run_cv.py path/to/DATSCAN.csv results/cv_results.csv                 # nested repeated CV (about 45 min on 8 cores)
python code/analyze.py path/to/DATSCAN.csv results/cv_results.csv results eng    # statistics, hold-out, figures
```

Some validation scripts contain absolute Windows paths from the original environment. Edit them to point at your local copy of the data.

## Data availability

The input file `DATSCAN.csv` has the columns `CAUDATE_R, CAUDATE_L, PUTAMEN_R, PUTAMEN_L, PUTAMEN_R_ANT, PUTAMEN_L_ANT, DATSCAN_VISINTRP`. It is derived from the [Parkinson's Progression Markers Initiative (PPMI)](https://www.ppmi-info.org) and is **not included**, because PPMI data may not be redistributed. Qualified researchers can request access under the PPMI Data Use Agreement at <https://www.ppmi-info.org/access-data-specimens/download-data>.
