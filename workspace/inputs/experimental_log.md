# Experimental log: EBM + derived SBR indices for predicting the DaTSCAN visual read

Ground truth for every number in `final/paper.tex`. Sources: `results/*.csv`, `results/analysis_log.json`,
plus the independent validation run of 2026-12-02 (section 7).

## 1. Setup

- Data: `DATSCAN.csv`, 2,069 rows x 7 columns, no missing values. 1 exact duplicate row removed -> n = 2,068.
  Label `DATSCAN_VISINTRP`: 1,537 abnormal (74.3%), 531 normal (25.7%). No identical feature vectors with
  conflicting labels. One PUTAMEN_L value = -0.01 (kept as measurement noise). No subject identifiers are
  available, so repeated scans of the same person cannot be identified.
- Inputs: 6 regional SBRs (CAUDATE_R/L, PUTAMEN_R/L, PUTAMEN_R/L_ANT). Derived (row-wise, no fitted
  parameters, eps = 1e-3 guards division): PUT_MIN, CAU_MIN, PUT_MEAN, CAU_MEAN, PC_RATIO_MIN, PUT_AI, CAU_AI,
  ANT_RATIO_MIN. 14 features in total.
- Models: LR, LDA, GNB, kNN, SVM-RBF, DT, RF (500 trees), XGBoost (300 trees), LightGBM (300 trees), MLP,
  EBM (InterpretML, default settings, interactions in {0, 10}). Each with raw (6) and derived (14) features
  = 22 configurations. Scaling (StandardScaler) inside pipelines for LR, LDA, kNN, SVM, MLP.
- Grids: LR C in {0.01, 0.1, 1, 10, 100}; kNN k in {5, 11, 21, 31} x weights {uniform, distance};
  SVM C in {0.1, 1, 10, 100} x gamma {scale, 0.01, 0.1}; DT max_depth {3, 5, 7, None} x min_samples_leaf {1, 5, 20};
  RF max_features {1, 2, sqrt} x min_samples_leaf {1, 5}; XGBoost max_depth {2, 4, 6} x lr {0.03, 0.1};
  LightGBM num_leaves {4, 15, 31} x lr {0.03, 0.1}; MLP hidden {(16), (32,16), (64,32)} x alpha {1e-4, 1e-2}
  (early stopping); EBM interactions {0, 10}; LDA and GNB no tuning.
- Nested CV: outer 5 x repeated stratified 10-fold (50 folds, seed 42); inner stratified 3-fold grid search
  on ROC-AUC. Threshold 0.5 for threshold-dependent metrics.
- Hold-out: stratified 80/20 split (seed 42): 1,654 train / 414 test (308 abnormal, 106 normal). Inner 5-fold
  grid search on the training part. 2,000 stratified bootstrap resamples of the test set (percentile 95% CI).
  DeLong test (AUC) and exact McNemar test (errors at 0.5) vs EBM-derived. NOTE: the hold-out rows are also
  part of the CV benchmark data, and the feature set of the reference model was chosen with knowledge of the
  CV results; the hold-out is therefore a complementary internal validation, not an independent one.
- Statistics: Nadeau-Bengio corrected resampled t-test (n_test/n_train = 1/9, df = 49), EBM-derived vs each
  of the other 21 configurations, Holm correction per metric over 21 tests. Friedman test over 22 configs x
  50 folds; mean ranks (1 = best). Nemenyi critical difference (alpha = 0.05, k = 22, N = 50) = 4.67 (computed
  in the validation run).
- Software (original run): Python 3.14, scikit-learn 1.9.1, interpret-core 0.7.8, xgboost, lightgbm 4.7.0.
  Timing measured on a single core per fold, 8 folds in parallel.

## 2. Cohort and univariate statistics

Class means (normal / abnormal): CAUDATE_R 2.973 / 2.019; CAUDATE_L 2.983 / 2.006; PUTAMEN_R 2.164 / 0.913;
PUTAMEN_L 2.176 / 0.872; PUTAMEN_R_ANT 2.632 / 1.413; PUTAMEN_L_ANT 2.610 / 1.351.
Class SD (normal / abnormal): CAUDATE_R 0.651 / 0.667; CAUDATE_L 0.648 / 0.654; PUTAMEN_R 0.570 / 0.446;
PUTAMEN_L 0.556 / 0.405; PUTAMEN_R_ANT 0.608 / 0.548; PUTAMEN_L_ANT 0.591 / 0.502.
All six raw SBRs differ between classes (Mann-Whitney p < 1e-129).
Medians (normal / abnormal): PC_RATIO_MIN 0.684 / 0.373; PUT_MIN 2.00 / 0.67; PUT_AI 9.4 / 31.7 %;
CAU_AI 6.6 / 16.7 %; ANT_RATIO_MIN 0.787 / 0.576.

Univariate AUC (direction-corrected; asymmetry indices: higher = abnormal):
PUT_MIN 0.981, PC_RATIO_MIN 0.975, PUT_MEAN 0.974, PUTAMEN_L 0.969, PUTAMEN_R 0.958, ANT_RATIO_MIN 0.951,
PUTAMEN_L_ANT 0.949, PUTAMEN_R_ANT 0.935, CAU_MIN 0.890, CAU_MEAN 0.869, CAUDATE_L 0.864, CAUDATE_R 0.853,
PUT_AI 0.815, CAU_AI 0.766.

Region counts: CAU_AI > 30%: 295 scans, 99.7% abnormal; CAU_AI > 40%: 107 scans, 100% abnormal.
PC_RATIO_MIN < 0.45: 1,211 scans, 99.5% abnormal; PC_RATIO_MIN > 0.6: 483 scans, 11.6% abnormal.
PUT_MIN < 1.0: 1,316 scans, 99.8% abnormal.

## 3. Nested CV (mean +- SD over 50 folds)

| Feat | Model | AUC | PR-AUC | ACC | BACC | F1 | MCC | Sens | Spec | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| der | SVM-RBF | 0.9859 +- 0.0062 | 0.9956 | 0.9469 | 0.9364 +- 0.0171 | 0.9640 | 0.8634 +- 0.0351 | 0.9580 | 0.9148 | 0.0387 |
| der | LDA | 0.9858 +- 0.0059 | 0.9955 | 0.9461 | 0.9291 +- 0.0161 | 0.9638 | 0.8592 +- 0.0328 | 0.9641 | 0.8941 | 0.0433 |
| der | LR | 0.9856 +- 0.0060 | 0.9954 | 0.9483 | 0.9340 +- 0.0167 | 0.9651 | 0.8655 +- 0.0341 | 0.9633 | 0.9047 | 0.0395 |
| der | EBM | 0.9848 +- 0.0060 | 0.9952 | 0.9473 | 0.9394 +- 0.0172 | 0.9642 | 0.8653 +- 0.0350 | 0.9556 | 0.9231 | 0.0402 |
| der | RF | 0.9847 +- 0.0059 | 0.9950 | 0.9461 | 0.9371 +- 0.0178 | 0.9634 | 0.8621 +- 0.0367 | 0.9556 | 0.9186 | 0.0403 |
| der | MLP | 0.9841 +- 0.0067 | 0.9947 | 0.9455 | 0.9409 +- 0.0187 | 0.9627 | 0.8628 +- 0.0381 | 0.9503 | 0.9315 | 0.0458 |
| der | XGBoost | 0.9841 +- 0.0057 | 0.9950 | 0.9458 | 0.9387 +- 0.0169 | 0.9632 | 0.8621 +- 0.0341 | 0.9534 | 0.9239 | 0.0415 |
| der | kNN | 0.9838 +- 0.0067 | 0.9946 | 0.9474 | 0.9445 +- 0.0165 | 0.9640 | 0.8678 +- 0.0363 | 0.9504 | 0.9386 | 0.0405 |
| der | LightGBM | 0.9835 +- 0.0058 | 0.9948 | 0.9437 | 0.9365 +- 0.0175 | 0.9617 | 0.8571 +- 0.0366 | 0.9513 | 0.9216 | 0.0426 |
| der | GNB | 0.9800 +- 0.0086 | 0.9937 | 0.9365 | 0.9306 +- 0.0177 | 0.9565 | 0.8405 +- 0.0402 | 0.9426 | 0.9186 | 0.0597 |
| der | DT | 0.9749 +- 0.0104 | 0.9879 | 0.9415 | 0.9331 +- 0.0209 | 0.9602 | 0.8512 +- 0.0421 | 0.9503 | 0.9159 | 0.0452 |
| raw | SVM-RBF | 0.9841 +- 0.0064 | 0.9950 | 0.9474 | 0.9370 +- 0.0157 | 0.9643 | 0.8648 +- 0.0315 | 0.9584 | 0.9156 | 0.0396 |
| raw | EBM | 0.9838 +- 0.0064 | 0.9947 | 0.9474 | 0.9399 +- 0.0153 | 0.9642 | 0.8659 +- 0.0342 | 0.9552 | 0.9246 | 0.0406 |
| raw | RF | 0.9828 +- 0.0086 | 0.9931 | 0.9464 | 0.9358 +- 0.0172 | 0.9637 | 0.8623 +- 0.0363 | 0.9576 | 0.9141 | 0.0401 |
| raw | kNN | 0.9827 +- 0.0077 | 0.9937 | 0.9480 | 0.9454 +- 0.0169 | 0.9644 | 0.8694 +- 0.0365 | 0.9507 | 0.9401 | 0.0401 |
| raw | LDA | 0.9813 +- 0.0075 | 0.9940 | 0.9364 | 0.9122 +- 0.0240 | 0.9574 | 0.8326 +- 0.0438 | 0.9619 | 0.8625 | 0.0496 |
| raw | LR | 0.9813 +- 0.0073 | 0.9940 | 0.9385 | 0.9161 +- 0.0231 | 0.9588 | 0.8385 +- 0.0430 | 0.9621 | 0.8700 | 0.0460 |
| raw | LightGBM | 0.9810 +- 0.0085 | 0.9931 | 0.9453 | 0.9375 +- 0.0166 | 0.9628 | 0.8606 +- 0.0370 | 0.9534 | 0.9216 | 0.0425 |
| raw | XGBoost | 0.9810 +- 0.0082 | 0.9933 | 0.9436 | 0.9346 +- 0.0161 | 0.9617 | 0.8561 +- 0.0363 | 0.9531 | 0.9160 | 0.0430 |
| raw | MLP | 0.9807 +- 0.0116 | 0.9933 | 0.9412 | 0.9274 +- 0.0218 | 0.9602 | 0.8488 +- 0.0424 | 0.9558 | 0.8990 | 0.0493 |
| raw | DT | 0.9709 +- 0.0112 | 0.9855 | 0.9372 | 0.9247 +- 0.0193 | 0.9574 | 0.8395 +- 0.0367 | 0.9504 | 0.8990 | 0.0478 |
| raw | GNB | 0.9569 +- 0.0148 | 0.9848 | 0.9002 | 0.8897 +- 0.0248 | 0.9313 | 0.7523 +- 0.0475 | 0.9113 | 0.8681 | 0.0896 |

Range of mean AUC: 0.9569-0.9859; 19/22 configurations have mean AUC >= 0.980.

Gain from derived features (derived minus raw, mean CV): AUC: GNB +0.0231, LDA +0.0045, LR +0.0044, DT +0.0040,
MLP +0.0034, XGBoost +0.0032, LightGBM +0.0025, RF +0.0020, SVM +0.0018, kNN +0.0012, EBM +0.0010.
BACC: GNB +0.0409, LR +0.0179, LDA +0.0169, MLP +0.0135, DT +0.0084, XGBoost +0.0041, RF +0.0013,
SVM -0.0005, EBM -0.0006, kNN -0.0009, LightGBM -0.0010. MCC: GNB +0.0882, LR +0.0271, LDA +0.0266, MLP +0.0140,
DT +0.0117, others within +-0.006.

Hyper-parameter selection: EBM-raw interactions = 10 in 50/50 folds; EBM-derived interactions = 0 in 27/50 and
10 in 23/50. Most frequent other selections: see HANDOFF section 4.2 (e.g. XGBoost-derived depth 2, lr 0.03 in
46/50; LightGBM-derived 4 leaves, lr 0.03 in 47/50; LR C = 1).

Median seconds per outer fold incl. inner grid (raw / derived): EBM 243.0 / 186.3; RF 30.7 / 31.8; XGBoost 4.9 / 8.1;
SVM 5.5 / 6.3; LightGBM 3.4 / 5.4; MLP 4.2 / 3.4; kNN 0.54 / 0.80; DT 0.42 / 0.64; LR 0.29 / 0.32; LDA 0.03 / 0.03;
GNB 0.03 / 0.03.

## 4. Statistical comparisons (CV)

Nadeau-Bengio, EBM-derived minus other (p raw / p Holm). Holm-significant (p_H < 0.05) only:
- DT-derived: dAUC +0.0098 (p 0.0008 / 0.0153)
- DT-raw: dAUC +0.0138 (0.0001 / 0.0014)
- GNB-raw: dAUC +0.0279, dBACC +0.0497, dMCC +0.1131 (all p_H < 0.001)
- LDA-raw: dBACC +0.0272 (0.0001 / 0.0023)
- LR-raw: dBACC +0.0233 (0.0002 / 0.0039)
No configuration is significantly better than EBM-derived on any metric. Notable non-significant: SVM-derived
dAUC -0.0012 (p_H 1.0); LDA-derived -0.0010 (1.0); LR-derived -0.0009 (1.0); GNB-derived dAUC +0.0047
(p 0.024 / 0.44); EBM-raw dAUC +0.0010 (p_H 1.0). Full table: `results/cv_tests_vs_ebm.csv`.

Friedman (AUC): chi2 = 452.7, df = 21, p ~ 1e-82. Friedman (BACC): chi2 = 404.4, p ~ 1e-72.
Mean AUC ranks: SVM-der 5.4, LDA-der 6.1, LR-der 6.5, EBM-der 8.0 (8.05 in log), RF-der 8.2, MLP-der 8.9,
EBM-raw 9.1, SVM-raw 9.3, XGB-der 9.8, kNN-der 10.1, RF-raw 10.1, kNN-raw 10.8, LGBM-der 10.9, MLP-raw 11.5,
LGBM-raw 13.4, LDA-raw 13.4, LR-raw 13.7, XGB-raw 13.7, GNB-der 14.8, DT-der 17.8, DT-raw 19.8, GNB-raw 21.7.
Mean BACC ranks: kNN-raw 5.8, kNN-der 6.3, MLP-der 7.7, EBM-raw 7.9, EBM-der 8.6, ...; LR-raw 17.7, LDA-raw 18.7,
GNB-raw 21.5. Nemenyi CD = 4.67: EBM-der lies within CD of every config ranked above it (max gap 2.6 to SVM-der).
Note: 39/50 folds contain exact AUC ties between configurations; ranks shift by <= 0.03 depending on float
parsing, so ranks are reported to one decimal.

## 5. Hold-out test (n = 414)

| Feat | Model | AUC [95% CI] | BACC [95% CI] | ACC | MCC | Sens | Spec | Brier | DeLong p | McNemar p (b/c) |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | LR | 0.983 [0.972-0.992] | 0.910 [0.873-0.943] | 0.935 | 0.827 | 0.961 | 0.858 | 0.0451 | 0.297 | 0.021 (9/1) |
| raw | LDA | 0.981 [0.971-0.991] | 0.907 [0.869-0.941] | 0.935 | 0.827 | 0.964 | 0.849 | 0.0492 | 0.138 | 0.021 (9/1) |
| raw | GNB | 0.946 [0.923-0.965] | 0.868 [0.827-0.906] | 0.882 | 0.706 | 0.896 | 0.840 | 0.1037 | <0.001 | <0.001 (32/2) |
| raw | kNN | 0.984 [0.974-0.993] | 0.951 [0.922-0.976] | 0.959 | 0.893 | 0.968 | 0.934 | 0.0371 | 0.428 | 0.500 (0/2) |
| raw | SVM-RBF | 0.986 [0.976-0.993] | 0.935 [0.903-0.964] | 0.949 | 0.867 | 0.964 | 0.906 | 0.0383 | 0.914 | 0.688 |
| raw | DT | 0.963 [0.940-0.983] | 0.935 [0.905-0.962] | 0.940 | 0.847 | 0.945 | 0.925 | 0.0488 | 0.013 | 0.070 |
| raw | RF | 0.984 [0.973-0.992] | 0.941 [0.910-0.968] | 0.954 | 0.880 | 0.968 | 0.915 | 0.0394 | 0.328 | 1.000 |
| raw | XGBoost | 0.984 [0.974-0.993] | 0.940 [0.908-0.968] | 0.952 | 0.874 | 0.964 | 0.915 | 0.0402 | 0.425 | 1.000 |
| raw | LightGBM | 0.985 [0.976-0.994] | 0.944 [0.914-0.971] | 0.954 | 0.881 | 0.964 | 0.925 | 0.0382 | 0.810 | 1.000 |
| raw | MLP | 0.981 [0.969-0.991] | 0.916 [0.880-0.949] | 0.940 | 0.840 | 0.964 | 0.868 | 0.0473 | 0.111 | 0.070 |
| raw | EBM | 0.987 [0.978-0.994] | 0.941 [0.910-0.968] | 0.954 | 0.880 | 0.968 | 0.915 | 0.0372 | 0.604 | 1.000 |
| der | LR | 0.988 [0.980-0.995] | 0.938 [0.907-0.967] | 0.954 | 0.879 | 0.971 | 0.906 | 0.0354 | 0.136 | 1.000 |
| der | LDA | 0.987 [0.978-0.994] | 0.937 [0.905-0.965] | 0.952 | 0.873 | 0.968 | 0.906 | 0.0419 | 0.458 | 1.000 |
| der | GNB | 0.979 [0.967-0.990] | 0.930 [0.899-0.959] | 0.942 | 0.850 | 0.955 | 0.906 | 0.0558 | 0.010 | 0.125 |
| der | kNN | 0.982 [0.970-0.992] | 0.948 [0.919-0.973] | 0.954 | 0.882 | 0.961 | 0.934 | 0.0387 | 0.064 | 1.000 |
| der | SVM-RBF | 0.986 [0.978-0.994] | 0.937 [0.905-0.965] | 0.952 | 0.873 | 0.968 | 0.906 | 0.0380 | 0.504 | 1.000 |
| der | DT | 0.983 [0.972-0.992] | 0.921 [0.886-0.952] | 0.942 | 0.847 | 0.964 | 0.877 | 0.0434 | 0.117 | 0.125 |
| der | RF | 0.985 [0.975-0.993] | 0.946 [0.918-0.973] | 0.957 | 0.887 | 0.968 | 0.925 | 0.0379 | 0.410 | 1.000 |
| der | XGBoost | 0.989 [0.981-0.995] | 0.938 [0.908-0.965] | 0.949 | 0.868 | 0.961 | 0.915 | 0.0354 | 0.043 | 0.500 |
| der | LightGBM | 0.989 [0.982-0.995] | 0.949 [0.921-0.974] | 0.957 | 0.888 | 0.964 | 0.934 | 0.0351 | 0.029 | 1.000 |
| der | MLP | 0.983 [0.971-0.992] | 0.941 [0.911-0.968] | 0.949 | 0.869 | 0.958 | 0.925 | 0.0488 | 0.078 | 0.625 |
| der | EBM | 0.986 [0.977-0.993] | 0.941 [0.911-0.968] | 0.954 | 0.880 | 0.968 | 0.915 | 0.0377 | - | - |

EBM-derived confusion matrix: TN 97, FP 9, FN 10, TP 298. Selected params: interactions = 0 (14 additive terms).
Holm over the 21 DeLong tests: only raw GNB remains significant (LightGBM-der 0.029 and XGBoost-der 0.043 do not).
Holm over the 21 McNemar tests: only raw GNB remains significant (raw LR / raw LDA p = 0.021 do not).

## 6. EBM interpretation (hold-out model)

Mean |logit contribution|: PC_RATIO_MIN 1.140, CAU_AI 0.500, PUT_MIN 0.496, PUT_AI 0.432, PUTAMEN_L 0.429,
ANT_RATIO_MIN 0.366, PUT_MEAN 0.311, PUTAMEN_L_ANT 0.268, PUTAMEN_R 0.225, PUTAMEN_R_ANT 0.182, CAUDATE_R 0.135,
CAU_MIN 0.108, CAU_MEAN 0.101, CAUDATE_L 0.044.
Shape functions: PC_RATIO_MIN monotone decreasing, about +1.4 logit at low ratios to about -2.3 at ratio > 0.7,
steepest around 0.4-0.5. PUT_MIN decreasing with a sharp step near SBR 1.0 (+0.6 at 0 to about -1.2 at 3.5).
CAU_AI increasing, about -0.7 at 0% to a jump at ~30% (to ~+1.5) and ~+2.0 above ~43%; wide CI in the sparse
high-asymmetry region.
Calibration (fig_roc_calibration): all top models close to the diagonal; LDA-derived the least calibrated.

## 7. Independent validation (2026-12-02, Python 3.12, scikit-learn 1.8.0, interpret-core 0.7.8)

- All summary files re-derived from the 1,100 fold rows: cv_summary, Nadeau-Bengio t-tests and Holm (cross-checked
  with statsmodels), univariate AUCs, confusion matrix vs Sens/Spec: all identical.
- Friedman chi2 452.67 (vs 452.67 logged); mean ranks within 0.03 (tie handling).
- Hold-out EBM-derived refit (interactions = 0): AUC 0.98597 (identical), term importances identical to 2e-9.
- Re-run of analyze.py hold-out models and of CV folds: see `final/validation_report.md`.
