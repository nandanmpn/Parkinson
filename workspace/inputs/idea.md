## Problem Statement

Dopamine-transporter SPECT ([123I]FP-CIT / DaTSCAN) is read visually by nuclear-medicine physicians as "normal" or "abnormal" (evidence of dopaminergic deficit). Visual reads are subjective and reader-dependent; semi-quantitative striatal binding ratios (SBRs) are routinely computed alongside. The task is binary classification of the expert visual interpretation (0 = normal, 1 = abnormal) from six regional SBRs (right/left caudate, right/left whole putamen, right/left anterior putamen). Prior machine-learning work on SBR features has relied on SVMs, logistic regression, LDA, k-NN, naive Bayes, decision trees, random forests, boosted trees (AdaBoost/GBT) and neural networks. These are either opaque (kernel/ensemble/neural) or too rigid (linear) to expose the non-linear, region-specific dose–response that physicians implicitly apply. An Explainable Boosting Machine (EBM) has been used on PPMI clinical+imaging data to separate PD from SWEDD (diagnostic label, mixed clinical features), but, to our knowledge, not to reproduce the expert visual read directly from regional SBRs, nor combined with physiologically derived SBR indices, nor benchmarked under a fully nested, repeated protocol against the classical SBR classifiers.

## Core Hypothesis

A glass-box generalised additive model with automatically selected pairwise interactions (EBM, a GA2M fitted by cyclic gradient boosting with bagging) can match or exceed the discrimination of black-box classifiers for predicting the visual read from SBRs, while producing per-region shape functions that are directly auditable by clinicians. Augmenting the six raw SBRs with clinically motivated derived indices — minimum (most-affected) putamen SBR, putamen-to-caudate ratio, inter-hemispheric asymmetry indices, and whole-to-anterior putamen ratio, which encode the known caudal-to-rostral, asymmetric pattern of nigrostriatal degeneration — should further help models that cannot easily synthesise such ratios.

## Proposed Methodology (Detailed Technical Approach)

- Data: 2,069 scans (2,068 after removing one exact duplicate row) with SBRs for six striatal ROIs and the binary visual interpretation label (1,537 abnormal, 531 normal).
- Derived features (row-wise, no fitted parameters, so no leakage): PUT_MIN = min(P_R, P_L); CAU_MIN = min(C_R, C_L); PUT_MEAN, CAU_MEAN; PC_RATIO_MIN = min(P_R/C_R, P_L/C_L); PUT_AI = 200|P_R − P_L|/(P_R + P_L); CAU_AI analogously; ANT_RATIO_MIN = min(P_R/A_R, P_L/A_L), where A is the anterior putamen SBR. Total 14 features.
- EBM model: logit P(y=1|x) = β0 + Σ_j f_j(x_j) + Σ_(i,j)∈S f_ij(x_i, x_j), with each f learned as a piecewise-constant function over histogram bins via round-robin boosting of shallow trees with a small learning rate, outer bagging, and FAST-based selection of the pairwise interaction set S. Number of interactions tuned in {0, 10}.
- Baselines (all previously used on SBR features): logistic regression, LDA, Gaussian naive Bayes, k-NN, RBF-SVM, decision tree, random forest, XGBoost, LightGBM, MLP. Each run with raw (6) and derived (14) feature sets.
- Evaluation: 5×repeated stratified 10-fold outer CV (50 folds) with inner 3-fold grid search on ROC-AUC (nested; no tuning leakage). Metrics: ROC-AUC, PR-AUC, accuracy, balanced accuracy, F1, sensitivity, specificity, MCC, Brier score. Statistics: Nadeau–Bengio corrected resampled t-test with Holm correction; Friedman test with mean ranks. Independent stratified 80/20 hold-out with 5-fold inner tuning, 2,000-sample stratified bootstrap CIs, DeLong test for AUC and McNemar's exact test for error-pattern differences. Calibration curves and EBM shape-function interpretation.

## Expected Contribution

1. First (to our knowledge) application of an interpretable GA2M/EBM to predicting the expert DaTSCAN visual read from regional SBRs, with clinically derived SBR indices.
2. A rigorous, leakage-free benchmark of eleven classifier families × two feature sets on 2,068 scans with corrected statistical testing.
3. Clinically auditable shape functions that recover known physiology (putaminal dominance, asymmetry), supporting decision-support use where transparency is required.
