# Validation report — DaTSCAN EBM study (2026-12-02)

Environment for re-execution: Python 3.12.10, scikit-learn 1.8.0, interpret-core 0.7.8, xgboost 3.4.1,
lightgbm 4.7.0 (original run: Python 3.14, scikit-learn 1.9.1). Scripts: `workspace/code/validation/`.

## 1. Data
| Check | Result |
|---|---|
| 2,069 rows, 7 columns, no missing values | PASS |
| 1 exact duplicate → n = 2,068; 1,537 abnormal / 531 normal | PASS |
| Identical feature vectors with conflicting labels | none |
| Negative SBR | 1 value (PUTAMEN_L = −0.01), kept |
| Subject IDs available | **No** — repeated scans per person cannot be excluded (stated as limitation) |

## 2. Statistics re-derived from the 1,100 per-fold rows
| Check | Result |
|---|---|
| 22 configurations × 50 folds, fold ids 0–49, no NaN | PASS |
| `cv_summary.csv` (means/SDs) | identical |
| Nadeau–Bengio t-tests + Holm (independent code, Holm via statsmodels) | identical for AUC, BACC, MCC |
| No configuration significantly better than EBM-derived | confirmed |
| Univariate AUCs | identical |
| Friedman χ² | 452.67 vs 452.67; mean ranks differ ≤ 0.03 because 39/50 folds contain exact AUC ties (float parsing). Ranks reported to 1 decimal. |
| Confusion matrix vs Sens/Spec | consistent |
| Added: Nemenyi critical difference (k = 22, N = 50) | 4.67 |

## 3. Re-execution of the pipeline
| Check | Result |
|---|---|
| CV: 104 outer-fold fits (all 11 models × raw/derived × 5 folds; EBM × 2 folds) | **bit-identical** metrics (max diff 1e-16), identical selected hyper-parameters |
| Hold-out (`analyze.py` re-run, all 22 configs, bootstrap, DeLong, McNemar) | 19/22 identical |
| Raw LDA | one borderline scan flips: BACC 0.907→0.902, McNemar p 0.021→0.012 (version-sensitive) |
| Raw EBM | metrics identical; DeLong p 0.604→0.635 |
| Hold-out EBM-derived (proposed) | identical AUC 0.986, CM TN 97 / FP 9 / FN 10 / TP 298, importances (≤ 2e-9) |

## 4. Corrections made to the hand-off materials
1. Hold-out described as *internal* (same pool as CV; feature set chosen after CV) — not "independent".
2. Hold-out DeLong / McNemar: stated that only raw GNB survives Holm correction (raw LR/LDA McNemar p = 0.021 do not).
3. Related Work citation claims checked against abstracts:
   - Nakajima 2022: ML model was *more accurate* than ROI-based SBR assessment (AUC 0.93 vs 0.86), not "comparable" → fixed.
   - Choi 2017: "comparable with experts", not "reach or exceed" → fixed.
   - Mushta 2025: abstract reports AdaBoost; classifier comparison in body → reworded.
   - Taylor 2017: gain was modest → added.
   - Prashanth 2014: abstract not retrievable online; claim retained (consistent with title).
4. Bibliography: years aligned with volume years (darcourt 2010, djang 2012, martinez-murcia 2014, mushta 2025,
   oliveira 2018); pages/volume added for pedregosa2011 and ke2017; author lists > 10 truncated to 6 + "others".
5. Figures: `fig_ebm_explanations` title said "interactions in blue" although the model has none → regenerated
   (all 14 terms, panel labels); `fig_distributions` legend overlapped data → moved. Regeneration refits the
   hold-out EBM and reproduces the stored importances (`code/validation/fix_figs.py`).
6. Wording: no "best/outperforms" claims; EBM described as matching the strongest models.

## 5. Open items for the authors
- DONE: data source confirmed as PPMI; authors, affiliations, no funding, no conflicts added.
- If PPMI subject IDs (PATNO) can be linked to the scans, re-run with subject-grouped CV.
- Check the PPMI publication policy for the exact acknowledgement wording and author-review requirements.
- Optional: fill in the Author contributions (CRediT) section.
