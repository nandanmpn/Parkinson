# DaTSCAN paper — progress snapshot (2026-12-02)

## Goal
Classify DaTSCAN visual interpretation (DATSCAN_VISINTRP, 0 = normal, 1 = abnormal) from 6 regional SBRs in
`D:\paper\DATSCAN.csv` with a method not previously applied, and write a full research article
(PaperOrchestra pipeline, workspace = this folder).

## Decisions taken
- Data: 2,069 rows, 1 exact duplicate removed -> n = 2,068 (1,537 abnormal / 531 normal). No missing values.
- Proposed method: **Explainable Boosting Machine (EBM, GA2M)** + 8 derived clinical SBR indices
  (PUT_MIN, CAU_MIN, PUT_MEAN, CAU_MEAN, PC_RATIO_MIN, PUT_AI, CAU_AI, ANT_RATIO_MIN).
  - TabPFN was the first choice, but its weights need a browser licence login on Hugging Face (not done).
  - Novelty is scoped narrowly: Sarica et al. 2022 already used an EBM on PPMI (PD vs SWEDD, clinical + imaging
    features). Ours = expert **visual-read** target, SBR-only inputs, nested benchmark. Claim "to our knowledge".
- Baselines: LR, LDA, GNB, kNN, SVM-RBF, DT, RF, XGBoost, LightGBM, MLP; each with raw (6) and derived (14) features.
- Protocol: 5x10 repeated stratified nested CV (inner 3-fold grid on AUC); Nadeau-Bengio corrected t-test + Holm;
  Friedman; 80/20 hold-out with 5-fold inner tuning, bootstrap CIs, DeLong, McNemar.

## Key CV results (done, see results/)
All models reach AUC ~0.97–0.986. EBM-eng AUC 0.9848 ± 0.0060, BACC 0.9394, MCC 0.8653.
Top AUC: SVM-eng 0.9859, LDA-eng 0.9858, LR-eng 0.9856. Best BACC/MCC: kNN-raw (0.9454/0.8694).
=> Honest framing: EBM **matches** the best black-box accuracy (differences ≈0.001 AUC) while being glass-box.
Derived features strongly help simple models (LR BACC 0.916 -> 0.934; GNB AUC 0.957 -> 0.980).
EBM-raw picks 10 interactions in 50/50 folds; EBM-eng picks 0 interactions in 27/50 folds (ratios absorb interactions).
Median fit time per outer fold (incl. inner grid): EBM ~190–240 s, RF ~31 s, others < 10 s.

## Done
- inputs/idea.md, inputs/conference_guidelines.md (template.tex = minimal fallback)
- citation_pool.json + refs.bib: 37 references verified via Crossref/OpenAlex (fuzzy title match >= 70, DOI-fixed)
- drafts/intro_relwork.tex (Introduction + Related Work, cites the pool)
- code/: run_cv.py (benchmark), analyze.py (stats + hold-out + figures), verify_refs.py, tex2pdf.py (ReportLab
  renderer, because no LaTeX install is available)
- results/: cv_results.csv (1,100 fold rows), cv_summary.csv, cv_tests_vs_ebm.csv, cv_summary_table.txt

## Remaining steps
1. Finish/re-run hold-out analysis (~15 min) if `results/holdout_results.csv` is missing:
   `python code/analyze.py D:/paper/DATSCAN.csv results/cv_results.csv results eng`
   (outputs: holdout_results.csv, ebm_importance.csv, analysis_log.json, fig_*.png). Copy the figs to figures/.
   Partial hold-out AUC/BACC already seen: EBM-raw 0.987/0.941, LR-eng 0.988/0.938, RF-eng 0.985/0.946.
2. Write inputs/experimental_log.md from the results (exact numbers).
3. Write the full paper (drafts/paper.tex): abstract, methods, results tables, figures, discussion and limitations.
4. Gates: orphan_cite_gate, latex_sanity, claim_evidence_gate; one refinement pass.
5. Render: final/paper.tex + final/paper.pdf (code/tex2pdf.py), or compile the .tex in Overleaf or MiKTeX.

## Environment
Python venv lived in the session scratchpad (may be gone). Recreate with:
`python -m venv venv && venv\Scripts\pip install numpy pandas scipy scikit-learn matplotlib xgboost lightgbm interpret-core reportlab rapidfuzz requests`
(exact versions in code/requirements_frozen.txt; scikit-learn 1.9.1, Python 3.14)
