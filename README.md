# Explainable Boosting Machines for DaTSCAN Visual-Read Prediction

Code, results, figures and manuscript for predicting the expert visual read of
[123I]FP-CIT SPECT (DaTSCAN) — normal vs. abnormal — from six regional striatal
binding ratios (SBRs), using an Explainable Boosting Machine (EBM) benchmarked
against classical SBR classifiers under nested, repeated cross-validation.

## Repository layout

| Path | Contents |
|------|----------|
| `workspace/code/run_cv.py` | Nested repeated cross-validation of EBM and baseline classifiers (raw and engineered SBR features) |
| `workspace/code/analyze.py` | Summary statistics, corrected tests vs. EBM, hold-out evaluation, figures |
| `workspace/code/validation/` | Reproduction and verification scripts and their outputs |
| `workspace/code/requirements_frozen.txt` | Exact Python package versions used |
| `workspace/results/` | Per-fold CV metrics, CV summary, statistical tests, hold-out results, EBM term importances |
| `workspace/figures/`, `workspace/final/figures/` | Result figures (CV box plots, ROC/calibration, feature ablation, EBM explanations, architecture) |
| `workspace/final/` | Manuscript (`paper.tex`, `refs.bib`, `paper.pdf`) and validation report |
| `workspace/inputs/` | Idea summary, experimental log, template and guidelines used to write the paper |

## Data availability

The dataset (`DATSCAN.csv`: `CAUDATE_R, CAUDATE_L, PUTAMEN_R, PUTAMEN_L,
PUTAMEN_R_ANT, PUTAMEN_L_ANT, DATSCAN_VISINTRP`) is derived from the
Parkinson's Progression Markers Initiative (PPMI) and is **not included** in this
repository. PPMI data are available to qualified researchers who sign the PPMI
Data Use Agreement at <https://www.ppmi-info.org/access-data-specimens/download-data>.

## Reproducing

```bash
pip install -r workspace/code/requirements_frozen.txt
cd workspace
python code/run_cv.py path/to/DATSCAN.csv results/cv_results.csv          # nested repeated CV
python code/analyze.py path/to/DATSCAN.csv results/cv_results.csv results eng   # stats, hold-out, figures
```

Some scripts (notably under `validation/`) contain absolute Windows paths from the
original environment; edit them to point at your local copy of the data.
