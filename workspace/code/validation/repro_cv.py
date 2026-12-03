"""Re-fit a subset of outer CV folds with the original run_cv.py functions and compare to cv_results.csv."""
import sys, os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

W = "D:/RESEARCH_PAPERS/Parkinson/workspace"
sys.path.insert(0, W + "/code")
sys.argv = [sys.argv[0], "D:/RESEARCH_PAPERS/Parkinson/DATSCAN.csv"]
from run_cv import load, models, run_fold, RAW, SEED

df, _ = load()
X = df[RAW]; y = df["DATSCAN_VISINTRP"].values
splits = list(RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED).split(X, y))
M = models()
FOLDS = [0, 1, 17, 33, 49]
jobs = []
for fs in ["raw", "eng"]:
    for name, (est, grid) in M.items():
        for k in (FOLDS if name != "EBM" else [0, 17]):
            tr, te = splits[k]
            jobs.append(delayed(run_fold)(name, est, grid, fs, X, y, tr, te, k))
n = os.cpu_count()
out = pd.DataFrame(Parallel(n_jobs=max(1, n - 2), verbose=0)(jobs))
orig = pd.read_csv(W + "/results/cv_results.csv")
m = out.merge(orig, on=["features", "model", "fold"], suffixes=("_new", "_orig"))
for met in ["AUC", "BACC", "MCC"]:
    m[met + "_absdiff"] = (m[met + "_new"] - m[met + "_orig"]).abs()
m["params_same"] = m.params_new == m.params_orig
pd.set_option("display.width", 200)
print(m[["features", "model", "fold", "AUC_new", "AUC_orig", "AUC_absdiff", "BACC_absdiff", "params_same"]].round(5).to_string())
print("max |dAUC| = %.2e, max |dBACC| = %.2e, params identical in %d/%d fits" %
      (m.AUC_absdiff.max(), m.BACC_absdiff.max(), m.params_same.sum(), len(m)))
print("by model max |dAUC|:\n", m.groupby("model").AUC_absdiff.max())
m.to_csv("repro_cv_compare.csv", index=False)
