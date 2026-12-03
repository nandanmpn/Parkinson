"""Repeated nested CV benchmark for DaTSCAN visual-interpretation classification.

Outer: 5 x repeated stratified 10-fold CV (50 folds) on the de-duplicated data.
Inner: 3-fold stratified grid search for models with hyperparameters.
"""
import sys, json, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, matthews_corrcoef, brier_score_loss, average_precision_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from interpret.glassbox import ExplainableBoostingClassifier

warnings.filterwarnings("ignore")
SEED = 42
RAW = ["CAUDATE_R", "CAUDATE_L", "PUTAMEN_R", "PUTAMEN_L", "PUTAMEN_R_ANT", "PUTAMEN_L_ANT"]


def load():
    df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "D:/paper/DATSCAN.csv")
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, n0 - len(df)


def engineer(X):
    """Clinically motivated SBR-derived features (computed per row, no fitting -> no leakage)."""
    X = pd.DataFrame(X, columns=RAW) if not isinstance(X, pd.DataFrame) else X[RAW]
    eps = 1e-3
    out = X.copy()
    cR, cL, pR, pL, aR, aL = (X[c] for c in RAW)
    out["PUT_MIN"] = np.minimum(pR, pL)
    out["CAU_MIN"] = np.minimum(cR, cL)
    out["PUT_MEAN"] = (pR + pL) / 2
    out["CAU_MEAN"] = (cR + cL) / 2
    out["PC_RATIO_MIN"] = np.minimum(pR / np.maximum(cR, eps), pL / np.maximum(cL, eps))
    out["PUT_AI"] = 200 * (pR - pL).abs() / np.maximum(pR + pL, eps)
    out["CAU_AI"] = 200 * (cR - cL).abs() / np.maximum(cR + cL, eps)
    out["ANT_RATIO_MIN"] = np.minimum(pR / np.maximum(aR, eps), pL / np.maximum(aL, eps))
    return out


def models():
    sc = StandardScaler
    rs = SEED
    return {
        "LR": (make_pipeline(sc(), LogisticRegression(max_iter=5000)),
               {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}),
        "LDA": (make_pipeline(sc(), LinearDiscriminantAnalysis()), None),
        "GNB": (GaussianNB(), None),
        "kNN": (make_pipeline(sc(), KNeighborsClassifier()),
                {"kneighborsclassifier__n_neighbors": [5, 11, 21, 31],
                 "kneighborsclassifier__weights": ["uniform", "distance"]}),
        "SVM-RBF": (make_pipeline(sc(), SVC(probability=True, random_state=rs)),
                    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]}),
        "DT": (DecisionTreeClassifier(random_state=rs),
               {"max_depth": [3, 5, 7, None], "min_samples_leaf": [1, 5, 20]}),
        "RF": (RandomForestClassifier(n_estimators=500, random_state=rs, n_jobs=1),
               {"max_features": [1, 2, "sqrt"], "min_samples_leaf": [1, 5]}),
        "XGBoost": (XGBClassifier(n_estimators=300, random_state=rs, n_jobs=1, verbosity=0),
                    {"max_depth": [2, 4, 6], "learning_rate": [0.03, 0.1]}),
        "LightGBM": (LGBMClassifier(n_estimators=300, random_state=rs, n_jobs=1, verbose=-1),
                     {"num_leaves": [4, 15, 31], "learning_rate": [0.03, 0.1]}),
        "MLP": (make_pipeline(sc(), MLPClassifier(max_iter=2000, early_stopping=True, random_state=rs)),
                {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16), (64, 32)],
                 "mlpclassifier__alpha": [1e-4, 1e-2]}),
        "EBM": (ExplainableBoostingClassifier(random_state=rs, n_jobs=1),
                {"interactions": [0, 10]}),
    }


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(AUC=roc_auc_score(y, p), PRAUC=average_precision_score(y, p),
                ACC=accuracy_score(y, yh), BACC=balanced_accuracy_score(y, yh),
                F1=f1_score(y, yh), SENS=recall_score(y, yh), SPEC=recall_score(y, yh, pos_label=0),
                MCC=matthews_corrcoef(y, yh), BRIER=brier_score_loss(y, p))


def run_fold(name, est, grid, fs, X, y, tr, te, fold):
    from sklearn.base import clone
    Xf = engineer(X) if fs == "eng" else X
    Xtr, Xte = Xf.iloc[tr], Xf.iloc[te]
    t = time.time()
    if grid:
        g = GridSearchCV(clone(est), grid, scoring="roc_auc",
                         cv=StratifiedKFold(3, shuffle=True, random_state=fold), n_jobs=1)
        g.fit(Xtr, y[tr]); m = g.best_estimator_; bp = g.best_params_
    else:
        m = clone(est).fit(Xtr, y[tr]); bp = {}
    p = m.predict_proba(Xte)[:, 1]
    r = metrics(y[te], p)
    r.update(model=name, features=fs, fold=fold, secs=time.time() - t, params=json.dumps(bp, default=str))
    return r


if __name__ == "__main__":
    df, ndup = load()
    X = df[RAW]; y = df["DATSCAN_VISINTRP"].values
    print(f"n={len(df)} (removed {ndup} duplicate) pos={y.sum()} neg={(1-y).sum()}", flush=True)
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED)
    splits = list(cv.split(X, y))
    M = models()
    jobs = []
    for fs in ["raw", "eng"]:
        for name, (est, grid) in M.items():
            for k, (tr, te) in enumerate(splits):
                jobs.append(delayed(run_fold)(name, est, grid, fs, X, y, tr, te, k))
    t = time.time()
    res = Parallel(n_jobs=8, verbose=5)(jobs)
    out = pd.DataFrame(res)
    out.to_csv(sys.argv[2] if len(sys.argv) > 2 else "cv_results.csv", index=False)
    print("total secs", time.time() - t)
    s = out.groupby(["features", "model"])[["AUC", "BACC", "ACC", "F1", "MCC", "SENS", "SPEC", "BRIER"]].agg(["mean", "std"])
    print(s.round(4).to_string())
