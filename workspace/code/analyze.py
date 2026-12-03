"""Statistics on CV results + held-out test evaluation + figures.

usage: analyze.py <data.csv> <cv_results.csv> <outdir> <best_feature_set>
"""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.calibration import calibration_curve

sys.path.insert(0, __import__("os").path.dirname(__file__))
from run_cv import load, engineer, models, metrics, RAW, SEED

warnings.filterwarnings("ignore")
data, cvf, out, FS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.argv = [sys.argv[0], data]
res = pd.read_csv(cvf)
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
log = {}

# ---------- 1. CV statistics ----------
K, R = 10, 5
n_te_over_n_tr = 1 / (K - 1)


def nb_ttest(a, b):
    """Nadeau & Bengio corrected resampled t-test (two-sided)."""
    d = np.asarray(a) - np.asarray(b); J = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_te_over_n_tr) * var) if var > 0 else np.inf
    return d.mean(), t, 2 * stats.t.sf(abs(t), J - 1)


summ = res.groupby(["features", "model"]).agg(
    **{f"{m}_{s}": (m, s) for m in ["AUC", "PRAUC", "ACC", "BACC", "F1", "SENS", "SPEC", "MCC", "BRIER"]
       for s in ["mean", "std"]}).reset_index()
summ.to_csv(f"{out}/cv_summary.csv", index=False)

ref = res[(res.model == "EBM") & (res.features == FS)].sort_values("fold")
tests = []
for (fs, m), g in res.groupby(["features", "model"]):
    if fs == FS and m == "EBM":
        continue
    g = g.sort_values("fold")
    row = {"features": fs, "model": m}
    for met in ["AUC", "BACC", "MCC"]:
        d, t, p = nb_ttest(ref[met].values, g[met].values)
        row.update({f"{met}_diff": d, f"{met}_t": t, f"{met}_p": p})
    tests.append(row)
tests = pd.DataFrame(tests)
# Holm correction per metric
for met in ["AUC", "BACC", "MCC"]:
    p = tests[f"{met}_p"].values; o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(1, run)
    tests[f"{met}_p_holm"] = adj
tests.to_csv(f"{out}/cv_tests_vs_ebm.csv", index=False)

# Friedman over all 22 configs on AUC
piv = res.pivot_table(index="fold", columns=["features", "model"], values="AUC")
fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
log["friedman_auc"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue), "k": piv.shape[1], "N": piv.shape[0]}
log["mean_rank_auc"] = {f"{a}|{b}": float(v) for (a, b), v in ranks.items()}
pivb = res.pivot_table(index="fold", columns=["features", "model"], values="BACC")
frb = stats.friedmanchisquare(*[pivb[c].values for c in pivb.columns])
log["friedman_bacc"] = {"chi2": float(frb.statistic), "p": float(frb.pvalue)}
log["mean_rank_bacc"] = {f"{a}|{b}": float(v) for (a, b), v in
                         pivb.rank(axis=1, ascending=False).mean().sort_values().items()}

# ---------- 2. Held-out test ----------
df, _ = load()
X = df[RAW]; y = df["DATSCAN_VISINTRP"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
log["holdout"] = {"n_train": int(len(ytr)), "n_test": int(len(yte)), "test_pos": int(yte.sum()),
                  "test_neg": int((1 - yte).sum())}
M = models()
probs, hold, fitted = {}, [], {}
for fs in ["raw", "eng"]:
    A, B = (engineer(Xtr), engineer(Xte)) if fs == "eng" else (Xtr, Xte)
    for name, (est, grid) in M.items():
        if grid:
            g = GridSearchCV(clone(est), grid, scoring="roc_auc",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(A, ytr)
            m, bp = g.best_estimator_, g.best_params_
        else:
            m, bp = clone(est).fit(A, ytr), {}
        p = m.predict_proba(B)[:, 1]
        probs[(fs, name)] = p; fitted[(fs, name)] = m
        r = metrics(yte, p); r.update(features=fs, model=name, params=json.dumps(bp, default=str))
        hold.append(r)
        print(fs, name, round(r["AUC"], 4), round(r["BACC"], 4), flush=True)
hold = pd.DataFrame(hold)

# bootstrap CIs (2000 resamples, stratified)
rng = np.random.default_rng(SEED)
pos, neg = np.where(yte == 1)[0], np.where(yte == 0)[0]
boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(2000)]
ci = []
for (fs, name), p in probs.items():
    bm = pd.DataFrame([metrics(yte[b], p[b]) for b in boots])
    row = {"features": fs, "model": name}
    for met in ["AUC", "ACC", "BACC", "MCC"]:
        row[f"{met}_lo"], row[f"{met}_hi"] = np.percentile(bm[met], [2.5, 97.5])
    ci.append(row)
hold = hold.merge(pd.DataFrame(ci), on=["features", "model"])


# DeLong test vs proposed
def delong(y, p1, p2):
    def comps(p):
        P, N = p[y == 1], p[y == 0]
        V10 = np.array([(np.sum(x > N) + 0.5 * np.sum(x == N)) / len(N) for x in P])
        V01 = np.array([(np.sum(P > x) + 0.5 * np.sum(P == x)) / len(P) for x in N])
        return V10.mean(), V10, V01
    a1, v10a, v01a = comps(p1); a2, v10b, v01b = comps(p2)
    S10 = np.cov(np.vstack([v10a, v10b])); S01 = np.cov(np.vstack([v01a, v01b]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / len(v10a) + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / len(v01a)
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return z, 2 * stats.norm.sf(abs(z))


def mcnemar(y, p1, p2):
    c1, c2 = (p1 >= .5) == y, (p2 >= .5) == y
    b, c = int(np.sum(c1 & ~c2)), int(np.sum(~c1 & c2))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(b, b + c, 0.5).pvalue)


pref = probs[(FS, "EBM")]
dl = []
for k, p in probs.items():
    if k == (FS, "EBM"):
        continue
    z, pv = delong(yte, pref, p); b, c, pm = mcnemar(yte, pref, p)
    dl.append({"features": k[0], "model": k[1], "delong_z": z, "delong_p": pv,
               "mcnemar_ebm_only_correct": b, "mcnemar_other_only_correct": c, "mcnemar_p": pm})
hold = hold.merge(pd.DataFrame(dl), on=["features", "model"], how="left")
hold.to_csv(f"{out}/holdout_results.csv", index=False)
cm = confusion_matrix(yte, (pref >= .5).astype(int))
log["ebm_confusion_matrix_test"] = {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])}

# ---------- 3. EBM explanations ----------
ebm = fitted[(FS, "EBM")]
gl = ebm.explain_global()
d = gl.data()
imp = pd.DataFrame({"term": d["names"], "importance": d["scores"]}).sort_values("importance", ascending=False)
imp.to_csv(f"{out}/ebm_importance.csv", index=False)
log["ebm_params"] = hold[(hold.features == FS) & (hold.model == "EBM")]["params"].iloc[0]
log["ebm_n_terms"] = int(len(d["names"]))

# ---------- 4. Figures ----------
fig_names = {}
# F1: CV AUC & BACC boxplots
order = summ[summ.features == FS].sort_values("AUC_mean", ascending=False).model.tolist()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
for ax, met in zip(axes, ["AUC", "BACC"]):
    data_ = [res[(res.model == m) & (res.features == FS)][met].values for m in order]
    bp = ax.boxplot(data_, vert=False, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops=dict(color="black", lw=1))
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(OKABE[3] if order[i] == "EBM" else "#BBBBBB"); b.set_edgecolor("#444444")
    ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels(order)
    ax.invert_yaxis(); ax.set_xlabel({"AUC": "ROC-AUC", "BACC": "Balanced accuracy"}[met])
    ax.grid(axis="x", color="#E5E5E5", lw=0.6); ax.set_axisbelow(True)
axes[1].set_yticklabels([])
fig.suptitle(f"50-fold repeated nested CV ({'engineered' if FS == 'eng' else 'raw'} features)", fontsize=9)
fig.savefig(f"{out}/fig_cv_boxplots.png"); plt.close(fig)

# F2: raw vs engineered mean AUC per model (dot plot)
fig, ax = plt.subplots(figsize=(4.2, 3.4))
s = summ.pivot(index="model", columns="features", values="AUC_mean").loc[order[::-1]]
yy = np.arange(len(s))
ax.hlines(yy, s.min(axis=1), s.max(axis=1), color="#BBBBBB", lw=1.5)
ax.plot(s["raw"], yy, "o", color=OKABE[0], label="Raw SBR (6)")
ax.plot(s["eng"], yy, "D", color=OKABE[1], label="Raw + derived (14)")
ax.set_yticks(yy); ax.set_yticklabels(s.index); ax.set_xlabel("Mean CV ROC-AUC")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=2); ax.grid(axis="x", color="#E5E5E5", lw=0.6)
fig.savefig(f"{out}/fig_feature_ablation.png"); plt.close(fig)

# F3: ROC on held-out test, EBM vs top baselines
top = hold[(hold.features == FS) & (hold.model != "EBM")].sort_values("AUC", ascending=False).model.head(4).tolist()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
ax = axes[0]
for i, m in enumerate(["EBM"] + top):
    p = probs[(FS, m)]; fpr, tpr, _ = roc_curve(yte, p)
    a = hold[(hold.features == FS) & (hold.model == m)].AUC.iloc[0]
    ax.plot(fpr, tpr, color=OKABE[3] if m == "EBM" else OKABE[[0, 2, 4, 5][i - 1]],
            lw=2 if m == "EBM" else 1.2, label=f"{m} ({a:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=0.8)
ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity"); ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.set_title("ROC, held-out test set", fontsize=9)
ax = axes[1]
for i, m in enumerate(["EBM"] + top):
    fp, mp = calibration_curve(yte, probs[(FS, m)], n_bins=8, strategy="quantile")
    ax.plot(mp, fp, marker="o", ms=3, color=OKABE[3] if m == "EBM" else OKABE[[0, 2, 4, 5][i - 1]],
            lw=2 if m == "EBM" else 1.0, label=m)
ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=0.8)
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraction abnormal")
ax.set_title("Calibration, held-out test set", fontsize=9)
fig.savefig(f"{out}/fig_roc_calibration.png"); plt.close(fig)

# F4: EBM global importance + top shape functions
fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 3)
ax = fig.add_subplot(gs[0, :])
ti = imp.head(12).iloc[::-1]
ax.barh(ti.term, ti.importance, color=[OKABE[3] if " & " not in t else OKABE[0] for t in ti.term])
ax.set_xlabel("Mean |contribution| (logit)"); ax.set_title("EBM term importance (main effects in vermillion, interactions in blue)", fontsize=9)
mains = [t for t in imp.term if " & " not in t][:3]
for j, t in enumerate(mains):
    ax = fig.add_subplot(gs[1, j])
    idx = d["names"].index(t); loc = gl.data(idx)
    xs = np.asarray(loc["names"]); sc = np.asarray(loc["scores"])
    xs = xs[:len(sc) + 1]
    ax.step(xs[:-1], sc, where="post", color=OKABE[3], lw=1.5)
    if "upper_bounds" in loc and loc["upper_bounds"] is not None:
        ax.fill_between(xs[:-1], loc["lower_bounds"], loc["upper_bounds"], step="post", color=OKABE[3], alpha=0.15, lw=0)
    ax.axhline(0, color="#999999", lw=0.6); ax.set_xlabel(t); ax.set_ylabel("Contribution (logit)" if j == 0 else "")
fig.tight_layout(); fig.savefig(f"{out}/fig_ebm_explanations.png"); plt.close(fig)

# F5: class-conditional distributions of the two key features
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
E = engineer(X)
for ax, f in zip(axes, [mains[0], mains[1] if len(mains) > 1 else "CAU_MIN"]):
    for c, col, lab in [(0, OKABE[0], "Normal visual read"), (1, OKABE[1], "Abnormal visual read")]:
        ax.hist(E[f][y == c], bins=40, alpha=0.6, color=col, label=lab, density=True)
    ax.set_xlabel(f); ax.set_ylabel("Density")
axes[0].legend(frameon=False, fontsize=7)
fig.savefig(f"{out}/fig_distributions.png"); plt.close(fig)

# misc dataset stats
log["dataset"] = {"n": int(len(df)), "pos": int(y.sum()), "neg": int((1 - y).sum()),
                  "class_means": df.groupby("DATSCAN_VISINTRP")[RAW].mean().round(3).to_dict(),
                  "class_std": df.groupby("DATSCAN_VISINTRP")[RAW].std().round(3).to_dict(),
                  "uni_auc": {c: float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(y, -E[c]))
                              for c in E.columns}}
json.dump(log, open(f"{out}/analysis_log.json", "w"), indent=2, default=str)
print(json.dumps(log, indent=1, default=str)[:3000])
