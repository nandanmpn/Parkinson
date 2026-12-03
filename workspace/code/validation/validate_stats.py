"""Independent re-derivation of all reported statistics from the raw files."""
import sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = sys.argv[1]
W = ROOT + "/workspace"
sys.path.insert(0, W + "/code")
from run_cv import engineer, RAW

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg)

# ---------- A. data ----------
raw = pd.read_csv(ROOT + "/DATSCAN.csv")
print("raw shape", raw.shape, "missing", int(raw.isna().sum().sum()))
dup = raw.duplicated().sum()
df = raw.drop_duplicates().reset_index(drop=True)
y = df.DATSCAN_VISINTRP.values
ok(raw.shape == (2069, 7) and dup == 1 and len(df) == 2068, f"n raw 2069, 1 dup, n 2068 (dup={dup})")
ok(y.sum() == 1537 and (1 - y).sum() == 531, f"class counts {y.sum()}/{(1-y).sum()} ({y.mean():.3%})")
print("labels:", sorted(raw.DATSCAN_VISINTRP.unique()))
neg = (df[RAW] < 0).sum()
print("negative values per col:", neg[neg > 0].to_dict(), "min", df[RAW].min().min())
print("range per col:\n", df[RAW].describe().T[["min", "max", "mean"]].round(3))
# near-duplicates with conflicting labels
g = df.groupby(RAW).DATSCAN_VISINTRP.nunique()
print("feature vectors with conflicting labels:", int((g > 1).sum()))
cm = df.groupby("DATSCAN_VISINTRP")[RAW].mean().round(3)
print("class means\n", cm)
E = engineer(df[RAW])
uni = {c: roc_auc_score(y, -E[c]) for c in E.columns}
log = json.load(open(W + "/results/analysis_log.json"))
ok(all(abs(uni[c] - log["dataset"]["uni_auc"][c]) < 1e-9 for c in uni), "univariate AUCs reproduce")
print("uni AUC (direction-corrected):", {c: round(max(a, 1 - a), 3) for c, a in sorted(uni.items(), key=lambda t: -max(t[1], 1 - t[1]))})
print("derived feature class medians\n", E.groupby(y)[["PC_RATIO_MIN", "PUT_MIN", "PUT_AI", "CAU_AI", "ANT_RATIO_MIN"]].median().round(3))
# Mann-Whitney between classes for each raw SBR
for c in RAW:
    print(c, "MWU p=%.2e" % stats.mannwhitneyu(df[c][y == 1], df[c][y == 0]).pvalue)

# ---------- B. CV results ----------
res = pd.read_csv(W + "/results/cv_results.csv")
ok(len(res) == 1100, f"cv rows {len(res)}")
cnt = res.groupby(["features", "model"]).fold.nunique()
ok((cnt == 50).all() and len(cnt) == 22, "22 configs x 50 folds")
ok(res.groupby(["features", "model"]).fold.apply(lambda s: sorted(s) == list(range(50))).all(), "fold ids 0..49")
ok(res[["AUC", "BACC", "MCC"]].notna().all().all(), "no NaN metrics")
summ = pd.read_csv(W + "/results/cv_summary.csv")
re = res.groupby(["features", "model"]).agg(AUC_mean=("AUC", "mean"), AUC_std=("AUC", "std"), BACC_mean=("BACC", "mean"),
                                            MCC_mean=("MCC", "mean"), BRIER_mean=("BRIER", "mean")).reset_index()
mm = summ.merge(re, on=["features", "model"], suffixes=("", "_re"))
ok(np.allclose(mm.AUC_mean, mm.AUC_mean_re) and np.allclose(mm.BACC_mean, mm.BACC_mean_re) and np.allclose(mm.AUC_std, mm.AUC_std_re),
   "cv_summary.csv reproduces from fold rows")
print("AUC range across configs: %.4f - %.4f" % (re.AUC_mean.min(), re.AUC_mean.max()))
print("configs with AUC>=0.980:", int((re.AUC_mean >= 0.980).sum()), "/22")

# Nadeau-Bengio (independent implementation)
ref = res[(res.model == "EBM") & (res.features == "eng")].set_index("fold").sort_index()
rows = []
for (fs, m), gdf in res.groupby(["features", "model"]):
    if (fs, m) == ("eng", "EBM"):
        continue
    gdf = gdf.set_index("fold").sort_index()
    r = {"features": fs, "model": m}
    for met in ["AUC", "BACC", "MCC"]:
        d = ref[met].values - gdf[met].values
        J = len(d); se = np.sqrt((1 / J + 1 / 9) * d.var(ddof=1))
        t = d.mean() / se
        r[met + "_diff"] = d.mean(); r[met + "_p"] = 2 * stats.t.sf(abs(t), J - 1)
    rows.append(r)
T = pd.DataFrame(rows)
from statsmodels.stats.multitest import multipletests  # noqa
for met in ["AUC", "BACC", "MCC"]:
    T[met + "_p_holm"] = multipletests(T[met + "_p"], method="holm")[1]
F = pd.read_csv(W + "/results/cv_tests_vs_ebm.csv")
mm = F.merge(T, on=["features", "model"], suffixes=("", "_re"))
for met in ["AUC", "BACC", "MCC"]:
    ok(np.allclose(mm[met + "_diff"], mm[met + "_diff_re"]) and np.allclose(mm[met + "_p"], mm[met + "_p_re"]) and
       np.allclose(mm[met + "_p_holm"], mm[met + "_p_holm_re"]), f"NB t-test + Holm ({met}) reproduce (statsmodels Holm)")
sig = T[(T.AUC_p_holm < .05) | (T.BACC_p_holm < .05) | (T.MCC_p_holm < .05)]
print("Holm-significant comparisons:\n", sig[["features", "model", "AUC_diff", "AUC_p_holm", "BACC_diff", "BACC_p_holm", "MCC_diff", "MCC_p_holm"]].round(4).to_string())
print("Any comparison where another config is significantly BETTER than EBM-eng:",
      bool(((T.AUC_diff < 0) & (T.AUC_p_holm < .05)).any() | ((T.BACC_diff < 0) & (T.BACC_p_holm < .05)).any() | ((T.MCC_diff < 0) & (T.MCC_p_holm < .05)).any()))

# Friedman + ranks
piv = res.pivot_table(index="fold", columns=["features", "model"], values="AUC")
fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
ok(abs(fr.statistic - log["friedman_auc"]["chi2"]) < 1e-6, f"Friedman AUC chi2={fr.statistic:.1f} p={fr.pvalue:.2e}")
rk = piv.rank(axis=1, ascending=False).mean().sort_values()
print("top-6 mean ranks:", [(f"{a}|{b}", round(v, 2)) for (a, b), v in rk.head(6).items()])
# Nemenyi critical difference (Demsar 2006), alpha .05, k=22 -> q_alpha via studentized range
k, N = piv.shape[1], piv.shape[0]
q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
print("Nemenyi CD (k=22,N=50): %.2f" % (q * np.sqrt(k * (k + 1) / (6 * N))))

# hyper-parameter choice counts
for fs in ["raw", "eng"]:
    p = res[(res.model == "EBM") & (res.features == fs)].params.value_counts()
    print("EBM", fs, p.to_dict())
# timing
tm = res.groupby(["model", "features"]).secs.median().unstack().round(2)
print("median secs/fold\n", tm)

# ---------- C. hold-out file ----------
H = pd.read_csv(W + "/results/holdout_results.csv")
print(H.columns.tolist())
cols = ["features", "model", "AUC", "AUC_lo", "AUC_hi", "BACC", "BACC_lo", "BACC_hi", "MCC", "SENS", "SPEC", "BRIER", "delong_p", "mcnemar_p",
        "mcnemar_ebm_only_correct", "mcnemar_other_only_correct"]
print(H[cols].round(4).to_string())
# Holm over 21 DeLong p
hd = H.dropna(subset=["delong_p"])
print("DeLong Holm-adjusted min p: %.3f" % multipletests(hd.delong_p, method="holm")[1].min())
print("McNemar Holm-adjusted min p: %.3f" % multipletests(hd.mcnemar_p, method="holm")[1].min())
e = H[(H.features == "eng") & (H.model == "EBM")].iloc[0]
c = log["ebm_confusion_matrix_test"]
ok(abs(c["TP"] / (c["TP"] + c["FN"]) - e.SENS) < 1e-9 and abs(c["TN"] / (c["TN"] + c["FP"]) - e.SPEC) < 1e-9, "confusion matrix consistent with Sens/Spec")
imp = pd.read_csv(W + "/results/ebm_importance.csv")
print(imp.round(3).to_string())
