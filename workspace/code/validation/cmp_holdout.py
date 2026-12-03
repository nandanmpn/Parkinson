import pandas as pd, json
R = "D:/RESEARCH_PAPERS/Parkinson/workspace/results/"
a = pd.read_csv(R + "holdout_results.csv"); b = pd.read_csv("repro_holdout/holdout_results.csv")
m = a.merge(b, on=["features", "model"], suffixes=("_o", "_n"))
cols = ["AUC", "BACC", "MCC", "SENS", "SPEC", "BRIER", "AUC_lo", "AUC_hi", "BACC_lo", "BACC_hi", "delong_p", "mcnemar_p"]
for c in cols:
    m["d_" + c] = (m[c + "_o"] - m[c + "_n"]).abs().fillna(0)
m["maxd"] = m[["d_" + c for c in cols]].max(axis=1)
bad = m[m.maxd > 1e-9]
print("configs identical:", len(m) - len(bad), "/", len(m))
pd.set_option("display.width", 250)
print(bad[["features", "model", "maxd"] + [x for c in ["AUC", "BACC", "MCC", "SPEC", "delong_p", "mcnemar_p"] for x in (c + "_o", c + "_n")] + ["params_o", "params_n"]].round(4).to_string())
print("max diff in rounded (3 dp) table values for other configs:", m[m.maxd <= 1e-9].maxd.max())
lo = json.load(open(R + "analysis_log.json")); ln = json.load(open("repro_holdout/analysis_log.json"))
print("CM", lo["ebm_confusion_matrix_test"], ln["ebm_confusion_matrix_test"], ln["ebm_params"])
i1 = pd.read_csv(R + "ebm_importance.csv").set_index("term").importance; i2 = pd.read_csv("repro_holdout/ebm_importance.csv").set_index("term").importance
print("importance max diff", (i1 - i2).abs().max())
print("friedman", lo["friedman_auc"]["chi2"], ln["friedman_auc"]["chi2"])
