"""Regenerate fig_ebm_explanations (correct title) and fig_distributions (legend placement).
Refits the hold-out EBM exactly as analyze.py does (selected params interactions=0) and checks importances."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.base import clone

W = "D:/RESEARCH_PAPERS/Parkinson/workspace"
OUT = sys.argv[1]
sys.path.insert(0, W + "/code")
sys.argv = [sys.argv[0], "D:/RESEARCH_PAPERS/Parkinson/DATSCAN.csv"]
from run_cv import load, engineer, models, RAW, SEED

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
df, _ = load()
X = df[RAW]; y = df["DATSCAN_VISINTRP"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
ebm = clone(models()["EBM"][0]).set_params(interactions=0).fit(engineer(Xtr), ytr)
gl = ebm.explain_global(); d = gl.data()
imp = pd.DataFrame({"term": d["names"], "importance": d["scores"]}).sort_values("importance", ascending=False)
ref = pd.read_csv(W + "/results/ebm_importance.csv")
mm = imp.merge(ref, on="term", suffixes=("_new", "_ref"))
print("max |importance diff| vs stored:", float((mm.importance_new - mm.importance_ref).abs().max()))
from sklearn.metrics import roc_auc_score
print("refit hold-out AUC:", roc_auc_score(yte, ebm.predict_proba(engineer(Xte))[:, 1]))

fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1])
ax = fig.add_subplot(gs[0, :])
ti = imp.head(14).iloc[::-1]
ax.barh(ti.term, ti.importance, color=OKABE[3], height=0.7); ax.tick_params(axis="y", length=0, labelsize=8)
ax.set_xlabel("Mean |contribution| (logit)")
ax.set_title("(a) EBM term importance (hold-out model: 14 main effects, no interactions)", fontsize=9, loc="left")
for j, t in enumerate(imp.term[:3]):
    ax = fig.add_subplot(gs[1, j])
    loc = gl.data(d["names"].index(t))
    xs = np.asarray(loc["names"]); sc = np.asarray(loc["scores"]); xs = xs[:len(sc) + 1]
    ax.step(xs[:-1], sc, where="post", color=OKABE[3], lw=1.5)
    if loc.get("upper_bounds") is not None:
        ax.fill_between(xs[:-1], loc["lower_bounds"], loc["upper_bounds"], step="post", color=OKABE[3], alpha=0.15, lw=0)
    ax.axhline(0, color="#999999", lw=0.6); ax.set_xlabel(t); ax.set_ylabel("Contribution (logit)" if j == 0 else "")
    ax.set_title("(%s)" % "bcd"[j], fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ebm_explanations.png"); plt.close(fig)

E = engineer(X)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
for ax, f in zip(axes, ["PC_RATIO_MIN", "CAU_AI"]):
    for c, col, lab in [(0, OKABE[0], "Normal visual read"), (1, OKABE[1], "Abnormal visual read")]:
        ax.hist(E[f][y == c], bins=40, alpha=0.6, color=col, label=lab, density=True)
    ax.set_xlabel(f); ax.set_ylabel("Density")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
fig.savefig(f"{OUT}/fig_distributions.png"); plt.close(fig)
print("figures written")
