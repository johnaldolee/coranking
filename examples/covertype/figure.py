"""Figure: Monte-Carlo estimate of R_NX(K) for BH t-SNE on CoverType.

Usage: python examples/covertype/figure.py
Reads eval_*.npz from DATA (see tsne.py) and writes <repo>/docs/covertype_rnx.png.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(os.environ.get("COVERTYPE_DIR", os.path.join(_REPO, "data", "covertype")), "")
OUT = os.path.join(_REPO, "docs", "covertype_rnx.png")
C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # categorical palette, first 3 slots
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})

e20 = np.load(DATA + "eval_20000.npz")
e100 = np.load(DATA + "eval_100000.npz")
efull = np.load(DATA + "eval_581012.npz")

fig, ax = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)

# A. N = 20,000: exact vs Monte-Carlo, with PCA reference
a = ax[0]
K = e20["K"]
a.plot(K, e20["RNX_exact"], color=C1, lw=2, label="BH t-SNE, exact")
r, s = e20["RNX_M1000"][0], e20["se_M1000"][0]
a.errorbar(K[::3], r[::3], yerr=1.96 * s[::3], fmt="o", ms=3.5, color=C2, ecolor=C2,
           elinewidth=1, capsize=0, mec="white", mew=0.6,
           label="BH t-SNE, Monte-Carlo M=1000")
a.plot(K, e20["RNX_pca_exact"], color=C3, lw=2, label="2D PCA, exact")
a.set(xscale="log", xlabel="K", ylabel="$R_{NX}(K)$", ylim=(0, 0.75),
      title=f"A. N = 20,000: exact vs estimated (bars: 95% CI)\nAUC t-SNE {e20['AUC_exact']:.3f}, "
            f"PCA {e20['AUC_pca_exact']:.3f}")
a.legend(loc="center left", bbox_to_anchor=(0.0, 0.33), fontsize=8)

# B. effect of the size N (BH t-SNE)
a = ax[1]
for e, col, lab in [(e20, C1, "N = 20,000 (exact)"), (e100, C2, "N = 100,000 (exact)")]:
    a.plot(e["K"], e["RNX_exact"], color=col, lw=2,
           label=f"{lab}, AUC {e['AUC_exact']:.3f}")
Mf = max(int(k[5:]) for k in efull.files if k.startswith("RNX_M"))
rf, sf = efull[f"RNX_M{Mf}"], efull[f"se_M{Mf}"]
Kf = efull["K"]
a.fill_between(Kf, rf[0] - 1.96 * sf[0], rf[0] + 1.96 * sf[0], color=C3, alpha=0.25, lw=0)
a.plot(Kf, rf[0], color=C3, lw=2,
       label=f"N = 581,012 (MC), AUC {efull[f'AUC_M{Mf}'][0]:.3f}"
             f"±{1.96 * efull[f'seAUC_M{Mf}'][0]:.3f}")
a.set(xscale="log", xlabel="K", ylabel="$R_{NX}(K)$", ylim=(0, 0.75),
      title="B. BH t-SNE on CoverType vs N")
a.legend(loc="lower left", fontsize=8)

# C. estimator error vs M (N = 20,000)
a = ax[2]
Ms = sorted(int(k[5:]) for k in e20.files if k.startswith("RNX_M"))
rmse = [np.sqrt(np.mean((e20[f"RNX_M{m}"] - e20["RNX_exact"]) ** 2)) for m in Ms]
rmse100 = [np.sqrt(np.mean((e100[f"RNX_M{m}"] - e100["RNX_exact"]) ** 2))
           for m in sorted(int(k[5:]) for k in e100.files if k.startswith("RNX_M"))]
Ms100 = sorted(int(k[5:]) for k in e100.files if k.startswith("RNX_M"))
a.plot(Ms, rmse, "o-", color=C1, lw=2, ms=6, mec="white", mew=0.8, label="N = 20,000")
a.plot(Ms100, rmse100, "s-", color=C2, lw=2, ms=6, mec="white", mew=0.8, label="N = 100,000")
ref = rmse[0] * np.sqrt(Ms[0] / np.array(Ms, float))
a.plot(Ms, ref, "--", color=INK2, lw=1, label=r"slope $1/\sqrt{M}$")
a.set(xscale="log", yscale="log", xlabel="M (rows drawn)",
      ylabel="root mean square error of $R_{NX}(K)$",
      title="C. Accuracy of the Monte-Carlo estimator")
a.legend(loc="upper right", fontsize=8)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=160)
print(f"Wrote {OUT}")
