"""ATLAS 2016 and CMS 2016 UNDER EACH OTHER (asked for explicitly), same mass axis: one figure for the peak search and one for the
separate 1 GeV bins against one smooth curve. Pair momentum below 5 GeV, 135-400 GeV.
Writes figs/fig_smooth_curve_peak_below5_atlas_over_cms.png and figs/fig_smooth_curve_bins_below5_atlas_over_cms.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv"))) if float(r["mass (GeV)"]) >= 135]; M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"
U = (np.log(M) - np.log(M).mean()) / np.log(M).std(); X = np.vander(U, 5, increasing=True)
def fit(h):
    p = np.zeros(5); p[0] = np.log(h.mean())
    for _ in range(80):
        mu = np.exp(X @ p); d = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (h - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(X @ p)
S = list(csv.DictReader(open(os.path.join(H, "search_global_fit.csv")))); G = np.array([float(r["mass (GeV)"]) for r in S])
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for kind in ("peak", "bins"):
    fig, axs = plt.subplots(2, 1, figsize=(24, 12), sharex=True); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.06, top=0.94, hspace=0.22)
    for ax, (nm, col) in zip(axs, (("ATLAS 2016", "#257de0"), ("CMS 2016", "#f47230"))):
        ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
        for lo, hi, c in ((191.5, 201.5, "#d62728"), (274.5, 283.5, "#d62728"), (182.5, 188.5, "#257de0")): ax.axvspan(lo, hi, color=c, alpha=0.09, lw=0)
        if kind == "peak":
            zz = np.array([float(r["%s peak significance (sigma), below 5 GeV" % nm]) for r in S]); ax.plot(G, zz, color=col, lw=2.0, label="%s alone, pair momentum below 5 GeV: significance of a peak at each mass" % nm)
            for g in (195, 279, 186): i = int(np.where(G == g)[0][0]); ax.annotate("%d GeV: %+.1fσ" % (g, zz[i]), xy=(g, zz[i]), xytext=(g, zz[i] + (1.5 if zz[i] > 0 else -1.5)), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
            ax.set_title("%s — peak search with one smooth background curve (highest of this experiment: %d GeV, %+.1fσ)" % (nm, G[zz.argmax()], zz.max()), fontsize=13, loc="left")
        else:
            o = np.array([float(r["%s, pair momentum below 5 GeV: observed (pairs)" % nm]) for r in R]); b = fit(o); z = (o - b) / np.sqrt(b); s = lambda lo, hi: (o[(M >= lo) & (M <= hi)].sum(), b[(M >= lo) & (M <= hi)].sum(), (o[(M >= lo) & (M <= hi)].sum() - b[(M >= lo) & (M <= hi)].sum()) / np.sqrt(b[(M >= lo) & (M <= hi)].sum()))
            ax.plot(M, z, ls="-", lw=1.0, marker="o", ms=5, color=col, label="%s, pair momentum below 5 GeV: each 1 GeV bin against ONE smooth curve (points linked, not smoothed)" % nm)
            ax.set_title("%s — 192–201 GeV: %d / %.0f pairs, %+.1fσ   |   275–283 GeV: %d / %.0f pairs, %+.1fσ   |   183–188 GeV: %d / %.0f pairs, %+.1fσ" % (nm, *s(192, 201), *s(275, 283), *s(183, 188)), fontsize=13, loc="left")
        ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.set_xlim(134, 401); ax.set_xticks(np.arange(140, 401, 10)); ax.set_xticks(np.arange(135, 401, 1), minor=True); ax.tick_params(length=5, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8); ax.legend(frameon=False, fontsize=12, loc="upper right")
    axs[1].set_xlabel("two-photon mass (GeV)"); fig.savefig(os.path.join(H, "figs", "fig_smooth_curve_%s_below5_atlas_over_cms.png" % kind), dpi=110); plt.close(fig)
print("written")
