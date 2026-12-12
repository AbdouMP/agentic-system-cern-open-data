"""The Higgs boson in our data, point by point: 110 to 150 GeV, all pair momenta, separate 1 GeV bins, not smoothed.
Each point = observed pairs minus expected pairs in that bin, with its statistical uncertainty (square root of the expected pairs).
Panels: ATLAS 2016, CMS 2016, and the two added. Data: two_photon_unsmoothed_all_data.csv. Writes figs/fig_higgs_points_all_momenta.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv"))) if 110 <= float(r["mass (GeV)"]) <= 150]
M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"; CUT = "all pair momenta"
def get(nm): k = "%s, pair momentum %s: " % (nm, CUT); return np.array([float(r[k + "observed (pairs)"]) for r in R]), np.array([float(r[k + "expected (pairs)"]) for r in R])
A, C = get("ATLAS 2016"), get("CMS 2016"); S = (A[0] + C[0], A[1] + C[1])
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
fig, axs = plt.subplots(3, 1, figsize=(16, 14), sharex=True); fig.subplots_adjust(left=0.08, right=0.98, bottom=0.05, top=0.95, hspace=0.25)
for ax, ((o, b), col, nm) in zip(axs, ((A, "#257de0", "ATLAS 2016"), (C, "#f47230", "CMS 2016"), (S, "#5b3fa0", "ATLAS 2016 + CMS 2016 added"))):
    d = o - b; e = np.sqrt(b); k = (M >= 122) & (M <= 128); so, sb = o[k].sum(), b[k].sum()
    ax.axhline(0, color=INK, lw=0.9); ax.axvspan(121.5, 128.5, color="#2a9d5c", alpha=0.10, lw=0)
    ax.errorbar(M, d, yerr=e, ls="none", marker="o", ms=6, color=col, ecolor=col, elinewidth=1.2, capsize=2.5, label="%s, all pair momenta: observed − expected pairs per 1 GeV bin (bar = ±1σ)" % nm)
    lim = 1.25 * max(abs(d).max(), (abs(d) + e).max()); ax.set_ylim(-lim, lim); ax.set_ylabel("observed − expected (pairs)"); ax.legend(frameon=False, fontsize=11, loc="upper right")
    ax.set_title("%s — Higgs boson region 122–128 GeV (shaded): %d observed / %.0f expected pairs, %+d extra pairs, %+.1fσ" % (nm, so, sb, so - sb, (so - sb) / np.sqrt(sb)), fontsize=12, loc="left")
    ax.set_xlim(109.5, 150.5); ax.set_xticks(np.arange(110, 151, 5)); ax.set_xticks(np.arange(110, 151, 1), minor=True); ax.tick_params(length=4, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
    print(nm, "122-128 GeV: %d / %.1f pairs, %+.1f sigma | per bin:" % (so, sb, (so - sb) / np.sqrt(sb)), " ".join("%d:%+d(%+.1f)" % (m, x, x / y) for m, x, y in zip(M[(M >= 119) & (M <= 131)], d[(M >= 119) & (M <= 131)], e[(M >= 119) & (M <= 131)])))
axs[-1].set_xlabel("two-photon mass (GeV)"); fig.savefig(os.path.join(H, "figs", "fig_higgs_points_all_momenta.png"), dpi=120)
