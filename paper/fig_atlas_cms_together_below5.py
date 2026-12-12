"""ATLAS 2016 and CMS 2016 together in ONE plot, pair momentum below 5 GeV, 110-400 GeV, separate 1 GeV bins, not smoothed.
Points = observed pairs per bin (line = +-sqrt(observed)); dashed line = expected pairs per bin of the same experiment.
Vertical axis logarithmic. Writes figs/fig_atlas_cms_together_below5.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"; CUT = "below 5 GeV"
def get(nm): k = "%s, pair momentum %s: " % (nm, CUT); return np.array([float(r[k + "observed (pairs)"]) for r in R]), np.array([float(r[k + "expected (pairs)"]) for r in R])
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(46, 9)); fig.subplots_adjust(left=0.035, right=0.995, bottom=0.09, top=0.93)
for nm, col, dx in (("ATLAS 2016", "#257de0", -0.12), ("CMS 2016", "#f47230", +0.12)):
    o, b = get(nm); oo = np.where(o > 0, o, np.nan)
    ax.plot(M, b, color=col, lw=1.6, ls="--", label="%s expected pairs per 1 GeV bin" % nm)
    ax.errorbar(M + dx, oo, yerr=[np.minimum(np.sqrt(o), o - 0.5).clip(0), np.sqrt(o)], ls="none", marker="o", ms=5.5, color=col, ecolor=col, elinewidth=1.0, capsize=2, label="%s observed pairs per 1 GeV bin (line = ±√observed)" % nm)
ax.axvspan(121.5, 128.5, color="#2a9d5c", alpha=0.10, lw=0); ax.set_yscale("log"); ax.set_ylim(0.6, 600); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"]); ax.set_ylabel("pairs per 1 GeV bin"); ax.legend(frameon=False, fontsize=12, loc="upper right", ncol=2); ax.grid(axis="y", color="#bbbbbb", lw=0.6)
ax.set_title("ATLAS 2016 and CMS 2016 together, pair momentum below 5 GeV — points: observed, dashed lines: expected (bins with zero pairs are not drawn on this scale)", fontsize=13, loc="left")
ax.set_xlim(109, 401); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)")
fig.savefig(os.path.join(H, "figs", "fig_atlas_cms_together_below5.png"), dpi=80); print("written")
