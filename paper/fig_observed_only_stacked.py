"""ONLY the observed pairs, ATLAS 2016 above CMS 2016 on the same mass axis. Pair momentum below 5 GeV, 135-400 GeV, one point per
separate 1 GeV bin. No expected curve, no subtraction, no significance, nothing smoothed.
Writes figs/fig_observed_only_below5_atlas_over_cms.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv"))) if float(r["mass (GeV)"]) >= 135]; M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, axs = plt.subplots(2, 1, figsize=(24, 13), sharex=True); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.055, top=0.945, hspace=0.20)
for ax, (nm, col) in zip(axs, (("ATLAS 2016", "#257de0"), ("CMS 2016", "#f47230"))):
    o = np.array([float(r["%s, pair momentum below 5 GeV: observed (pairs)" % nm]) for r in R]); s = lambda lo, hi: int(o[(M >= lo) & (M <= hi)].sum())
    ax.plot(M, np.where(o > 0, o, np.nan), ls="none", marker="o", ms=5.5, color=col, label="%s: observed pairs per 1 GeV bin" % nm)
    ax.set_yscale("log"); ax.set_ylim(0.6, 300); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"]); ax.set_ylabel("observed pairs per 1 GeV bin"); ax.grid(axis="y", color="#bbbbbb", lw=0.6)
    ax.set_title("%s, pair momentum below 5 GeV — OBSERVED pairs only   |   192–201 GeV: %d pairs   |   275–283 GeV: %d pairs   |   183–188 GeV: %d pairs   (bins with zero pairs are not drawn)" % (nm, s(192, 201), s(275, 283), s(183, 188)), fontsize=13, loc="left")
    ax.set_xlim(134, 401); ax.set_xticks(np.arange(140, 401, 10)); ax.set_xticks(np.arange(135, 401, 1), minor=True); ax.tick_params(length=5, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8); ax.legend(frameon=False, fontsize=12, loc="upper right")
axs[1].set_xlabel("two-photon mass (GeV)"); fig.savefig(os.path.join(H, "figs", "fig_observed_only_below5_atlas_over_cms.png"), dpi=110); print("written")
