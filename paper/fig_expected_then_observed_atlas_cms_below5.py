"""The same figure for ATLAS 2016 alone and for CMS 2016 alone (one file each). Original description:
ATLAS 2016 + CMS 2016 added, pair momentum below 5 GeV, 110-400 GeV, separate 1 GeV bins.
Top: only the EXPECTED pairs per bin. Bottom: only the OBSERVED pairs per bin (with the counting uncertainty, square root of the count).
Same horizontal and vertical scales in both, so they can be compared by eye. Vertical axis logarithmic (the pairs fall from
hundreds per bin to a few). Writes figs/fig_expected_then_observed_added_below5.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"; CUT = "below 5 GeV"
def get(nm): k = "%s, pair momentum %s: " % (nm, CUT); return np.array([float(r[k + "observed (pairs)"]) for r in R]), np.array([float(r[k + "expected (pairs)"]) for r in R])
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
for NM, COL, TAG in (("ATLAS 2016", "#257de0", "atlas2016"), ("CMS 2016", "#f47230", "cms2016")):
    o, b = get(NM)
    fig, axs = plt.subplots(2, 1, figsize=(46, 13), sharex=True, sharey=True); fig.subplots_adjust(left=0.035, right=0.995, bottom=0.06, top=0.95, hspace=0.16)
    axs[0].plot(M, b, ls="none", marker="o", ms=5.5, color=INK, label="EXPECTED pairs per 1 GeV bin (from the neighbouring bins, ±40 GeV, the bin itself left out)")
    axs[0].set_title(NM + ", pair momentum below 5 GeV — EXPECTED only", fontsize=13, loc="left")
    oo = np.where(o > 0, o, np.nan); axs[1].errorbar(M, oo, yerr=[np.minimum(np.sqrt(o), o - 0.5).clip(0), np.sqrt(o)], ls="none", marker="o", ms=5.5, color=COL, ecolor=COL, elinewidth=1.1, capsize=2, label="OBSERVED pairs per 1 GeV bin (line = ±√observed)")
    axs[1].set_title(NM + ", pair momentum below 5 GeV — OBSERVED only (%d bins with zero pairs are not drawn on this scale)" % int((o == 0).sum()), fontsize=13, loc="left")
    for ax in axs:
        ax.axvspan(121.5, 128.5, color="#2a9d5c", alpha=0.10, lw=0); ax.set_yscale("log"); ax.set_ylim(0.6, 900); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"]); ax.set_ylabel("pairs per 1 GeV bin"); ax.legend(frameon=False, fontsize=12, loc="upper right")
        ax.set_xlim(109, 401); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 1), minor=True); ax.tick_params(length=5, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8); ax.grid(axis="y", color="#bbbbbb", lw=0.6)
    axs[1].set_xlabel("two-photon mass (GeV)"); fig.savefig(os.path.join(H, "figs", "fig_expected_then_observed_%s_below5.png" % TAG), dpi=80)
    for g in (125, 160, 185, 194, 197, 200, 278, 340): i = int(g - 110); print(NM, g, "expected %.1f, observed %d" % (b[i], o[i]))
    plt.close(fig)
