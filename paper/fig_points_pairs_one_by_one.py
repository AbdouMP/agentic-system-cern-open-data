"""ONE plot per figure file (one sample each), otherwise identical to fig_points_pairs_full_range:
Same style as fig_higgs_points (observed minus expected pairs per separate 1 GeV bin, with a +-1 sigma bar), for the WHOLE range
110 to 400 GeV, extra wide. ATLAS 2016, CMS 2016 and the two added. Two figures: all pair momenta, and pair momentum below 5 GeV.
The bar is the statistical uncertainty of a count: the square root of the expected number of pairs in that bin.
Because the number of pairs falls from thousands per bin at 110 GeV to a few per bin at 400 GeV, the vertical axis is linear near
zero and compressed (logarithmic) further out; the tick labels give the true number of pairs.
Writes figs/fig_points_pairs_full_range_all.png and figs/fig_points_pairs_full_range_below5.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"
def get(nm, cut): k = "%s, pair momentum %s: " % (nm, cut); return np.array([float(r[k + "observed (pairs)"]) for r in R]), np.array([float(r[k + "expected (pairs)"]) for r in R])
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
for cut, tag, lin, ticks in (("all pair momenta", "all", 60, [-300, -100, -30, 0, 30, 100, 300]), ("below 5 GeV", "below5", 15, [-100, -30, -10, 0, 10, 30, 100])):
    A, C = get("ATLAS 2016", cut), get("CMS 2016", cut); S = (A[0] + C[0], A[1] + C[1])
    for (o, b), col, nm, sn in ((A, "#257de0", "ATLAS 2016", "1_atlas2016"), (C, "#f47230", "CMS 2016", "2_cms2016"), (S, "#5b3fa0", "ATLAS 2016 + CMS 2016 added", "3_added")):
        fig, ax = plt.subplots(figsize=(46, 6.6)); fig.subplots_adjust(left=0.035, right=0.995, bottom=0.11, top=0.91)
        d = o - b; e = np.sqrt(b); ax.axhline(0, color=INK, lw=0.9); ax.axvspan(121.5, 128.5, color="#2a9d5c", alpha=0.10, lw=0)
        ax.errorbar(M, d, yerr=e, ls="none", marker="o", ms=5.5, color=col, ecolor=col, elinewidth=1.1, capsize=2, label="%s, pair momentum %s: observed − expected pairs per 1 GeV bin (bar = ±1σ = √expected)" % (nm, cut))
        ax.set_yscale("symlog", linthresh=lin, linscale=1.6); ax.set_yticks(ticks); ax.set_yticklabels([str(t) for t in ticks]); ax.set_ylim(ticks[0] * 2.2, ticks[-1] * 2.2); ax.set_ylabel("observed − expected (pairs)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
        def reg(a, b_): k = (M >= a) & (M <= b_); return "%d–%d GeV: %d / %.0f pairs, %+d, %+.1fσ" % (a, b_, o[k].sum(), b[k].sum(), o[k].sum() - b[k].sum(), (o[k].sum() - b[k].sum()) / np.sqrt(b[k].sum()))
        ax.set_title("%s, pair momentum %s   |   %s   |   %s   |   %s" % (nm, cut, reg(122, 128), reg(192, 201), reg(273, 282)), fontsize=13, loc="left")
        ax.set_xlim(109, 401); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 1), minor=True); ax.tick_params(length=5, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
        ax.set_xlabel("two-photon mass (GeV)"); f = os.path.join(H, "figs", "fig_points_pairs_%s_%s.png" % (tag, sn)); fig.savefig(f, dpi=80); plt.close(fig); print(os.path.basename(f))
