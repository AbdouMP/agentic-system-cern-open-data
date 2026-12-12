"""Significance per slice of pair momentum, one plot per figure. ATLAS 2016 (blue) and CMS 2016 (orange) together in each plot.
Slices: below 3 GeV, 3 to 5 GeV, 5 to 10 GeV, above 10 GeV. Two mass views: the Higgs boson (110-150 GeV) and 170-225 GeV.
Each point = one separate 1 GeV bin, significance = (observed - expected) / sqrt(expected), not smoothed; points linked by straight lines.
Observed and expected pairs of a slice are differences of the cumulative columns of two_photon_unsmoothed_all_data.csv.
Also prints the significance of the whole regions per slice. Writes figs/fig_slice_<view>_<slice>.png and slices_significance.csv"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"
def get(nm, cut): k = "%s, pair momentum %s: " % (nm, cut); return np.array([float(r[k + "observed (pairs)"]) for r in R]), np.array([float(r[k + "expected (pairs)"]) for r in R])
def slices(nm):
    c3, c5, c10, ca = get(nm, "below 3 GeV"), get(nm, "below 5 GeV"), get(nm, "below 10 GeV"), get(nm, "all pair momenta"); d = lambda a, b: (a[0] - b[0], a[1] - b[1])
    return [("below 3 GeV", "1_below3", c3), ("3 to 5 GeV", "2_3to5", d(c5, c3)), ("5 to 10 GeV", "3_5to10", d(c10, c5)), ("above 10 GeV", "4_above10", d(ca, c10))]
SA, SC = slices("ATLAS 2016"), slices("CMS 2016"); REG = [("Higgs boson 122–128 GeV", 122, 128), ("188–197 GeV", 188, 197), ("192–201 GeV", 192, 201), ("273–282 GeV", 273, 282)]
def sig(o, b, lo, hi): k = (M >= lo) & (M <= hi); return o[k].sum(), b[k].sum(), (o[k].sum() - b[k].sum()) / np.sqrt(b[k].sum())
rows = [["region", "slice of pair momentum", "ATLAS 2016 observed (pairs)", "ATLAS 2016 expected (pairs)", "ATLAS 2016 significance (sigma)", "CMS 2016 observed (pairs)", "CMS 2016 expected (pairs)", "CMS 2016 significance (sigma)", "added observed (pairs)", "added expected (pairs)", "added significance (sigma)"]]
for lab, lo, hi in REG:
    print("== %s" % lab)
    for (sl, tag, (oa, ba)), (_, _, (oc, bc)) in zip(SA, SC):
        a, c, s = sig(oa, ba, lo, hi), sig(oc, bc, lo, hi), sig(oa + oc, ba + bc, lo, hi); rows.append([lab, sl, int(a[0]), round(a[1], 1), round(a[2], 2), int(c[0]), round(c[1], 1), round(c[2], 2), int(s[0]), round(s[1], 1), round(s[2], 2)])
        print("   %-13s ATLAS %6d / %8.1f pairs %+5.1fσ | CMS %6d / %8.1f pairs %+5.1fσ | added %6d / %8.1f pairs %+5.1fσ" % (sl, *a, *c, *s))
csv.writer(open(os.path.join(H, "slices_significance.csv"), "w", newline="")).writerows(rows)
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for view, x0, x1, band, bl in (("higgs", 110, 150, (121.5, 128.5), "Higgs boson"), ("195", 170, 225, (191.5, 201.5), "192–201 GeV")):
    for (sl, tag, (oa, ba)), (_, _, (oc, bc)) in zip(SA, SC):
        fig, ax = plt.subplots(figsize=(20, 6.2)); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.12, top=0.88); k = (M >= x0) & (M <= x1)
        ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.axvspan(*band, color="#2a9d5c" if view == "higgs" else "#d62728", alpha=0.09, lw=0)
        for (o, b), col, nm, dx in (((oa, ba), "#257de0", "ATLAS 2016", -0.08), ((oc, bc), "#f47230", "CMS 2016", 0.08)):
            z = (o - b) / np.sqrt(b); s = sig(o, b, band[0] + .5, band[1] - .5); ax.plot(M[k] + dx, z[k], ls="-", lw=1.0, marker="o", ms=6, color=col, label="%s — in the shaded region: %d / %.1f pairs, %+.1fσ" % (nm, *s))
        ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.set_xlim(x0 - .5, x1 + .5); ax.set_xticks(np.arange(x0, x1 + 1, 5)); ax.set_xticks(np.arange(x0, x1 + 1, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
        ax.set_title("Pair momentum %s — %s view — one point per 1 GeV bin, not smoothed" % (sl, bl), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_slice_%s_%s.png" % (view, tag)), dpi=110); plt.close(fig)
print("figures written")
