"""More slices of pair momentum above 10 GeV (the earlier figures had one slice "above 10 GeV"): 10-20, 20-30, 30-50, 50-100 and
above 100 GeV. ATLAS 2016 and CMS 2016, separate 1 GeV bins, expected pairs from the same local fit as before, computed for each
slice by itself. One plot per figure (ATLAS blue, CMS orange together), Higgs boson view and 195 GeV view; table of significances.
Writes figs/fig_slice_<view>_<slice>.png and slices_above10_significance.csv"""
import os, csv, numpy as np
from multiprocessing import Pool
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_csv_all_unsmoothed as A
H = A.HERE; M = A.MS; INK = "#222222"; SL = [("10 to 20 GeV", "5_10to20", 10, 20), ("20 to 30 GeV", "6_20to30", 20, 30), ("30 to 50 GeV", "7_30to50", 30, 50), ("50 to 100 GeV", "8_50to100", 50, 100), ("above 100 GeV", "9_above100", 100, 1e9)]
def job(t):
    nm, lo, hi = t; a, res, lod = A.S[nm]; h = np.histogram(a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0], A.EDGES)[0].astype(float); o = np.array([h[int(np.argmin(abs(A.XC - g)))] for g in M]); b = np.array([A.expected(h, res, g, lod) for g in M]); return o, b
if __name__ == "__main__":
    jobs = [(nm, lo, hi) for nm in ("ATLAS 2016", "CMS 2016") for _, _, lo, hi in SL]
    with Pool(6) as pool: R = dict(zip(jobs, pool.map(job, jobs)))
    REG = [("Higgs boson 122–128 GeV", 122, 128), ("188–197 GeV", 188, 197), ("192–201 GeV", 192, 201), ("273–282 GeV", 273, 282)]
    def sig(o, b, lo, hi): k = (M >= lo) & (M <= hi); return o[k].sum(), b[k].sum(), (o[k].sum() - b[k].sum()) / np.sqrt(b[k].sum())
    rows = [["region", "slice of pair momentum", "ATLAS 2016 observed (pairs)", "ATLAS 2016 expected (pairs)", "ATLAS 2016 significance (sigma)", "CMS 2016 observed (pairs)", "CMS 2016 expected (pairs)", "CMS 2016 significance (sigma)", "added significance (sigma)"]]
    for lab, lo, hi in REG:
        print("== %s" % lab)
        for sl, tag, a_, b_ in SL:
            (oa, ba), (oc, bc) = R[("ATLAS 2016", a_, b_)], R[("CMS 2016", a_, b_)]; x, y, s = sig(oa, ba, lo, hi), sig(oc, bc, lo, hi), sig(oa + oc, ba + bc, lo, hi); rows.append([lab, sl, int(x[0]), round(x[1], 1), round(x[2], 2), int(y[0]), round(y[1], 1), round(y[2], 2), round(s[2], 2)])
            print("   %-14s ATLAS %6d / %8.1f pairs %+5.1fσ | CMS %6d / %8.1f pairs %+5.1fσ | added %+5.1fσ" % (sl, *x, *y, s[2]))
    csv.writer(open(os.path.join(H, "slices_above10_significance.csv"), "w", newline="")).writerows(rows)
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
    for view, x0, x1, band, bl in (("higgs", 110, 150, (121.5, 128.5), "Higgs boson"), ("195", 170, 225, (191.5, 201.5), "192–201 GeV")):
        for sl, tag, a_, b_ in SL:
            fig, ax = plt.subplots(figsize=(20, 6.2)); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.12, top=0.88); k = (M >= x0) & (M <= x1)
            ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.axvspan(*band, color="#2a9d5c" if view == "higgs" else "#d62728", alpha=0.09, lw=0)
            for nm, col, dx in (("ATLAS 2016", "#257de0", -0.08), ("CMS 2016", "#f47230", 0.08)):
                o, b = R[(nm, a_, b_)]; z = (o - b) / np.sqrt(b); s = sig(o, b, band[0] + .5, band[1] - .5); ax.plot(M[k] + dx, z[k], ls="-", lw=1.0, marker="o", ms=6, color=col, label="%s — in the shaded region: %d / %.1f pairs, %+.1fσ" % (nm, *s))
            ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.set_xlim(x0 - .5, x1 + .5); ax.set_xticks(np.arange(x0, x1 + 1, 5)); ax.set_xticks(np.arange(x0, x1 + 1, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
            ax.set_title("Pair momentum %s — %s view — one point per 1 GeV bin, not smoothed" % (sl, bl), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_slice_%s_%s.png" % (view, tag)), dpi=110); plt.close(fig)
    print("figures written")
