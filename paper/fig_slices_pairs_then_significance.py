"""For every slice of pair momentum, TWO separate figures: first the real pairs (observed points with their counting line, and the
expected pairs as a dashed line), then the significance. ATLAS 2016 (blue) and CMS 2016 (orange) together in each plot.
Nine slices: below 3, 3-5, 5-10, 10-20, 20-30, 30-50, 50-100, above 100 GeV... (all computed directly from the pairs, each slice
with its own expected curve from the local fit). Views: 195 GeV (170-225 GeV) and Higgs boson (110-150 GeV). Separate 1 GeV bins.
Writes figs/fig_slicepairs_<view>_<slice>.png, figs/fig_slicesig_<view>_<slice>.png and slices_all.npz / slices_all_significance.csv"""
import os, csv, numpy as np
from multiprocessing import Pool
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_csv_all_unsmoothed as A
H = A.HERE; M = A.MS; INK = "#222222"
SL = [("below 3 GeV", "1_below3", 0, 3), ("3 to 5 GeV", "2_3to5", 3, 5), ("5 to 10 GeV", "3_5to10", 5, 10), ("10 to 20 GeV", "4_10to20", 10, 20), ("20 to 30 GeV", "5_20to30", 20, 30), ("30 to 50 GeV", "6_30to50", 30, 50), ("50 to 100 GeV", "7_50to100", 50, 100), ("above 100 GeV", "8_above100", 100, 1e9)]
def job(t):
    nm, lo, hi = t; a, res, lod = A.S[nm]; h = np.histogram(a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0], A.EDGES)[0].astype(float); o = np.array([h[int(np.argmin(abs(A.XC - g)))] for g in M]); b = np.array([A.expected(h, res, g, lod) for g in M]); return o, b
if __name__ == "__main__":
    jobs = [(nm, lo, hi) for nm in ("ATLAS 2016", "CMS 2016") for _, _, lo, hi in SL]
    with Pool(6) as pool: R = dict(zip(jobs, pool.map(job, jobs)))
    np.savez(os.path.join(H, "slices_all.npz"), mass=M, **{"%s|%s|%s" % (nm, sl, w): R[(nm, lo, hi)][i] for nm in ("ATLAS 2016", "CMS 2016") for sl, _, lo, hi in SL for i, w in enumerate(("observed", "expected"))})
    sig = lambda o, b, lo, hi: (o[(M >= lo) & (M <= hi)].sum(), b[(M >= lo) & (M <= hi)].sum(), (o[(M >= lo) & (M <= hi)].sum() - b[(M >= lo) & (M <= hi)].sum()) / np.sqrt(b[(M >= lo) & (M <= hi)].sum()))
    rows = [["region", "slice of pair momentum", "ATLAS 2016 observed (pairs)", "ATLAS 2016 expected (pairs)", "ATLAS 2016 extra (pairs)", "ATLAS 2016 significance (sigma)", "CMS 2016 observed (pairs)", "CMS 2016 expected (pairs)", "CMS 2016 extra (pairs)", "CMS 2016 significance (sigma)"]]
    for lab, lo, hi in (("Higgs boson 122-128 GeV", 122, 128), ("188-197 GeV", 188, 197), ("192-201 GeV", 192, 201), ("273-282 GeV", 273, 282)):
        for sl, tag, a_, b_ in SL: x, y = sig(*R[("ATLAS 2016", a_, b_)], lo, hi), sig(*R[("CMS 2016", a_, b_)], lo, hi); rows.append([lab, sl, int(x[0]), round(x[1], 1), round(x[0] - x[1], 1), round(x[2], 2), int(y[0]), round(y[1], 1), round(y[0] - y[1], 1), round(y[2], 2)])
    csv.writer(open(os.path.join(H, "slices_all_significance.csv"), "w", newline="")).writerows(rows)
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
    for view, x0, x1, band, bl in (("195", 170, 225, (191.5, 201.5), "192–201 GeV"), ("higgs", 110, 150, (121.5, 128.5), "Higgs boson")):
        k = (M >= x0) & (M <= x1)
        for sl, tag, a_, b_ in SL:
            for kind in ("pairs", "sig"):
                fig, ax = plt.subplots(figsize=(20, 6.6)); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.11, top=0.89); ax.axvspan(*band, color="#2a9d5c" if view == "higgs" else "#d62728", alpha=0.09, lw=0)
                if kind == "sig": ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
                for nm, col, dx in (("ATLAS 2016", "#257de0", -0.08), ("CMS 2016", "#f47230", 0.08)):
                    o, b = R[(nm, a_, b_)]; s = sig(o, b, band[0] + .5, band[1] - .5)
                    if kind == "pairs":
                        ax.plot(M[k], b[k], color=col, lw=1.6, ls="--"); ax.errorbar(M[k] + dx, o[k], yerr=np.sqrt(np.maximum(o[k], 1)), ls="none", marker="o", ms=6, color=col, ecolor=col, elinewidth=1.1, capsize=2.5, label="%s: points = observed pairs, dashed = expected — shaded region: %d observed, %.1f expected, %+.0f extra pairs" % (nm, s[0], s[1], s[0] - s[1]))
                    else: ax.plot(M[k] + dx, ((o - b) / np.sqrt(b))[k], ls="-", lw=1.0, marker="o", ms=6, color=col, label="%s — shaded region: %d / %.1f pairs, %+.1fσ" % (nm, *s))
                if kind == "pairs": top = max(np.max((R[(n, a_, b_)][0] + np.sqrt(R[(n, a_, b_)][0]))[k]) for n in ("ATLAS 2016", "CMS 2016")); ax.set_ylim(0, 1.25 * top); ax.set_ylabel("pairs per 1 GeV bin")
                else: ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)")
                ax.set_xlim(x0 - .5, x1 + .5); ax.set_xticks(np.arange(x0, x1 + 1, 5)); ax.set_xticks(np.arange(x0, x1 + 1, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
                ax.set_title("Pair momentum %s — %s view — %s, one point per 1 GeV bin, not smoothed" % (sl, bl, "REAL PAIRS" if kind == "pairs" else "SIGNIFICANCE"), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_slice%s_%s_%s.png" % (kind, view, tag)), dpi=110); plt.close(fig)
    print("figures written:", 2 * 2 * len(SL))
