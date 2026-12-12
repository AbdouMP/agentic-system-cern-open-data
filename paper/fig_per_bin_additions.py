"""The extra pairs, bin by bin (1 GeV), for the Higgs boson and for the candidate in the three samples. New file.
Each bar is observed minus expected pairs in one 1 GeV bin: coloured where pairs are added, grey where pairs are missing.
The expectation is a smooth curve, exp(cubic), fitted outside the marked region. The dotted lines are plus and minus one standard deviation."""
import os, sys, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import methods_table as M
HERE = os.path.dirname(os.path.abspath(__file__)); COL = ["#257de0", "#f47230", "#2a9d5c"]; INK, GREY = "#222222", "#9a9a9a"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
def perbin(m, lo, hi, ex_lo, ex_hi):
    e = np.arange(lo, hi + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (lo + hi)) / (.5 * (hi - lo)); X = np.vander(u, 4, increasing=True); side = (x < ex_lo) | (x > ex_hi)
    h, _ = np.histogram(m, e); b = np.zeros(4); b[0] = np.log(max(h.mean(), 1))
    for _ in range(80):
        mu = np.exp(X[side] @ b); d = np.linalg.solve(X[side].T @ (mu[:, None] * X[side]), X[side].T @ (h[side] - mu)); b += d
        if abs(d).max() < 1e-10: break
    return x, h.astype(float), np.exp(X @ b)
ROWS = [("higgs", "Higgs boson, all pairs", 105., 160., 119., 131., 110., 140.), ("candidate", "candidate, pair momentum below 5 GeV", 160., 240., 187., 205., 178., 214.)]
NM = [("atlas", "ATLAS, 13 TeV"), ("cms16", "CMS 2016, 13 TeV"), ("cms12", "CMS 2012, 8 TeV (mixed)")]
fig, axs = plt.subplots(2, 3, figsize=(12.0, 6.8)); fig.subplots_adjust(left=0.075, right=0.985, bottom=0.09, top=0.92, wspace=0.27, hspace=0.42); out = {}
for i, (t, lab, lo, hi, a, b, v0, v1) in enumerate(ROWS):
    for j, (s, nm) in enumerate(NM):
        m, pp, _ = M.sample(s, t); mm = m if t == "higgs" else m[pp < 5]; x, h, mu = perbin(mm, lo, hi, a, b); d = h - mu; k = (x > v0) & (x < v1); w = (x > a) & (x < b); ax = axs[i, j]
        ax.bar(x[k], np.where(d[k] > 0, d[k], 0), width=0.92, color=COL[j], lw=0); ax.bar(x[k], np.where(d[k] < 0, d[k], 0), width=0.92, color=GREY, lw=0)
        ax.plot(x[k], np.sqrt(mu[k]), color=INK, lw=1.0, ls=":"); ax.plot(x[k], -np.sqrt(mu[k]), color=INK, lw=1.0, ls=":"); ax.axhline(0, color=INK, lw=0.9)
        ax.axvspan(a, b, color=COL[j], alpha=0.07, lw=0); ax.set_xlim(v0, v1); ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4)); ax.set_box_aspect(0.66); ax.tick_params(length=4, width=1.0)
        tot = d[w].sum(); ax.set_title("%s\n%s: %+.0f pairs in %.0f–%.0f GeV" % (nm, "Higgs boson" if t == "higgs" else "candidate", tot, a, b), fontsize=10, loc="left"); ax.set_xlabel("two-photon mass (GeV), 1 GeV bins")
        out["%s %s" % (t, s)] = dict(region_GeV=[a, b], extra_pairs=round(float(tot), 1), expected_pairs=round(float(mu[w].sum()), 1), bins_above=int((d[w] > 0).sum()), bins=int(w.sum()))
    axs[i, 0].set_ylabel("extra pairs per GeV\n(observed − expected)")
fig.savefig(os.path.join(HERE, "figs", "fig_per_bin_additions.png"), dpi=200); fig.savefig(os.path.join(HERE, "figs", "fig_per_bin_additions.pdf")); print(json.dumps(out, indent=0))
