"""How the Higgs boson looks when it has only as many extra pairs as the candidate. New file.
Each sample is cut, in the order of the run numbers, into parts small enough that the Higgs boson adds about 70 pairs (ATLAS) or about 55 pairs (CMS 2016).
Top row: the Higgs boson in the part whose excess is closest to the candidate's, all pairs, 1 GeV bins. Bottom row: the candidate in the full sample, pair momentum below 5 GeV.
Bars: observed minus expected pairs per GeV; dotted lines: plus and minus one standard deviation."""
import os, sys, json, glob, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import methods_table as M
HERE = os.path.dirname(os.path.abspath(__file__)); COL = ["#257de0", "#f47230"]; INK, GREY = "#222222", "#9a9a9a"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
def perbin(m, lo, hi, a, b):
    e = np.arange(lo, hi + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (lo + hi)) / (.5 * (hi - lo)); X = np.vander(u, 4, increasing=True); side = (x < a) | (x > b)
    h, _ = np.histogram(m, e); c = np.zeros(4); c[0] = np.log(max(h.mean(), 1))
    for _ in range(80):
        mu = np.exp(X[side] @ c); d = np.linalg.solve(X[side].T @ (mu[:, None] * X[side]), X[side].T @ (h[side] - mu)); c += d
        if abs(d).max() < 1e-10: break
    return x, h.astype(float), np.exp(X @ c)
def runs(s):
    if s == "atlas": r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > 0.35 * m) & (r[:, 2] > 0.25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
    else: r = M.tables("cms_gamgam"); m = r[:, 0]; r = r[(r[:, 6] != 0) & (r[:, 1] > m / 3) & (r[:, 2] > m / 4)]
    return r[np.argsort(r[:, 4], kind="stable")]
fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.8)); fig.subplots_adjust(left=0.12, right=0.98, bottom=0.09, top=0.92, wspace=0.28, hspace=0.42); out = {}
for j, (s, nm, target) in enumerate((("atlas", "ATLAS, 13 TeV", 71.), ("cms16", "CMS 2016, 13 TeV", 56.))):
    r = runs(s); x, h, mu = perbin(r[:, 0], 105., 160., 121., 129.); w = (x > 121) & (x < 129); full = (h - mu)[w].sum(); n = max(int(round(full / target)), 1); parts = np.array_split(np.arange(len(r)), n); res = []
    for p in parts:
        xx, hh, mm = perbin(r[p, 0], 105., 160., 121., 129.); d = (hh - mm)[w].sum(); res.append((d, d / np.sqrt(mm[w].sum())))
    res = np.array(res); out[s] = dict(higgs_extra_pairs_full=round(float(full), 0), parts=n, share_of_data_per_part="1/%d" % n, extra_pairs_per_part_mean=round(float(res[:, 0].mean()), 1),
                                       sigma_per_part=[round(float(z), 1) for z in res[:, 1]], parts_above_2_sigma=int((res[:, 1] > 2).sum()), parts_negative=int((res[:, 1] < 0).sum()))
    ip = int(np.argmin(abs(res[:, 0] - target))); out[s]["part_shown"] = ip + 1     # the part whose Higgs excess is closest to the candidate's
    xx, hh, mm = perbin(r[parts[ip], 0], 105., 160., 121., 129.); d = hh - mm; k = (xx > 110) & (xx < 140); ax = axs[0, j]
    ax.bar(xx[k], np.where(d[k] > 0, d[k], 0), width=0.92, color=COL[j], lw=0); ax.bar(xx[k], np.where(d[k] < 0, d[k], 0), width=0.92, color=GREY, lw=0); ax.plot(xx[k], np.sqrt(mm[k]), color=INK, lw=1, ls=":"); ax.plot(xx[k], -np.sqrt(mm[k]), color=INK, lw=1, ls=":")
    ax.axvspan(121, 129, color=COL[j], alpha=0.07, lw=0); ax.set_xlim(110, 140); ax.set_title("%s\nHiggs boson, 1/%d of the data: %+.0f pairs, %+.1fσ" % (nm, n, res[ip, 0], res[ip, 1]), fontsize=9.5, loc="left")
    m, pp, _ = M.sample(s, "candidate"); xc, hc, mc = perbin(m[pp < 5], 160., 240., 187., 205.); d = hc - mc; k = (xc > 178) & (xc < 214); wc = (xc > 187) & (xc < 205); ax2 = axs[1, j]
    ax2.bar(xc[k], np.where(d[k] > 0, d[k], 0), width=0.92, color=COL[j], lw=0); ax2.bar(xc[k], np.where(d[k] < 0, d[k], 0), width=0.92, color=GREY, lw=0); ax2.plot(xc[k], np.sqrt(mc[k]), color=INK, lw=1, ls=":"); ax2.plot(xc[k], -np.sqrt(mc[k]), color=INK, lw=1, ls=":")
    ax2.axvspan(187, 205, color=COL[j], alpha=0.07, lw=0); ax2.set_xlim(178, 214); ax2.set_title("%s\ncandidate, all the data: %+.0f pairs, %+.1fσ" % (nm, d[wc].sum(), d[wc].sum() / np.sqrt(mc[wc].sum())), fontsize=9.5, loc="left")
    out[s].update(candidate_extra_pairs=round(float(d[wc].sum()), 0), candidate_expected_pairs=round(float(mc[wc].sum()), 0), higgs_expected_pairs_in_window_per_part=round(float(mm[w].sum()), 0))
    for a in (ax, ax2): a.axhline(0, color=INK, lw=0.9); a.xaxis.set_major_locator(MaxNLocator(4)); a.yaxis.set_major_locator(MaxNLocator(4)); a.set_box_aspect(0.66); a.tick_params(length=4, width=1.0); a.set_xlabel("two-photon mass (GeV), 1 GeV bins")
for i in (0, 1): axs[i, 0].set_ylabel("extra pairs per GeV\n(observed − expected)")
fig.savefig(os.path.join(HERE, "figs", "fig_higgs_at_70.png"), dpi=200); fig.savefig(os.path.join(HERE, "figs", "fig_higgs_at_70.pdf")); json.dump(out, open(os.path.join(HERE, "fig_higgs_at_70.json"), "w"), indent=1); print(json.dumps(out))
