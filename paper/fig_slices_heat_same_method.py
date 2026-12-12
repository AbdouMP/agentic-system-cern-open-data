"""Heat maps of the photon-pair spectrum by slice of pair momentum, one figure per experiment, same method and same colour scale:
separate 1 GeV bins (no smoothing), one smooth curve per slice over 140-260 GeV, colour = (observed - curve)/sqrt(curve) in sigma.
ATLAS 2015+2016 (table atlas_gamgam) and CMS 2016 at all pair momenta (table cms_gamgam, runs of the certified list).
Writes figs/fig_slices_heat_same_method_1_atlas.png and _2_cms.png, and the numbers to fig_slices_heat_same_method.csv"""
import os, sys, io, json, csv, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
SL = [(0, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 100), (100, 1e9), (0, 1e9)]; LAB = ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100", "all"]
INK = "#222222"; plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"}); rows = []
for tag, name, r in (("1_atlas", "ATLAS 2015+2016, 13 TeV", A), ("2_cms", "CMS 2016, 13 TeV", C)):
    Z = []
    for (lo, hi), lab in zip(SL, LAB):
        cc, n, mu, sc = T.curve(r[(r[:, 3] >= lo) & (r[:, 3] < hi), 0], 140); z = (n - mu) / np.sqrt(mu); Z.append(z)
        for i in range(len(cc)): rows.append([name, lab, "%d-%d" % (cc[i] - .5, cc[i] + .5), int(n[i]), round(mu[i], 1), round(z[i], 2)])
    Z = np.array(Z); k = (cc > 160) & (cc < 240)
    fig, ax = plt.subplots(figsize=(26, 6.6)); fig.subplots_adjust(left=0.09, right=1.03, bottom=0.13, top=0.90)
    im = ax.imshow(Z[:, k], aspect="auto", cmap="jet", vmin=-3, vmax=3, extent=[160, 240, len(SL), 0], interpolation="nearest"); ax.axhline(len(SL) - 1, color="white", lw=3)
    ax.set_yticks(np.arange(len(SL)) + .5); ax.set_yticklabels(LAB); ax.set_ylabel("pair momentum (GeV)"); ax.set_xticks(np.arange(160, 241, 5)); ax.set_xticks(np.arange(160, 241, 1), minor=True); ax.set_xlabel("two-photon mass (GeV), 1 GeV bins, not smoothed")
    for g in (183, 188, 190, 201): ax.axvline(g, color="white", lw=1.2, ls="--")
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, -2, -1, 0, 1, 2, 3]); cb.set_label("observed − curve, in σ per 1 GeV bin")
    ax.set_title("%s — photon pairs by slice of pair momentum (white dashed lines: 183–188 GeV and 190–201 GeV)" % name, fontsize=13, loc="left"); fig.savefig(os.path.join(HERE, "figs", "fig_slices_heat_same_method_%s.png" % tag), dpi=110); plt.close(fig)
    w = (cc > 190) & (cc < 201); print(name, "| mean sigma per bin at 190-201 GeV by slice:", " ".join("%s %+.2f" % (l, Z[i, w].mean()) for i, l in enumerate(LAB)), "| bins above zero of 11:", " ".join("%d" % (Z[i, w] > 0).sum() for i in range(len(LAB))))
csv.writer(open(os.path.join(HERE, "fig_slices_heat_same_method.csv"), "w")).writerows([["experiment", "pair momentum slice (GeV)", "mass bin (GeV)", "observed (pairs)", "curve (pairs)", "difference (sigma)"]] + rows)
