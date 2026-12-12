"""The highest resolution the data have: EVERY photon pair drawn as one point at its exact measured mass and pair momentum.
No bins, no expected curve, no smoothing. ATLAS 2015+2016 on top, CMS 2016 (all pair momenta, runs of the certified list) under it.
Mass 176-210 GeV; pair momentum on a logarithmic axis so that the low values are spread out.
Writes figs/fig_every_pair_as_a_point_atlas_over_cms.png"""
import os, sys, io, json, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
INK = "#222222"; plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, axs = plt.subplots(2, 1, figsize=(34, 22), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.05, top=0.96, hspace=0.09)
for ax, name, r in ((axs[0], "ATLAS 2015+2016, 13 TeV", A), (axs[1], "CMS 2016, 13 TeV", C)):
    k = (r[:, 0] > 176) & (r[:, 0] < 210); ax.plot(r[k, 0], np.maximum(r[k, 3], .2), ".", color=INK, ms=2.6, mew=0, alpha=.75)
    ax.set_yscale("log"); ax.set_ylim(.2, 600); ax.set_xlim(176, 210); ax.set_yticks([.3, 1, 3, 5, 10, 20, 30, 50, 100, 300]); ax.set_yticklabels(["0.3", "1", "3", "5", "10", "20", "30", "50", "100", "300"]); ax.set_ylabel("pair momentum (GeV)")
    ax.set_xticks(np.arange(176, 211, 1)); ax.tick_params(labelbottom=True)
    for g in (183, 188, 190, 201): ax.axvline(g, color="#c00000", lw=1.3, ls="--")
    for y in (3, 5): ax.axhline(y, color="#1f5fbf", lw=1.0, ls=":")
    ax.set_title("%s — every photon pair as one point, %d pairs shown (red dashed: 183–188 and 190–201 GeV; blue dotted: 3 and 5 GeV)" % (name, k.sum()), fontsize=14, loc="left")
    print(name, "pairs drawn", k.sum(), "| below 5 GeV:", (k & (r[:, 3] < 5)).sum())
axs[1].set_xlabel("two-photon mass (GeV), exact value of each pair"); fig.savefig(os.path.join(HERE, "figs", "fig_every_pair_as_a_point_atlas_over_cms.png"), dpi=100)
