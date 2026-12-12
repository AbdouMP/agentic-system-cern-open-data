"""Finest COLOUR map the data allow: observed photon pairs counted in very small cells, 0.1 GeV in mass by 120 steps of pair momentum
(logarithmic, 0.3 to 600 GeV). Colour (jet) = number of observed pairs in the cell; empty cells are white. Raw counts only: no
expected curve, no significance, no smoothing. ATLAS 2015+2016 on top, CMS 2016 (all pair momenta) under it. Mass 176-210 GeV.
Writes figs/fig_finest_colour_map_2_smaller_cells_atlas_over_cms.png"""
import os, sys, io, json, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
XE = np.arange(176, 210.001, .1); YE = np.geomspace(.3, 600, 121); INK = "#222222"; cm = plt.get_cmap("jet").copy(); cm.set_bad("white")
plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, axs = plt.subplots(2, 1, figsize=(40, 26), sharex=True); fig.subplots_adjust(left=0.05, right=1.03, bottom=0.05, top=0.96, hspace=0.09)
for ax, name, r in ((axs[0], "ATLAS 2015+2016, 13 TeV", A), (axs[1], "CMS 2016, 13 TeV", C)):
    N = np.histogram2d(r[:, 0], np.maximum(r[:, 3], .31), [XE, YE])[0].T; im = ax.pcolormesh(XE, YE, np.ma.masked_equal(N, 0), cmap=cm, vmin=1, vmax=N.max(), shading="flat")
    ax.set_yscale("log"); ax.set_yticks([.3, 1, 3, 5, 10, 20, 30, 50, 100, 300]); ax.set_yticklabels(["0.3", "1", "3", "5", "10", "20", "30", "50", "100", "300"]); ax.set_ylabel("pair momentum (GeV)"); ax.set_xticks(np.arange(176, 211, 1)); ax.tick_params(labelbottom=True)
    for g in (183, 188, 190, 201): ax.axvline(g, color="black", lw=1.5, ls="--")
    for y in (3, 5): ax.axhline(y, color="black", lw=1.0, ls=":")
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("observed pairs in the cell (0.1 GeV of mass)")
    ax.set_title("%s — observed photon pairs in the finest cells; white = no pair (black dashed: 183–188 and 190–201 GeV; dotted: 3 and 5 GeV); largest cell %d pairs" % (name, N.max()), fontsize=14, loc="left")
axs[1].set_xlabel("two-photon mass (GeV), 0.1 GeV cells, not smoothed"); fig.savefig(os.path.join(HERE, "figs", "fig_finest_colour_map_2_smaller_cells_atlas_over_cms.png"), dpi=110)
