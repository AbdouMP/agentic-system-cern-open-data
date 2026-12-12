"""Bin-by-bin view in 1 GeV steps, pair momentum below 5 GeV: observed pairs and the smooth expectation (top),
and their difference with the one-sigma band (bottom), for the three samples. Uses per_bin_table.json. New file."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(os.path.join(HERE, "per_bin_table.json")))
COL = ["#257de0", "#f47230", "#2a9d5c"]; INK, GREY = "#222222", "#8a8a8a"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4)); fig.subplots_adjust(left=0.07, right=0.985, bottom=0.09, top=0.93, wspace=0.26, hspace=0.38)
for j, (s, nm) in enumerate((("atlas", "ATLAS, 13 TeV"), ("cms16", "CMS 2016, 13 TeV (certified)"), ("cms12", "CMS 2012, 8 TeV (mixed)"))):
    lo = np.array(D[s]["mass_low"]); o = np.array(D[s]["observed"], float); e = np.array(D[s]["expected"]); k = (lo >= 178) & (lo < 214); x = lo[k] + .5; edges = np.r_[lo[k], lo[k][-1] + 1]
    a = axs[0, j]; a.stairs(o[k], edges, color=COL[j], lw=1.9, label="observed", baseline=None); a.set_ylim(0, None); a.plot(x, e[k], color=INK, lw=1.4, ls="--", label="expected (smooth curve)")
    a.set_title(nm, fontsize=11, loc="left"); a.legend(frameon=False, fontsize=9, loc="upper right")
    b = axs[1, j]; b.fill_between(x, -np.sqrt(e[k]), np.sqrt(e[k]), color=GREY, alpha=0.25, lw=0, step="mid"); b.stairs(o[k] - e[k], edges, color=COL[j], lw=1.9, baseline=None); b.axhline(0, color=GREY, lw=0.9)
    b.set_xlabel("two-photon mass (GeV), 1 GeV bins")
    for ax in (a, b): ax.set_xlim(178, 214); ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4)); ax.set_box_aspect(0.66); ax.tick_params(length=4, width=1.0)
axs[0, 0].set_ylabel("pairs per GeV"); axs[1, 0].set_ylabel("observed − expected (pairs per GeV)")
fig.savefig(os.path.join(HERE, "figs", "fig_per_bin.png"), dpi=200); fig.savefig(os.path.join(HERE, "figs", "fig_per_bin.pdf"))
