"""Higgs validation figure drawn as lines through the bin centres (not steps), with the statistical band. New file; the step version is kept."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
A_COL, C_COL, INK, GREY = "#257de0", "#f47230", "#222222", "#8a8a8a"; M0 = 125.1
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "pdf.fonttype": 42, "figure.facecolor": "white"})
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2)); fig.subplots_adjust(left=0.11, right=0.98, bottom=0.19, top=0.88, wspace=0.28)
for ax, (nm, ch, col) in zip(axs, (("ATLAS", "atlas_gamgam", A_COL), ("CMS", "cms_gamgam", C_COL))):
    r, c, _, _ = scan.load(ch); m = r[scan.CHANNELS[ch]["cut"](r, c), c["mass"]]; res = scan.CHANNELS[ch]["res"](M0)
    e = np.arange(M0 - 12 * res, M0 + 12 * res + 1e-9, res / 2); h, _ = np.histogram(m, e); x = .5 * (e[1:] + e[:-1]); sig = abs(x - M0) < 2 * res
    u = (x - x.mean()) / (x.max() - x.min()); Am = np.vander(u, 4, increasing=True); f = lambda p: (np.exp(Am[~sig] @ p) - h[~sig] * (Am[~sig] @ p)).sum()
    p0 = np.zeros(4); p0[0] = np.log(h.mean()); mu = np.exp(Am @ minimize(f, p0, method="BFGS").x)
    ax.fill_between(x, -np.sqrt(mu), np.sqrt(mu), color=GREY, alpha=0.25, lw=0); ax.plot(x, h - mu, color=col, lw=2.0); ax.axhline(0, color=GREY, lw=0.9); ax.axvspan(M0 - 2 * res, M0 + 2 * res, color=col, alpha=0.12, lw=0)
    ax.set_xlim(x[0], x[-1]); ax.set_title(f"{nm}: {h[sig].sum()} obs., {mu[sig].sum():.0f} exp.", fontsize=11, loc="left"); ax.set_xlabel("two-photon mass (GeV)")
    ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3)); ax.set_box_aspect(0.68); ax.tick_params(length=4, width=1.0)
axs[0].set_ylabel("pairs − fit")
fig.savefig(os.path.join(HERE, "figs", "fig_higgs_line.pdf")); fig.savefig(os.path.join(HERE, "figs", "fig_higgs_line.png"), dpi=450)
