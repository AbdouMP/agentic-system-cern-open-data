"""A larger figure of the 197 GeV excess: the spectra with their sideband fits (top) and the data minus the fit with its
statistical band (bottom), ATLAS and certified CMS. Real counts only; nothing is smoothed. New file, the earlier figure is kept."""
import os, sys, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
from scipy.optimize import minimize
OUT = os.path.join(HERE, "..", "out", "auto"); A_COL, C_COL, INK, GREY = "#257de0", "#f47230", "#222222", "#8a8a8a"; M0 = 197.0
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "pdf.fonttype": 42, "figure.facecolor": "white"})
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]; mA = A[A[:, ca["ptpair"]] < 5, ca["mass"]]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c = {k: i for i, k in enumerate(t[0]["cols"])}; r = np.concatenate([x["rows"] for x in t]); r = r[r[:, c["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r[:, c["run"]], r[:, c["lumi"]])]); r = r[ok]; mC = r[r[:, c["ptpair"]] < 5, c["mass"]]
def fit(m, res):
    edges = np.arange(M0 - 12 * res, M0 + 12 * res + 1e-9, res); h, _ = np.histogram(m, edges); x = .5 * (edges[1:] + edges[:-1]); sig = abs(x - M0) < 2 * res
    u = (x - x.mean()) / (x.max() - x.min()); Am = np.vander(u, 4, increasing=True); f = lambda p: (np.exp(Am[~sig] @ p) - h[~sig] * (Am[~sig] @ p)).sum()
    p0 = np.zeros(4); p0[0] = np.log(h.mean()); mu = np.exp(Am @ minimize(f, p0, method="BFGS").x); return edges, x, h, mu, sig
fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.0)); fig.subplots_adjust(left=0.11, right=0.98, bottom=0.10, top=0.93, wspace=0.28, hspace=0.42)
for j, (nm, m, res, col) in enumerate((("ATLAS", mA, scan.CHANNELS["atlas_gamgam"]["res"](M0), A_COL), ("CMS", mC, scan.CHANNELS["cms_gamgam"]["res"](M0), C_COL))):
    e, x, h, mu, sig = fit(m, res); obs, exp = h[sig].sum(), mu[sig].sum()
    a = axs[0, j]; a.step(e, np.r_[h, h[-1]], where="post", color=col, lw=2.0); a.plot(x, mu, color=INK, lw=1.5); a.axvspan(M0 - 2 * res, M0 + 2 * res, color=col, alpha=0.12, lw=0)
    a.set_xlim(e[0], e[-1]); a.set_ylim(0, None); a.set_title(f"{nm}: {obs} observed, {exp:.0f} expected", fontsize=11, loc="left"); a.set_xlabel("two-photon mass (GeV)")
    b = axs[1, j]; b.fill_between(np.repeat(e, 2)[1:-1], np.repeat(-np.sqrt(mu), 2), np.repeat(np.sqrt(mu), 2), color=GREY, alpha=0.25, lw=0); b.step(e, np.r_[h - mu, (h - mu)[-1]], where="post", color=col, lw=2.0)
    b.axhline(0, color=GREY, lw=0.9); b.axvspan(M0 - 2 * res, M0 + 2 * res, color=col, alpha=0.12, lw=0); b.set_xlim(e[0], e[-1]); b.set_title(f"{nm}: excess of {obs - exp:+.0f} pairs", fontsize=11, loc="left"); b.set_xlabel("two-photon mass (GeV)")
    for q in (a, b): q.xaxis.set_major_locator(MaxNLocator(3)); q.yaxis.set_major_locator(MaxNLocator(3)); q.set_box_aspect(0.68); q.tick_params(length=4, width=1.0)
axs[0, 0].set_ylabel("pairs per bin"); axs[1, 0].set_ylabel("pairs − fit")
fig.savefig(os.path.join(HERE, "figs", "fig_excess197.pdf")); fig.savefig(os.path.join(HERE, "figs", "fig_excess197.png"), dpi=660)
