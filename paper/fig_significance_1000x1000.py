"""SIGNIFICANCE version of the 1000 by 1000 map. 1000 mass bins (logarithmic, 105-3000 GeV) by 1000 slices of pair momentum with
equal numbers of pairs. Expected pairs per cell: the 1000 slices are grouped in 20 bands of 50; in each band one smooth curve
(exp of a degree-6 polynomial in log mass) is fitted to the band's mass spectrum, and each slice gets that shape scaled to its own
total. Colour = how far the observed count is from the expected one, in sigma, computed from the exact counting (Poisson)
probability because the cells hold very few pairs. No smoothing of the data. A strip at the bottom shows every column with all
slices added (a particle = one mass at every pair momentum = a vertical line, clearest in this strip).
The fit starts at 105 GeV: below it the Z boson (CMS) and the trigger switching on (ATLAS) cannot be described by a smooth curve.
Writes figs/fig_significance_1000x1000_atlas_over_cms.png"""
import os, sys, io, json, contextlib, numpy as np
from scipy.optimize import minimize; from scipy.stats import poisson, norm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
NX = NY = 1000; NB = 20; LO, HI = 105., 3000.; INK = "#222222"; xp = lambda v: np.log(np.asarray(v, float) / LO) / np.log(HI / LO) * NX; cen = LO * (HI / LO) ** ((np.arange(NX) + .5) / NX); u = np.log(cen / 400.)
def fit(n):
    nll = lambda p: np.sum(np.exp(np.clip(np.polyval(p, u), -60, 50)) - n * np.polyval(p, u)); k = n > 0; p0 = np.polyfit(u[k], np.log(n[k]), 6, w=np.sqrt(n[k])); q = minimize(nll, p0, method="BFGS", options=dict(maxiter=400))
    return np.exp(np.clip(np.polyval(q.x if np.isfinite(q.fun) and q.fun <= nll(p0) else p0, u), -60, 50))
def zpois(n, mu):   # signed sigma from the exact counting probability (mid-p)
    mu = np.maximum(mu, 1e-12); up = poisson.sf(n, mu) + .5 * poisson.pmf(n, mu); return norm.isf(np.clip(up, 1e-300, 1 - 1e-16))
plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, axs = plt.subplots(2, 1, figsize=(26, 46)); fig.subplots_adjust(left=0.07, right=1.0, bottom=0.03, top=0.975, hspace=0.07); STRIP = 60
for ax, name, r in ((axs[0], "ATLAS 2015+2016, 13 TeV", A), (axs[1], "CMS 2016, 13 TeV", C)):
    r = r[(r[:, 0] >= LO) & (r[:, 0] < HI)]; q = np.quantile(r[:, 3], np.linspace(0, 1, NY + 1)); q[-1] += 1e-6; row = np.clip(np.searchsorted(q, r[:, 3], side="right") - 1, 0, NY - 1); col = np.clip(xp(r[:, 0]).astype(int), 0, NX - 1)
    N = np.zeros((NY, NX)); np.add.at(N, (row, col), 1); MU = np.zeros_like(N)
    for b in range(NB):
        s = slice(b * NY // NB, (b + 1) * NY // NB); shape = fit(N[s].sum(0)); MU[s] = shape / shape.sum() * N[s].sum(1, keepdims=True)
    Z = zpois(N, MU); zc = (N.sum(0) - MU.sum(0)) / np.sqrt(MU.sum(0)); ok = MU.sum(0) > 20; full = np.vstack([Z, np.tile(np.where(ok, zc, 0.), (STRIP, 1))])
    im = ax.imshow(full, aspect="auto", cmap="jet", vmin=-3, vmax=3, extent=[0, NX, NY + STRIP, 0], interpolation="nearest"); ax.axhline(NY, color="white", lw=3)
    tv = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200]; ax.set_yticks([np.searchsorted(q, v) for v in tv] + [NY + STRIP / 2]); ax.set_yticklabels(["%g" % v for v in tv] + ["all"]); ax.set_ylabel("pair momentum (GeV) — 1000 slices with equal numbers of pairs")
    xt = [105, 115, 125, 140, 160, 180, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000, 3000]; ax.set_xticks(xp(xt)); ax.set_xticklabels(["%d" % v for v in xt])
    ax.plot(xp([125, 183, 188, 190, 201]), [0] * 5, "o", color="red", ms=9, mec="white", mew=0.8, clip_on=False, zorder=10); ax.set_ylim(NY + STRIP, 0)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, -2, -1, 0, 1, 2, 3]); cb.set_label("observed − expected, in σ per cell")
    ax.set_title("%s — significance per cell, 1000 × 1000, %d pairs (red points on top: Higgs boson 125, then 183, 188, 190, 201 GeV)" % (name, len(r)), fontsize=15, loc="left")
    sc = np.std(zc[ok]); best = np.argsort(-np.where(ok, zc, -9))[:5]; wid = lambda g: (xp(g * .988) < np.arange(NX) + .5) & (np.arange(NX) + .5 < xp(g * 1.012))
    print(name, "| pairs %d | scatter of the 'all' strip %.2f (1 = pure counting noise) | cells beyond 3 sigma: %.3f%% (noise alone: 0.27%%)" % (len(r), sc, 100 * (np.abs(Z) > 3).mean()))
    for g in (125, 185.5, 196, 201): w = wid(g); print("   %.1f GeV (+-1.2%%): all slices %d / %.1f pairs, %+.1f sigma | slices-bands above expectation: %d of %d" % (g, N[:, w].sum(), MU[:, w].sum(), (N[:, w].sum() - MU[:, w].sum()) / np.sqrt(MU[:, w].sum()), sum(N[b * 50:(b + 1) * 50][:, w].sum() > MU[b * 50:(b + 1) * 50][:, w].sum() for b in range(NB)), NB))
    print("   five highest single columns of the 'all' strip: " + ", ".join("%.1f GeV %+.1f" % (cen[i], zc[i]) for i in best))
axs[1].set_xlabel("two-photon mass (GeV), logarithmic axis, 1000 bins, not smoothed"); fig.savefig(os.path.join(HERE, "figs", "fig_significance_1000x1000_atlas_over_cms.png"), dpi=100)
