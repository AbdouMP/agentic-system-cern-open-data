"""SIGNIFICANCE map with exactly the layout of fig_slices_heat_raw_9 (all masses 60-3000 GeV, 1000 logarithmic mass bins by 1000
slices of pair momentum with equal numbers of pairs, ATLAS over CMS), red points on the top AND the bottom edge at the Z boson
(91 GeV), the Higgs boson (125 GeV), 183, 188, 190 and 201 GeV. Colour = observed minus expected in sigma per cell, from the exact
counting (Poisson) probability. The data are not smoothed.
Expected pairs per cell: the 1000 slices are grouped in 20 bands of 50 and each slice gets its band's shape scaled to its total.
  110-1000 GeV: one smooth curve per band (exp of a degree-6 Legendre polynomial in log mass);
  above 1000 GeV: straight continuation of that curve (power law);
  below 110 GeV: no smooth curve exists (Z boson, trigger switching on), so the level is interpolated from the band's own counts
                 8% to 20% lower and higher in mass. This makes a narrow peak show red with blue borders (ringing).
Writes figs/fig_significance_1000x1000_all_masses_atlas_over_cms.png"""
import os, sys, io, json, contextlib, numpy as np
from numpy.polynomial import legendre as L
from scipy.optimize import minimize; from scipy.stats import poisson, norm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
NX = NY = 1000; NB = 20; LO, HI = 60., 3000.; INK = "#222222"; xp = lambda v: np.log(np.asarray(v, float) / LO) / np.log(HI / LO) * NX; cen = LO * (HI / LO) ** ((np.arange(NX) + .5) / NX); lc = np.log(cen)
mid = (cen >= 110) & (cen < 1000); hi_ = cen >= 1000; low = cen < 110; u = 2 * (lc - np.log(110)) / (np.log(1000) - np.log(110)) - 1; V = L.legvander(u, 6); step = np.log(HI / LO) / NX; k1, k2 = int(round(np.log(1.08) / step)), int(round(np.log(1.20) / step))
def expected(n):
    nm, Vm = n[mid], V[mid]; f = lambda p: (lambda e: (np.sum(np.exp(e) - nm * e), Vm.T @ (np.exp(e) - nm)))(np.clip(Vm @ p, -60, 50)); k = nm > 0; p0 = np.linalg.lstsq(Vm[k] * np.sqrt(nm[k])[:, None], np.log(nm[k]) * np.sqrt(nm[k]), rcond=None)[0]
    q = minimize(f, p0, jac=True, method="BFGS", options=dict(maxiter=2000)); p = q.x if np.isfinite(q.fun) else p0; mu = np.zeros(NX); mu[mid] = np.exp(Vm @ p)
    j = np.where(mid)[0][-1]; slope = (np.log(mu[j]) - np.log(mu[j - 20])) / (lc[j] - lc[j - 20]); mu[hi_] = mu[j] * np.exp(slope * (lc[hi_] - lc[j]))
    cs = np.r_[0, np.cumsum(n)]
    for i in np.where(low)[0]:
        a0, a1, b0, b1 = i - k2, i - k1, i + k1, i + k2; R = (cs[b1 + 1] - cs[b0]) / (b1 - b0 + 1)
        if a0 >= 0: Lft = (cs[a1 + 1] - cs[a0]) / (a1 - a0 + 1); mu[i] = np.sqrt(max(Lft, 1e-3) * max(R, 1e-3))
        else: mu[i] = np.nan
    return mu
def zpois(n, mu):
    mu = np.maximum(mu, 1e-12); up = poisson.sf(n, mu) + .5 * poisson.pmf(n, mu); return norm.isf(np.clip(up, 1e-300, 1 - 1e-16))
plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"}); cmap = plt.get_cmap("jet").copy(); cmap.set_bad("white")
fig, axs = plt.subplots(2, 1, figsize=(26, 46)); fig.subplots_adjust(left=0.07, right=1.0, bottom=0.03, top=0.975, hspace=0.07); PTS = [91.19, 125, 183, 188, 190, 201]
for ax, name, r in ((axs[0], "ATLAS 2015+2016, 13 TeV", A), (axs[1], "CMS 2016, 13 TeV", C)):
    r = r[(r[:, 0] >= LO) & (r[:, 0] < HI)]; q = np.quantile(r[:, 3], np.linspace(0, 1, NY + 1)); q[-1] += 1e-6; row = np.clip(np.searchsorted(q, r[:, 3], side="right") - 1, 0, NY - 1); col = np.clip(xp(r[:, 0]).astype(int), 0, NX - 1)
    N = np.zeros((NY, NX)); np.add.at(N, (row, col), 1); MU = np.zeros_like(N)
    for b in range(NB):
        s = slice(b * NY // NB, (b + 1) * NY // NB); nb = N[s].sum(0); MU[s] = expected(nb) / nb.sum() * N[s].sum(1, keepdims=True)
    Z = np.where(np.isfinite(MU), zpois(N, np.nan_to_num(MU, nan=1.)), np.nan)
    im = ax.imshow(np.ma.masked_invalid(Z), aspect="auto", cmap=cmap, vmin=-3, vmax=3, extent=[0, NX, NY, 0], interpolation="nearest")
    tv = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200]; ax.set_yticks([np.searchsorted(q, v) for v in tv]); ax.set_yticklabels(["%g" % v for v in tv]); ax.set_ylabel("pair momentum (GeV) — 1000 slices with equal numbers of pairs")
    xt = [60, 70, 80, 90, 100, 110, 125, 140, 160, 180, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000, 3000]; ax.set_xticks(xp(xt)); ax.set_xticklabels(["%d" % v for v in xt])
    for y in (0, NY): ax.plot(xp(PTS), [y] * len(PTS), "o", color="red", ms=9, mec="white", mew=0.8, clip_on=False, zorder=10)
    ax.set_ylim(NY, 0); cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, -2, -1, 0, 1, 2, 3]); cb.set_label("observed − expected, in σ per cell")
    ax.set_title("%s — SIGNIFICANCE per cell, all masses 60–3000 GeV, 1000 × 1000 cells; red points top and bottom: Z 91, Higgs 125, 183, 188, 190, 201 GeV" % name, fontsize=14, loc="left")
    o = N.sum(0); e = MU.sum(0); zc = (o - e) / np.sqrt(e); okm = mid & (e > 20); print(name, "| scatter of whole columns at 110-1000 GeV: %.2f (1 = pure counting noise)" % np.nanstd(zc[okm]))
    for g, hw in ((91.19, .03), (125, .012), (185.5, .012), (196, .012)):
        w = (cen > g * (1 - hw)) & (cen < g * (1 + hw)); print("   %.1f GeV (+-%.1f%%): %d / %.1f pairs, %+.1f sigma | bands above expectation: %d of %d" % (g, 100 * hw, o[w].sum(), e[w].sum(), (o[w].sum() - e[w].sum()) / np.sqrt(e[w].sum()), sum(N[b * 50:(b + 1) * 50][:, w].sum() > MU[b * 50:(b + 1) * 50][:, w].sum() for b in range(NB)), NB))
axs[1].set_xlabel("two-photon mass (GeV), logarithmic axis, 1000 bins, not smoothed"); fig.savefig(os.path.join(HERE, "figs", "fig_significance_1000x1000_all_masses_atlas_over_cms.png"), dpi=100)
