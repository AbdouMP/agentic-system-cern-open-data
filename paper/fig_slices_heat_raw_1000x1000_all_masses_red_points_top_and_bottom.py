"""Version with NO vertical lines: red points on the top AND bottom edges at the Z boson (91 GeV), 125, 183, 188, 190, 201 GeV.
1000 by 1000 over ALL masses: RAW observed photon pairs in 1000 mass bins from 60 to 3000 GeV (logarithmic axis, each bin 0.39%
of the mass) by 1000 slices of pair momentum with equal numbers of pairs. Each row has its own colour window (row's lowest to
row's highest count), jet; no expected curve, no significance, no smoothing. ATLAS 2015+2016 on top, CMS 2016 under it.
Writes figs/fig_slices_heat_raw_10_1000x1000_all_masses_red_points_top_and_bottom.png"""
import os, sys, io, json, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
NX = NY = 1000; LO, HI = 60., 3000.; INK = "#222222"
plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, axs = plt.subplots(2, 1, figsize=(26, 46)); fig.subplots_adjust(left=0.07, right=1.0, bottom=0.03, top=0.975, hspace=0.07); xp = lambda v: np.log(np.asarray(v, float) / LO) / np.log(HI / LO) * NX
for ax, name, r in ((axs[0], "ATLAS 2015+2016, 13 TeV", A), (axs[1], "CMS 2016, 13 TeV", C)):
    print(name, "all selected pairs %d, mass %.0f to %.0f GeV" % (len(r), r[:, 0].min(), r[:, 0].max())); r = r[(r[:, 0] >= LO) & (r[:, 0] < HI)]
    q = np.quantile(r[:, 3], np.linspace(0, 1, NY + 1)); q[-1] += 1e-6; row = np.clip(np.searchsorted(q, r[:, 3], side="right") - 1, 0, NY - 1); col = np.clip(xp(r[:, 0]).astype(int), 0, NX - 1)
    N = np.zeros((NY, NX)); np.add.at(N, (row, col), 1); lo = N.min(1, keepdims=True); hi = N.max(1, keepdims=True); Z = (N - lo) / np.maximum(hi - lo, 1)
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=0, vmax=1, extent=[0, NX, NY, 0], interpolation="nearest")
    tv = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200]; ax.set_yticks([np.searchsorted(q, v) for v in tv]); ax.set_yticklabels(["%g" % v for v in tv]); ax.set_ylabel("pair momentum (GeV) — 1000 slices with equal numbers of pairs")
    xt = [60, 70, 80, 90, 100, 110, 125, 140, 160, 180, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000, 3000]; ax.set_xticks(xp(xt)); ax.set_xticklabels(["%d" % v for v in xt])
    [ax.plot(xp([91.19, 125, 183, 188, 190, 201]), [yy] * 6, "o", color="red", ms=9, mec="white", mew=0.8, clip_on=False, zorder=10) for yy in (0, NY)]; ax.set_ylim(NY, 0)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[0, 1]); cb.ax.set_yticklabels(["row's lowest", "row's highest"]); cb.set_label("observed pairs per cell")
    ax.set_title("%s — RAW observed pairs, all masses 60–3000 GeV, 1000 × 1000 cells; %d pairs (%.2f per cell); %.0f%% of cells empty; fullest cell %d pairs (red points top and bottom: Z boson 91, Higgs boson 125, then 183, 188, 190, 201 GeV)" % (name, len(r), len(r) / 1e6, 100 * (N == 0).mean(), N.max()), fontsize=14, loc="left")
    print("   in 60-3000 GeV: %d pairs | per row %.0f | empty cells %.1f%% | max %d" % (len(r), len(r) / NY, 100 * (N == 0).mean(), N.max()))
axs[1].set_xlabel("two-photon mass (GeV), logarithmic axis, 1000 bins, not smoothed"); fig.savefig(os.path.join(HERE, "figs", "fig_slices_heat_raw_10_1000x1000_all_masses_red_points_top_and_bottom.png"), dpi=100)
