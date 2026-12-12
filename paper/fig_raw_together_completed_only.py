"""RAW map of ONLY the samples that are complete at every mass: ATLAS 2015 + 2016 and CMS 2016, added in one picture.
(CMS 2011, 2012 and 2015 are left out until their every-mass reading is finished.) Same drawing as fig_raw_together_*:
observed pairs only, mass 60-1000 GeV and pair momentum 0-250 GeV in equal steps of 0.25 GeV, each row with its own colour window.
Writes figs/fig_raw_together_10_completed_only_atlas_plus_cms2016.png"""
import os, sys, io, json, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
a = T.load("atlas_gamgam", ["mass", "ptpair", "pt1", "pt2"]); m = a[:, 0]; A = a[(a[:, 2] > .35 * m) & (a[:, 3] > .25 * m) & (a[:, 2] > 25) & (a[:, 3] > 25)][:, :2]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 5] != 0) & (c[:, 2] > m / 3) & (c[:, 3] > m / 4) & np.isin(c[:, 4].astype(int), good)][:, :2]
r = np.concatenate([A, C]); NX, NY = 3760, 1000; LO, HI, PMAX = 60., 1000., 250.; INK = "#222222"; xp = lambda v: (np.asarray(v, float) - LO) / (HI - LO) * NX
plt.rcParams.update({"font.size": 22, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
r = r[(r[:, 0] >= LO) & (r[:, 0] < HI) & (r[:, 1] < PMAX)]; row = np.clip((r[:, 1] / PMAX * NY).astype(int), 0, NY - 1); col = np.clip(xp(r[:, 0]).astype(int), 0, NX - 1)
N = np.zeros((NY, NX)); np.add.at(N, (row, col), 1); lo = N.min(1, keepdims=True); hi = N.max(1, keepdims=True); Z = (N - lo) / np.maximum(hi - lo, 1)
fig, ax = plt.subplots(figsize=(80, 24)); fig.subplots_adjust(left=0.025, right=1.03, bottom=0.07, top=0.93)
im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=0, vmax=1, extent=[0, NX, NY, 0], interpolation="nearest")
tv = list(range(0, 251, 10)); ax.set_yticks([v / PMAX * NY for v in tv]); ax.set_yticklabels(["%d" % v for v in tv]); ax.set_ylabel("pair momentum (GeV), equal steps of 0.25 GeV")
xt = list(range(60, 1001, 20)); ax.set_xticks(xp(xt)); ax.set_xticklabels(["%d" % v for v in xt]); ax.set_xticks(xp(np.arange(60, 1001, 5)), minor=True); ax.set_xlabel("two-photon mass (GeV), equal steps of 0.25 GeV, not smoothed")
cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[0, 1]); cb.ax.set_yticklabels(["row's\nlowest", "row's\nhighest"]); cb.set_label("observed pairs per cell")
ax.set_title("Only the samples complete at every mass: ATLAS 2015 + 2016 and CMS 2016, in one\nRAW observed pairs: %d shown (ATLAS %d, CMS 2016 %d)" % (len(r), ((A[:, 0] >= LO) & (A[:, 0] < HI) & (A[:, 1] < PMAX)).sum(), ((C[:, 0] >= LO) & (C[:, 0] < HI) & (C[:, 1] < PMAX)).sum()), fontsize=22, loc="left")
fig.savefig(os.path.join(HERE, "figs", "fig_raw_together_10_completed_only_atlas_plus_cms2016.png"), dpi=60); print("pairs", len(r))
