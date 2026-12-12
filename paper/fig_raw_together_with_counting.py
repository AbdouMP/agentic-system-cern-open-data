"""ATLAS 2015 + 2016 and CMS 2016 (the samples complete at every mass), not added: for each experiment the RAW map and, directly
under it, the COUNTING: observed pairs in each 0.25 GeV mass bin, all pair momenta 0-250 GeV added (no curve, no smoothing).
Writes figs/fig_raw_together_12_atlas_over_cms_with_counting.png and two CSV files:
  raw_map_counting_per_mass_bin.csv   one row per 0.25 GeV mass bin: observed pairs in ATLAS and in CMS, with a TOTAL row
  raw_map_cells.csv                   every non-empty cell of the two maps: experiment, mass bin, pair-momentum bin, observed pairs"""
import os, sys, io, csv, json, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
a = T.load("atlas_gamgam", ["mass", "ptpair", "pt1", "pt2"]); m = a[:, 0]; A = a[(a[:, 2] > .35 * m) & (a[:, 3] > .25 * m) & (a[:, 2] > 25) & (a[:, 3] > 25)][:, :2]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 5] != 0) & (c[:, 2] > m / 3) & (c[:, 3] > m / 4) & np.isin(c[:, 4].astype(int), good)][:, :2]
NX, NY = 3760, 1000; LO, HI, PMAX = 60., 1000., 250.; INK = "#222222"; xp = lambda v: (np.asarray(v, float) - LO) / (HI - LO) * NX; ML = LO + np.arange(NX) * .25; PL = np.arange(NY) * .25
plt.rcParams.update({"font.size": 22, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, axs = plt.subplots(4, 1, figsize=(80, 62), gridspec_kw=dict(height_ratios=[3, 1.3, 3, 1.3])); fig.subplots_adjust(left=0.03, right=0.965, bottom=0.03, top=0.975, hspace=0.16); CNT = {}; cells = []
for k, (name, short, r) in enumerate((("ATLAS 2015 + 2016, 13 TeV", "ATLAS 2015+2016", A), ("CMS 2016, 13 TeV (its trigger records only pairs above 90 GeV)", "CMS 2016", C))):
    r = r[(r[:, 0] >= LO) & (r[:, 0] < HI) & (r[:, 1] < PMAX)]; row = np.clip((r[:, 1] / PMAX * NY).astype(int), 0, NY - 1); col = np.clip(xp(r[:, 0]).astype(int), 0, NX - 1)
    N = np.zeros((NY, NX)); np.add.at(N, (row, col), 1); lo = N.min(1, keepdims=True); hi = N.max(1, keepdims=True); Z = (N - lo) / np.maximum(hi - lo, 1); cnt = N.sum(0); CNT[short] = cnt
    ii, jj = np.nonzero(N); cells += [(short, "%.2f" % ML[j], "%.2f" % (ML[j] + .25), "%.2f" % PL[i], "%.2f" % (PL[i] + .25), int(N[i, j])) for i, j in zip(ii, jj)]
    ax = axs[2 * k]; ax.imshow(Z, aspect="auto", cmap="jet", vmin=0, vmax=1, extent=[0, NX, NY, 0], interpolation="nearest")
    tv = list(range(0, 251, 10)); ax.set_yticks([v / PMAX * NY for v in tv]); ax.set_yticklabels(["%d" % v for v in tv]); ax.set_ylabel("pair momentum (GeV)")
    ax.set_title("%s — RAW observed pairs, %d shown; colour: each row from its lowest (blue) to its highest (red) count" % (name, len(r)), fontsize=22, loc="left")
    b = axs[2 * k + 1]; b.step(np.arange(NX) + .5, np.maximum(cnt, .5), where="mid", color=INK, lw=1.2); b.set_yscale("log"); b.set_ylim(.5, cnt.max() * 2); b.set_ylabel("observed pairs\nper 0.25 GeV"); b.grid(True, axis="y", color="#dddddd", lw=.8)
    b.set_title("%s — COUNTING: observed pairs in each 0.25 GeV mass bin (pair momentum 0–250 GeV added; not smoothed); total %d pairs" % (short, cnt.sum()), fontsize=22, loc="left")
    for x in (ax, b): xt = list(range(60, 1001, 20)); x.set_xticks(xp(xt)); x.set_xticklabels(["%d" % v for v in xt]); x.set_xticks(xp(np.arange(60, 1001, 5)), minor=True); x.set_xlim(0, NX)
    b.set_xlabel("two-photon mass (GeV), equal steps of 0.25 GeV")
fig.savefig(os.path.join(HERE, "figs", "fig_raw_together_12_atlas_over_cms_with_counting.png"), dpi=60)
w = csv.writer(open(os.path.join(HERE, "raw_map_counting_per_mass_bin.csv"), "w")); w.writerow(["mass bin low (GeV)", "mass bin high (GeV)", "ATLAS 2015+2016 observed (pairs)", "CMS 2016 observed (pairs)", "ATLAS + CMS observed (pairs)"])
for j in range(NX): w.writerow(["%.2f" % ML[j], "%.2f" % (ML[j] + .25), int(CNT["ATLAS 2015+2016"][j]), int(CNT["CMS 2016"][j]), int(CNT["ATLAS 2015+2016"][j] + CNT["CMS 2016"][j])])
w.writerow(["TOTAL 60.00", "1000.00", int(CNT["ATLAS 2015+2016"].sum()), int(CNT["CMS 2016"].sum()), int(CNT["ATLAS 2015+2016"].sum() + CNT["CMS 2016"].sum())])
w = csv.writer(open(os.path.join(HERE, "raw_map_cells.csv"), "w")); w.writerow(["experiment", "mass bin low (GeV)", "mass bin high (GeV)", "pair momentum bin low (GeV)", "pair momentum bin high (GeV)", "observed (pairs)"]); w.writerows(cells)
print("cells written", len(cells), "| ATLAS total", int(CNT["ATLAS 2015+2016"].sum()), "| CMS total", int(CNT["CMS 2016"].sum()))
for g in (91, 125, 185, 195): j = int(xp(g)); print("  %d.00-%d.25 GeV: ATLAS %d pairs, CMS %d pairs" % (g, g, CNT["ATLAS 2015+2016"][j], CNT["CMS 2016"][j]))
