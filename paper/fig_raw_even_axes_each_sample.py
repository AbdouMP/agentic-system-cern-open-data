"""BOTH axes in equal steps: pair momentum 0-250 GeV in rows of 0.25 GeV (no longer slices with equal numbers of pairs), so 100-200 GeV is not squeezed.
WIDE version (not square): LINEAR mass axis from 60 to 1000 GeV, 0.25 GeV per bin (3760 bins), 1000 slices; no region is squeezed.
RAW 1000 by 1000 map (observed photon pairs only) for EACH sample and year, one figure per sample:
ATLAS 2015, ATLAS 2016, CMS 2015, CMS 2016 (13 TeV); CMS 2012 B-D, CMS 2012 A (8 TeV); CMS 2011 (7 TeV).
1000 logarithmic mass bins from 60 to 3000 GeV by 1000 slices of pair momentum with equal numbers of pairs; each row has its own
colour window (row's lowest to row's highest count), jet. No expected curve, no significance, no smoothing, no markers.
The CMS 7 and 8 TeV samples are the first selection (photons and electron-like objects mixed).
Writes figs/fig_raw_1000x1000_<n>_<sample>.png"""
import os, sys, io, glob, json, contextlib, runpy, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); AUTO = os.path.join(HERE, "..", "out", "auto")
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
a = T.load("atlas_gamgam", ["mass", "ptpair", "pt1", "pt2", "run"]); m = a[:, 0]; a = a[(a[:, 2] > .35 * m) & (a[:, 3] > .25 * m) & (a[:, 2] > 25) & (a[:, 3] > 25)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; c = c[(c[:, 5] != 0) & (c[:, 2] > m / 3) & (c[:, 3] > m / 4) & np.isin(c[:, 4].astype(int), good)]
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, "..", "autosearch"))
with contextlib.redirect_stdout(io.StringIO()): K = runpy.run_path(os.path.join(HERE, "..", "autosearch", "cms15_final.py"))
def first(folder):
    P = []
    for f in glob.glob(os.path.join(AUTO, folder, "*.npz")):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; cc = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        if len(r): P.append(r[:, [cc["mass"], cc["ptpair"]]])
    return np.concatenate(P)
S = [("1_atlas_2015", "ATLAS 2015, 13 TeV", a[a[:, 4] < 290000][:, :2]), ("2_atlas_2016", "ATLAS 2016, 13 TeV", a[a[:, 4] >= 290000][:, :2]), ("3_cms_2015", "CMS 2015, 13 TeV", np.c_[K["m"], K["pp"]][K["sel"]]), ("4_cms_2016", "CMS 2016 (periods G and H), 13 TeV", c[:, :2]),
     ("5_cms_2012_bd", "CMS 2012 periods B–D, 8 TeV (photons and electron-like mixed)", first("cms12_gamgam")), ("6_cms_2012_a", "CMS 2012 period A, 8 TeV (photons and electron-like mixed)", first("cms12a_gamgam")), ("7_cms_2011", "CMS 2011, 7 TeV (photons and electron-like mixed)", first("cms11_gamgam"))]
NX, NY = 3760, 1000; LO, HI = 60., 1000.; PMAX = 250.; INK = "#222222"; xp = lambda v: (np.asarray(v, float) - LO) / (HI - LO) * NX
plt.rcParams.update({"font.size": 22, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for tag, name, r in S:
    tot = len(r); mmin, mmax = r[:, 0].min(), r[:, 0].max(); r = r[(r[:, 0] >= LO) & (r[:, 0] < HI)]
    r = r[r[:, 1] < PMAX]; row = np.clip((r[:, 1] / PMAX * NY).astype(int), 0, NY - 1); col = np.clip(xp(r[:, 0]).astype(int), 0, NX - 1)
    N = np.zeros((NY, NX)); np.add.at(N, (row, col), 1); lo = N.min(1, keepdims=True); hi = N.max(1, keepdims=True); Z = (N - lo) / np.maximum(hi - lo, 1)
    fig, ax = plt.subplots(figsize=(80, 24)); fig.subplots_adjust(left=0.025, right=1.03, bottom=0.07, top=0.93)
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=0, vmax=1, extent=[0, NX, NY, 0], interpolation="nearest")
    tv = list(range(0, int(PMAX) + 1, 10)); ax.set_yticks([v / PMAX * NY for v in tv]); ax.set_yticklabels(["%d" % v for v in tv]); ax.set_ylabel("pair momentum (GeV), equal steps of 0.25 GeV")
    xt = list(range(60, 1001, 20)); ax.set_xticks(xp(xt)); ax.set_xticklabels(["%d" % v for v in xt]); ax.set_xticks(xp(np.arange(60, 1001, 5)), minor=True); ax.set_xlabel("two-photon mass (GeV), equal steps of 0.25 GeV, 3760 bins, not smoothed")
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[0, 1]); cb.ax.set_yticklabels(["row's\nlowest", "row's\nhighest"]); cb.set_label("observed pairs per cell")
    ax.set_title("%s — RAW observed pairs; mass 60–1000 GeV and pair momentum 0–250 GeV, both in equal steps of 0.25 GeV (3760 × 1000 cells)\n%d pairs (%.2f per cell, %.0f per row on average); %.0f%% of cells empty; fullest cell %d pairs" % (name, len(r), len(r) / (NX * NY), len(r) / NY, 100 * (N == 0).mean(), N.max()), fontsize=22, loc="left")
    fig.savefig(os.path.join(HERE, "figs", "fig_raw_even_axes_%s.png" % tag), dpi=60); plt.close(fig)
    print("%s | all pairs %d, mass %.0f-%.0f GeV | in 60-1000 GeV %d | per cell %.2f | empty %.0f%% | fullest cell %d" % (name, tot, mmin, mmax, len(r), len(r) / (NX * NY), 100 * (N == 0).mean(), N.max()))
