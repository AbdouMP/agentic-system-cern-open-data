"""RAW heat maps: observed photon pairs per 1 GeV bin (no expected curve, no significance, no smoothing), by slice of pair
momentum, one figure per experiment. Because the spectrum falls with mass and the slices have very different sizes, each row has
its own window: colour runs from the row's smallest to its largest count in 160-240 GeV (the two numbers are printed at the right).
ATLAS 2015+2016 (atlas_gamgam) and CMS 2016 at all pair momenta (cms_gamgam, runs of the certified list).
Writes figs/fig_slices_heat_raw_1_atlas.png and _2_cms.png and fig_slices_heat_raw.csv"""
import os, sys, io, json, csv, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
SL = [(0, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 100), (100, 1e9), (0, 1e9)]; LAB = ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100", "all"]
E = np.arange(160, 241, 1.0); INK = "#222222"; plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"}); rows = []
for tag, name, r in (("1_atlas", "ATLAS 2015+2016, 13 TeV", A), ("2_cms", "CMS 2016, 13 TeV", C)):
    N = np.array([np.histogram(r[(r[:, 3] >= lo) & (r[:, 3] < hi), 0], E)[0] for lo, hi in SL], float); Z = (N - N.min(1, keepdims=True)) / (N.max(1, keepdims=True) - N.min(1, keepdims=True))
    for i, lab in enumerate(LAB):
        for j in range(len(E) - 1): rows.append([name, lab, "%d-%d" % (E[j], E[j + 1]), int(N[i, j])])
    fig, ax = plt.subplots(figsize=(26, 6.6)); fig.subplots_adjust(left=0.09, right=0.99, bottom=0.13, top=0.90)
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=0, vmax=1, extent=[160, 240, len(SL), 0], interpolation="nearest"); ax.axhline(len(SL) - 1, color="white", lw=3)
    ax.set_yticks(np.arange(len(SL)) + .5); ax.set_yticklabels(LAB); ax.set_ylabel("pair momentum (GeV)"); ax.set_xticks(np.arange(160, 241, 5)); ax.set_xticks(np.arange(160, 241, 1), minor=True); ax.set_xlabel("two-photon mass (GeV), 1 GeV bins, not smoothed")
    for g in (183, 188, 190, 201): ax.axvline(g, color="white", lw=1.2, ls="--")
    for i in range(len(SL)): ax.text(240.4, i + .5, "%d to %d pairs" % (N[i].min(), N[i].max()), va="center", fontsize=11, color=INK)
    cb = fig.colorbar(im, ax=ax, pad=0.075, ticks=[0, 1]); cb.ax.set_yticklabels(["row's lowest", "row's highest"]); cb.set_label("observed pairs per 1 GeV bin")
    ax.set_title("%s — RAW observed photon pairs by slice of pair momentum (white dashed lines: 183–188 GeV and 190–201 GeV)" % name, fontsize=13, loc="left"); fig.savefig(os.path.join(HERE, "figs", "fig_slices_heat_raw_%s.png" % tag), dpi=110); plt.close(fig)
csv.writer(open(os.path.join(HERE, "fig_slices_heat_raw.csv"), "w")).writerows([["experiment", "pair momentum slice (GeV)", "mass bin (GeV)", "observed (pairs)"]] + rows)
