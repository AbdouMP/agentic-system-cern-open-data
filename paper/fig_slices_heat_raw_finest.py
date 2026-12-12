"""FINEST version (0.25 GeV mass bins, 25 slices of pair momentum plus all) of: RAW observed photon pairs per 0.25 GeV bin by slice of pair momentum, ATLAS on top and CMS directly under it, same mass axis.
Same content as fig_slices_heat_raw.py (each row has its own colour window, range printed at the right; no expected curve, no
significance, no smoothing). Writes figs/fig_slices_heat_raw_5_finest_atlas_over_cms.png"""
import os, sys, io, json, contextlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
A = T.S["ATLAS photon pairs"][0]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
SL = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 10), (10, 12), (12, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 40), (40, 50), (50, 60), (60, 70), (70, 85), (85, 100), (100, 125), (125, 150), (150, 200), (200, 1e9), (0, 1e9)]; LAB = ["0–1", "1–2", "2–3", "3–4", "4–5", "5–6", "6–7", "7–8", "8–10", "10–12", "12–15", "15–20", "20–25", "25–30", "30–35", "35–40", "40–50", "50–60", "60–70", "70–85", "85–100", "100–125", "125–150", "150–200", "above 200", "all"]
E = np.arange(160, 240.001, 0.25); INK = "#222222"; plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, axs = plt.subplots(2, 1, figsize=(40, 30), sharex=True); fig.subplots_adjust(left=0.09, right=0.99, bottom=0.07, top=0.95, hspace=0.10)
for ax, name, r in ((axs[0], "ATLAS 2015+2016, 13 TeV", A), (axs[1], "CMS 2016, 13 TeV", C)):
    N = np.array([np.histogram(r[(r[:, 3] >= lo) & (r[:, 3] < hi), 0], E)[0] for lo, hi in SL], float); Z = (N - N.min(1, keepdims=True)) / (N.max(1, keepdims=True) - N.min(1, keepdims=True))
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=0, vmax=1, extent=[160, 240, len(SL), 0], interpolation="nearest"); ax.axhline(len(SL) - 1, color="white", lw=3)
    ax.set_yticks(np.arange(len(SL)) + .5); ax.set_yticklabels(LAB); ax.set_ylabel("pair momentum (GeV)"); ax.set_xticks(np.arange(160, 241, 5)); ax.set_xticks(np.arange(160, 241, 1), minor=True); ax.tick_params(labelbottom=True)
    for g in (183, 188, 190, 201): ax.axvline(g, color="white", lw=1.2, ls="--")
    for i in range(len(SL)): ax.text(240.4, i + .5, "%d to %d pairs" % (N[i].min(), N[i].max()), va="center", fontsize=10, color=INK)
    cb = fig.colorbar(im, ax=ax, pad=0.075, ticks=[0, 1]); cb.ax.set_yticklabels(["row's lowest", "row's highest"]); cb.set_label("observed pairs per 0.25 GeV bin")
    ax.set_title("%s — RAW observed photon pairs by slice of pair momentum (white dashed lines: 183–188 GeV and 190–201 GeV)" % name, fontsize=13, loc="left")
axs[1].set_xlabel("two-photon mass (GeV), 0.25 GeV bins, not smoothed"); fig.savefig(os.path.join(HERE, "figs", "fig_slices_heat_raw_5_finest_atlas_over_cms.png"), dpi=120)
