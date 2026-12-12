"""Two-colour maps (red = above the row's own level, blue = below; one cell = one separate 1 GeV bin; not smoothed):
 (1) by SLICE of pair momentum: 0-3, 3-5, 5-10, 10-20, 20-30, 30-50, 50-100, above 100 GeV, ATLAS 2016 rows then CMS 2016 rows,
     and below them three summed rows with NO threshold (all pair momenta): ATLAS, CMS, ATLAS + CMS.
     -> figs/fig_two_colour_slices.png      (window +-15%: the low slices hold few pairs)
 (2) by THRESHOLD, ATLAS + CMS added: below 3, below 5, below 10, below 20, below 30, below 50, below 100 GeV, and no threshold.
     Shows how the Higgs boson appears as the threshold on the pair momentum is raised and finally removed.
     -> figs/fig_two_colour_thresholds.png  (window +-8%)
Colour = observed pairs of the bin relative to the local level of its row, in percent (not a significance). 116-260 GeV."""
import os, numpy as np
import parts_registered as P
P.G = np.arange(116., 260.01, 1.); P.REG = [np.abs(P.M - g) < 0.5 for g in P.G]; P.SIDE = [((P.M / g - 1 < -.043) & (P.M / g - 1 > -.15)) | ((P.M / g - 1 > .043) & (P.M / g - 1 < .15)) for g in P.G]
P.XS = [(np.vander(((P.M - g) / (.15 * g))[sb], 3, increasing=True), np.vander(((P.M - g) / (.15 * g))[rg], 3, increasing=True)) for g, sb, rg in zip(P.G, P.SIDE, P.REG)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = P.H; G = P.G; INK = "#222222"; ED = [0, 3, 5, 10, 20, 30, 50, 100, 1e9]; SL = ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"]
hist = lambda t, lo, hi: np.histogram(t["mass"][(t["ptpair"] >= lo) & (t["ptpair"] < hi)], P.E)[0].astype(float)
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
def draw(Rt, names, lines, win, title, fname, marks):
    fig, ax = plt.subplots(figsize=(30, 1.8 + 0.62 * len(names))); fig.subplots_adjust(left=0.115, right=1.02, bottom=0.09, top=0.88)
    im = ax.imshow(Rt, aspect="auto", cmap="seismic", vmin=-win, vmax=win, extent=[G[0] - .5, G[-1] + .5, len(names), 0], interpolation="nearest")
    for y, c, w in lines: ax.axhline(y, color=c, lw=w)
    ax.set_yticks(np.arange(len(names)) + .5); ax.set_yticklabels(names); ax.set_xticks(np.arange(120, 261, 5)); ax.set_xticks(np.arange(116, 261, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
    for g, lab in marks: ax.annotate(lab, xy=(g, 0), xytext=(g, -0.07 * len(names) - 0.25), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-win, 0, win]); cb.set_label("observed pairs relative to the row's local level (%)"); fig.suptitle(title, fontsize=13, x=0.115, ha="left", y=0.965); fig.savefig(os.path.join(H, "figs", fname), dpi=110); plt.close(fig)
MK = ((125, "Higgs boson"), (196, "190–201"), (211, "209–214"))
# (1) slices
Hh = np.array([hist(P.A, a, b) for a, b in zip(ED[:-1], ED[1:])] + [hist(P.C, a, b) for a, b in zip(ED[:-1], ED[1:])] + [hist(P.A, 0, 1e9), hist(P.C, 0, 1e9), hist(P.A, 0, 1e9) + hist(P.C, 0, 1e9)]); Z, O, B = P.local(Hh); Rt = 100 * (O / np.maximum(B, .05) - 1)
names = ["ATLAS  " + s for s in SL] + ["CMS  " + s for s in SL] + ["ATLAS, no threshold", "CMS, no threshold", "ATLAS + CMS, no threshold"]
draw(Rt, names, [(8, "white", 3), (16, INK, 3)], 15, "By slice of pair momentum (GeV), two colours, window ±15%. Bottom three rows: no threshold on the pair momentum (all pairs).", "fig_two_colour_slices.png", MK)
k = (G >= 124) & (G <= 127); print("Higgs boson 124-127 GeV, by slice: observed / level pairs, percent, and extra pairs in units of the natural scatter")
for nm, o, b in zip(names, O, B): print("   %-28s %7d / %9.1f  %+6.1f%%  %+5.1f" % (nm.replace("  ", " "), o[k].sum(), b[k].sum(), 100 * (o[k].sum() / b[k].sum() - 1), (o[k].sum() - b[k].sum()) / np.sqrt(b[k].sum())))
# (2) thresholds, ATLAS + CMS added
TH = [3, 5, 10, 20, 30, 50, 100, 1e9]; Hh = np.array([hist(P.A, 0, t) + hist(P.C, 0, t) for t in TH]); Z, O, B = P.local(Hh); Rt = 100 * (O / np.maximum(B, .05) - 1); names = ["below %d GeV" % t for t in TH[:-1]] + ["no threshold (all pairs)"]
draw(Rt, names, [(7, INK, 3)], 8, "By threshold on the pair momentum, ATLAS 2016 + CMS 2016 added, two colours, window ±8%. The threshold is raised from top to bottom; the last row has none.", "fig_two_colour_thresholds.png", MK)
print("\nHiggs boson 124-127 GeV, by threshold (ATLAS + CMS added): observed / level pairs, extra pairs, percent, in units of the natural scatter")
for nm, o, b in zip(names, O, B): print("   %-26s %7d / %9.1f  %+6.0f  %+5.1f%%  %+5.1f" % (nm, o[k].sum(), b[k].sum(), o[k].sum() - b[k].sum(), 100 * (o[k].sum() / b[k].sum() - 1), (o[k].sum() - b[k].sum()) / np.sqrt(b[k].sum())))
k2 = (G >= 190) & (G <= 201); print("\n190-201 GeV, by threshold (ATLAS + CMS added):")
for nm, o, b in zip(names, O, B): print("   %-26s %7d / %9.1f  %+6.0f  %+5.1f%%  %+5.1f" % (nm, o[k2].sum(), b[k2].sum(), o[k2].sum() - b[k2].sum(), 100 * (o[k2].sum() / b[k2].sum() - 1), (o[k2].sum() - b[k2].sum()) / np.sqrt(b[k2].sum())))
