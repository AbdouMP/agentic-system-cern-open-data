"""The window/level map made easier to read: only TWO colours (red = above the row's own level, blue = below, white = on it), so a
stripe that goes through all rows stands out from the scatter; the mass range is limited to 116-260 GeV, where a bin holds enough
pairs for a +-8% window; and three summed rows are added underneath (all ATLAS rows added, all CMS rows added, everything added).
Adding rows is not smoothing: every cell is still one separate 1 GeV bin; only more pairs of the same bin are counted together.
Colour = observed pairs of the bin relative to the local level of its row, in percent (not a significance).
Writes figs/fig_parts_map_two_colour_<way>.png"""
import os, numpy as np
import parts_registered as P
P.G = np.arange(116., 260.01, 1.); P.REG = [np.abs(P.M - g) < 0.5 for g in P.G]; P.SIDE = [((P.M / g - 1 < -.043) & (P.M / g - 1 > -.15)) | ((P.M / g - 1 > .043) & (P.M / g - 1 < .15)) for g in P.G]
P.XS = [(np.vander(((P.M - g) / (.15 * g))[sb], 3, increasing=True), np.vander(((P.M - g) / (.15 * g))[rg], 3, increasing=True)) for g, sb, rg in zip(P.G, P.SIDE, P.REG)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = P.H; G = P.G; INK = "#222222"; WIN = 8
LAB = {"time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for way, tag, note in (("angle", "3_angle_all", "angle to the beam, all pair momenta"), ("time", "2_time_all", "quarters of 2016, all pair momenta")):
    sets = P.parts_all(P.A, way, 105) + P.parts_all(P.C, way, 105); Hh = np.array([np.histogram(x, P.E)[0] for x in sets], float); Z, O, B = P.local(Hh); n = O.shape[0] // 2
    O2 = np.vstack([O, O[:n].sum(0), O[n:].sum(0), O.sum(0)]); B2 = np.vstack([B, B[:n].sum(0), B[n:].sum(0), B.sum(0)]); Rt = 100 * (O2 / B2 - 1); names = ["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]] + ["ATLAS, all rows added", "CMS, all rows added", "ATLAS + CMS added"]
    fig, ax = plt.subplots(figsize=(30, 9.5)); fig.subplots_adjust(left=0.10, right=1.02, bottom=0.10, top=0.88)
    im = ax.imshow(Rt, aspect="auto", cmap="seismic", vmin=-WIN, vmax=WIN, extent=[G[0] - .5, G[-1] + .5, Rt.shape[0], 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3); ax.axhline(2 * n, color=INK, lw=3)
    ax.set_yticks(np.arange(Rt.shape[0]) + .5); ax.set_yticklabels(names); ax.set_xticks(np.arange(120, 261, 5)); ax.set_xticks(np.arange(116, 261, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
    for g, lab in ((125, "Higgs boson"), (197, "195–200"), (211, "209–214")): ax.annotate(lab, xy=(g, 0), xytext=(g, -0.75), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-8, -4, 0, 4, 8]); cb.set_label("observed pairs relative to the row's local level (%)")
    fig.suptitle("Two colours: red = above the row's own level, blue = below. One cell = one separate 1 GeV bin. Window ±%d%% — %s. Bottom three rows: rows added together." % (WIN, note), fontsize=13, x=0.10, ha="left", y=0.96); fig.savefig(os.path.join(H, "figs", "fig_parts_map_two_colour_%s.png" % tag), dpi=110); plt.close(fig)
    a = Rt[-1]; print("== %s | ATLAS + CMS added, percent above the level, bin by bin:" % note)
    for lo, hi in ((117, 131), (186, 204), (205, 216)): k = (G >= lo) & (G <= hi); print("   %d-%d GeV: " % (lo, hi) + " ".join("%+.0f" % v for v in a[k]))
