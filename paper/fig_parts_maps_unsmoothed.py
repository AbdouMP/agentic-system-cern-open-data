"""The maps by slices, as before, but NOT smoothed: every cell is one separate 1 GeV mass bin of one part.
Rows: the independent parts (ATLAS 2016 on top, CMS 2016 below). Columns: 1 GeV bins from 124 to 385 GeV. Colour: significance of
that single bin of that part against the part's own local background (bins 4.3% to 15% away on each side; the bin itself and its
near neighbours are not used). No mass windows, no sliding sums.
Three maps: slices of pair momentum, quarters of 2016 (all pair momenta), angle to the beam (all pair momenta).
Writes figs/fig_parts_map_unsmoothed_<way>.png and parts_map_unsmoothed.csv"""
import os, csv, numpy as np
import parts_registered as P
P.REG = [np.abs(P.M - g) < 0.5 for g in P.G]
P.XS = [(np.vander(((P.M - g) / (.15 * g))[sb], 3, increasing=True), np.vander(((P.M - g) / (.15 * g))[rg], 3, increasing=True)) for g, sb, rg in zip(P.G, P.SIDE, P.REG)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = P.H; G = P.G; INK = "#222222"; rows = []
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for way, tag, fn, note in (("pair momentum", "1_pair_momentum", P.parts, "slices of pair momentum (GeV)"), ("time", "2_time_all", P.parts_all, "quarters of 2016, all pair momenta"), ("angle", "3_angle_all", P.parts_all, "angle to the beam, all pair momenta")):
    sets = fn(P.A, way, 105) + fn(P.C, way, 105); Hh = np.array([np.histogram(x, P.E)[0] for x in sets], float); Z, O, B = P.local(Hh); Z = np.clip(Z, -8, 8); n = Z.shape[0] // 2; names = ["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]]
    fig, ax = plt.subplots(figsize=(28, 2.6 + 0.6 * 2 * n)); fig.subplots_adjust(left=0.11, right=1.02, bottom=0.13, top=0.86)
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=-3, vmax=3, extent=[G[0] - .5, G[-1] + .5, 2 * n, 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3)
    ax.set_yticks(np.arange(2 * n) + .5); ax.set_yticklabels(names); ax.set_xticks(np.arange(130, 386, 10)); ax.set_xticks(np.arange(124, 386, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
    for g, lab in ((125, "Higgs boson"), (195, "195"), (279, "279"), (320, "320")): ax.annotate(lab, xy=(g, 0), xytext=(g, -0.4 * n / 4 - 0.2), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, 0, 3]); cb.set_label("significance of the single bin (σ)")
    fig.suptitle("NOT smoothed: one cell = one separate 1 GeV bin of one part, against that part's own local background — %s" % note, fontsize=13, x=0.11, ha="left", y=0.97); fig.savefig(os.path.join(H, "figs", "fig_parts_map_unsmoothed_%s.png" % tag), dpi=110); plt.close(fig)
    print("== %s | scatter of the cells %.2f (1.00 = pure noise) | cells above +3: %d, below -3: %d, of %d" % (note, Z.std(), (Z > 3).sum(), (Z < -3).sum(), Z.size))
    for lo, hi, lab in ((122, 128, "Higgs boson 122-128"), (192, 201, "192-201"), (275, 283, "275-283"), (315, 325, "315-325")):
        k = (G >= lo) & (G <= hi); print("   %-20s cells above zero: %3d of %3d | per row (cells above zero of %d): %s" % (lab, (Z[:, k] > 0).sum(), Z[:, k].size, k.sum(), " ".join("%d" % v for v in (Z[:, k] > 0).sum(1))))
    for i, g in enumerate(G): rows.append([way, int(g)] + [round(float(v), 2) for v in Z[:, i]] + [int(v) for v in O[:, i]] + [round(float(v), 2) for v in B[:, i]])
with open(os.path.join(H, "parts_map_unsmoothed.csv"), "w", newline="") as f: w = csv.writer(f); w.writerow(["way of cutting", "mass (GeV)", "then for each part (ATLAS parts first, then CMS): significance (sigma) ..., observed (pairs) ..., expected (pairs) ..."]); w.writerows(rows)
