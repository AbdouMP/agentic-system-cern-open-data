"""RAW maps by slices, extended to masses BELOW the Higgs boson (from 106 GeV) and drawn with a spectrum colour bar that has many
more distinguishable colours than the previous one, so small differences between neighbouring cells are easier to see.
Colour = number of observed pairs in that 1 GeV bin of that part (logarithmic scale; white = zero pairs).
No expected value, no subtraction, no significance, nothing smoothed. Writes figs/fig_parts_map_raw_spectrum_<way>.png"""
import os, numpy as np
import parts_registered as P
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
H = P.H; INK = "#222222"; E = np.arange(105.5, 400.6, 1.); G = .5 * (E[1:] + E[:-1])
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for way, tag, fn, note in (("pair momentum", "1_pair_momentum", P.parts, "slices of pair momentum (GeV)"), ("time", "2_time_all", P.parts_all, "quarters of 2016, all pair momenta"), ("angle", "3_angle_all", P.parts_all, "angle to the beam, all pair momenta")):
    sets = fn(P.A, way, 105) + fn(P.C, way, 105); O = np.array([np.histogram(x, E)[0] for x in sets], float); n2 = O.shape[0]; n = n2 // 2; names = ["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]]
    cm = plt.get_cmap("nipy_spectral").copy(); cm.set_bad("white"); fig, ax = plt.subplots(figsize=(30, 2.6 + 0.6 * n2)); fig.subplots_adjust(left=0.10, right=1.02, bottom=0.13, top=0.86)
    im = ax.imshow(np.ma.masked_less(O, 0.5), aspect="auto", cmap=cm, norm=LogNorm(vmin=1, vmax=O.max()), extent=[G[0] - .5, G[-1] + .5, n2, 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3)
    ax.set_yticks(np.arange(n2) + .5); ax.set_yticklabels(names); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(106, 401, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
    for g, lab in ((125, "Higgs boson"), (195, "195"), (279, "279"), (320, "320")): ax.annotate(lab, xy=(g, 0), xytext=(g, -0.4 * n / 4 - 0.2), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("observed pairs in the 1 GeV bin")
    fig.suptitle("RAW, from 106 GeV (below the Higgs boson) to 400 GeV: one cell = the observed pairs in one separate 1 GeV bin of one part (white = zero pairs) — %s" % note, fontsize=13, x=0.10, ha="left", y=0.97); fig.savefig(os.path.join(H, "figs", "fig_parts_map_raw_spectrum_%s.png" % tag), dpi=110); plt.close(fig)
    print("== %s | observed pairs per bin at 108 / 115 / 120 / 125 / 130 GeV:" % note)
    for nm, row in zip(names, O): print("   %-22s " % nm.replace("  ", " ") + " ".join("%6d" % row[int(np.where(G == g)[0][0])] for g in (108, 115, 120, 125, 130)))
