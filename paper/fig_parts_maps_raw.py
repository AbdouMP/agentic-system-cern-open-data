"""The maps by slices with the RAW values: colour = number of observed pairs in that 1 GeV bin of that part.
No expected value, no subtraction, no significance, nothing smoothed. Colour scale logarithmic (the counts run from thousands
to zero); cells with zero pairs are white. Reads parts_map_unsmoothed.csv. Writes figs/fig_parts_map_raw_<way>.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.reader(open(os.path.join(H, "parts_map_unsmoothed.csv"))))[1:]; INK = "#222222"
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
NOTE = {"pair momentum": "slices of pair momentum (GeV)", "time": "quarters of 2016, all pair momenta", "angle": "angle to the beam, all pair momenta"}; TAG = {"pair momentum": "1_pair_momentum", "time": "2_time_all", "angle": "3_angle_all"}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for way in LAB:
    rr = [r for r in R if r[0] == way]; n2 = 2 * len(LAB[way]); G = np.array([float(r[1]) for r in rr]); O = np.array([[float(v) for v in r[2 + n2:2 + 2 * n2]] for r in rr]).T; n = n2 // 2
    names = ["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]]; cm = plt.get_cmap("jet").copy(); cm.set_bad("white")
    fig, ax = plt.subplots(figsize=(28, 2.6 + 0.6 * n2)); fig.subplots_adjust(left=0.11, right=1.02, bottom=0.13, top=0.86)
    im = ax.imshow(np.ma.masked_less(O, 0.5), aspect="auto", cmap=cm, norm=LogNorm(vmin=1, vmax=max(10, O.max())), extent=[G[0] - .5, G[-1] + .5, n2, 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3)
    ax.set_yticks(np.arange(n2) + .5); ax.set_yticklabels(names); ax.set_xticks(np.arange(130, 386, 10)); ax.set_xticks(np.arange(124, 386, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
    for g, lab in ((125, "Higgs boson"), (195, "195"), (279, "279"), (320, "320")): ax.annotate(lab, xy=(g, 0), xytext=(g, -0.4 * n / 4 - 0.2), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("observed pairs in the 1 GeV bin")
    fig.suptitle("RAW: one cell = the observed pairs in one separate 1 GeV bin of one part (white = zero pairs) — %s" % NOTE[way], fontsize=13, x=0.11, ha="left", y=0.97); fig.savefig(os.path.join(H, "figs", "fig_parts_map_raw_%s.png" % TAG[way]), dpi=110); plt.close(fig)
    print("== %s | observed pairs per bin, by row, at 125 / 195 / 279 / 320 GeV:" % NOTE[way])
    for nm, row in zip(names, O): print("   %-22s %6d %6d %6d %6d" % (nm.replace("  ", " "), *[row[int(np.where(G == g)[0][0])] for g in (125, 195, 279, 320)]))
