"""The maps of fig_steady_growth_all_masses extended down to 115 GeV so that the Higgs boson is in the picture.
One smooth curve per part fitted from 110 to 400 GeV. Three maps:
  by slice of pair momentum (all pair momenta), by quarter of 2016 (ALL pair momenta), by angle to the beam (ALL pair momenta).
For time and angle all pair momenta are used here, because that is where the Higgs boson is; the earlier maps used below 10 GeV.
CMS is less reliable below about 135 GeV (trigger switching on). Writes figs/fig_parts_map_with_higgs_<way>.png"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(H, "search_steady_growth.py")).read(); exec(src[:src.index("J = {}; rows = []")].replace("__file__", "os.path.join(H, 'search_steady_growth.py')"))
INK = "#222222"
def parts_all(t, way, lo):
    k = t["mass"] >= lo; x = t["run"] if way == "time" else t["cos"]; e = list(np.quantile(x[k], [0, .25, .5, .75])) + [1e12]; return [t["mass"][k & (x >= a) & (x < b)] for a, b in zip(e[:-1], e[1:])]
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for way, tag, fn, note in (("pair momentum", "1_pair_momentum", parts, "slices of pair momentum"), ("time", "2_time_all", parts_all, "quarters of 2016, all pair momenta"), ("angle", "3_angle_all", parts_all, "angle to the beam, all pair momenta")):
    sets = fn(A, way, 110) + fn(C, way, 110); G, Z, S, npos, _, O, B = scan(sets, 110, 400, 0); n = Z.shape[0] // 2
    fig, ax = plt.subplots(figsize=(26, 2.4 + 0.55 * 2 * n)); fig.subplots_adjust(left=0.12, right=1.02, bottom=0.14, top=0.84)
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=-3, vmax=3, extent=[G[0] - .5, G[-1] + .5, 2 * n, 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3)
    ax.set_yticks(np.arange(2 * n) + .5); ax.set_yticklabels(["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]]); ax.set_xticks(np.arange(120, 396, 10)); ax.set_xticks(np.arange(115, 396, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
    for g, lab in ((125, "Higgs boson 125"), (195, "195"), (279, "279"), (320, "320")):
        i = int(np.where(G == g)[0][0]); ax.annotate("%s\nS = %+.1fσ, %d of %d" % (lab, S[i], npos[i], 2 * n), xy=(g, 0), xytext=(g, -0.55 * n / 4 - 0.3), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, 0, 3]); cb.set_label("significance of the part (σ)")
    ax.set_title("Every mass from 115 GeV, every independent part — %s" % note, fontsize=13, loc="left", pad=52); fig.savefig(os.path.join(H, "figs", "fig_parts_map_with_higgs_%s.png" % tag), dpi=110); plt.close(fig)
    print("%-36s" % note, " | ".join("%d GeV: S = %+.1f, %d of %d above zero" % (g, S[int(np.where(G == g)[0][0])], npos[int(np.where(G == g)[0][0])], 2 * n) for g in (125, 195, 279, 320)), "| highest S: %+.1f at %d GeV | lowest S: %+.1f at %d GeV" % (S.max(), G[S.argmax()], S.min(), G[S.argmin()]))
