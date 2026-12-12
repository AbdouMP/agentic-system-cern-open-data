"""The behaviour of every mass, to compare with 195 GeV and the Higgs boson.
(a) One map per way of cutting the data (pair momentum, time, angle): mass 150-395 GeV across, the independent parts down
    (ATLAS 2016 parts on top, CMS 2016 parts below), colour = significance of that part at that mass. A real particle shows as a
    vertical stripe of the same colour through most parts; noise shows as scattered patches.   -> figs/fig_parts_map_<way>.png
(b) The per-part plot (as for 195 GeV), by slice of pair momentum, for every 10 GeV from 150 to 390 GeV.
    -> figs/fig_parts_<mass>_1_pair_momentum.png
Reads search_steady_growth.csv."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.reader(open(os.path.join(H, "search_steady_growth.csv"))))[1:]; INK = "#222222"
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
UNIT = {"pair momentum": "slice of pair momentum (GeV)", "time": "quarter of 2016", "angle": "part in angle to the beam"}; TAG = {"pair momentum": "1_pair_momentum", "time": "2_time", "angle": "3_angle"}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"}); D = {}
for way in LAB:
    rr = [r for r in R if r[0] == way and float(r[1]) >= 150]; G = np.array([float(r[1]) for r in rr]); S = np.array([float(r[2]) for r in rr]); Z = np.array([[float(v) for v in r[5:]] for r in rr]).T; n = Z.shape[0] // 2; D[way] = (G, S, Z)
    fig, ax = plt.subplots(figsize=(24, 2.2 + 0.55 * 2 * n)); fig.subplots_adjust(left=0.13, right=1.02, bottom=0.14, top=0.86)
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=-3, vmax=3, extent=[G[0] - .5, G[-1] + .5, 2 * n, 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3)
    ax.set_yticks(np.arange(2 * n) + .5); ax.set_yticklabels(["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]]); ax.set_xticks(np.arange(150, 396, 10)); ax.set_xticks(np.arange(150, 396, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)"); ax.set_ylabel(UNIT[way])
    for g in (195, 279): ax.annotate("%d" % g, xy=(g, 0), xytext=(g, -0.35 * n / 4 - 0.25), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, 0, 3]); cb.set_label("significance of the part (σ)")
    ax.set_title("Every mass, every independent part by %s — a real particle would be a vertical stripe of one colour through most rows" % way, fontsize=13, loc="left", pad=26); fig.savefig(os.path.join(H, "figs", "fig_parts_map_%s.png" % TAG[way]), dpi=110); plt.close(fig)
G, S, Z = D["pair momentum"]; n = 8; x = np.arange(n); made = 0
for g in range(150, 391, 10):
    i = int(np.where(G == g)[0][0]); za, zc = Z[:n, i], Z[n:, i]
    fig, ax = plt.subplots(figsize=(13, 6)); fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.86); ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.9)
    ax.errorbar(x - 0.09, za, yerr=1, ls="none", marker="o", ms=9, color="#257de0", ecolor="#257de0", elinewidth=1.3, capsize=3, label="ATLAS 2016 (%d of %d parts above zero)" % ((za > 0).sum(), n)); ax.errorbar(x + 0.09, zc, yerr=1, ls="none", marker="o", ms=9, color="#f47230", ecolor="#f47230", elinewidth=1.3, capsize=3, label="CMS 2016 (%d of %d parts above zero)" % ((zc > 0).sum(), n))
    ax.set_xticks(x); ax.set_xticklabels(LAB["pair momentum"]); ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(-4, 5); ax.set_yticks([-3, 0, 3]); ax.set_ylabel("significance of the part (σ)"); ax.set_xlabel("slice of pair momentum (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
    ax.set_title("%d GeV — each independent part by pair momentum (line = ±1σ)\nall parts together: S = %+.1fσ, %d of 16 parts above zero" % (g, S[i], (Z[:, i] > 0).sum()), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_parts_%d_1_pair_momentum.png" % g), dpi=120); plt.close(fig); made += 1
print("maps: 3, per-mass plots:", made)
print("mass | S | parts above zero of 16 (pair momentum)"); print("  ".join("%d: %+.1f, %d" % (g, S[int(np.where(G == g)[0][0])], (Z[:, int(np.where(G == g)[0][0])] > 0).sum()) for g in list(range(150, 391, 10)) + [195, 279]))
