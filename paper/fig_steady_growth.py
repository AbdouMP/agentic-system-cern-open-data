"""Plots of search_steady_growth, one plot per figure.
(a) For 195 GeV and for 279 GeV: the significance of every independent part, ATLAS 2016 (blue) and CMS 2016 (orange),
    for the three ways of cutting the data: slices of pair momentum, quarters of 2016, parts in the angle to the beam.
    -> figs/fig_parts_<mass>_<way>.png   (6 figures)
(b) For all masses 140-395 GeV: the combined significance S of all parts, per way of cutting.
    -> figs/fig_parts_scan_<way>.png     (3 figures)
Reads search_steady_growth.json and search_steady_growth.csv."""
import os, csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(os.path.join(H, "search_steady_growth.json"))); INK = "#222222"
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
XL = {"pair momentum": "slice of pair momentum (GeV)", "time": "quarter of the 2016 data (pair momentum below 10 GeV)", "angle": "part in the angle to the beam, |cos θ*| (pair momentum below 10 GeV)"}
TAG = {"pair momentum": "1_pair_momentum", "time": "2_time", "angle": "3_angle"}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for g in ("195", "279"):
    for way in ("pair momentum", "time", "angle"):
        d = J[way]["at"][g]; n = len(d["ATLAS_z"]); x = np.arange(n)
        fig, ax = plt.subplots(figsize=(13, 6)); fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.86)
        ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.9)
        ax.errorbar(x - 0.09, d["ATLAS_z"], yerr=1, ls="none", marker="o", ms=9, color="#257de0", ecolor="#257de0", elinewidth=1.3, capsize=3, label="ATLAS 2016 (%d of %d parts above zero)" % (sum(v > 0 for v in d["ATLAS_z"]), n))
        ax.errorbar(x + 0.09, d["CMS_z"], yerr=1, ls="none", marker="o", ms=9, color="#f47230", ecolor="#f47230", elinewidth=1.3, capsize=3, label="CMS 2016 (%d of %d parts above zero)" % (sum(v > 0 for v in d["CMS_z"]), n))
        ax.set_xticks(x); ax.set_xticklabels(LAB[way]); ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(-4, 5); ax.set_yticks([-3, 0, 3]); ax.set_ylabel("significance of the part (σ)"); ax.set_xlabel(XL[way]); ax.legend(frameon=False, fontsize=12, loc="upper right")
        ax.set_title("%s GeV — each independent part by %s (line = ±1σ)\nall parts together: S = %+.1fσ, %d of %d parts above zero" % (g, way, d["S"], d["parts_above_zero"], 2 * n), fontsize=13, loc="left")
        fig.savefig(os.path.join(H, "figs", "fig_parts_%s_%s.png" % (g, TAG[way])), dpi=120); plt.close(fig)
R = list(csv.reader(open(os.path.join(H, "search_steady_growth.csv"))))[1:]
for way in ("pair momentum", "time", "angle"):
    rr = [r for r in R if r[0] == way]; G = np.array([float(r[1]) for r in rr]); S = np.array([float(r[2]) for r in rr]); k = G >= 150      # the first masses sit at the edge of the fitted range and are not reliable
    fig, ax = plt.subplots(figsize=(24, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.88)
    ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.axhline(J[way]["noise_median_highest"], color=INK, lw=1.0, ls=":"); ax.text(398, J[way]["noise_median_highest"] + 0.15, "typical highest point of pure noise", ha="right", fontsize=11)
    ax.plot(G[k], S[k], color="#5b3fa0", lw=2.0, label="ATLAS 2016 and CMS 2016, all %d parts by %s together: combined significance S at each mass" % (J[way]["parts"], way))
    for g in (195, 279): i = int(np.where(G == g)[0][0]); ax.annotate("%d GeV: %+.1fσ" % (g, S[i]), xy=(g, S[i]), xytext=(g, S[i] + 1.3), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
    ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("combined significance S (σ)"); ax.set_xlim(149, 396); ax.set_xticks(np.arange(150, 396, 10)); ax.set_xticks(np.arange(150, 396, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
    ax.set_title("All masses — parts by %s (150–395 GeV; below 150 GeV the fit edge makes the result unreliable)" % way, fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_parts_scan_%s.png" % TAG[way]), dpi=110); plt.close(fig)
print("written 9 figures")
