"""The same per-part plots as fig_steady_growth, for the Higgs boson at 125 GeV, as the reference of how a real particle behaves.
ATLAS 2016 and CMS 2016, each with one smooth curve fitted from 110 to 400 GeV per part. (CMS is less reliable at this mass:
its trigger is still switching on just below, so its smooth curve fits less well there.)
Parts: slices of pair momentum (all pair momenta), quarters of 2016 and parts in the angle to the beam.
For time and angle the Higgs boson is shown twice: with pair momentum below 10 GeV (as for 195 GeV) and with ALL pair momenta
(where most of the Higgs boson is). Writes figs/fig_parts_higgs_<way>.png and search_steady_growth_higgs.json"""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(H, "search_steady_growth.py")).read(); exec(src[:src.index("J = {}; rows = []")].replace("__file__", "os.path.join(H, 'search_steady_growth.py')"))
INK = "#222222"
def parts_all(t, way, lo):
    """as parts(), but for time and angle WITHOUT the cut on pair momentum"""
    k = t["mass"] >= lo; x = t["run"] if way == "time" else t["cos"]; e = list(np.quantile(x[k], [0, .25, .5, .75])) + [1e12]; return [t["mass"][k & (x >= a) & (x < b)] for a, b in zip(e[:-1], e[1:])]
def at125(sets):
    G, Z, S, npos, _, O, B = scan(sets, 110, 400, 0); i = int(np.where(G == 125)[0][0]); return [round(float(v), 2) for v in Z[:, i]], [int(v) for v in O[:, i]], [round(float(v), 1) for v in B[:, i]]
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
CASES = [("pair momentum", "1_pair_momentum", "slice of pair momentum (GeV)", parts), ("time", "2_time_below10", "quarter of the 2016 data (pair momentum below 10 GeV)", parts), ("angle", "3_angle_below10", "part in the angle to the beam (pair momentum below 10 GeV)", parts),
         ("time", "4_time_all", "quarter of the 2016 data (ALL pair momenta)", parts_all), ("angle", "5_angle_all", "part in the angle to the beam (ALL pair momenta)", parts_all)]
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"}); J = {}
for way, tag, xl, fn in CASES:
    za, oa, ba = at125(fn(A, way, 110)); zc, oc, bc = at125(fn(C, way, 110)); n = len(za); x = np.arange(n); S = (sum(za) + sum(zc)) / np.sqrt(2 * n); npos = sum(v > 0 for v in za + zc)
    J[tag] = dict(ATLAS_z=za, CMS_z=zc, ATLAS_observed=oa, ATLAS_expected=ba, CMS_observed=oc, CMS_expected=bc, S=round(float(S), 2), parts_above_zero=npos, parts=2 * n)
    print("Higgs boson, %-52s S = %+.1f, %2d of %2d parts above zero | ATLAS %s | CMS %s" % (xl[:52], S, npos, 2 * n, " ".join("%+.1f" % v for v in za), " ".join("%+.1f" % v for v in zc)))
    fig, ax = plt.subplots(figsize=(13, 6)); fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.86); ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.9)
    ax.errorbar(x - 0.09, za, yerr=1, ls="none", marker="o", ms=9, color="#257de0", ecolor="#257de0", elinewidth=1.3, capsize=3, label="ATLAS 2016 (%d of %d parts above zero)" % (sum(v > 0 for v in za), n))
    ax.errorbar(x + 0.09, zc, yerr=1, ls="none", marker="o", ms=9, color="#f47230", ecolor="#f47230", elinewidth=1.3, capsize=3, label="CMS 2016 (%d of %d parts above zero)" % (sum(v > 0 for v in zc), n))
    top = max(5, np.ceil(max(za + zc)) + 1.5); ax.set_xticks(x); ax.set_xticklabels(LAB[way]); ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(-4, top); ax.set_yticks([-3, 0, 3, 6] if top > 6 else [-3, 0, 3]); ax.set_ylabel("significance of the part (σ)"); ax.set_xlabel(xl); ax.legend(frameon=False, fontsize=12, loc="upper left")
    ax.set_title("Higgs boson, 125 GeV — each independent part by %s (line = ±1σ)\nall parts together: S = %+.1fσ, %d of %d parts above zero" % (way, S, npos, 2 * n), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_parts_higgs_%s.png" % tag), dpi=120); plt.close(fig)
json.dump(J, open(os.path.join(H, "search_steady_growth_higgs.json"), "w"), indent=1)
