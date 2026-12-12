"""Ratio of muon pairs to electron pairs, bin by bin, in the same experiment. Real data, separate 1 GeV bins, 150-260 GeV.
Ordinary production gives electron pairs and muon pairs in a fixed proportion that changes only slowly with mass (it reflects the
detector efficiencies), so in the ratio the falling background and its exact shape cancel. Anything that is in the muons but not in
the electrons (or the reverse) at one mass shows as a departure of the ratio from its slow trend.
For ATLAS 2015-16 and CMS 2016 (CMS with opposite charges):
  - the ratio in every bin with its uncertainty, and its slow trend (a straight line in mass fitted to all bins outside 186-205 GeV);
  - 190-201 GeV: muon pairs observed against "trend x electron pairs", in pairs and in sigma;
  - the same test at nine other 12-bin regions, to see what is normal.
One plot per figure: figs/fig_ratio_mu_e_cms.png, figs/fig_ratio_mu_e_atlas.png. Writes ratio_muons_electrons.json/.csv"""
import os, glob, json, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto"); E = np.arange(149.5, 260.6, 1.); M = .5 * (E[1:] + E[:-1]); INK = "#222222"


def hist(d, opposite):
    h = np.zeros(len(M))
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}; s = (r[:, c["qprod"]] < 0) if (opposite and "qprod" in c) else np.ones(len(r), bool); h += np.histogram(r[s, c["mass"]], E)[0]
    return h


J = {}; rows = []
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for exp, de, dm, opp, col in (("CMS 2016", "cms_ee", "cms_mumu", True, "#f47230"), ("ATLAS 2015-16", "atlas_ee", "atlas_mumu", False, "#257de0")):
    e, m = hist(de, opp), hist(dm, opp); R = m / e; dR = R * np.sqrt(1 / m + 1 / e); fitk = (M < 186) | (M > 205); w = 1 / dR[fitk] ** 2
    X = np.vander(M - 205., 2, increasing=True); p = np.linalg.solve(X[fitk].T @ (w[:, None] * X[fitk]), X[fitk].T @ (w * R[fitk])); T = X @ p; pull = (R - T) / dR

    def reg(lo, hi):
        k = (M >= lo) & (M <= hi); exp_m = (T[k] * e[k]).sum(); var = m[k].sum() * 0 + exp_m + (T[k] ** 2 * e[k]).sum(); return m[k].sum(), exp_m, (m[k].sum() - exp_m) / np.sqrt(var), int((R[k] > T[k]).sum()), int(k.sum()), e[k].sum()
    o, x, z, up, n, ne = reg(190, 201); other = [(a, a + 11) for a in (152, 164, 176, 206, 218, 230, 242)]; zo = np.array([reg(a, b)[2] for a, b in other])
    J[exp] = dict(muon_pairs_190_201=int(o), electron_pairs_190_201=int(ne), expected_muon_pairs_from_ratio=round(float(x), 1), extra_muon_pairs=round(float(o - x), 1), sigma=round(float(z), 2), bins_above=up, ratio_trend_at_195=round(float(np.interp(195, M, T)), 3), ratio_190_201=round(float(o / ne), 3), other_regions={"%d-%d" % ab: round(float(v), 2) for ab, v in zip(other, zo)}, scatter_of_single_bins=round(float(pull[fitk].std()), 2))
    print("== %s | ratio of muon pairs to electron pairs: slow trend %.3f at 160 GeV, %.3f at 195 GeV, %.3f at 250 GeV | scatter of the single bins around the trend: %.2f (1.00 = counting noise)" % (exp, np.interp(160, M, T), np.interp(195, M, T), np.interp(250, M, T), pull[fitk].std()))
    print("   190-201 GeV: %d muon pairs, %d electron pairs, ratio %.3f against trend %.3f | muon pairs expected from the electrons: %.1f | difference %+.0f pairs, %+.1fσ | %d of 12 bins above the trend" % (o, ne, o / ne, np.interp(195.5, M, T), x, o - x, z, up))
    print("   the same test elsewhere: " + " ".join("%d-%d: %+.1f" % (a, b, v) for (a, b), v in zip(other, zo)))
    print("   bin by bin 186-205 GeV (ratio, and departure from the trend in σ): " + " ".join("%d: %.2f (%+.1f)" % (g, r, q) for g, r, q in zip(M, R, pull) if 186 <= g <= 205))
    for g, a, b, r, d, t, q in zip(M, m, e, R, dR, T, pull): rows.append([exp, int(g), int(a), int(b), round(float(r), 4), round(float(d), 4), round(float(t), 4), round(float(q), 2)])
    fig, ax = plt.subplots(figsize=(26, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.89); ax.axvspan(189.5, 201.5, color="#d62728", alpha=0.09, lw=0)
    ax.plot(M, T, color=INK, lw=1.6, ls="--", label="slow trend of the ratio (straight line fitted outside 186–205 GeV)"); ax.errorbar(M, R, yerr=dR, ls="none", marker="o", ms=5.5, color=col, ecolor=col, elinewidth=1.0, capsize=2, label="%s: muon pairs divided by electron pairs, one point per 1 GeV bin (line = ±1σ)" % exp)
    mid = float(np.median(T)); ax.set_ylim(mid * 0.72, mid * 1.28); ax.set_yticks([round(mid * 0.8, 2), round(mid, 2), round(mid * 1.2, 2)]); ax.set_ylabel("muon pairs / electron pairs"); ax.set_xlim(149, 261); ax.set_xticks(np.arange(150, 261, 5)); ax.set_xticks(np.arange(150, 261, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("mass of the pair (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
    ax.set_title("%s — ratio of muon pairs to electron pairs, not smoothed — shaded 190–201 GeV: %d muon pairs against %.0f expected from the electrons, %+.0f pairs, %+.1fσ, %d of 12 bins above the trend" % (exp, o, x, o - x, z, up), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_ratio_mu_e_%s.png" % ("cms" if exp.startswith("CMS") else "atlas")), dpi=110); plt.close(fig)
json.dump(J, open(os.path.join(H, "ratio_muons_electrons.json"), "w"), indent=1)
with open(os.path.join(H, "ratio_muons_electrons.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["experiment", "mass (GeV)", "muon pairs", "electron pairs", "ratio", "ratio uncertainty", "ratio trend", "departure from the trend (sigma)"]); w.writerows(rows)
