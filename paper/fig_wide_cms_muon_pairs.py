"""Wide plots of the CMS 2016 muon pairs (opposite charges), 125 to 285 GeV, separate 1 GeV bins, nothing smoothed.
One plot per figure:
  figs/fig_wide_cms_muons_1_observed.png      - only the observed pairs per bin
  figs/fig_wide_cms_muons_2_difference.png    - observed minus the level from the neighbouring masses, in pairs (line = counting scatter)
  figs/fig_wide_cms_muons_3_significance.png  - the same in units of the counting scatter, points linked
Also the same-charge pairs as a control, printed. Writes fig_wide_cms_muon_pairs.csv"""
import os, glob, csv, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto"); E = np.arange(104.5, 330.6, 1.); M = .5 * (E[1:] + E[:-1]); G = np.arange(125., 286.); INK = "#222222"; COL = "#1b8a5a"
ho = np.zeros(len(M)); hs = np.zeros(len(M)); nf = 0
for f in sorted(glob.glob(os.path.join(AUTO, "cms_mumu", "*.npz"))):
    z = np.load(f, allow_pickle=True); r = z["rows"]
    if not len(r): continue
    c = {str(k): i for i, k in enumerate(z["cols"])}; nf += 1; ho += np.histogram(r[r[:, c["qprod"]] < 0, c["mass"]], E)[0]; hs += np.histogram(r[r[:, c["qprod"]] > 0, c["mass"]], E)[0]
def level(h, g):
    sb = ((M / g - 1 < -.043) & (M / g - 1 > -.15)) | ((M / g - 1 > .043) & (M / g - 1 < .15)); u = (M - g) / (.15 * g); X = np.vander(u, 3, increasing=True); p = np.zeros(3); p[0] = np.log(max(h[sb].mean(), 1e-3))
    for _ in range(40):
        mu = np.exp(np.clip(X[sb] @ p, -30, 30)); A = X[sb].T @ (mu[:, None] * X[sb]) + 1e-9 * np.eye(3); d = np.linalg.solve(A, X[sb].T @ (h[sb] - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return float(np.exp(p[0]))
O = np.array([ho[int(np.where(M == g)[0][0])] for g in G]); B = np.array([level(ho, g) for g in G]); Z = (O - B) / np.sqrt(B); Os = np.array([hs[int(np.where(M == g)[0][0])] for g in G])
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
def frame(ax): ax.axvspan(189.5, 201.5, color="#d62728", alpha=0.09, lw=0); ax.set_xlim(124, 286); ax.set_xticks(np.arange(125, 286, 5)); ax.set_xticks(np.arange(125, 286, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("mass of the muon pair (GeV)")
k = (G >= 190) & (G <= 201); lab = "CMS 2016 muon pairs, opposite charges, all pair momenta (%d files, 13 TeV)" % nf
fig, ax = plt.subplots(figsize=(26, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.89); frame(ax); ax.plot(G, O, ls="none", marker="o", ms=5.5, color=COL, label=lab + ": observed pairs per 1 GeV bin"); ax.set_yscale("log"); ax.set_ylabel("observed pairs per 1 GeV bin"); ax.grid(axis="y", which="both", color="#cccccc", lw=0.5); ax.legend(frameon=False, fontsize=12, loc="upper right")
ax.set_title("OBSERVED only — one point = one separate 1 GeV bin — shaded: 190–201 GeV, %d pairs" % O[k].sum(), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_wide_cms_muons_1_observed.png"), dpi=110); plt.close(fig)
fig, ax = plt.subplots(figsize=(26, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.89); frame(ax); ax.axhline(0, color=INK, lw=0.9); ax.errorbar(G, O - B, yerr=np.sqrt(B), ls="none", marker="o", ms=5.5, color=COL, ecolor=COL, elinewidth=1.0, capsize=2, label=lab + ": observed minus level, pairs per 1 GeV bin (line = ±√level)")
ax.set_ylim(-260, 260); ax.set_yticks([-200, 0, 200]); ax.set_ylabel("observed − level (pairs)"); ax.legend(frameon=False, fontsize=12, loc="upper right"); ax.set_title("DIFFERENCE in pairs — shaded 190–201 GeV: %d observed, %.0f level, %+.0f pairs" % (O[k].sum(), B[k].sum(), O[k].sum() - B[k].sum()), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_wide_cms_muons_2_difference.png"), dpi=110); plt.close(fig)
fig, ax = plt.subplots(figsize=(26, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.89); frame(ax); ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.plot(G, Z, ls="-", lw=1.0, marker="o", ms=5.5, color=COL, label=lab + ": each 1 GeV bin against its level, points linked, not smoothed")
ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=12, loc="upper right"); ax.set_title("SIGNIFICANCE per bin — shaded 190–201 GeV: %+.1fσ together, %d of 12 bins above their level" % ((O[k].sum() - B[k].sum()) / np.sqrt(B[k].sum()), (O[k] > B[k]).sum()), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_wide_cms_muons_3_significance.png"), dpi=110); plt.close(fig)
with open(os.path.join(H, "fig_wide_cms_muon_pairs.csv"), "w", newline="") as f: w = csv.writer(f); w.writerow(["mass (GeV)", "observed opposite-charge pairs", "level (pairs)", "significance (sigma)", "observed same-charge pairs"]); [w.writerow([int(g), int(o), round(float(b), 1), round(float(z), 2), int(s)]) for g, o, b, z, s in zip(G, O, B, Z, Os)]
print("bin by bin 186-205 GeV: mass observed/level (σ)"); print("  ".join("%d: %d/%.0f (%+.1f)" % (g, o, b, z) for g, o, b, z in zip(G, O, B, Z) if 186 <= g <= 205))
W = 12; so = np.lib.stride_tricks.sliding_window_view(O, W).sum(1); sb = np.lib.stride_tricks.sliding_window_view(B, W).sum(1); zz = (so - sb) / np.sqrt(sb); g0 = G[:len(zz)]; print("12-bin regions elsewhere (non-overlapping, from 130): " + " ".join("%d-%d: %+.1f" % (g0[i], g0[i] + 11, zz[i]) for i in range(5, len(zz), 12)))
print("scatter of the single bins over the whole range: %.2f (1.00 = counting noise) | bins above +2.5σ: %s | below -2.5σ: %s" % (Z.std(), [int(g) for g in G[Z > 2.5]], [int(g) for g in G[Z < -2.5]]))
print("same-charge pairs 190-201: %d (single bins: %s)" % (Os[k].sum(), " ".join("%d" % v for v in Os[k])))
