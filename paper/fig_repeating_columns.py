"""Which mass columns repeat their colour over the rows? ATLAS 2016 + CMS 2016 added, 124-260 GeV, separate 1 GeV bins.
 figs/fig_repeating_1_thresholds.png  - for each mass: in how many of the 8 thresholds (below 3 ... no threshold) the bin is above its level
 figs/fig_repeating_2_slices.png      - the same count for the 8 INDEPENDENT slices (0-3, 3-5, ... above 100 GeV), no pair counted twice
 figs/fig_repeating_3_slices_map.png  - the two-colour map of the 8 independent slices (ATLAS + CMS added in each)
In the count plots a bar is red when at least 7 of 8 rows are above the level, blue when at most 1 of 8, grey otherwise."""
import os, numpy as np
import parts_registered as P
P.G = np.arange(116., 260.01, 1.); P.REG = [np.abs(P.M - g) < 0.5 for g in P.G]; P.SIDE = [((P.M / g - 1 < -.043) & (P.M / g - 1 > -.15)) | ((P.M / g - 1 > .043) & (P.M / g - 1 < .15)) for g in P.G]
P.XS = [(np.vander(((P.M - g) / (.15 * g))[sb], 3, increasing=True), np.vander(((P.M - g) / (.15 * g))[rg], 3, increasing=True)) for g, sb, rg in zip(P.G, P.SIDE, P.REG)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = P.H; INK = "#222222"; k = P.G >= 124; G = P.G[k]; hist = lambda t, lo, hi: np.histogram(t["mass"][(t["ptpair"] >= lo) & (t["ptpair"] < hi)], P.E)[0].astype(float)
TH = [3, 5, 10, 20, 30, 50, 100, 1e9]; ED = [0] + TH; SL = ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"]
Zt, Ot, Bt = P.local(np.array([hist(P.A, 0, t) + hist(P.C, 0, t) for t in TH])); Zs, Os, Bs = P.local(np.array([hist(P.A, a, b) + hist(P.C, a, b) for a, b in zip(ED[:-1], ED[1:])]))
ut = (Ot > Bt).sum(0)[k]; us = (Os > Bs).sum(0)[k]; Rs = (100 * (Os / np.maximum(Bs, .05) - 1))[:, k]
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for u, tag, lab in ((ut, "1_thresholds", "the 8 thresholds (below 3, 5, 10, 20, 30, 50, 100 GeV, no threshold) — rows share pairs"), (us, "2_slices", "the 8 INDEPENDENT slices (0–3, 3–5, 5–10, 10–20, 20–30, 30–50, 50–100, above 100 GeV) — no pair counted twice")):
    fig, ax = plt.subplots(figsize=(28, 6.4)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.12, top=0.88); col = np.where(u >= 7, "#c0281f", np.where(u <= 1, "#1f4fc0", "#b5b5b5"))
    ax.bar(G, u, width=0.8, color=col); ax.axhline(4, color=INK, lw=1.0, ls=":"); ax.text(259.5, 4.15, "half (what pure noise gives on average)", ha="right", fontsize=11)
    for lo, hi, t in ((123.5, 127.5, "Higgs boson"), (189.5, 201.5, "190–201"), (142.5, 146.5, "143–146")): ax.axvspan(lo, hi, color="#f0c419", alpha=0.18, lw=0); ax.text(.5 * (lo + hi), 8.45, t, ha="center", fontsize=12)
    ax.set_ylim(0, 9.1); ax.set_yticks([0, 4, 8]); ax.set_ylabel("rows above their level (of 8)"); ax.set_xlim(123, 261); ax.set_xticks(np.arange(125, 261, 5)); ax.set_xticks(np.arange(124, 261, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)")
    ax.set_title("For every 1 GeV bin: in how many of %s\nred bars: at least 7 of 8 (%d bins)   blue bars: at most 1 of 8 (%d bins)   of %d bins" % (lab, (u >= 7).sum(), (u <= 1).sum(), len(u)), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_repeating_%s.png" % tag), dpi=110); plt.close(fig)
    print(tag, "| at least 7 of 8:", [int(g) for g in G[u >= 7]], "| at most 1 of 8:", [int(g) for g in G[u <= 1]])
fig, ax = plt.subplots(figsize=(30, 6.8)); fig.subplots_adjust(left=0.07, right=1.02, bottom=0.11, top=0.88)
im = ax.imshow(Rs, aspect="auto", cmap="seismic", vmin=-15, vmax=15, extent=[G[0] - .5, G[-1] + .5, 8, 0], interpolation="nearest"); ax.set_yticks(np.arange(8) + .5); ax.set_yticklabels(SL); ax.set_ylabel("slice of pair momentum (GeV)"); ax.set_xticks(np.arange(125, 261, 5)); ax.set_xticks(np.arange(124, 261, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
for g, lab in ((125.5, "Higgs boson"), (195.5, "190–201"), (144.5, "143–146")): ax.annotate(lab, xy=(g, 0), xytext=(g, -0.75), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-15, 0, 15]); cb.set_label("observed relative to the row's local level (%)")
fig.suptitle("The 8 independent slices of pair momentum, ATLAS 2016 + CMS 2016 added in each. Red = above the row's level, blue = below. One cell = one separate 1 GeV bin. Window ±15%.", fontsize=13, x=0.07, ha="left", y=0.965); fig.savefig(os.path.join(H, "figs", "fig_repeating_3_slices_map.png"), dpi=110)
