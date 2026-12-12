"""Schematic (not data): why a split by pair transverse momentum helps. Left: all pairs together, the conventional analysis.
Right: pairs at low pair transverse momentum only, our proposed analysis. Same signal in both; the background is smaller on the right."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figs"); BLUE, ORANGE, INK = "#257de0", "#f47230", "#222222"
plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.0, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
x = np.linspace(150, 250, 600); sig = np.exp(-0.5 * ((x - 197) / 3.2) ** 2)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(wspace=0.28))
for ax, title, bkg, s, ymax in ((axs[0], "Conventional analysis", 20 * np.exp(-(x - 150) / 38), 1.0, 22), (axs[1], "Our proposed analysis", 1.0 * np.exp(-(x - 150) / 38), 1.0, 2.4)):
    ax.fill_between(x, 0, bkg, color=BLUE, alpha=0.12, lw=0); ax.plot(x, bkg, color=BLUE, lw=2.0, label="background")
    ax.fill_between(x, bkg, bkg + s * sig, color=ORANGE, alpha=0.30, lw=0); ax.plot(x, bkg + s * sig, color=ORANGE, lw=2.0, label="background + signal")
    ax.axvline(197, color=ORANGE, lw=0.9, ls="--"); ax.set_xlim(150, 250); ax.set_ylim(0, ymax); ax.set_xticks([197]); ax.set_xticklabels(["197 GeV"]); ax.set_yticks([]); ax.set_title(title, fontsize=10.5, loc="left", fontweight="bold")
    ax.set_xlabel("two-photon mass"); ax.set_box_aspect(0.72); ax.tick_params(length=3, width=0.8)
    for sp in ax.spines.values(): sp.set_visible(True)
axs[0].set_ylabel("pairs per GeV (schematic)"); axs[0].text(0.97, 0.93, "all pair momenta", transform=axs[0].transAxes, ha="right", va="top", fontsize=9, color=INK); axs[1].text(0.97, 0.93, "pair momentum below 5 GeV\n(vertical scale enlarged)", transform=axs[1].transAxes, ha="right", va="top", fontsize=9, color=INK)
axs[0].legend(loc="center right", fontsize=8.5, frameon=False)
fig.text(0.5, 0.005, "Illustration, not data: the same signal on a background about twenty times smaller.", ha="center", fontsize=8.5, color="#555555")
fig.savefig(os.path.join(FIG, "fig_concept.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_concept.png"), dpi=450, bbox_inches="tight")
