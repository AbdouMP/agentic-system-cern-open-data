"""Figure 1 and the one-resonance figure together (2 x 2). Top: schematic, conventional analysis against our proposed analysis.
Bottom: one resonance behind 193, 195 and 197 GeV (left: illustration of the response of each sample; right: data, fit improvement
against the common true mass). Bottom-right uses one_resonance_profiles.npz."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figs"); A_COL, C_COL, G_COL, INK, GREY = "#257de0", "#f47230", "#2a9d5c", "#222222", "#888888"
plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.0, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
fig, axs = plt.subplots(2, 2, figsize=(7.6, 6.6), gridspec_kw=dict(wspace=0.30, hspace=0.50))
x = np.linspace(150, 250, 600); sig = np.exp(-0.5 * ((x - 197) / 3.2) ** 2)
for ax, title, bkg, ymax, note in ((axs[0, 0], "(a) Conventional analysis", 20 * np.exp(-(x - 150) / 38), 22, "all pair momenta"), (axs[0, 1], "(b) Our proposed analysis", np.exp(-(x - 150) / 38), 2.4, "pair momentum\nbelow 5 GeV\n(scale enlarged)")):
    ax.fill_between(x, 0, bkg, color=A_COL, alpha=0.12, lw=0); ax.plot(x, bkg, color=A_COL, lw=2.0, label="background"); ax.fill_between(x, bkg, bkg + sig, color=C_COL, alpha=0.30, lw=0); ax.plot(x, bkg + sig, color=C_COL, lw=2.0, label="background + signal")
    ax.axvline(197, color=C_COL, lw=0.9, ls="--"); ax.set_xlim(150, 250); ax.set_ylim(0, ymax); ax.set_xticks([197]); ax.set_xticklabels(["197 GeV"]); ax.set_yticks([]); ax.set_title(title, fontsize=10.5, loc="left"); ax.set_xlabel("two-photon mass"); ax.text(0.97, 0.93, note, transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
axs[0, 0].set_ylabel("pairs per GeV (illustration)"); axs[0, 0].legend(loc="center right", fontsize=7.8, frameon=False)
P = np.load(os.path.join(HERE, "one_resonance_profiles.npz")); mg = P["mg"]; tot = P["atlas"] + P["cms16"] + P["cms12_8"]; M0 = float(mg[tot.argmax()])
x = np.linspace(180, 210, 600); g = lambda mu, s: np.exp(-0.5 * ((x - mu) / s) ** 2); ax = axs[1, 0]
for lab, mu, s, col in (("ATLAS 2015-16", M0, 2.30, A_COL), ("CMS 2016", M0, 1.57, C_COL), ("CMS 2012 (scale 0.8% low)", M0 * 0.992, 3.9, G_COL)): ax.plot(x, g(mu, s), color=col, lw=2.0, label=lab)
for v in (193, 195, 197): ax.axvline(v, color=GREY, lw=0.8, ls="--")
ax.set_xlim(180, 210); ax.set_ylim(0, 1.5); ax.set_yticks([]); ax.set_xlabel("reconstructed two-photon mass (GeV)"); ax.set_ylabel("signal density (illustration)"); ax.set_title(f"(c) One particle at {M0:.1f} GeV", fontsize=10.5, loc="left"); ax.legend(loc="upper left", fontsize=7.5, frameon=False); ax.xaxis.set_major_locator(MaxNLocator(3))
ax = axs[1, 1]
for lab, q, col in (("ATLAS 2015-16", P["atlas"], A_COL), ("CMS 2016", P["cms16"], C_COL), ("CMS 2012", P["cms12_8"], G_COL), ("sum", tot, INK)): ax.plot(mg, q, color=col, lw=2.4 if lab == "sum" else 1.8, label=lab)
ax.axvline(M0, color=GREY, lw=0.8, ls="--"); ax.set_xlim(mg[0], mg[-1]); ax.set_ylim(0, 1.25 * tot.max()); ax.set_xlabel("common true mass (GeV)"); ax.set_ylabel(r"improvement of the fit, $2\Delta\ln L$"); ax.set_title("(d) Data: one mass for all samples", fontsize=10.5, loc="left"); ax.legend(loc="upper right", fontsize=7.5, frameon=False); ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3))
for ax in axs.ravel(): ax.set_box_aspect(0.74); ax.tick_params(length=3, width=0.8)
fig.savefig(os.path.join(FIG, "fig_concept_and_one.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_concept_and_one.png"), dpi=450, bbox_inches="tight")
