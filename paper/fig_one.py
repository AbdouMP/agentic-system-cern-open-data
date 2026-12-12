"""One resonance behind 193, 195 and 197 GeV? Left: illustration of the detector response of each sample to ONE particle
(resolution and energy scale of each sample). Right: data, improvement of the likelihood against the common true mass for each
sample and their sum (CMS 2012 masses corrected for an energy scale low by 0.8 per cent). Profiles from one_resonance_profiles.npz."""
import os, sys, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figs"); A_COL, C_COL, G_COL, INK, GREY = "#257de0", "#f47230", "#2a9d5c", "#222222", "#888888"
plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.0, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
P = np.load(os.path.join(HERE, "one_resonance_profiles.npz")); mg = P["mg"]; tot = P["atlas"] + P["cms16"] + P["cms12_8"]; M0 = float(mg[tot.argmax()])
x = np.linspace(180, 210, 600); g = lambda mu, s: np.exp(-0.5 * ((x - mu) / s) ** 2)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.5), gridspec_kw=dict(wspace=0.30))
ax = axs[0]
for lab, mu, s, col in (("ATLAS 2015-16", M0, 2.30, A_COL), ("CMS 2016", M0, 1.57, C_COL), ("CMS 2012 (scale 0.8% low)", M0 * 0.992, 3.9, G_COL)): ax.plot(x, g(mu, s), color=col, lw=2.0, label=lab)
for v in (193, 195, 197): ax.axvline(v, color=GREY, lw=0.8, ls="--")
ax.set_xlim(180, 210); ax.set_ylim(0, 1.45); ax.set_yticks([]); ax.set_xlabel("reconstructed two-photon mass (GeV)"); ax.set_ylabel("signal density (illustration)"); ax.set_title(f"One particle at {M0:.1f} GeV", fontsize=10.5, loc="left"); ax.legend(loc="upper left", fontsize=7.8, frameon=False)
ax = axs[1]
for lab, q, col in (("ATLAS 2015-16", P["atlas"], A_COL), ("CMS 2016", P["cms16"], C_COL), ("CMS 2012", P["cms12_8"], G_COL), ("sum", tot, INK)): ax.plot(mg, q, color=col, lw=2.4 if lab == "sum" else 1.8, label=lab)
ax.axvline(M0, color=GREY, lw=0.8, ls="--"); ax.set_xlim(mg[0], mg[-1]); ax.set_ylim(0, 1.25 * tot.max()); ax.set_xlabel("common true mass (GeV)"); ax.set_ylabel(r"improvement of the fit, $2\Delta\ln L$"); ax.set_title("Data: one mass for all samples", fontsize=10.5, loc="left"); ax.legend(loc="upper right", fontsize=7.8, frameon=False)
for ax in axs:
    ax.set_box_aspect(0.78); ax.xaxis.set_major_locator(MaxNLocator(3)); ax.tick_params(length=3, width=0.8)
axs[1].yaxis.set_major_locator(MaxNLocator(3))
fig.savefig(os.path.join(FIG, "fig_one_resonance.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_one_resonance.png"), dpi=450, bbox_inches="tight")
ins = mg[tot > tot.max() - 1]; print("common mass", M0, "interval", ins.min(), ins.max(), "sum", round(float(tot.max()), 2))
