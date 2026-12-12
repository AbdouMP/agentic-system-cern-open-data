"""RAW values, ATLAS 2016 above CMS 2016 on the same mass axis, pair momentum below 5 GeV, 135-400 GeV, separate 1 GeV bins.
  figs/fig_raw_pairs_below5_atlas_over_cms.png  - observed pairs per bin (points with their counting line) and the single smooth curve
  figs/fig_raw_extra_below5_atlas_over_cms.png  - observed minus smooth curve, in pairs (points with their counting line)
No significance, nothing smoothed. The smooth curve is fitted once per experiment over the whole range."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv"))) if float(r["mass (GeV)"]) >= 135]; M = np.array([float(r["mass (GeV)"]) for r in R]); INK = "#222222"
U = (np.log(M) - np.log(M).mean()) / np.log(M).std(); X = np.vander(U, 5, increasing=True)
def fit(h):
    p = np.zeros(5); p[0] = np.log(h.mean())
    for _ in range(80):
        mu = np.exp(X @ p); d = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (h - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(X @ p)
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for kind in ("pairs", "extra"):
    fig, axs = plt.subplots(2, 1, figsize=(24, 13), sharex=True); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.055, top=0.945, hspace=0.20)
    for ax, (nm, col) in zip(axs, (("ATLAS 2016", "#257de0"), ("CMS 2016", "#f47230"))):
        o = np.array([float(r["%s, pair momentum below 5 GeV: observed (pairs)" % nm]) for r in R]); b = fit(o); s = lambda lo, hi: (o[(M >= lo) & (M <= hi)].sum(), b[(M >= lo) & (M <= hi)].sum(), o[(M >= lo) & (M <= hi)].sum() - b[(M >= lo) & (M <= hi)].sum())
        for lo, hi, c in ((191.5, 201.5, "#d62728"), (274.5, 283.5, "#d62728"), (182.5, 188.5, "#257de0")): ax.axvspan(lo, hi, color=c, alpha=0.09, lw=0)
        if kind == "pairs":
            ax.plot(M, b, color=INK, lw=1.6, ls="--", label="one smooth curve fitted to the whole range (expected pairs)"); oo = np.where(o > 0, o, np.nan)
            ax.errorbar(M, oo, yerr=[np.minimum(np.sqrt(o), o - 0.5).clip(0), np.sqrt(o)], ls="none", marker="o", ms=5, color=col, ecolor=col, elinewidth=1.0, capsize=2, label="%s: observed pairs per 1 GeV bin (line = ±√observed)" % nm)
            ax.set_yscale("log"); ax.set_ylim(0.6, 300); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"]); ax.set_ylabel("pairs per 1 GeV bin"); ax.grid(axis="y", color="#bbbbbb", lw=0.6)
        else:
            ax.axhline(0, color=INK, lw=0.9); ax.errorbar(M, o - b, yerr=np.sqrt(b), ls="none", marker="o", ms=5, color=col, ecolor=col, elinewidth=1.0, capsize=2, label="%s: observed minus smooth curve, pairs per 1 GeV bin (line = ±√expected)" % nm)
            lim = 30 if nm.startswith("ATLAS") else 24; ax.set_ylim(-lim, lim); ax.set_yticks([-20, 0, 20]); ax.set_ylabel("observed − expected (pairs)")
        ax.set_title("%s, pair momentum below 5 GeV — RAW %s   |   192–201 GeV: %d observed, %.0f expected, %+.0f pairs   |   275–283 GeV: %d, %.0f, %+.0f   |   183–188 GeV: %d, %.0f, %+.0f" % (nm, "PAIRS" if kind == "pairs" else "DIFFERENCE", *s(192, 201), *s(275, 283), *s(183, 188)), fontsize=13, loc="left")
        ax.set_xlim(134, 401); ax.set_xticks(np.arange(140, 401, 10)); ax.set_xticks(np.arange(135, 401, 1), minor=True); ax.tick_params(length=5, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8); ax.legend(frameon=False, fontsize=12, loc="upper right")
    axs[1].set_xlabel("two-photon mass (GeV)"); fig.savefig(os.path.join(H, "figs", "fig_raw_%s_below5_atlas_over_cms.png" % kind), dpi=110); plt.close(fig)
print("written")
