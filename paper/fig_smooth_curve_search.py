"""The search with ONE smooth background curve per experiment (no local fit, no sliding window), pair momentum below 5 GeV,
ATLAS 2016 + CMS 2016, 135-400 GeV. Two separate figures:
  figs/fig_smooth_curve_bins_below5.png  - every separate 1 GeV bin against the smooth curve, the two experiments added; not smoothed
  figs/fig_smooth_curve_peak_below5.png  - significance of a peak of the detector resolution at each mass (ATLAS and CMS combined)
The smooth curve is the exponential of a polynomial of order 4 in log(mass), fitted once to all bins of each experiment."""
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
a = np.array([float(r["ATLAS 2016, pair momentum below 5 GeV: observed (pairs)"]) for r in R]); c = np.array([float(r["CMS 2016, pair momentum below 5 GeV: observed (pairs)"]) for r in R]); ba, bc = fit(a), fit(c); o, b = a + c, ba + bc; z = (o - b) / np.sqrt(b)
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
def frame(ax):
    ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.set_xlim(134, 401); ax.set_xticks(np.arange(140, 401, 10)); ax.set_xticks(np.arange(135, 401, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)")
fig, ax = plt.subplots(figsize=(24, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.89); frame(ax)
ax.plot(M, z, ls="-", lw=1.0, marker="o", ms=5, color="#5b3fa0", label="ATLAS 2016 + CMS 2016 added, pair momentum below 5 GeV: each 1 GeV bin against ONE smooth curve (points linked, not smoothed)")
s = lambda lo, hi: (o[(M >= lo) & (M <= hi)].sum(), b[(M >= lo) & (M <= hi)].sum(), (o[(M >= lo) & (M <= hi)].sum() - b[(M >= lo) & (M <= hi)].sum()) / np.sqrt(b[(M >= lo) & (M <= hi)].sum()))
for lo, hi, col in ((191.5, 201.5, "#d62728"), (274.5, 283.5, "#d62728"), (182.5, 188.5, "#257de0")): ax.axvspan(lo, hi, color=col, alpha=0.09, lw=0)
ax.set_title("Separate 1 GeV bins against one smooth curve — 192–201 GeV: %d / %.0f pairs, %+.1fσ   |   275–283 GeV: %d / %.0f pairs, %+.1fσ   |   183–188 GeV: %d / %.0f pairs, %+.1fσ" % (*s(192, 201), *s(275, 283), *s(183, 188)), fontsize=13, loc="left"); ax.legend(frameon=False, fontsize=12, loc="upper right")
fig.savefig(os.path.join(H, "figs", "fig_smooth_curve_bins_below5.png"), dpi=110); plt.close(fig)
S = list(csv.DictReader(open(os.path.join(H, "search_global_fit.csv")))); G = np.array([float(r["mass (GeV)"]) for r in S]); zz = np.array([float(r["combined peak significance (sigma), below 5 GeV"]) for r in S])
fig, ax = plt.subplots(figsize=(24, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.89); frame(ax); ax.plot(G, zz, color="#1f6f8b", lw=2.0, label="ATLAS 2016 and CMS 2016 combined, pair momentum below 5 GeV: significance of a peak of the detector resolution at each mass")
ax.axhline(2.1, color=INK, lw=1.0, ls=":"); ax.text(398, 2.25, "typical highest point of pure noise (+2.1σ)", ha="right", fontsize=11)
for g in (int(G[zz.argmax()]), 279, int(G[zz.argmin()])): i = int(np.where(G == g)[0][0]); ax.annotate("%d GeV: %+.1fσ" % (g, zz[i]), xy=(g, zz[i]), xytext=(g, zz[i] + (1.3 if zz[i] > 0 else -1.3)), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
ax.set_title("Peak search with one smooth background curve per experiment — highest: %d GeV, %+.1fσ (noise gives this somewhere in about 2%% of cases)" % (G[zz.argmax()], zz.max()), fontsize=13, loc="left"); ax.legend(frameon=False, fontsize=12, loc="upper right")
fig.savefig(os.path.join(H, "figs", "fig_smooth_curve_peak_below5.png"), dpi=110); plt.close(fig)
print("rms of the bins against the smooth curve: %.2f | bins above +2.5σ: %s | below -2.5σ: %s" % (z.std(), [int(m) for m in M[z > 2.5]], [int(m) for m in M[z < -2.5]])); print(s(192, 201), s(275, 283), s(183, 188))
