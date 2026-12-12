"""Wide plot WITHOUT smoothing, pair momentum below 5 GeV, 110 to 400 GeV. New file, new output.
Every point is one separate 1 GeV mass bin and no pair is shared between two points (the earlier wide plots used a window of
+-2 resolutions that slides in 1 GeV steps, so neighbouring points shared most of their pairs and the curves looked smooth).
For each bin: observed pairs in the bin; expected pairs from a fit of the exponential of a cubic to the 1 GeV bins within +-40 GeV,
leaving out the bins within +-2 resolutions of the bin tested; significance = exact Poisson probability of the observed count,
written in sigma. Drawn as steps, one flat step per bin, no line between points.
Panels: ATLAS 2015, ATLAS 2016, CMS 2015, CMS 2016 (all runs with the trigger), CMS 2012 periods B-D (reading in progress), then
the four 13 TeV samples added, then all five added (observed and expected pairs added bin by bin).
Writes figs/fig_wide_unsmoothed_below5.png/.pdf and fig_wide_unsmoothed_below5.csv/.json"""
import os, sys, json, csv, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import poisson, norm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fig_wide_combined_below5 as W          # same samples and the same cuts as the combined figure (pair momentum below 5 GeV)
S, N12 = W.S, W.N12; NAMES = list(S); INK = "#222222"; MS = np.arange(110., 400.01, 1.); EDGES = np.arange(69.5, 441.0, 1.); XC = .5 * (EDGES[1:] + EDGES[:-1])
START = {"CMS 2012": 141.}                   # the 2012 table starts at 100 GeV, as in the earlier figures


def expected(h, res, g, lo_data):
    """Poisson fit of exp(polynomial) to the side bins; cubic, and if the cubic does not converge (few pairs) a lower order"""
    from scipy.optimize import minimize
    a, b = max(g - 40, lo_data), g + 40; k = (XC >= a) & (XC <= b) & (abs(XC - g) >= 2 * res * g); x = XC[k]; y = h[k]; u = (x - .5 * (a + b)) / (.5 * (b - a)); ug = (g - .5 * (a + b)) / (.5 * (b - a))
    start = np.array([np.log(max(y.mean(), 1e-3))])
    for order in (1, 2, 3):                                     # build up: each order starts from the one below
        X = np.vander(u, order + 1, increasing=True); p0 = np.r_[start, 0.0]
        f = lambda p: float((np.exp(np.clip(X @ p, -40, 40)) - y * np.clip(X @ p, -40, 40)).sum()); gr = lambda p: X.T @ (np.exp(np.clip(X @ p, -40, 40)) - y)
        r = minimize(f, p0, jac=gr, method="BFGS")
        if not np.isfinite(r.fun) or abs(r.x).max() > 30: break
        start = r.x
    return float(np.exp(np.vander([ug], len(start), increasing=True) @ start)[0])


def zscore(o, b):
    o = np.asarray(o, float); b = np.asarray(b, float); hi = o >= b
    p = np.where(hi, poisson.sf(o - 1, b), poisson.cdf(o, b)); z = norm.isf(np.clip(p, 1e-300, 1)); z = np.maximum(z, 0); return np.where(hi, z, -z)


O, B = {}, {}
for nm in NAMES:
    mass, res = S[nm]; h, _ = np.histogram(mass, EDGES); lo = 95. if nm != "CMS 2012" else 101.; o = np.full(len(MS), np.nan); b = np.full(len(MS), np.nan)
    for i, g in enumerate(MS):
        if g < START.get(nm, 110.): continue
        o[i] = h[int(np.argmin(abs(XC - g)))]; b[i] = expected(h.astype(float), res, g, lo)
    O[nm], B[nm] = o, b
G13 = ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016"]
def added(names):
    o = np.nansum([O[n] for n in names], axis=0); b = np.nansum([B[n] for n in names], axis=0); return o, b
O["13 TeV samples added"], B["13 TeV samples added"] = added(G13); O["all five samples added"], B["all five samples added"] = added(NAMES)
PAN = [("ATLAS 2015", "#7a7a7a"), ("ATLAS 2016", "#257de0"), ("CMS 2015", "#b8860b"), ("CMS 2016", "#f47230"), ("CMS 2012", "#2a9d5c"), ("13 TeV samples added", "#1f6f8b"), ("all five samples added", "#5b3fa0")]
Z = {nm: zscore(O[nm], B[nm]) for nm, _ in PAN}
for nm in NAMES: Z[nm][np.isnan(O[nm])] = np.nan
j = lambda g: int(np.where(MS == g)[0][0])
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
fig, axs = plt.subplots(len(PAN), 1, figsize=(22, 4.3 * len(PAN)), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.03, top=0.975, hspace=0.30)
for ax, (nm, col) in zip(axs, PAN):
    lab = {"CMS 2012": "CMS 2012 periods B–D (%d of 8011 files)" % N12, "CMS 2016": "CMS 2016 (all runs with the trigger)"}.get(nm, nm)
    ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0)
    ax.step(MS, Z[nm], where="mid", color=col, lw=1.6, label=lab + ", pair momentum below 5 GeV, one step = one 1 GeV bin"); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right")
    txt = "   ".join("%d GeV: %d / %.1f pairs, %+.1fσ" % (g, O[nm][j(g)], B[nm][j(g)], Z[nm][j(g)]) for g in (193, 197, 278))
    ax.set_title("%s — not smoothed: separate 1 GeV bins, no pair shared between points   |   single bins: %s" % (lab, txt), fontsize=12, loc="left")
    ax.set_xlim(110, 400); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 1), minor=True); ax.tick_params(length=4, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
axs[-1].set_xlabel("two-photon mass (GeV)")
fig.savefig(os.path.join(HERE, "figs", "fig_wide_unsmoothed_below5.png"), dpi=110); fig.savefig(os.path.join(HERE, "figs", "fig_wide_unsmoothed_below5.pdf"))
with open(os.path.join(HERE, "fig_wide_unsmoothed_below5.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mass (GeV)"] + [c for nm, _ in PAN for c in (nm + " observed (pairs)", nm + " expected (pairs)", nm + " significance (sigma)")])
    for i, g in enumerate(MS): w.writerow([int(g)] + [v for nm, _ in PAN for v in ("" if np.isnan(Z[nm][i]) else int(O[nm][i]), "" if np.isnan(Z[nm][i]) else round(float(B[nm][i]), 2), "" if np.isnan(Z[nm][i]) else round(float(Z[nm][i]), 2))])
json.dump(dict(pt_max_GeV=5.0, cms12_files=N12, bin_GeV=1.0), open(os.path.join(HERE, "fig_wide_unsmoothed_below5.json"), "w"))
print("CMS 2012: %d of 8011 files" % N12)
for nm, _ in PAN:
    z = Z[nm]; ok = ~np.isnan(z); top = np.argsort(-np.where(ok, z, -99))[:5]
    print("%-24s bins: %d | rms of sigma %.2f | above +3 sigma: %d bins | below -3 sigma: %d bins | largest: %s" % (nm, ok.sum(), np.nanstd(z), (z[ok] > 3).sum(), (z[ok] < -3).sum(), ", ".join("%+.1f at %d GeV (%d / %.1f pairs)" % (z[k], MS[k], O[nm][k], B[nm][k]) for k in top)))
    print("     10 GeV sums: " + " | ".join("%d-%d GeV: %d / %.1f pairs, %+.1f sigma" % (a, a + 9, np.nansum(O[nm][j(a):j(a) + 10]), np.nansum(B[nm][j(a):j(a) + 10]), float(zscore(np.nansum(O[nm][j(a):j(a) + 10]), np.nansum(B[nm][j(a):j(a) + 10])))) for a in (188, 192, 273)))
