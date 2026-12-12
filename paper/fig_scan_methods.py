"""Scan from 160 to 240 GeV for each year in the pair-momentum band of its maximum, by two methods, and the correlation between samples.
  counting: sideband counting test (window +-2 resolutions, neighbours as reference)
  fit:      likelihood fit in a sliding range of +-40 GeV, exp(cubic) background plus a Gaussian of the sample's resolution,
            signed significance (negative when the fitted yield is negative)
  correlation: pulls per 2 GeV bin, (observed - smooth fit) / sqrt(fit), compared between samples; chance level from shifting one sample in mass.
New file; writes fig_scan_methods.png/pdf, fig_scan_correlation.png/pdf and scan_methods.json."""
import os, sys, json, glob, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.optimize import minimize
import methods_table as M
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); from where148 import test
AUTO = os.path.join(HERE, "..", "out", "auto"); COL = ["#7a7a7a", "#257de0", "#b07aa1", "#f47230", "#2a9d5c"]; INK = "#222222"
plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
S = []
r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > 0.35 * m) & (r[:, 2] > 0.25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
S.append(("ATLAS 2015", "below 3 GeV", r[r[:, 4] < 290000][:, [0, 3]], 0.016, 0, 3, 100, 1e9)); S.append(("ATLAS 2016", "below 3 GeV", r[r[:, 4] >= 290000][:, [0, 3]], 0.016, 0, 3, 100, 1e9))
G = []; n15 = 0
for f in glob.glob(os.path.join(AUTO, "cms15_gamgam", "*.npz")):
    try: d = np.load(f, allow_pickle=True)
    except Exception: continue
    c = {str(k): i for i, k in enumerate(d["cols"])}; n15 += 1
    if len(d["rows_gg"]): G.append(d["rows_gg"][:, [c["mass"], c["ptpair"]]])
S.append(("CMS 2015", "below 3 GeV", np.concatenate(G), 0.012, 0, 3, 100, 1e9))
mm, pp, _ = M.sample("cms16", "candidate"); S.append(("CMS 2016", "3–5 GeV", np.c_[mm, pp], 0.012, 3, 5, 150, 260))
P = []; n12 = 0
for f in glob.glob(os.path.join(AUTO, "cms12_gamgam", "*.npz")):
    try: d = np.load(f, allow_pickle=True); rr = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}
    except Exception: continue
    n12 += 1
    if len(rr): P.append(rr[:, [c["mass"], c["ptpair"]]])
S.append(("CMS 2012 total", "below 3 GeV", np.concatenate(P), 0.012, 0, 3, 100, 1e9))
def signed_fit(mass, res, m0, lo, hi):
    a, b = max(m0 - 40, lo), min(m0 + 40, hi); e = np.arange(a, b + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (a + b)) / (.5 * (b - a)); X = np.vander(u, 4, increasing=True); h, _ = np.histogram(mass, e)
    w = res * m0; g = np.exp(-.5 * ((x - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi)); S0 = max(np.sqrt(h.sum()), 1.)
    bb = np.zeros(4); bb[0] = np.log(max(h.mean(), 1e-2))
    for _ in range(60):
        mu = np.exp(X @ bb); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(4), X.T @ (h - mu)); bb += d
        if abs(d).max() < 1e-10: break
    mu = np.exp(X @ bb); f0 = (mu - h * np.log(mu)).sum()
    def f(p):
        mu = np.exp(X @ p[:4]) + p[4] * S0 * g
        if (mu <= 1e-9).any(): return 1e30
        return (mu - h * np.log(mu)).sum()
    rr_ = minimize(f, np.r_[bb, 0.0], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=20000, maxfev=20000))
    return float(np.sign(rr_.x[4]) * np.sqrt(max(2 * (f0 - rr_.fun), 0))), float(rr_.x[4] * S0)
masses = np.arange(160., 240.01, 1.); out = {"mass": masses.tolist(), "cms15_files": n15, "cms12_files": n12}; pulls = {}
fig, axs = plt.subplots(2, 5, figsize=(15.5, 6.2)); fig.subplots_adjust(left=0.055, right=0.99, bottom=0.10, top=0.90, wspace=0.26, hspace=0.42)
for j, (name, band, a, res, plo, phi, mlo, mhi) in enumerate(S):
    mass = a[(a[:, 1] >= plo) & (a[:, 1] < phi), 0]; ok = np.array([(g - 12 * res * g >= mlo) and (g + 12 * res * g <= mhi) for g in masses])
    zc = np.array([test(mass, res * g, g)[2] if o else np.nan for g, o in zip(masses, ok)]); zf = np.array([signed_fit(mass, res, g, max(mlo, 110), min(mhi, 300))[0] if o else np.nan for g, o in zip(masses, ok)])
    out[name] = dict(band=band, counting=[None if np.isnan(v) else round(float(v), 2) for v in zc], fit=[None if np.isnan(v) else round(float(v), 2) for v in zf])
    ic, i_f = int(np.nanargmax(zc)), int(np.nanargmax(zf)); out[name].update(counting_max=dict(sigma=round(float(zc[ic]), 2), mass_GeV=float(masses[ic])), fit_max=dict(sigma=round(float(zf[i_f]), 2), mass_GeV=float(masses[i_f])))
    # pulls per 2 GeV bin against one smooth fit over the usable range
    lo_, hi_ = max(mlo, 160), min(mhi, 240); e = np.arange(lo_, hi_ + .01, 2.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (lo_ + hi_)) / (.5 * (hi_ - lo_)); X = np.vander(u, 4, increasing=True); h, _ = np.histogram(mass, e); bb = np.zeros(4); bb[0] = np.log(max(h.mean(), 1e-2))
    for _ in range(60):
        mu = np.exp(X @ bb); d = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (h - mu)); bb += d
        if abs(d).max() < 1e-10: break
    mu = np.exp(X @ bb); pulls[name] = dict(zip(x.tolist(), ((h - mu) / np.sqrt(mu)).tolist()))
    for i, (z, lab) in enumerate(((zc, "counting"), (zf, "likelihood fit"))):
        ax = axs[i, j]; ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.plot(masses, z, color=COL[j], lw=1.9); k = int(np.nanargmax(z)); ax.axvline(masses[k], color=COL[j], lw=1.0, ls=":")
        ax.set_xlim(160, 240); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.xaxis.set_major_locator(MaxNLocator(4)); ax.set_box_aspect(0.72); ax.tick_params(length=4, width=1.0)
        ax.set_title("%s, %s\n%s: max %+.1fσ at %.0f GeV" % (name, band, lab, z[k], masses[k]), fontsize=9.3, loc="left")
        if i == 1: ax.set_xlabel("two-photon mass (GeV)")
    print(name, band, "| counting max %+.1f at %d | fit max %+.1f at %d" % (zc[ic], masses[ic], zf[i_f], masses[i_f]), flush=True)
axs[0, 0].set_ylabel("significance (σ)"); axs[1, 0].set_ylabel("significance (σ)")
fig.savefig(os.path.join(HERE, "figs", "fig_scan_methods.png"), dpi=170); fig.savefig(os.path.join(HERE, "figs", "fig_scan_methods.pdf"))
# ---------------- correlation between samples (pulls per 2 GeV bin, independent bins)
names = [s[0] for s in S]; corr = {}
def cc(a, b, shift=0):
    xs = sorted(set(a) & set(k + shift for k in b)); 
    if len(xs) < 8: return np.nan, 0
    va = np.array([a[x] for x in xs]); vb = np.array([b[x - shift] for x in xs]); return float(np.corrcoef(va, vb)[0, 1]), len(xs)
print("correlation of the pulls per 2 GeV bin (r, number of bins, chance probability from mass shifts):")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        r0, n = cc(pulls[names[i]], pulls[names[j]]); sh = [cc(pulls[names[i]], pulls[names[j]], s)[0] for s in range(-30, 31, 2) if abs(s) >= 6]; sh = np.array([v for v in sh if not np.isnan(v)])
        p = float((sh >= r0).mean()) if len(sh) else np.nan; corr["%s vs %s" % (names[i], names[j])] = dict(r=round(r0, 3), bins=n, z_naive=round(r0 * np.sqrt(max(n - 3, 1)), 2), shifted_as_large=p)
        print("  %-30s r=%+.2f  bins=%d  naive %.1f sigma  | shifted versions with r as large: %.0f%%" % (names[i] + " vs " + names[j], r0, n, r0 * np.sqrt(max(n - 3, 1)), 100 * p))
out["correlation"] = corr
A, C = pulls["ATLAS 2016"], pulls["CMS 2016"]; xs = sorted(set(A) & set(C)); fig2, ax2 = plt.subplots(1, 3, figsize=(13.5, 4.3)); fig2.subplots_adjust(left=0.07, right=0.985, bottom=0.15, top=0.88, wspace=0.28)
ax2[0].axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax2[0].plot(xs, [A[x] for x in xs], color=COL[1], lw=1.9, label="ATLAS 2016, below 3 GeV"); ax2[0].plot(xs, [C[x] for x in xs], color=COL[3], lw=1.9, label="CMS 2016, 3–5 GeV"); ax2[0].axhline(0, color=INK, lw=0.8)
ax2[0].set_xlabel("two-photon mass (GeV), 2 GeV bins"); ax2[0].set_ylabel("pull per bin (σ)"); ax2[0].legend(frameon=False, fontsize=9); ax2[0].set_title("the two 2016 samples, bin by bin", fontsize=10, loc="left")
va = np.array([A[x] for x in xs]); vc = np.array([C[x] for x in xs]); win = (np.array(xs) > 190) & (np.array(xs) < 202)
ax2[1].axhline(0, color=INK, lw=0.8); ax2[1].axvline(0, color=INK, lw=0.8); ax2[1].plot(va[~win], vc[~win], "o", color="#8a8a8a", ms=5, label="other masses"); ax2[1].plot(va[win], vc[win], "o", color="#d62728", ms=7, label="190–202 GeV")
ax2[1].set_xlabel("ATLAS 2016 pull (σ)"); ax2[1].set_ylabel("CMS 2016 pull (σ)"); ax2[1].legend(frameon=False, fontsize=9); ax2[1].set_title("same mass bin in both: r = %+.2f (%d bins)" % (np.corrcoef(va, vc)[0, 1], len(xs)), fontsize=10, loc="left")
lags = np.arange(-30, 31, 2); rl = [cc(A, C, int(s))[0] for s in lags]; ax2[2].axhline(0, color=INK, lw=0.8); ax2[2].plot(lags, rl, color=INK, lw=1.9); ax2[2].axvline(0, color="#d62728", lw=1.0, ls=":")
ax2[2].set_xlabel("mass shift applied to CMS (GeV)"); ax2[2].set_ylabel("correlation r"); ax2[2].set_title("correlation against a shift in mass", fontsize=10, loc="left")
for a_ in ax2: a_.set_box_aspect(0.78); a_.tick_params(length=4, width=1.0); a_.xaxis.set_major_locator(MaxNLocator(4)); a_.yaxis.set_major_locator(MaxNLocator(4))
fig2.savefig(os.path.join(HERE, "figs", "fig_scan_correlation.png"), dpi=170); fig2.savefig(os.path.join(HERE, "figs", "fig_scan_correlation.pdf"))
json.dump(out, open(os.path.join(HERE, "scan_methods.json"), "w"))
