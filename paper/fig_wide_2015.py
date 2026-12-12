"""Wide view of the two 2015 samples at 13 TeV, 118 to 400 GeV, in three pair-momentum bands: below 5 GeV, 5-10 GeV and below 10 GeV.
ATLAS 2015 (all files) and CMS 2015 (files read so far; photon pairs with electron veto and no pixel seed, loose reading selection).
Two outputs in the style of fig_wide_2016_2012_below5_xscale: counting test, and likelihood fit. New file."""
import os, sys, json, glob, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import methods_table as M
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); from where148 import test
INK = "#222222"; A_COL, C_COL = "#7a7a7a", "#b07aa1"
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > 0.35 * m) & (r[:, 2] > 0.25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]; A = r[r[:, 4] < 290000][:, [0, 3]]
G = []; n15 = 0
for f in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms15_gamgam", "*.npz")):
    try: d = np.load(f, allow_pickle=True)
    except Exception: continue
    c = {str(k): i for i, k in enumerate(d["cols"])}; n15 += 1
    if len(d["rows_gg"]): G.append(d["rows_gg"][:, [c["mass"], c["ptpair"]]])
C = np.concatenate(G)
def signed_fit(mass, res, m0):
    a, b = max(m0 - 40, 100), m0 + 40; e = np.arange(a, b + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (a + b)) / (.5 * (b - a)); X = np.vander(u, 4, increasing=True); h, _ = np.histogram(mass, e)
    w = res * m0; g = np.exp(-.5 * ((x - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi)); S0 = max(np.sqrt(h.sum()), 1.); bb = np.zeros(4); bb[0] = np.log(max(h.mean(), 1e-2))
    for _ in range(60):
        mu = np.exp(X @ bb); dd = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(4), X.T @ (h - mu)); bb += dd
        if abs(dd).max() < 1e-10: break
    mu = np.exp(X @ bb); f0 = (mu - h * np.log(np.maximum(mu, 1e-300))).sum()
    def f(p):
        mu = np.exp(X @ p[:4]) + p[4] * S0 * g
        return 1e30 if (mu <= 1e-9).any() else (mu - h * np.log(mu)).sum()
    rr = minimize(f, np.r_[bb, 0.0], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=20000, maxfev=20000)); return float(np.sign(rr.x[4]) * np.sqrt(max(2 * (f0 - rr.fun), 0)))
MS = np.arange(118., 400.01, 1.); BANDS = [("below 5 GeV", 0, 5), ("5–10 GeV", 5, 10), ("below 10 GeV", 0, 10)]; out = {"mass": MS.tolist(), "cms15_files": n15}
Z = {}
for bl, lo, hi in BANDS:
    for nm, a, res in (("ATLAS 2015", A, 0.016), ("CMS 2015", C, 0.012)):
        mm = a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0]; tt = [test(mm, res * g, g)[:3] for g in MS]
        Z[(bl, nm, "counting")] = np.array([t[2] for t in tt]); Z[(bl, nm, "fit")] = np.array([signed_fit(mm, res, g) if g >= 141 else np.nan for g in MS])
        out["%s, %s" % (nm, bl)] = dict(pairs_150_260=int(((mm > 150) & (mm < 260)).sum()), observed=[t[0] for t in tt], expected=[round(t[1], 1) for t in tt], counting=Z[(bl, nm, "counting")].round(2).tolist(), fit=[None if np.isnan(v) else round(float(v), 2) for v in Z[(bl, nm, "fit")]])
        i = int(np.nanargmax(Z[(bl, nm, "counting")])); j = int(np.where(MS == 197)[0][0]); k = int(np.where(MS == 278)[0][0])
        print("%-11s %-13s pairs(150-260)=%5d | counting max %+.1f sigma at %d GeV | at 197 GeV: %d / %.1f pairs, %+.1f sigma (fit %+.1f) | at 278 GeV: %d / %.1f pairs, %+.1f sigma (fit %+.1f)" % (nm, bl, out["%s, %s" % (nm, bl)]["pairs_150_260"], Z[(bl, nm, "counting")][i], MS[i], tt[j][0], tt[j][1], tt[j][2], Z[(bl, nm, "fit")][j], tt[k][0], tt[k][1], tt[k][2], Z[(bl, nm, "fit")][k]), flush=True)
for meth, lab in (("counting", "counting test"), ("fit", "likelihood fit")):
    fig, axs = plt.subplots(3, 1, figsize=(22, 12.5), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.06, top=0.95, hspace=0.20)
    for ax, (bl, lo, hi) in zip(axs, BANDS):
        a, c_ = Z[(bl, "ATLAS 2015", meth)], Z[(bl, "CMS 2015", meth)]; ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
        ax.plot(MS, a, color=A_COL, lw=2.0, label="ATLAS 2015 (6 of 6 files)"); ax.plot(MS, c_, color=C_COL, lw=2.0, label="CMS 2015 (%d of 3568 files)" % n15)
        ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=2)
        ok = ~np.isnan(a) & ~np.isnan(c_); ax.set_title("%s, pair momentum %s — correlation of the two curves: r = %+.2f over the range, r = %+.2f over 180–210 GeV" % (lab, bl, np.corrcoef(a[ok], c_[ok])[0, 1], np.corrcoef(a[ok & (MS >= 180) & (MS <= 210)], c_[ok & (MS >= 180) & (MS <= 210)])[0, 1]), fontsize=12, loc="left")
    axs[2].set_xlabel("two-photon mass (GeV)")
    for ax in axs: ax.set_xlim(110, 400); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 2), minor=True); ax.tick_params(length=4, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
    fig.savefig(os.path.join(HERE, "figs", "fig_wide_2015_%s.png" % meth), dpi=130); fig.savefig(os.path.join(HERE, "figs", "fig_wide_2015_%s.pdf" % meth))
json.dump(out, open(os.path.join(HERE, "fig_wide_2015.json"), "w"))
