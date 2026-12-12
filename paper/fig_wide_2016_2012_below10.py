"""Same figure as fig_wide_2016_2012_below5_xscale (same size, colours, legends, bands and mass ticks); only the pair-momentum cut
is changed, from below 5 GeV to below 10 GeV. New file, new output.
Wide view, 110 to 400 GeV: ATLAS 2016, CMS 2016 (all runs that pass the trigger) and the CMS 2012 total (reading in progress),
counting test (top), likelihood fit (middle), ATLAS 2015 pair counts (bottom). The scans use the same counting test and the same
signed fit (+-40 GeV, exponential of a cubic) as fig_wide_2016_2012.py. Writes fig_wide_2016_2012_below10.json and the figure."""
import os, sys, glob, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "autosearch"))
import methods_table as M
from where148 import test
PT = 10.0; INK = "#222222"


def signed_fit(mass, res, m0):
    a, b = max(m0 - 40, 95), m0 + 40; e = np.arange(a, b + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (a + b)) / (.5 * (b - a)); X = np.vander(u, 4, increasing=True); h, _ = np.histogram(mass, e)
    w = res * m0; g = np.exp(-.5 * ((x - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi)); S0 = max(np.sqrt(h.sum()), 1.); bb = np.zeros(4); bb[0] = np.log(max(h.mean(), 1e-2))
    for _ in range(60):
        mu = np.exp(X @ bb); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(4), X.T @ (h - mu)); bb += d
        if abs(d).max() < 1e-10: break
    mu = np.exp(X @ bb); f0 = (mu - h * np.log(mu)).sum()
    def f(p):
        mu = np.exp(X @ p[:4]) + p[4] * S0 * g
        return 1e30 if (mu <= 1e-9).any() else (mu - h * np.log(mu)).sum()
    rr = minimize(f, np.r_[bb, 0.0], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=20000, maxfev=20000)); return float(np.sign(rr.x[4]) * np.sqrt(max(2 * (f0 - rr.fun), 0)))


def load():
    r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > 0.35 * m) & (r[:, 2] > 0.25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
    A16 = r[(r[:, 4] >= 290000) & (r[:, 3] < PT), 0]; A15 = r[(r[:, 4] < 290000) & (r[:, 3] < PT), 0]
    c = M.tables("cms_gamgam"); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]; C16 = c[c[:, 3] < PT, 0]
    P, n = [], 0
    for f_ in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms12_gamgam", "*.npz")):
        try: d_ = np.load(f_, allow_pickle=True); rr_ = d_["rows"]; c_ = {str(k): i for i, k in enumerate(d_["cols"])}
        except Exception: continue
        n += 1
        if len(rr_): P.append(rr_[:, [c_["mass"], c_["ptpair"]]])
    P = np.concatenate(P); return A16, A15, C16, P[P[:, 1] < PT, 0], n


A16, A15, C16, C12, n12 = load()
MS = np.arange(110., 400.01, 1.)
def job(t):
    k, g = t; x, res = {"A16": (A16, .016), "C16": (C16, .012), "C12": (C12, .012), "A15": (A15, .016)}[k]
    if k == "A15": return test(x, res * g, g)[:3]
    if k == "C12" and g < 118: return (np.nan, np.nan)
    cz = test(x, res * g, g)[2]; fz = signed_fit(x, res, g) if (k != "C12" or g >= 141) else np.nan; return (cz, fz)


if __name__ == "__main__":
    with Pool(6) as pool: R = pool.map(job, [(k, g) for k in ("A16", "C16", "C12", "A15") for g in MS])
    n = len(MS); RA, RC, R12, R15 = R[:n], R[n:2 * n], R[2 * n:3 * n], R[3 * n:]
    cA, fA = np.array([v[0] for v in RA]), np.array([v[1] for v in RA]); cC, fC = np.array([v[0] for v in RC]), np.array([v[1] for v in RC]); c12, f12 = np.array([v[0] for v in R12]), np.array([v[1] for v in R12])
    o15, b15 = np.array([v[0] for v in R15], float), np.array([v[1] for v in R15])
    nn = lambda a: [None if np.isnan(v) else round(float(v), 2) for v in a]
    json.dump(dict(mass=MS.tolist(), pt_max_GeV=PT, cms12_files=n12, atlas16_counting=nn(cA), cms16_counting=nn(cC), cms12_counting=nn(c12), atlas16_fit=nn(fA), cms16_fit=nn(fC), cms12_fit=nn(f12),
                   atlas15_observed=o15.tolist(), atlas15_expected=b15.round(1).tolist()), open(os.path.join(HERE, "fig_wide_2016_2012_below10.json"), "w"), indent=0)
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
    def corr(a, b, lo, hi):
        k = (MS >= lo) & (MS <= hi) & ~np.isnan(a) & ~np.isnan(b); return float(np.corrcoef(a[k], b[k])[0, 1])
    fig, axs = plt.subplots(3, 1, figsize=(22, 12.5), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.06, top=0.95, hspace=0.20)
    for ax, (a, c, t, lab) in zip(axs[:2], ((cA, cC, c12, "counting test"), (fA, fC, f12, "likelihood fit"))):
        ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
        ax.plot(MS, a, color="#257de0", lw=2.0, label="ATLAS 2016"); ax.plot(MS, c, color="#f47230", lw=2.0, label="CMS 2016 (all runs with the trigger)"); ax.plot(MS, t, color="#2a9d5c", lw=2.0, label="CMS 2012 total (%d of 8011 files)" % n12)
        ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=3)
        ax.set_title("%s, all three at pair momentum below 10 GeV — correlation over 180–210 GeV: ATLAS 2016 vs CMS 2016 r = %+.2f, CMS 2012 vs CMS 2016 r = %+.2f, CMS 2012 vs ATLAS 2016 r = %+.2f" % (lab, corr(a, c, 180, 210), corr(t, c, 180, 210), corr(t, a, 180, 210)), fontsize=12, loc="left")
    ax = axs[2]; ax.plot(MS, o15, color="#7a7a7a", lw=2.0, label="ATLAS 2015: observed pairs in the window"); ax.plot(MS, b15, color=INK, lw=1.4, ls="--", label="expected pairs")
    ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0); ax.set_yscale("log"); ax.set_ylabel("pairs in the window"); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=2)
    i = int(np.where(MS == 197)[0][0]); ax.set_title("ATLAS 2015, pair momentum below 10 GeV: number of pairs per mass window (at 197 GeV: %d observed, %.0f expected)" % (o15[i], b15[i]), fontsize=12, loc="left")
    for ax in axs: ax.set_xlim(110, 400); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 2), minor=True); ax.tick_params(length=4, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
    fig.savefig(os.path.join(HERE, "figs", "fig_wide_2016_2012_below10.png"), dpi=130); fig.savefig(os.path.join(HERE, "figs", "fig_wide_2016_2012_below10.pdf"))
    print("CMS 2012: %d of 8011 files" % n12)
    for g in (191, 193, 194, 195, 197, 199, 278): j = int(np.where(MS == g)[0][0]); print("%d GeV | counting: ATLAS 2016 %+.1f, CMS 2016 %+.1f, CMS 2012 %+.1f | fit: %+.1f, %+.1f, %+.1f sigma" % (g, cA[j], cC[j], c12[j], fA[j], fC[j], f12[j]))
