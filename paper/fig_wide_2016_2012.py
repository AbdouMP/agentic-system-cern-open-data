"""Version with the CMS 2012 total added (green; solid for pair momentum below 5 GeV, dashed for below 3 GeV). New file, new output.
Wide view over the whole mass range, 110 to 400 GeV: ATLAS 2016 and CMS 2016 scan curves together, pair momentum below 5 GeV,
by the counting test (top) and by the likelihood fit (middle); and the number of pairs in the ATLAS 2015 window (bottom).
CMS 2016 here is all runs that pass the trigger (the certified table covers only 150-260 GeV). New file."""
import os, sys, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import methods_table as M
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); from where148 import test
INK, A_COL, C_COL, G_COL = "#222222", "#257de0", "#f47230", "#7a7a7a"
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > 0.35 * m) & (r[:, 2] > 0.25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
A16 = r[(r[:, 4] >= 290000) & (r[:, 3] < 5), 0]; A15 = r[(r[:, 4] < 290000) & (r[:, 3] < 5), 0]
c = M.tables("cms_gamgam"); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]; C16 = c[c[:, 3] < 5, 0]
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
import glob
P12 = []; n12 = 0
for f_ in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms12_gamgam", "*.npz")):
    try: d_ = np.load(f_, allow_pickle=True); rr_ = d_["rows"]; c_ = {k: i for i, k in enumerate(d_["cols"])}
    except Exception: continue
    n12 += 1
    if len(rr_): P12.append(rr_[:, [c_["mass"], c_["ptpair"]]])
P12 = np.concatenate(P12); C12 = P12[P12[:, 1] < 5, 0]; C12b = P12[P12[:, 1] < 3, 0]
MS = np.arange(110., 400.01, 1.)
cA = np.array([test(A16, 0.016 * g, g)[2] for g in MS]); cC = np.array([test(C16, 0.012 * g, g)[2] for g in MS]); print("counting done", flush=True)
fA = np.array([signed_fit(A16, 0.016, g) for g in MS]); fC = np.array([signed_fit(C16, 0.012, g) for g in MS]); print("fit done", flush=True)
ok12 = MS >= 118       # the 2012 table starts at 100 GeV
c12 = np.array([test(C12, 0.012 * g, g)[2] if o else np.nan for g, o in zip(MS, ok12)]); c12b = np.array([test(C12b, 0.012 * g, g)[2] if o else np.nan for g, o in zip(MS, ok12)])
f12 = np.array([signed_fit(C12, 0.012, g) if g >= 141 else np.nan for g in MS]); f12b = np.array([signed_fit(C12b, 0.012, g) if g >= 141 else np.nan for g in MS]); print("2012 done", flush=True)
t15 = [test(A15, 0.016 * g, g)[:3] for g in MS]; o15 = np.array([t[0] for t in t15]); b15 = np.array([t[1] for t in t15]); z15 = np.array([t[2] for t in t15])
def corr(a, b, lo, hi): k = (MS >= lo) & (MS <= hi); return float(np.corrcoef(a[k], b[k])[0, 1])
out = dict(mass=MS.tolist(), atlas16_counting=cA.round(2).tolist(), cms16_counting=cC.round(2).tolist(), atlas16_fit=fA.round(2).tolist(), cms16_fit=fC.round(2).tolist(), atlas15_observed=o15.tolist(), atlas15_expected=b15.round(1).tolist(), atlas15_counting=z15.round(2).tolist(),
           correlation={"%s %d-%d GeV" % (n, lo, hi): round(corr(a, b, lo, hi), 2) for n, a, b in (("counting", cA, cC), ("fit", fA, fC)) for lo, hi in ((110, 400), (110, 150), (150, 180), (180, 210), (210, 260), (260, 400))})
def corr2(a, b, lo, hi):
    k = (MS >= lo) & (MS <= hi) & ~np.isnan(a) & ~np.isnan(b); return float(np.corrcoef(a[k], b[k])[0, 1])
out["cms12_files"] = n12; out.update(cms12_counting_below5=[None if np.isnan(v) else round(float(v), 2) for v in c12], cms12_counting_below3=[None if np.isnan(v) else round(float(v), 2) for v in c12b], cms12_fit_below5=[None if np.isnan(v) else round(float(v), 2) for v in f12], cms12_fit_below3=[None if np.isnan(v) else round(float(v), 2) for v in f12b])
out["correlation_2012"] = {"%s, 2012 %s vs %s, %d-%d GeV" % (meth, band, nm, lo, hi): round(corr2(x, y, lo, hi), 2) for meth, band, x, pairs in (("counting", "below 5 GeV", c12, (("ATLAS 2016", cA), ("CMS 2016", cC))), ("counting", "below 3 GeV", c12b, (("ATLAS 2016", cA), ("CMS 2016", cC))), ("fit", "below 5 GeV", f12, (("ATLAS 2016", fA), ("CMS 2016", fC))), ("fit", "below 3 GeV", f12b, (("ATLAS 2016", fA), ("CMS 2016", fC)))) for nm, y in pairs for lo, hi in ((141, 400), (180, 210))}
print(json.dumps(out["correlation_2012"], indent=0))
print(json.dumps(out["correlation"]))
# places where both are above +2 sigma (fit) or both below -2
both = [(int(g), round(float(a), 1), round(float(b), 1)) for g, a, b in zip(MS, fA, fC) if a > 2 and b > 2]; out["both_above_2_sigma_fit"] = both; print("both above +2 sigma (fit):", both)
bothc = [(int(g), round(float(a), 1), round(float(b), 1)) for g, a, b in zip(MS, cA, cC) if a > 2.5 and b > 2.5]; out["both_above_2.5_sigma_counting"] = bothc; print("both above +2.5 sigma (counting):", bothc)
fig, axs = plt.subplots(3, 1, figsize=(22, 12.5), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.06, top=0.95, hspace=0.20)
for ax, (a, b, lab) in zip(axs[:2], ((cA, cC, "counting test"), (fA, fC, "likelihood fit"))):
    ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.plot(MS, a, color=A_COL, lw=2.0, label="ATLAS 2016"); ax.plot(MS, b, color=C_COL, lw=2.0, label="CMS 2016 (all runs with the trigger)")
    z12, z12b = (c12, c12b) if lab == "counting test" else (f12, f12b); ax.plot(MS, z12, color="#2a9d5c", lw=2.0, label="CMS 2012 total, below 5 GeV (%d of 8011 files)" % n12); ax.plot(MS, z12b, color="#2a9d5c", lw=1.3, ls="--", label="CMS 2012 total, below 3 GeV")
    ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)")
    ax.set_title("%s, pair momentum below 5 GeV — correlation of the two curves: r = %+.2f over 110–400 GeV, r = %+.2f over 180–210 GeV" % (lab, corr(a, b, 110, 400), corr(a, b, 180, 210)), fontsize=12.5, loc="left"); ax.legend(frameon=False, fontsize=10.5, loc="upper right", ncol=4)
ax = axs[2]; ax.plot(MS, o15, color=G_COL, lw=2.0, label="ATLAS 2015: observed pairs in the window"); ax.plot(MS, b15, color=INK, lw=1.4, ls="--", label="expected pairs"); ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0)
ax.set_yscale("log"); ax.set_ylabel("pairs in the window"); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=2)
k197 = int(np.where(MS == 197)[0][0]); ax.set_title("ATLAS 2015, pair momentum below 5 GeV: number of pairs per mass window (at 197 GeV: %d observed, %.0f expected)" % (o15[k197], b15[k197]), fontsize=12.5, loc="left")
for ax in axs: ax.set_xlim(110, 400); ax.set_xticks(np.arange(120, 401, 20)); ax.tick_params(length=4, width=1.0)
fig.savefig(os.path.join(HERE, "figs", "fig_wide_2016_2012.png"), dpi=130); fig.savefig(os.path.join(HERE, "figs", "fig_wide_2016_2012.pdf")); json.dump(out, open(os.path.join(HERE, "fig_wide_2016_2012.json"), "w"))
for g in (125, 150, 175, 191, 193, 195, 197, 199, 225, 250, 300, 350): i = int(np.where(MS == g)[0][0]); print("ATLAS 2015 below 5 GeV at %d GeV: %d observed / %.1f expected pairs, %+.1f sigma" % (g, o15[i], b15[i], z15[i]))
