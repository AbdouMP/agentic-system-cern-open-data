"""Version of fig_wide_combined_below10 for pair momentum below 5 GeV, in two panels with one curve each: all five samples added (top),
and the four samples at 13 TeV added, without the CMS 2012 data (bottom). New file, new output.

ONE curve for all samples, weighted by their data: at every mass the observed pairs and the expected pairs of the five samples
(ATLAS 2015, ATLAS 2016, CMS 2015, CMS 2016 all runs with the trigger, CMS 2012 total, reading in progress) are ADDED, and the
significance is computed from the sums, (sum observed - sum expected) / sqrt(sum expected). A sample with few pairs therefore
counts little and a large sample counts much. Pair momentum below 10 GeV, 110 to 400 GeV in steps of 1 GeV.
As a check, a likelihood fit to the ADDED spectra (exponential of a cubic over +-40 GeV, peak of either sign whose width mixes the
ATLAS and CMS resolutions by their share of pairs) is computed and written to the json, not drawn.
Same wide layout as fig_wide_2016_2012_below5_xscale (bands, mass ticks). New file, new output."""
import os, sys, glob, io, json, contextlib, runpy, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); AS = os.path.join(HERE, "..", "autosearch"); sys.path.insert(0, HERE); sys.path.insert(0, AS)
import methods_table as M
from where148 import test
PT = 5.0; INK = "#222222"; MS = np.arange(110., 400.01, 1.)


def load():
    S = {}
    r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > .35 * m) & (r[:, 2] > .25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
    S["ATLAS 2015"] = (r[(r[:, 4] < 290000) & (r[:, 3] < PT), 0], .016); S["ATLAS 2016"] = (r[(r[:, 4] >= 290000) & (r[:, 3] < PT), 0], .016)
    with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(AS, "cms15_final.py"))
    S["CMS 2015"] = (C["m"][C["sel"] & (C["pp"] < PT)], .012)
    c = M.tables("cms_gamgam"); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]; S["CMS 2016"] = (c[c[:, 3] < PT, 0], .012)
    P, n = [], 0
    for f_ in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms12_gamgam", "*.npz")):
        try: d_ = np.load(f_, allow_pickle=True); rr_ = d_["rows"]; c_ = {str(k): i for i, k in enumerate(d_["cols"])}
        except Exception: continue
        n += 1
        if len(rr_): P.append(rr_[:, [c_["mass"], c_["ptpair"]]])
    P = np.concatenate(P); S["CMS 2012"] = (P[P[:, 1] < PT, 0], .012); return S, n


S, N12 = load(); NAMES = list(S)


def count(t):
    nm, g = t; x, res = S[nm]
    if nm == "CMS 2012" and g < 118: return (0, 0.0)            # the 2012 table starts at 100 GeV
    o, b, _, _, _ = test(x, res * g, g); return (o, b)


def fit(t):
    g, names = t
    a, b = max(g - 40, 95), g + 40; e = np.arange(a, b + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (a + b)) / (.5 * (b - a)); X = np.vander(u, 4, increasing=True)
    h = np.zeros(len(x)); tmpl = np.zeros(len(x)); ws = 0.
    for nm in names:
        if nm == "CMS 2012" and g < 141: continue
        mass, res = S[nm]; hh, _ = np.histogram(mass, e); h += hh; w = float(((mass > g - 2 * res * g) & (mass < g + 2 * res * g)).sum()); ws += w; s = res * g
        tmpl += w * np.exp(-.5 * ((x - g) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    tmpl /= ws; S0 = max(np.sqrt(h.sum()), 1.); bb = np.zeros(4); bb[0] = np.log(max(h.mean(), 1e-2))
    for _ in range(60):
        mu = np.exp(X @ bb); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(4), X.T @ (h - mu)); bb += d
        if abs(d).max() < 1e-10: break
    mu = np.exp(X @ bb); f0 = (mu - h * np.log(mu)).sum()
    def f(p):
        mu = np.exp(X @ p[:4]) + p[4] * S0 * tmpl
        return 1e30 if (mu <= 1e-9).any() else (mu - h * np.log(mu)).sum()
    rr = minimize(f, np.r_[bb, 0.0], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=20000, maxfev=20000)); return float(np.sign(rr.x[4]) * np.sqrt(max(2 * (f0 - rr.fun), 0))), float(rr.x[4] * S0)


G13 = ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016"]
if __name__ == "__main__":
    with Pool(6) as pool:
        R = pool.map(count, [(nm, g) for nm in NAMES for g in MS]); FA = pool.map(fit, [(g, NAMES) for g in MS]); F13 = pool.map(fit, [(g, G13) for g in MS])
    n = len(MS); O = {nm: np.array([R[i * n + j][0] for j in range(n)], float) for i, nm in enumerate(NAMES)}; B = {nm: np.array([R[i * n + j][1] for j in range(n)]) for i, nm in enumerate(NAMES)}
    j = lambda g: int(np.where(MS == g)[0][0]); out = dict(mass=MS.tolist(), pt_max_GeV=PT, cms12_files=N12)
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 1, figsize=(22, 11), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.07, top=0.92, hspace=0.30)
    for ax, (key, names, F, col, lab) in zip(axs, (("all five samples", NAMES, FA, "#5b3fa0", "all five samples added"), ("13 TeV samples", G13, F13, "#1f6f8b", "ATLAS and CMS at 13 TeV added (2015 and 2016)"))):
        sO = sum(O[nm] for nm in names); sB = sum(B[nm] for nm in names); z = (sO - sB) / np.sqrt(sB); fz = np.array([v[0] for v in F]); fs = np.array([v[1] for v in F]); share = {nm: B[nm] / sB for nm in names}
        out[key] = dict(samples=names, observed_pairs=sO.astype(int).tolist(), expected_pairs=sB.round(1).tolist(), counting_sigma=z.round(2).tolist(), fit_sigma=fz.round(2).tolist(), fit_pairs=fs.round(1).tolist(), share_of_expected_pairs={nm: share[nm].round(3).tolist() for nm in names})
        ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0)
        ax.plot(MS, z, color=col, lw=2.2, label=lab + ", pair momentum below 5 GeV"); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right")
        i = j(197); sh = ", ".join("%s %.0f%%" % (nm, 100 * share[nm][i]) for nm in names)
        ax.set_title("Counting test on the added pairs of %s%s, pair momentum below 5 GeV: each sample counts by its number of pairs\nshare of the expected pairs at 197 GeV: %s   |   193 GeV: %d / %.0f pairs, %+.1fσ   197 GeV: %d / %.0f pairs, %+.1fσ   278 GeV: %d / %.0f pairs, %+.1fσ"
                     % (", ".join(names), " (CMS 2012: %d of 8011 files)" % N12 if "CMS 2012" in names else "", sh, sO[j(193)], sB[j(193)], z[j(193)], sO[i], sB[i], z[i], sO[j(278)], sB[j(278)], z[j(278)]), fontsize=12, loc="left")
        print("== %s (pair momentum below 5 GeV)" % key)
        for g in (125, 191, 193, 195, 197, 199, 278):
            k = j(g); print("  %d GeV | added: %d / %.1f pairs, %+.0f pairs, counting %+.1f sigma | fit of the added spectra %+.0f pairs, %+.1f sigma | shares: %s" % (g, sO[k], sB[k], sO[k] - sB[k], z[k], fs[k], fz[k], ", ".join("%s %.0f%%" % (nm, 100 * share[nm][k]) for nm in names)))
        top = sorted([k for k in range(n) if z[k] == z[max(0, k - 8):k + 9].max()], key=lambda k: -z[k])[:6]; print("  largest maxima (counting): " + ", ".join("%+.1f at %d GeV" % (z[k], MS[k]) for k in top))
        topf = sorted([k for k in range(n) if fz[k] == fz[max(0, k - 8):k + 9].max()], key=lambda k: -fz[k])[:6]; print("  largest maxima (fit): " + ", ".join("%+.1f at %d GeV" % (fz[k], MS[k]) for k in topf))
    for ax in axs: ax.set_xlim(110, 400); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 2), minor=True); ax.tick_params(length=4, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
    axs[1].set_xlabel("two-photon mass (GeV)")
    json.dump(out, open(os.path.join(HERE, "fig_wide_combined_below5.json"), "w"), indent=0)
    fig.savefig(os.path.join(HERE, "figs", "fig_wide_combined_below5.png"), dpi=130); fig.savefig(os.path.join(HERE, "figs", "fig_wide_combined_below5.pdf"))
    print("CMS 2012: %d of 8011 files" % N12)
