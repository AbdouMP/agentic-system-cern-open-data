"""The known particle and the candidate in all three samples and on two scales. New file, new outputs.
Columns: ATLAS 2015-16 (13 TeV), CMS 2016 (13 TeV), CMS 2012 (8 TeV, photons and electrons mixed).
Rows: the Higgs boson at 125 GeV (all pairs) and the candidate (pair momentum below 5 GeV; 197 GeV at 13 TeV, 193 GeV in 2012).
Output 1 (pairs): observed pairs minus fitted background per bin, each panel on its own scale, with the one-sigma band.
Output 2 (sigma): the same divided by the statistical uncertainty, one common vertical scale in all six panels."""
import os, sys, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); COL = ["#257de0", "#f47230", "#2a9d5c"]; INK, GREY = "#222222", "#8a8a8a"
plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "pdf.fonttype": 42, "figure.facecolor": "white"})
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
rc, cc, _, _ = scan.load("cms_gamgam"); C = rc[scan.CHANNELS["cms_gamgam"]["cut"](rc, cc)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
r3 = r3[np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])])]
T = []
for f in sorted(glob.glob(os.path.join(OUT, "cms12_gamgam", "*.npz"))):
    try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
    except Exception: continue
    if len(r): T.append(r[:, [c["mass"], c["ptpair"]]])
T = np.concatenate(T)
def fit(m, res, g):
    e = np.arange(g - 12 * res, g + 12 * res + 1e-9, res / 2); h, _ = np.histogram(m, e); x = .5 * (e[1:] + e[:-1]); sig = abs(x - g) < 2 * res; out = []
    for o in (2, 3, 4):
        u = (x - x.mean()) / (x.max() - x.min()); Am = np.vander(u, o + 1, increasing=True); f = lambda p: (np.exp(Am[~sig] @ p) - h[~sig] * (Am[~sig] @ p)).sum()
        p0 = np.zeros(o + 1); p0[0] = np.log(max(h.mean(), .5)); mu = np.exp(Am @ minimize(f, p0, method="BFGS").x); out.append(((h[sig].sum() - mu[sig].sum()) / np.sqrt(mu[sig].sum()), mu))
    mu = sorted(out, key=lambda v: v[0])[1][1]; return x, h, mu, sig
SAMP = [("ATLAS, 13 TeV", 0.016, A[:, ca["mass"]], A[A[:, ca["ptpair"]] < 5, ca["mass"]], 197.0),
        ("CMS 2016, 13 TeV", 0.012, C[:, cc["mass"]], r3[r3[:, c3["ptpair"]] < 5, c3["mass"]], 197.0),
        ("CMS 2012, 8 TeV", 0.012, T[:, 0], T[T[:, 1] < 5, 0], 193.0)]
P = {}; res_out = {}
for j, (nm, rr, mh, mc, gc) in enumerate(SAMP):
    for i, (m, g) in enumerate(((mh, 125.1), (mc, gc))):
        x, h, mu, sig = fit(m, rr * g, g); n = len(x) // 2 * 2; X = x[:n].reshape(-1, 2).mean(1); H = h[:n].reshape(-1, 2).sum(1); MU = mu[:n].reshape(-1, 2).sum(1)
        o, b = int(h[sig].sum()), float(mu[sig].sum()); P[(i, j)] = (X, H, MU, g, rr * g, o - b, (o - b) / np.sqrt(b)); res_out["%s %.0f GeV" % (nm, g)] = dict(observed_pairs=o, expected_pairs=round(b, 1), counting_sigma=round((o - b) / np.sqrt(b), 2), largest_bin_sigma=round(float(((H - MU) / np.sqrt(MU))[abs(X - g) < 2 * rr * g].max()), 2))
for mode in ("pairs", "sigma"):
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 5.3)); fig.subplots_adjust(left=0.085, right=0.985, bottom=0.10, top=0.92, wspace=0.30, hspace=0.50)
    for (i, j), (X, H, MU, g, res, exc, z) in P.items():
        ax = axs[i, j]; col = COL[j]; nm = SAMP[j][0]
        if mode == "pairs": ax.fill_between(X, -np.sqrt(MU), np.sqrt(MU), color=GREY, alpha=0.25, lw=0); ax.plot(X, H - MU, color=col, lw=1.9); ax.yaxis.set_major_locator(MaxNLocator(3))
        else: ax.fill_between(X, -1, 1, color=GREY, alpha=0.25, lw=0); ax.plot(X, (H - MU) / np.sqrt(MU), color=col, lw=1.9); ax.set_ylim(-4.5, 7.0); ax.set_yticks([0, 3, 6])
        ax.axhline(0, color=GREY, lw=0.9); ax.axvspan(g - 2 * res, g + 2 * res, color=col, alpha=0.12, lw=0); ax.set_xlim(X[0], X[-1])
        ax.set_title("%s\n%s: %+.0f pairs, %+.1fσ" % (nm, "Higgs boson" if i == 0 else "%.0f GeV" % g, exc, z), fontsize=9.6, loc="left"); ax.set_xlabel("two-photon mass (GeV)")
        ax.xaxis.set_major_locator(MaxNLocator(3)); ax.set_box_aspect(0.62); ax.tick_params(length=4, width=1.0)
    for i in (0, 1): axs[i, 0].set_ylabel("pairs − fit (pairs per bin)" if mode == "pairs" else "excess per bin (σ)")
    fig.savefig(os.path.join(HERE, "figs", "fig_higgs_cand_all_%s.pdf" % mode)); fig.savefig(os.path.join(HERE, "figs", "fig_higgs_cand_all_%s.png" % mode), dpi=400)
json.dump(res_out, open(os.path.join(HERE, "fig_combined_all.json"), "w"), indent=1); print(json.dumps(res_out))
