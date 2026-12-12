"""Same-scale version of fig_combined.py: the known particle and the candidate on ONE vertical scale.
Each bin shows (observed pairs - fitted background) divided by the statistical uncertainty of the background, in sigma per bin,
with the same bin width (one mass resolution) and the same vertical range in all four panels.
Top: the Higgs boson, all pairs. Bottom: 197 GeV, pair momentum below 5 GeV (CMS certified). New file, new output."""
import os, sys, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); A_COL, C_COL, INK, GREY = "#257de0", "#f47230", "#222222", "#8a8a8a"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "pdf.fonttype": 42, "figure.facecolor": "white"})
RA = scan.CHANNELS["atlas_gamgam"]["res"]; RC = scan.CHANNELS["cms_gamgam"]["res"]
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
rc, cc, _, _ = scan.load("cms_gamgam"); C = rc[scan.CHANNELS["cms_gamgam"]["cut"](rc, cc)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]
def fit(m, res, g):
    e = np.arange(g - 12 * res, g + 12 * res + 1e-9, res / 2); h, _ = np.histogram(m, e); x = .5 * (e[1:] + e[:-1]); sig = abs(x - g) < 2 * res; out = []
    for o in (2, 3, 4):
        u = (x - x.mean()) / (x.max() - x.min()); Am = np.vander(u, o + 1, increasing=True); f = lambda p: (np.exp(Am[~sig] @ p) - h[~sig] * (Am[~sig] @ p)).sum()
        p0 = np.zeros(o + 1); p0[0] = np.log(max(h.mean(), .5)); mu = np.exp(Am @ minimize(f, p0, method="BFGS").x); out.append(((h[sig].sum() - mu[sig].sum()) / np.sqrt(mu[sig].sum()), mu))
    mu = sorted(out, key=lambda v: v[0])[1][1]; return x, h, mu, sig
rows = [("Higgs boson, all pairs", 125.1, 2, A[:, ca["mass"]], C[:, cc["mass"]]), ("197 GeV, low pair momentum", 197.0, 2, A[A[:, ca["ptpair"]] < 5, ca["mass"]], r3[r3[:, c3["ptpair"]] < 5, c3["mass"]])]
fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.0)); fig.subplots_adjust(left=0.12, right=0.98, bottom=0.10, top=0.93, wspace=0.30, hspace=0.42); res_out = {}
for i, (lab, g, rb, mA, mC) in enumerate(rows):
    for j, (nm, m, res, col) in enumerate((("ATLAS", mA, RA(g), A_COL), ("CMS", mC, RC(g), C_COL))):
        x, h, mu, sig = fit(m, res, g); exc = h[sig].sum() - mu[sig].sum(); res_out[f"{nm} {g}"] = (int(h[sig].sum()), round(float(mu[sig].sum()), 1))
        n = len(x) // rb * rb; X = x[:n].reshape(-1, rb).mean(1); H = h[:n].reshape(-1, rb).sum(1); MU = mu[:n].reshape(-1, rb).sum(1); ax = axs[i, j]
        ax.fill_between(X, -1, 1, color=GREY, alpha=0.25, lw=0); ax.plot(X, (H - MU) / np.sqrt(MU), color=col, lw=2.0); ax.axhline(0, color=GREY, lw=0.9); ax.axvspan(g - 2 * res, g + 2 * res, color=col, alpha=0.12, lw=0)
        ax.set_ylim(-4.5, 7.0); ax.set_yticks([0, 3, 6]); res_out[f"{nm} {g} largest bin (sigma)"] = round(float(((H - MU) / np.sqrt(MU))[abs(X - g) < 2 * res].max()), 2)
        ax.set_xlim(X[0], X[-1]); ax.set_title(f"{nm}: {lab.split(',')[0]}, {exc:+.0f} pairs", fontsize=10.5, loc="left"); ax.set_xlabel("two-photon mass (GeV)")
        ax.xaxis.set_major_locator(MaxNLocator(3)); ax.set_box_aspect(0.68); ax.tick_params(length=4, width=1.0)
    axs[i, 0].set_ylabel("excess per bin (σ)")
fig.savefig(os.path.join(HERE, "figs", "fig_higgs_and_197_same_scale.pdf")); fig.savefig(os.path.join(HERE, "figs", "fig_higgs_and_197_same_scale.png"), dpi=660); print(res_out)
