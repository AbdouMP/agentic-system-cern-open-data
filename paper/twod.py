"""Joint analysis in two dimensions: two-photon mass and pair transverse momentum, ATLAS 2015-16 and certified CMS 2016.
In each step of pair momentum the background is a smooth function of mass with its own parameters. The signal is a narrow
peak in mass (published ATLAS shape; CMS width from the Higgs peak) times a one-parameter shape in pair momentum,
f(pT) proportional to pT exp(-pT^2 / 2 s^2), where s is small for production from photons and large for production from gluons.
Questions: (1) how significant is a common signal, (2) do the two experiments prefer the same s, (3) the same mass,
(4) how often does background alone give as much (pseudo-experiments). Writes twod.json and figs/fig_2d_*.pdf|png."""
import os, sys, json, glob, warnings
import numpy as np
from scipy.optimize import minimize
from scipy import stats
from scipy.special import erf
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); rng = np.random.default_rng(1970)
ME = np.arange(150, 260 + 1e-9, 1.0); MX = .5 * (ME[1:] + ME[:-1]); U = (MX - 205.0) / 55.0; PE = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10, 12.0]); NB = len(PE) - 1
def dscb(x, mu, s, al, ah, nl, nh):
    t = (x - mu) / s; y = np.exp(-0.5 * t * t); lo = t < -al; y[lo] = np.exp(-0.5 * al * al) * (al / nl * (nl / al - al - t[lo])) ** (-nl); hi = t > ah; y[hi] = np.exp(-0.5 * ah * ah) * (ah / nh * (nh / ah - ah + t[hi])) ** (-nh); return y
def sig_atlas(m):
    a = (m + 0.310 - 0.732e-3 * m, 1.179 + 0.569e-2 * m, 1.367 - 0.604e-4 * m, 1.717 - 0.018e-4 * m, 19.7, 16.9); xf = np.linspace(ME[0], ME[-1], (len(ME) - 1) * 20 + 1); y = dscb(xf, *a); xw = np.linspace(m - 60, m + 60, 24001)
    c = np.concatenate([[0], np.cumsum(.5 * (y[1:] + y[:-1]) * np.diff(xf))]); return np.diff(c[::20]) / np.trapz(dscb(xw, *a), xw)
def sig_cms(m): s = 1.0 * m / 125.0; return 0.5 * (erf((ME[1:] - m) / (np.sqrt(2) * s)) - erf((ME[:-1] - m) / (np.sqrt(2) * s)))
def fpt(s): return np.exp(-PE[:-1] ** 2 / (2 * s * s)) - np.exp(-PE[1:] ** 2 / (2 * s * s))          # share of the signal in each step of pair momentum
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]
H = {"ATLAS": np.histogram2d(A[:, ca["ptpair"]], A[:, ca["mass"]], [PE, ME])[0], "CMS": np.histogram2d(r3[:, c3["ptpair"]], r3[:, c3["mass"]], [PE, ME])[0]}
SIG = {"ATLAS": sig_atlas, "CMS": sig_cms}; W = {"ATLAS": 36.1, "CMS": 16.4}
VD = np.vander(U, 3, increasing=True)
def bfit(h, p0=None):
    p0 = np.r_[np.log(max(h.mean(), .5)), 0, 0] if p0 is None else p0; r = minimize(lambda p: float((np.exp(VD @ p) - h * (VD @ p)).sum()), p0, jac=lambda p: VD.T @ (np.exp(VD @ p) - h), method="BFGS"); return r.x, r.fun
B0 = {e: [bfit(H[e][j]) for j in range(NB)] for e in H}; LB = {e: sum(b[1] for b in B0[e]) for e in H}; MU0 = {e: np.array([np.exp(VD @ b[0]) for b in B0[e]]) for e in H}
print("pairs:", {e: int(H[e].sum()) for e in H}, "| fit quality per step (deviance/ndf):", {e: [round(float(2 * (MU0[e][j] - H[e][j] + H[e][j] * np.log(np.maximum(H[e][j], 1e-9) / MU0[e][j])).sum() / (len(MX) - 3)), 2) for j in range(NB)] for e in H})
def fit_sb(e, m, s):
    sm = SIG[e](m); T = np.outer(fpt(s), sm); h = H[e]; p0 = np.concatenate([b[0] for b in B0[e]]); num = ((h - MU0[e]) * T / MU0[e]).sum(); den = (T * T / MU0[e]).sum(); y0 = np.sqrt(max(num / den, 1e-3))
    def f(p):
        mu = np.exp(p[:-1].reshape(NB, 3) @ VD.T) + p[-1] ** 2 * T; return float((mu - h * np.log(np.maximum(mu, 1e-12))).sum())
    def g(p):
        b = np.exp(p[:-1].reshape(NB, 3) @ VD.T); mu = b + p[-1] ** 2 * T; r_ = 1 - h / np.maximum(mu, 1e-12); return np.r_[((r_ * b) @ VD).ravel(), 2 * p[-1] * (r_ * T).sum()]
    r = minimize(f, np.r_[p0, y0], jac=g, method="BFGS"); return max(2 * (LB[e] - r.fun), 0.0), r.x[-1] ** 2
MG = np.arange(185, 211, 1.0); SG = np.array([0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 12.0])
Q = {e: np.zeros((len(MG), len(SG))) for e in H}; Y = {e: np.zeros((len(MG), len(SG))) for e in H}
for e in H:
    for i, m in enumerate(MG):
        for j, s in enumerate(SG): Q[e][i, j], Y[e][i, j] = fit_sb(e, m, s)
R = {}
for e in H:
    i, j = np.unravel_index(Q[e].argmax(), Q[e].shape); k = int(np.argmin(abs(MG - 197))); js = int(Q[e][k].argmax()); inter = SG[Q[e][k] > Q[e][k].max() - 1]
    R[e] = dict(best_mass=float(MG[i]), best_s=float(SG[j]), q=round(float(Q[e][i, j]), 2), yield_=round(float(Y[e][i, j]), 1), at197=dict(best_s=float(SG[js]), q=round(float(Q[e][k, js]), 2), z=round(float(np.sqrt(Q[e][k, js])), 2), yield_=round(float(Y[e][k, js]), 1), s_interval=[float(inter.min()), float(inter.max())]))
    print(e, R[e])
QC = Q["ATLAS"] + Q["CMS"]; i, j = np.unravel_index(QC.argmax(), QC.shape); zc = lambda q, n: float(stats.norm.isf(stats.chi2.sf(q, n)))
R["common"] = dict(best_mass=float(MG[i]), best_s=float(SG[j]), q=round(float(QC[i, j]), 2), z_two_yields=round(zc(QC[i, j], 2), 2), q_atlas=round(float(Q["ATLAS"][i, j]), 2), q_cms=round(float(Q["CMS"][i, j]), 2), yields=[round(float(Y["ATLAS"][i, j]), 1), round(float(Y["CMS"][i, j]), 1)])
# compatibility of the pair-momentum shape at a common mass, and of the mass at free shapes
k = i; sep = Q["ATLAS"][k].max() + Q["CMS"][k].max(); com = QC[k].max(); R["shape_test"] = dict(mass=float(MG[k]), s_atlas=float(SG[Q["ATLAS"][k].argmax()]), s_cms=float(SG[Q["CMS"][k].argmax()]), s_common=float(SG[QC[k].argmax()]), dq=round(float(sep - com), 2), p=round(float(stats.chi2.sf(sep - com, 1)), 4), z=round(float(np.sqrt(max(sep - com, 0))), 2))
sepm = Q["ATLAS"].max(axis=1).max() + Q["CMS"].max(axis=1).max(); comm = (Q["ATLAS"].max(axis=1) + Q["CMS"].max(axis=1)).max(); R["mass_test"] = dict(m_atlas=float(MG[Q["ATLAS"].max(axis=1).argmax()]), m_cms=float(MG[Q["CMS"].max(axis=1).argmax()]), dq=round(float(sepm - comm), 2), p=round(float(stats.chi2.sf(sepm - comm, 1)), 3))
print("common:", R["common"]); print("shape test:", R["shape_test"]); print("mass test:", R["mass_test"])
# ---- global significance of a common signal anywhere in 160-250 GeV and any s: score statistic, pseudo-experiments
MT = np.arange(160, 251, 2.0); ST = np.array([0.8, 1.25, 2.0, 3.0, 4.0, 6.0, 10.0]); TS = {e: np.array([[np.outer(fpt(s), SIG[e](m)) for s in ST] for m in MT]) for e in H}
def score(hs, mus):
    num = 0; den = 0; ze = {}
    for e in H:
        a = np.tensordot(TS[e], (hs[e] - mus[e]) / mus[e], axes=([2, 3], [0, 1])); v = np.tensordot(TS[e] ** 2, 1 / mus[e], axes=([2, 3], [0, 1])); ze[e] = a / np.sqrt(v); num = num + W[e] * a; den = den + W[e] ** 2 * v
    return num / np.sqrt(den), ze
zd, zed = score(H, MU0); both = (zed["ATLAS"] > 0) & (zed["CMS"] > 0); zdd = np.where(both, zd, -9); i, j = np.unravel_index(zdd.argmax(), zdd.shape); obs = float(zdd[i, j]); mx = []
for it in range(300):
    hs = {e: rng.poisson(MU0[e]).astype(float) for e in H}; mus = {e: np.array([np.exp(VD @ bfit(hs[e][b], B0[e][b][0])[0]) for b in range(NB)]) for e in H}; z, ze = score(hs, mus); mx.append(float(np.where((ze["ATLAS"] > 0) & (ze["CMS"] > 0), z, -9).max()))
mx = np.array(mx); p = float((mx >= obs).mean()); R["global"] = dict(score_max=round(obs, 2), at_mass=float(MT[i]), at_s=float(ST[j]), toys=len(mx), p=round(p, 3), z=round(float(stats.norm.isf(max(p, 1 / len(mx)))), 2), median_max=round(float(np.median(mx)), 2), score_atlas=round(float(zed["ATLAS"][i, j]), 2), score_cms=round(float(zed["CMS"][i, j]), 2))
print("global:", R["global"]); json.dump(R, open(os.path.join(HERE, "twod.json"), "w"), indent=1); np.savez(os.path.join(HERE, "twod_q.npz"), MG=MG, SG=SG, QA=Q["ATLAS"], QC=Q["CMS"])
# ---- figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.ticker import MaxNLocator
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3)); fig.subplots_adjust(left=0.09, right=0.93, bottom=0.18, top=0.88, wspace=0.42)
for ax, e in zip(axs, ("ATLAS", "CMS")):
    k4 = (len(MX) // 4) * 4; d = (H[e] - MU0[e])[:, :k4].reshape(NB, -1, 4).sum(2); v = MU0[e][:, :k4].reshape(NB, -1, 4).sum(2); pull = d / np.sqrt(v); me = ME[:k4 + 1:4]
    im = ax.pcolormesh(me, np.arange(NB + 1), pull, cmap="jet", vmin=-3, vmax=3, rasterized=True); ax.set_yticks(np.arange(NB + 1)[::3]); ax.set_yticklabels([f"{x:g}" for x in PE[::3]]); ax.axvline(197, color="white", lw=1.0, ls=(0, (3, 2)))
    ax.set_title(f"{e}: (data − fit) / uncertainty", fontsize=11, loc="left"); ax.set_xlabel("two-photon mass (GeV)"); ax.xaxis.set_major_locator(MaxNLocator(3)); ax.set_box_aspect(0.72); cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.locator = MaxNLocator(3); cb.update_ticks()
axs[0].set_ylabel("pair transverse momentum (GeV)"); fig.savefig(os.path.join(HERE, "figs", "fig_2d_map.pdf")); fig.savefig(os.path.join(HERE, "figs", "fig_2d_map.png"), dpi=450)
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0)); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.88, wspace=0.28); k = int(np.argmin(abs(MG - R["common"]["best_mass"])))
for ax, (nm, q, col) in zip(axs, (("ATLAS", Q["ATLAS"][k], "#257de0"), ("CMS", Q["CMS"][k], "#f47230"), ("both, one shape", QC[k], "#222222"))):
    ax.plot(SG, q, color=col, lw=2.0); ax.set_xscale("log"); ax.set_xlim(SG[0], SG[-1]); ax.set_ylim(0, None); ax.set_title(nm, fontsize=11, loc="left"); ax.set_xlabel("width s of the pair-momentum shape (GeV)"); ax.yaxis.set_major_locator(MaxNLocator(3)); ax.set_xticks([1, 3, 10]); ax.set_xticklabels(["1", "3", "10"]); ax.set_box_aspect(0.68)
axs[0].set_ylabel("improvement of the fit, $q_0$"); fig.savefig(os.path.join(HERE, "figs", "fig_2d_shape.pdf")); fig.savefig(os.path.join(HERE, "figs", "fig_2d_shape.png"), dpi=450)
