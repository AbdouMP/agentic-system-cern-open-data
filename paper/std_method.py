"""The published two-photon resonance method, replayed on the low pair-momentum slice.
ATLAS signal shape: the double-sided Crystal Ball function with the parameters published with arXiv:2102.13405 (HEPData table 15).
CMS signal shape: a Gaussian whose width is measured on the Higgs peak in the same data and scaled with the mass.
Background: chosen among families of functions by the penalised likelihood, as in the discrete-profiling method of CMS; the ATLAS
function (1 - x^(1/3))^b x^a is one of them. Test statistic: q0, one-sided, signal >= 0. Global significance from pseudo-experiments.
Writes std_method.json and figs/fig_likelihood.pdf|png."""
import os, sys, json, glob, warnings
import numpy as np
from scipy.optimize import minimize
from scipy import stats
from scipy.special import erf
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); rng = np.random.default_rng(197)
# ------------------------------------------------------------------ data
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
rc, cc, _, _ = scan.load("cms_gamgam"); C = rc[scan.CHANNELS["cms_gamgam"]["cut"](rc, cc)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]
# ------------------------------------------------------------------ shapes
def dscb_pdf(x, mu, s, al, ah, nl, nh):
    tt = (x - mu) / s; y = np.exp(-0.5 * tt * tt)
    lo = tt < -al; y[lo] = np.exp(-0.5 * al * al) * (al / nl * (nl / al - al - tt[lo])) ** (-nl)
    hi = tt > ah; y[hi] = np.exp(-0.5 * ah * ah) * (ah / nh * (nh / ah - ah + tt[hi])) ** (-nh)
    return y
def atlas_signal(E, m):
    xf = np.linspace(E[0], E[-1], (len(E) - 1) * 20 + 1); y = dscb_pdf(xf, m + 0.310 - 0.732e-3 * m, 1.179 + 0.569e-2 * m, 1.367 - 0.604e-4 * m, 1.717 - 0.018e-4 * m, 19.7, 16.9)
    xw = np.linspace(m - 60, m + 60, 24001); norm = np.trapz(dscb_pdf(xw, m + 0.310 - 0.732e-3 * m, 1.179 + 0.569e-2 * m, 1.367 - 0.604e-4 * m, 1.717 - 0.018e-4 * m, 19.7, 16.9), xw)
    c = np.concatenate([[0], np.cumsum(.5 * (y[1:] + y[:-1]) * np.diff(xf))]); return np.diff(c[::20]) / norm
def gauss_signal(E, m, s): return 0.5 * (erf((E[1:] - m) / (np.sqrt(2) * s)) - erf((E[:-1] - m) / (np.sqrt(2) * s)))
def families(X, lo, hi):
    x = X / 13000.0; lx = np.log(x) - np.log(200 / 13000.0); l1 = np.log(1 - x ** (1 / 3)) - np.log(1 - (200 / 13000.0) ** (1 / 3)); u = (X - lo) / (hi - lo); lm = np.log(X / 200.0); v = (X - 200.0) / 50.0
    from scipy.special import comb
    def bern(n): return np.array([comb(n, k) * u ** k * (1 - u) ** (n - k) for k in range(n + 1)])
    B3, B4 = bern(3), bern(4)
    return {"ATLAS function": (3, lambda p: np.exp(p[0] + p[1] * l1 + p[2] * lx)), "ATLAS function, one more term": (4, lambda p: np.exp(p[0] + p[1] * l1 + p[2] * lx + p[3] * lx * lx)),
            "power law": (2, lambda p: np.exp(p[0] + p[1] * lm)), "two power laws": (4, lambda p: np.exp(p[0] + p[1] * lm) + np.exp(p[2] + p[3] * lm)),
            "exponential": (2, lambda p: np.exp(p[0] + p[1] * v)), "two exponentials": (4, lambda p: np.exp(p[0] + p[1] * v) + np.exp(p[2] + p[3] * v)),
            "Bernstein, order 3": (4, lambda p: np.exp(p) @ B3), "Bernstein, order 4": (5, lambda p: np.exp(p) @ B4),
            "Laurent series": (2, lambda p: np.exp(p[0]) * (X / 200.0) ** -4 + np.exp(p[1]) * (X / 200.0) ** -5)}
def nll(mu, h): mu = np.maximum(mu, 1e-9); return float((mu - h * np.log(mu)).sum())
def start(name, n, h):
    a = np.log(max(h.mean(), 1.0))
    return {"two power laws": [a, -4, a - 2, -8], "two exponentials": [a, -1, a - 2, -3], "Laurent series": [a, a]}.get(name, [a] + [0.0] * (n - 1)) if not name.startswith("Bernstein") else [np.log(max(v_, 1.0)) for v_ in np.linspace(h[:8].mean(), h[-8:].mean(), n)]
def best_fit(f, p0, h):
    r = minimize(lambda p: nll(f(p), h), p0, method="Nelder-Mead", options=dict(maxiter=8000, maxfev=8000, xatol=1e-5, fatol=1e-7)); r2 = minimize(lambda p: nll(f(p), h), r.x, method="BFGS"); return (r2.x, r2.fun) if r2.fun <= r.fun else (r.x, r.fun)
class Exp:
    def __init__(s, name, m, lo, hi, sigfun, bw=0.5):
        s.name = name; s.E = np.arange(lo, hi + 1e-9, bw); s.X = .5 * (s.E[1:] + s.E[:-1]); s.h = np.histogram(m, s.E)[0].astype(float); s.sig = lambda mm: sigfun(s.E, mm); s.F = families(s.X, lo, hi); s.B = {}
        for k, (n, f) in s.F.items(): s.B[k] = best_fit(f, start(k, n, s.h), s.h)
        s.pen = {k: 2 * s.B[k][1] + s.F[k][0] for k in s.F}; s.ref = min(s.pen, key=s.pen.get)
    def gof(s, k): mu = s.F[k][1](s.B[k][0]); return 2 * (mu - s.h + s.h * np.log(np.maximum(s.h, 1e-9) / mu)).sum() / (len(s.h) - s.F[k][0])
    def sb(s, k, mm):
        n, f = s.F[k]; sh = s.sig(mm); pB = s.B[k][0]; mu0 = f(pB); s0 = max(((s.h - mu0) * sh / mu0).sum() / (sh * sh / mu0).sum(), 0.0)
        r = minimize(lambda p: nll(f(p[:-1]) + p[-1] ** 2 * sh, s.h), np.r_[pB, np.sqrt(s0)], method="BFGS"); return r.x[-1] ** 2, r.fun, r.x
    def q0(s, mm, envelope=True):
        ks = list(s.F) if envelope else [s.ref]; b = min(2 * s.B[k][1] + s.F[k][0] for k in ks); best = None
        for k in ks:
            y, l, _ = s.sb(k, mm); v = 2 * l + s.F[k][0]
            if best is None or v < best[0]: best = (v, y, k)
        return max(b - best[0], 0.0), best[1], best[2]
    def yield_err(s, k, mm):
        y, l, x = s.sb(k, mm); n, f = s.F[k]; sh = s.sig(mm); ys = np.linspace(max(0, y - 80), y + 80, 81)
        pl = np.array([2 * (minimize(lambda p: nll(f(p) + yy * sh, s.h), x[:-1], method="BFGS").fun - l) for yy in ys]); ins = ys[pl < 1]; return y, (ins.max() - ins.min()) / 2
R = {}
# ------------------------------------------------------------------ validation on the Higgs boson, all pairs
hA = Exp("ATLAS", A[:, ca["mass"]], 105, 160, atlas_signal); mH = np.arange(120, 130.01, 0.25); qa = [hA.q0(m)[0] for m in mH]; i = int(np.argmax(qa)); R["higgs_atlas"] = dict(mass=float(mH[i]), z=round(float(np.sqrt(qa[i])), 2), ref=hA.ref, yield_=round(float(hA.q0(mH[i])[1])))
# CMS width from the data: scan the width at the best mass
best = None
for w_ in np.arange(1.0, 2.61, 0.1):
    hC = Exp("CMS", C[:, cc["mass"]], 110, 160, lambda E, m, w_=w_: gauss_signal(E, m, w_ * m / 125.0)); qc = [hC.q0(m, envelope=False)[0] for m in np.arange(123.5, 126.6, 0.5)]
    if best is None or max(qc) > best[0]: best = (max(qc), w_)
WC = best[1]; hC = Exp("CMS", C[:, cc["mass"]], 110, 160, lambda E, m: gauss_signal(E, m, WC * m / 125.0)); qc = [hC.q0(m)[0] for m in mH]; i = int(np.argmax(qc))
R["higgs_cms"] = dict(mass=float(mH[i]), z=round(float(np.sqrt(qc[i])), 2), ref=hC.ref, yield_=round(float(hC.q0(mH[i])[1])), width_at_125=round(float(WC), 2))
print("Higgs validation:", R["higgs_atlas"], R["higgs_cms"])
# ------------------------------------------------------------------ the slice
LO, HI = 150.0, 260.0
eA = Exp("ATLAS", A[A[:, ca["ptpair"]] < 5, ca["mass"]], LO, HI, atlas_signal); eC = Exp("CMS", r3[r3[:, c3["ptpair"]] < 5, c3["mass"]], LO, HI, lambda E, m: gauss_signal(E, m, WC * m / 125.0))
for e in (eA, eC): print(e.name, "pairs", int(e.h.sum()), "| families (penalised 2NLL relative to best, fit quality):", {k: (round(e.pen[k] - e.pen[e.ref], 1), round(float(e.gof(k)), 2)) for k in e.F})
MS = np.arange(160, 250.01, 0.5); out = {}
for e in (eA, eC):
    q = np.array([e.q0(m)[0] for m in MS]); i = int(np.argmax(q)); j = int(np.argmin(abs(MS - 197))); k_ = e.q0(197.0)[2]; y, er = e.yield_err(k_, 197.0)
    per = {k: round(float(np.sqrt(max(2 * (e.B[k][1] - e.sb(k, 197.0)[1]), 0))), 2) for k in e.F}
    out[e.name] = dict(q=q, z197=float(np.sqrt(q[j])), best_mass=float(MS[i]), z_best=float(np.sqrt(q[i])), fam197=k_, yield197=float(y), err=float(er), per_family=per, ref=e.ref)
    print(e.name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[e.name].items() if k != "q"})
# combination: one signal strength, yields in the ratio of the integrated luminosities (36.1 : 16.4), equal efficiency assumed
WA, WCw = 36.1, 16.4
def comb_q(m):
    fa, fc = eA.F[eA.ref][1], eC.F[eC.ref][1]; na = eA.F[eA.ref][0]; sa, sc_ = eA.sig(m), eC.sig(m); pa, pc = eA.B[eA.ref][0], eC.B[eC.ref][0]; lB = eA.B[eA.ref][1] + eC.B[eC.ref][1]
    ma0, mc0 = fa(pa), fc(pc); num = WA * ((eA.h - ma0) * sa / ma0).sum() + WCw * ((eC.h - mc0) * sc_ / mc0).sum(); den = WA ** 2 * (sa * sa / ma0).sum() + WCw ** 2 * (sc_ * sc_ / mc0).sum(); mu0 = max(num / den, 0)
    r = minimize(lambda p: nll(fa(p[:na]) + p[-1] ** 2 * WA * sa, eA.h) + nll(fc(p[na:-1]) + p[-1] ** 2 * WCw * sc_, eC.h), np.r_[pa, pc, np.sqrt(mu0)], method="BFGS"); return max(2 * (lB - r.fun), 0), r.x[-1] ** 2
qc_ = np.array([comb_q(m) for m in MS]); i = int(np.argmax(qc_[:, 0])); j = int(np.argmin(abs(MS - 197)))
R["combined"] = dict(best_mass=float(MS[i]), z_best=round(float(np.sqrt(qc_[i, 0])), 2), z197=round(float(np.sqrt(qc_[j, 0])), 2), yields197=[round(float(qc_[j, 1] * WA), 1), round(float(qc_[j, 1] * WCw), 1)])
print("combined:", R["combined"])
# ------------------------------------------------------------------ global significance: pseudo-experiments with the score statistic
def score_scan(hA_, hC_, mA_, mC_, SA, SC):
    za = ((hA_ - mA_) / mA_) @ SA.T; va = (1 / mA_) @ (SA * SA).T; zc = ((hC_ - mC_) / mC_) @ SC.T; vc = (1 / mC_) @ (SC * SC).T
    return (WA * za + WCw * zc) / np.sqrt(WA ** 2 * va + WCw ** 2 * vc), za / np.sqrt(va), zc / np.sqrt(vc)
MT = np.arange(160, 250.01, 1.0); SA = np.array([eA.sig(m) for m in MT]); SC = np.array([eC.sig(m) for m in MT]); fa, fc = eA.F[eA.ref][1], eC.F[eC.ref][1]; mA0, mC0 = fa(eA.B[eA.ref][0]), fc(eC.B[eC.ref][0])
zd, zda, zdc = score_scan(eA.h, eC.h, mA0, mC0, SA, SC); k197 = int(np.argmin(abs(MT - 197))); obs_max = float(zd.max()); mx = []; mxa = []; mxc = []
for it in range(400):
    ta, tc = rng.poisson(mA0).astype(float), rng.poisson(mC0).astype(float); pa, _ = best_fit(fa, eA.B[eA.ref][0], ta); pc, _ = best_fit(fc, eC.B[eC.ref][0], tc); z, z1, z2 = score_scan(ta, tc, fa(pa), fc(pc), SA, SC); mx.append(z.max()); mxa.append(z1.max()); mxc.append(z2.max())
mx = np.array(mx); pg = float((mx >= obs_max).mean()); R["global"] = dict(score_z197=round(float(zd[k197]), 2), score_max=round(obs_max, 2), score_max_mass=float(MT[int(zd.argmax())]), toys=len(mx), p_global_slice=round(pg, 3), z_global_slice=round(float(stats.norm.isf(max(pg, 1 / len(mx)))), 2),
                   median_max_in_toys=round(float(np.median(mx)), 2), atlas_alone=dict(max=round(float(zda.max()), 2), at=float(MT[int(zda.argmax())]), p=round(float((np.array(mxa) >= zda.max()).mean()), 3)), cms_alone=dict(max=round(float(zdc.max()), 2), at=float(MT[int(zdc.argmax())]), p=round(float((np.array(mxc) >= zdc.max()).mean()), 3)))
print("global:", R["global"])
for nm in ("ATLAS", "CMS"): R[nm] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[nm].items() if k != "q"}
R["cms_width_197"] = round(float(WC * 197 / 125), 2); R["atlas_sigma_197"] = round(1.179 + 0.569e-2 * 197, 2)
json.dump(R, open(os.path.join(HERE, "std_method.json"), "w"), indent=1)
# ------------------------------------------------------------------ figure: local significance against mass
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.ticker import MaxNLocator
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "pdf.fonttype": 42}); fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0)); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.88, wspace=0.28)
for ax, (nm, q, col) in zip(axs, (("ATLAS", out["ATLAS"]["q"], "#257de0"), ("CMS", out["CMS"]["q"], "#f47230"), ("combined", qc_[:, 0], "#222222"))):
    ax.plot(MS, np.sqrt(q), color=col, lw=2.0); ax.axvline(197, color="#8a8a8a", lw=0.9, ls=(0, (3, 2))); ax.set_xlim(MS[0], MS[-1]); ax.set_ylim(0, 4); ax.set_title(nm, fontsize=11, loc="left"); ax.set_xlabel("mass (GeV)")
    ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3)); ax.set_box_aspect(0.68); ax.tick_params(length=4, width=1.0)
axs[0].set_ylabel("local significance (σ)"); fig.savefig(os.path.join(HERE, "figs", "fig_likelihood.pdf")); fig.savefig(os.path.join(HERE, "figs", "fig_likelihood.png"), dpi=450)
