"""Is there a bend (a step in the background) near 195-200 GeV in the low pair-momentum two-photon spectrum?
Four models fitted over 170-230 GeV in 1 GeV bins: A smooth; B smooth + narrow peak (mass free 190-204); C smooth with a
step down (position, depth, width free); D step + peak. Compared by the likelihood. Background-shape study only:
the frozen signal test (frozen12.py) is not touched. Also: does the feature move when the photon cuts change?"""
import os, sys, json, glob, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf
from scipy import stats
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); E = np.arange(170, 230 + 1e-9, 1.0); X = .5 * (E[1:] + E[:-1]); U = (X - 200.0) / 30.0
def nll(mu, h): mu = np.maximum(mu, 1e-9); return float((mu - h * np.log(mu)).sum())
def gs(m, s): return 0.5 * (erf((E[1:] - m) / (np.sqrt(2) * s)) - erf((E[:-1] - m) / (np.sqrt(2) * s)))
def best(f, starts, h):
    out = None
    for p0 in starts:
        r = minimize(lambda p: nll(f(p), h), p0, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-8)); r = minimize(lambda p: nll(f(p), h), r.x, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000))
        if out is None or r.fun < out.fun: out = r
    return out
def models(h, sres):
    a0 = np.log(max(h.mean(), 1)); smooth = lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U)
    step = lambda p: smooth(p) * (1 - np.clip(p[3], -0.9, 0.9) / (1 + np.exp(-(X - p[4]) / max(abs(p[5]), 0.3))))
    A = best(smooth, [[a0, -1, 0]], h)
    B = min((best(lambda p, m=m: smooth(p) + p[3] ** 2 * gs(m, sres), [np.r_[A.x, 3.0]], h) for m in np.arange(190, 204.1, 1.0)), key=lambda r: r.fun); mB = [m for m in np.arange(190, 204.1, 1.0) if abs(best(lambda p, m=m: smooth(p) + p[3] ** 2 * gs(m, sres), [np.r_[A.x, 3.0]], h).fun - B.fun) < 1e-9][0]
    C = best(step, [np.r_[A.x, 0.2, mc, 1.0] for mc in (192, 196, 199, 202)], h)
    D = min((best(lambda p, m=m: step(p) + p[6] ** 2 * gs(m, sres), [np.r_[C.x, 2.0]], h) for m in np.arange(190, 204.1, 2.0)), key=lambda r: r.fun)
    q = lambda r0, r1: 2 * (r0.fun - r1.fun)
    return dict(n=int(h.sum()), peak_vs_smooth=dict(q=round(q(A, B), 2), mass=float(mB), yield_=round(float(B.x[3] ** 2), 1), z=round(float(np.sqrt(max(q(A, B), 0))), 2)),
                step_vs_smooth=dict(q=round(q(A, C), 2), depth=round(float(np.clip(C.x[3], -0.9, 0.9)), 3), at=round(float(C.x[4]), 1), width=round(float(max(abs(C.x[5]), 0.3)), 1), p=float(stats.chi2.sf(max(q(A, C), 0), 3))),
                peak_on_top_of_step=dict(q=round(q(C, D), 2), z=round(float(np.sqrt(max(q(C, D), 0))), 2), yield_=round(float(D.x[6] ** 2), 1)), step_better_than_peak=round(q(B, C), 2))
# ---------------- samples
c = {}
def load12(ff):
    rows = []
    for f in ff:
        d = np.load(f, allow_pickle=True); rows.append(d["rows"])
        if not c: c.update({k: i for i, k in enumerate(d["cols"])})
    return np.concatenate(rows)
fs = sorted(glob.glob(os.path.join(OUT, "cms12_gamgam", "*.npz"))); EXP = set(json.load(open(os.path.join(HERE, "frozen12_explored_list.json")))["files"])
r12 = load12(fs); isexp = np.concatenate([np.full(len(np.load(f, allow_pickle=True)["rows"]), os.path.basename(f) in EXP) for f in fs])
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]
H = lambda m: np.histogram(m, E)[0].astype(float); R = {}
S = {"CMS 2012, all files read": (r12[r12[:, c["ptpair"]] < 5, c["mass"]], 1.57), "CMS 2012, explored": (r12[isexp & (r12[:, c["ptpair"]] < 5), c["mass"]], 1.57), "CMS 2012, new files": (r12[~isexp & (r12[:, c["ptpair"]] < 5), c["mass"]], 1.57),
     "CMS 2016, certified": (r3[r3[:, c3["ptpair"]] < 5, c3["mass"]], 1.57), "ATLAS 2015-16": (A[A[:, ca["ptpair"]] < 5, ca["mass"]], 2.30)}
for nm, (m, sres) in S.items():
    R[nm] = models(H(m), sres); x = R[nm]
    print(f"{nm} ({x['n']} pairs in 170-230 GeV)\n   peak vs smooth: Z {x['peak_vs_smooth']['z']} at {x['peak_vs_smooth']['mass']} GeV, {x['peak_vs_smooth']['yield_']} pairs | step vs smooth: improvement {x['step_vs_smooth']['q']} (3 extra parameters, p={x['step_vs_smooth']['p']:.3f}), drop of {100*x['step_vs_smooth']['depth']:.0f}% at {x['step_vs_smooth']['at']} GeV, width {x['step_vs_smooth']['width']} | peak on top of step: Z {x['peak_on_top_of_step']['z']} | step minus peak: {x['step_better_than_peak']:+.2f}")
# ---------------- does the feature move with the photon cuts? (CMS 2012, all files; residual of the smooth fit, summed in two regions)
print("\nCMS 2012, all files: pairs minus smooth fit in 191-198 GeV and in 199-206 GeV, for different photon requirements")
m = r12[:, c["mass"]]; pp = r12[:, c["ptpair"]]; e1, e2 = abs(r12[:, c["eta1"]]), abs(r12[:, c["eta2"]]); deta = abs(r12[:, c["eta1"]] - r12[:, c["eta2"]])
def resid(k):
    h = H(m[k]); a0 = np.log(max(h.mean(), 1)); f = lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U); r = best(f, [[a0, -1, 0]], h); mu = f(r.x); lo = (X > 191) & (X < 198); hi = (X > 199) & (X < 206)
    return f"n={int(h.sum()):5d} | 191-198: {h[lo].sum()-mu[lo].sum():+6.1f} ({(h[lo].sum()-mu[lo].sum())/np.sqrt(mu[lo].sum()):+.1f}) | 199-206: {h[hi].sum()-mu[hi].sum():+6.1f} ({(h[hi].sum()-mu[hi].sum())/np.sqrt(mu[hi].sum()):+.1f})"
base = pp < 5
for lab, k in (("standard (pt1>m/3, pt2>m/4)", base), ("pt1>0.40m, pt2>0.30m", base & (r12[:, c["pt1"]] > 0.40 * m) & (r12[:, c["pt2"]] > 0.30 * m)), ("pt1>0.45m, pt2>0.35m", base & (r12[:, c["pt1"]] > 0.45 * m) & (r12[:, c["pt2"]] > 0.35 * m)),
               ("both central", base & (e1 < 1.4442) & (e2 < 1.4442)), ("at least one forward", base & ~((e1 < 1.4442) & (e2 < 1.4442))), ("photons close in angle (delta eta<0.8)", base & (deta < 0.8)), ("photons far in angle (delta eta>=0.8)", base & (deta >= 0.8)),
               ("pair momentum<3", pp < 3), ("pair momentum 3-5", (pp >= 3) & (pp < 5)), ("pair momentum 5-10", (pp >= 5) & (pp < 10)), ("pair momentum 10-20", (pp >= 10) & (pp < 20))): print(f"   {lab:38s} {resid(k)}")
json.dump(R, open(os.path.join(HERE, "bend.json"), "w"), indent=1)
