"""Four models for the low pair-momentum two-photon spectrum near 197 GeV, in non-overlapping 1 GeV bins (170-230 GeV):
M0 smooth; M1 smooth + narrow peak; M2 smooth with a localized slope transition (step); M3 smooth + peak with an
interference term (dispersive shape, either sign). Then pseudo-experiments for the counting test: background only, and
background with a simulated narrow peak injected at 197 GeV, to see whether the counting test makes peak-dip patterns.
Shape study only; the frozen 2012 test (frozen12.py) is not touched and the unexamined 2012 files are not used."""
import os, sys, json, glob, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, dawsn
from scipy import stats
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
from where148 import test
OUT = os.path.join(HERE, "..", "out", "auto"); E = np.arange(170, 230 + 1e-9, 1.0); X = .5 * (E[1:] + E[:-1]); U = (X - 200.0) / 30.0
def nll(mu, h): mu = np.maximum(mu, 1e-9); return float((mu - h * np.log(mu)).sum())
def gs(m, s): return 0.5 * (erf((E[1:] - m) / (np.sqrt(2) * s)) - erf((E[:-1] - m) / (np.sqrt(2) * s)))
def disp(m, s): return dawsn((X - m) / (np.sqrt(2) * s)) / 0.541 * (1.0 / (s * np.sqrt(2 * np.pi)))   # dispersive shape, peak height matched to a unit-area Gaussian
def best(f, starts, h):
    out = None
    for p0 in starts:
        r = minimize(lambda p: nll(f(p), h), p0, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-8)); r = minimize(lambda p: nll(f(p), h), r.x, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000))
        if out is None or r.fun < out.fun: out = r
    return out
MS = np.arange(190, 204.1, 1.0)
def models(h, sres):
    a0 = np.log(max(h.mean(), 1)); smooth = lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U)
    step = lambda p: smooth(p) * (1 - np.clip(p[3], -0.9, 0.9) / (1 + np.exp(-(X - p[4]) / max(abs(p[5]), 0.3))))
    M0 = best(smooth, [[a0, -1, 0]], h)
    f1 = [(m, best(lambda p, m=m: smooth(p) + p[3] ** 2 * gs(m, sres), [np.r_[M0.x, 3.0]], h)) for m in MS]; m1, M1 = min(f1, key=lambda t: t[1].fun)
    M2 = best(step, [np.r_[M0.x, d, mc, 1.0] for mc in (188, 192, 196, 199, 202) for d in (0.2, -0.2)], h)
    f3 = [(m, best(lambda p, m=m: np.maximum(smooth(p) + p[3] ** 2 * gs(m, sres) + p[4] * disp(m, sres), 1e-6), [np.r_[r.x, 5.0], np.r_[r.x, -5.0]], h)) for m, r in f1]; m3, M3 = min(f3, key=lambda t: t[1].fun)
    k = dict(M0=3, M1=5, M2=6, M3=6); L = dict(M0=M0.fun, M1=M1.fun, M2=M2.fun, M3=M3.fun)
    mu0 = smooth(M0.x); chi = float((((h - mu0) ** 2) / mu0).sum())
    out = dict(n=int(h.sum()), smooth_chi2=round(chi, 1), smooth_p=float(stats.chi2.sf(chi, len(h) - 3)))
    for nm in ("M1", "M2", "M3"):
        q = 2 * (L["M0"] - L[nm]); out[nm] = dict(improvement=round(q, 2), extra=k[nm] - 3, p=float(stats.chi2.sf(max(q, 0), k[nm] - 3)), aic_vs_M0=round(-q + 2 * (k[nm] - 3), 2))
    out["M1"].update(mass=float(m1), pairs=round(float(M1.x[3] ** 2), 1)); out["M2"].update(depth=round(float(np.clip(M2.x[3], -0.9, 0.9)), 3), at=round(float(M2.x[4]), 1), width=round(float(max(abs(M2.x[5]), 0.3)), 1))
    out["M3"].update(mass=float(m3), pairs=round(float(M3.x[3] ** 2), 1), interference=round(float(M3.x[4]), 1), over_M1=round(2 * (L["M1"] - L["M3"]), 2))
    return out
# ---------------- samples (13 TeV: all; 8 TeV: only the 496 already-explored files)
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]; RA = scan.CHANNELS["atlas_gamgam"]["res"]; RC = scan.CHANNELS["cms_gamgam"]["res"]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]
S = {"ATLAS 2015-16": (A[A[:, ca["ptpair"]] < 5, ca["mass"]], 2.30, RA), "CMS 2016 certified": (r3[r3[:, c3["ptpair"]] < 5, c3["mass"]], 1.57, RC)}
H = lambda m: np.histogram(m, E)[0].astype(float); R = {}
for nm, (m, sres, res) in S.items():
    x = R[nm] = models(H(m), sres)
    print(f"\n{nm}: {x['n']} pairs in 170-230 GeV; smooth alone: chi2 {x['smooth_chi2']}/57, p={x['smooth_p']:.3f}")
    print(f"   M1 peak:          improvement {x['M1']['improvement']:6.2f} for 2 extra, p={x['M1']['p']:.4f}, AIC {x['M1']['aic_vs_M0']:+.2f} | mass {x['M1']['mass']}, {x['M1']['pairs']} pairs")
    print(f"   M2 slope change:  improvement {x['M2']['improvement']:6.2f} for 3 extra, p={x['M2']['p']:.4f}, AIC {x['M2']['aic_vs_M0']:+.2f} | drop {100*x['M2']['depth']:.0f}% at {x['M2']['at']} GeV, width {x['M2']['width']}")
    print(f"   M3 interference:  improvement {x['M3']['improvement']:6.2f} for 3 extra, p={x['M3']['p']:.4f}, AIC {x['M3']['aic_vs_M0']:+.2f} | mass {x['M3']['mass']}, {x['M3']['pairs']} pairs, interference {x['M3']['interference']}, gain over M1 {x['M3']['over_M1']}")
# ---------------- pseudo-experiments for the counting test
rng = np.random.default_rng(197); GRID = np.arange(185, 209.1, 2.0); NT = int(os.environ.get("NT", 300))
for nm, (m, sres, res) in S.items():
    m = m[(m > 150) & (m < 260)]; e = np.arange(150, 260 + 1e-9, 0.25); x = .5 * (e[1:] + e[:-1]); u = (x - 200) / 50; h = np.histogram(m, e)[0].astype(float)
    r = minimize(lambda p: float((np.exp(p[0] + p[1] * u + p[2] * u * u + p[3] * u ** 3) - h * (p[0] + p[1] * u + p[2] * u * u + p[3] * u ** 3)).sum()), [np.log(h.mean()), -1, 0, 0], method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000)); mu = np.exp(r.x[0] + r.x[1] * u + r.x[2] * u * u + r.x[3] * u ** 3)
    zd = np.array([test(m, res(float(g)), float(g))[2] for g in GRID]); i197 = int(np.argmin(abs(GRID - 197)))
    below = GRID < 191; above = GRID > 203
    nsig = round(float(test(m, res(197.0), 197.0)[0] - test(m, res(197.0), 197.0)[1]))
    def toy(ns):
        k = rng.poisson(mu); mm = np.repeat(x, k) + rng.uniform(-0.125, 0.125, k.sum())
        if ns: mm = np.r_[mm, rng.normal(197.0, sres, rng.poisson(ns))]
        return np.array([test(mm, res(float(g)), float(g))[2] for g in GRID])
    Z0 = np.array([toy(0) for _ in range(NT)]); Z1 = np.array([toy(nsig) for _ in range(NT)])
    span = lambda Z: Z.max(-1) - Z.min(-1)
    R[nm]["toys"] = dict(n=NT, injected=nsig, data_z={float(g): round(float(z), 2) for g, z in zip(GRID, zd)},
        bkg_only=dict(spread_at_197=round(float(Z0[:, i197].std()), 2), frac_max_ge_3=float((Z0.max(1) >= 3).mean()), frac_peak_and_dip=float(((Z0.max(1) >= 2.5) & (Z0.min(1) <= -2.5)).mean()), frac_like_data=float(((Z0.max(1) >= zd.max()) & (Z0.min(1) <= zd.min())).mean()), frac_max_ge_data=float((Z0.max(1) >= zd.max()).mean())),
        injected_peak=dict(mean_z={float(g): round(float(z), 2) for g, z in zip(GRID, Z1.mean(0))}, mean_z_bkg_only={float(g): round(float(z), 2) for g, z in zip(GRID, Z0.mean(0))}, frac_dip_below_le_m2=float((Z1[:, below].min(1) <= -2).mean()), frac_dip_below_le_m3=float((Z1[:, below].min(1) <= -3).mean()), frac_dip_below_bkg_only_le_m2=float((Z0[:, below].min(1) <= -2).mean())))
    T = R[nm]["toys"]; print(f"\n{nm}: counting test, {NT} pseudo-experiments each; simulated peak of {nsig} pairs at 197 GeV")
    print("   data Z:                  ", " ".join(f"{g:.0f}:{z:+.1f}" for g, z in zip(GRID, zd)))
    print("   mean Z, background only: ", " ".join(f"{g:.0f}:{z:+.1f}" for g, z in zip(GRID, Z0.mean(0))))
    print("   mean Z, peak injected:   ", " ".join(f"{g:.0f}:{z:+.1f}" for g, z in zip(GRID, Z1.mean(0))))
    print("   background only:", T["bkg_only"]); print("   injected: dip<=-2 below 191:", T["injected_peak"]["frac_dip_below_le_m2"], " dip<=-3:", T["injected_peak"]["frac_dip_below_le_m3"], " (background only, dip<=-2:", T["injected_peak"]["frac_dip_below_bkg_only_le_m2"], ")")
json.dump(R, open(os.path.join(HERE, "fourmodel.json"), "w"), indent=1)
