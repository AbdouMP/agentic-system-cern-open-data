"""The method of the Higgs discovery in two photons, applied to the low pair-momentum slice: a likelihood fit of signal plus
background over a wide mass range. Background: a smooth analytic function fitted to the whole range (several families tried).
Signal: a Gaussian at mass m with the detector resolution. Test statistic: q0 = 2 ln[L(signal+background)/L(background)].
Writes higgs_method.json and prints the results."""
import os, sys, json, glob
import numpy as np
from scipy.optimize import minimize
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); LO, HI, BW = 150.0, 260.0, 0.5
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]; mA = A[A[:, ca["ptpair"]] < 5, ca["mass"]]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]; mC = r3[r3[:, c3["ptpair"]] < 5, c3["mass"]]
E = np.arange(LO, HI + 1e-9, BW); X = .5 * (E[1:] + E[:-1]); L = np.log(X / 200.0); U = (X - 205.0) / 55.0
FAM = {"exp-poly2": lambda p: np.exp(p[0] + p[1] * U + p[2] * U ** 2), "exp-poly3": lambda p: np.exp(p[0] + p[1] * U + p[2] * U ** 2 + p[3] * U ** 3),
       "power law": lambda p: np.exp(p[0] + p[1] * L), "power law, running": lambda p: np.exp(p[0] + p[1] * L + p[2] * L ** 2), "exp-poly4": lambda p: np.exp(p[0] + p[1] * U + p[2] * U ** 2 + p[3] * U ** 3 + p[4] * U ** 4)}
NP = {"exp-poly2": 3, "exp-poly3": 4, "power law": 2, "power law, running": 3, "exp-poly4": 5}
def gauss(m, s): 
    from scipy.special import erf
    return 0.5 * (erf((E[1:] - m) / (np.sqrt(2) * s)) - erf((E[:-1] - m) / (np.sqrt(2) * s)))
def nll(mu, h): return float((mu - h * np.log(np.maximum(mu, 1e-12))).sum())
def fitB(h, fam):
    p0 = np.zeros(NP[fam]); p0[0] = np.log(h.mean()); r = minimize(lambda p: nll(FAM[fam](p), h), p0, method="BFGS"); return r.x, r.fun
def fitSB(h, fam, m, s, pB):
    sh = gauss(m, s); r = minimize(lambda p: nll(FAM[fam](p[:-1]) + p[-1] * sh, h) if True else 0, np.r_[pB, 0.0], method="BFGS"); return r.x, r.fun
D = {"ATLAS": (np.histogram(mA, E)[0], 0.016), "CMS": (np.histogram(mC, E)[0], 0.012)}
print("pairs in 150-260 GeV:", {k: int(v[0].sum()) for k, v in D.items()})
res = {}
for fam in FAM:
    res[fam] = {}; tot = 0
    for nm, (h, rr) in D.items():
        pB, lB = fitB(h, fam); dev = 2 * (FAM[fam](pB) - h + h * np.log(np.maximum(h, 1e-9) / FAM[fam](pB))).sum(); ms = np.arange(160, 251, 0.5); q = []; sg = []
        for m in ms:
            p, lS = fitSB(h, fam, m, rr * m, pB); q.append(2 * (lB - lS) * (1 if p[-1] > 0 else -1)); sg.append(p[-1])
        q = np.array(q); i = int(np.argmax(q)); z197 = np.sign(q[ms == 197][0]) * np.sqrt(abs(q[ms == 197][0]))
        # uncertainty of the signal yield at 197 from the likelihood
        p197, l197 = fitSB(h, fam, 197.0, rr * 197, pB); s0 = p197[-1]; prof = lambda s: minimize(lambda p: nll(FAM[fam](p) + s * gauss(197.0, rr * 197), h), p197[:-1], method="BFGS").fun
        ss = np.linspace(max(0, s0 - 60), s0 + 60, 49); pl = np.array([2 * (prof(s) - l197) for s in ss]); inside = ss[pl < 1]; err = (inside.max() - inside.min()) / 2
        res[fam][nm] = dict(gof=round(float(dev / (len(X) - NP[fam])), 2), z197=round(float(z197), 2), yield197=round(float(s0), 1), err=round(float(err), 1), best_mass=float(ms[i]), z_best=round(float(np.sqrt(max(q[i], 0))), 2), q=q.tolist())
        tot += max(q[ms == 197][0], 0) if s0 > 0 else 0
    qs = np.array(res[fam]["ATLAS"]["q"]) .clip(0) + np.array(res[fam]["CMS"]["q"]).clip(0); both = (np.array(res[fam]["ATLAS"]["q"]) > 0) & (np.array(res[fam]["CMS"]["q"]) > 0); qs = np.where(both, qs, 0); i = int(np.argmax(qs))
    zc = stats.norm.isf(stats.chi2.sf(qs, 2) / 1.0); res[fam]["combined"] = dict(best_mass=float(ms[i]), q=round(float(qs[i]), 1), z=round(float(stats.norm.isf(stats.chi2.sf(qs[i], 2))), 2), z197=round(float(stats.norm.isf(stats.chi2.sf(qs[ms == 197][0], 2))), 2))
    a, c = res[fam]["ATLAS"], res[fam]["CMS"]
    print(f"{fam:20s} | ATLAS fit quality {a['gof']:.2f}, Z(197) {a['z197']:+.2f}, yield {a['yield197']:.0f} +- {a['err']:.0f}, best {a['best_mass']} ({a['z_best']:.2f}) | CMS fit quality {c['gof']:.2f}, Z(197) {c['z197']:+.2f}, yield {c['yield197']:.0f} +- {c['err']:.0f}, best {c['best_mass']} ({c['z_best']:.2f}) | combined best {res[fam]['combined']['best_mass']} Z {res[fam]['combined']['z']:.2f}, at 197 Z {res[fam]['combined']['z197']:.2f}")
# width free at the combined best mass, reference family
fam = "exp-poly3"
for nm, (h, rr) in D.items():
    pB, lB = fitB(h, fam); best = None
    for w in np.arange(0.5, 10.01, 0.25):
        p, lS = fitSB(h, fam, 197.0, w, pB)
        if best is None or lS < best[1]: best = (w, lS, p[-1])
    print(f"{nm}: fitted width {best[0]:.2f} GeV (resolution assumed {rr*197:.2f}), yield {best[2]:.0f}, Z {np.sqrt(max(2*(lB-best[1]),0)):.2f}")
json.dump({f: {k: {kk: vv for kk, vv in v.items() if kk != 'q'} for k, v in d.items()} for f, d in res.items()}, open(os.path.join(HERE, "higgs_method.json"), "w"), indent=1)
np.save(os.path.join(HERE, "higgs_method_q.npy"), np.array([res["exp-poly3"]["ATLAS"]["q"], res["exp-poly3"]["CMS"]["q"]]))
