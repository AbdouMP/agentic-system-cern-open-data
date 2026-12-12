"""Validation of the background estimate (exploratory; paper not touched). For each sample (pair momentum < 5 GeV), fit the mass
spectrum 155-255 GeV in 1 GeV bins with several background functions, with the signal region EXCLUDED from the fit (none, 190-200,
185-205, 180-210 GeV), and predict the background inside the counting window. Compare with the local counting estimate.
Shows whether the neighbouring dips drive the local-counting excess."""
import os, sys, json, glob, warnings
import numpy as np
from scipy.optimize import minimize
warnings.filterwarnings("ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.argv = sys.argv[:1]
import scan
from where148 import test
OUT = os.path.join(HERE, "..", "out", "auto"); E = np.arange(155, 255 + 1e-9, 1.0); X = .5 * (E[1:] + E[:-1]); U = (X - 205) / 50.0; L = np.log(X / 200.0); T = (X - 155) / 100.0
FAM = {"exp, 2nd order": (3, lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U)), "exp, 3rd order": (4, lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U + p[3] * U ** 3)), "exponential": (2, lambda p: np.exp(p[0] + p[1] * U)),
       "power law": (2, lambda p: np.exp(p[0] + p[1] * L)), "power law, running": (3, lambda p: np.exp(p[0] + p[1] * L + p[2] * L * L)),
       "Bernstein, 3rd order": (4, lambda p: p[0] ** 2 * (1 - T) ** 3 + 3 * p[1] ** 2 * T * (1 - T) ** 2 + 3 * p[2] ** 2 * T * T * (1 - T) + p[3] ** 2 * T ** 3)}
def fit(h, fam, keep):
    n, f = FAM[fam]; nll = lambda p: float((np.maximum(f(p), 1e-9) - h * np.log(np.maximum(f(p), 1e-9)))[keep].sum())
    p0 = np.r_[np.log(max(h.mean(), 1)), np.zeros(n - 1)] if "Bern" not in fam else np.sqrt(np.maximum([h[:5].mean(), h[30:35].mean(), h[60:65].mean(), h[-5:].mean()], 1))
    r = minimize(nll, p0, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-7, fatol=1e-9)); r = minimize(nll, r.x, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000)); return f(r.x)
def load():
    ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
    G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
    ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]; R = []
    for f in glob.glob(os.path.join(OUT, "cms12_gamgam", "*.npz")):
        try: r = np.load(f, allow_pickle=True)["rows"]
        except Exception: continue
        if len(r): R.append(r[:, [0, 7]])
    r12 = np.vstack(R)
    return {"ATLAS 2015-16": (A[A[:, ca["ptpair"]] < 5, ca["mass"]], 197.0, scan.CHANNELS["atlas_gamgam"]["res"](197.0)), "CMS 2016 certified": (r3[r3[:, c3["ptpair"]] < 5, c3["mass"]], 197.0, scan.CHANNELS["cms_gamgam"]["res"](197.0)), "CMS 2012 first run": (r12[r12[:, 1] < 5, 0], 194.0, 0.012 * 194)}
if __name__ == "__main__":
    RES = {}
    for nm, (m, m0, res) in load().items():
        lo, hi = int(np.floor(m0 - 2 * res)), int(np.ceil(m0 + 2 * res)); win = (X > lo) & (X < hi); h = np.histogram(m, E)[0].astype(float); obs = h[win].sum(); o, b, z, _, _ = test(m, res, m0)
        print(f"\n{nm}: window {lo}-{hi} GeV around {m0:.0f} GeV; observed {int(obs)} pairs in whole-GeV bins. Local counting: {o} observed, {b:.1f} expected, {o-b:+.1f} ({z:+.1f} sigma)")
        print(f"   {'background function':22s} | " + " | ".join(f"{lab:>22s}" for lab in ("fit to everything", "fit without 190-200", "without 185-205", "without 180-210")))
        RES[nm] = {}
        for fam in FAM:
            cells = []
            for a_, b_ in ((0, 0), (190, 200), (185, 205), (180, 210)):
                keep = ~((X > a_) & (X < b_)); mu = fit(h, fam, keep); pred = mu[win].sum(); chi = float((((h - mu) ** 2) / mu)[keep].sum()); nd = int(keep.sum()) - FAM[fam][0]
                cells.append(f"{pred:6.1f} -> {obs-pred:+6.1f} ({(obs-pred)/np.sqrt(pred):+.1f})"); RES[nm].setdefault(fam, []).append(dict(excluded=[a_, b_], pred=round(float(pred), 1), excess=round(float(obs - pred), 1), z=round(float((obs - pred) / np.sqrt(pred)), 2), chi2=round(chi, 1), ndf=nd))
            print(f"   {fam:22s} | " + " | ".join(f"{c:>22s}" for c in cells) + f"   [fit quality without 185-205: {RES[nm][fam][2]['chi2']}/{RES[nm][fam][2]['ndf']}]")
        # which neighbours are low? pulls of the data against the blinded 2nd-order fit, in 5 GeV groups
        mu = fit(h, "exp, 2nd order", ~((X > 185) & (X < 205))); g = lambda a_, b_: ((X > a_) & (X < b_))
        print("   data minus the blinded fit, in 5 GeV groups from 160 to 230 GeV (sigma): " + " ".join(f"{a_}:{(h[g(a_,a_+5)].sum()-mu[g(a_,a_+5)].sum())/np.sqrt(mu[g(a_,a_+5)].sum()):+.1f}" for a_ in range(160, 230, 5)))
    json.dump(RES, open(os.path.join(HERE, "bkgcheck.json"), "w"), indent=1)
