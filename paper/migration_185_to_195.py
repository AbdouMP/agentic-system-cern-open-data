"""Were the pairs missing at 183-188 GeV counted at 192-201 GeV instead?  (a shift of the measured mass by about 4%)
ATLAS 2016 and CMS 2016, pair momentum below 5 GeV, real data, separate 1 GeV bins against one smooth curve (140-330 GeV).
(1) Is the number conserved: missing pairs at 183-188 against extra pairs at 189-201?
(2) A mass shift would come from the energy measurement of some photons. The energy of a photon at a given mass is fixed by its
    direction (E = pT cosh(eta)), so the sample is split by the direction of the more forward photon, i.e. by the highest photon
    energy in the pair. If the step exists only above some energy (for example where the readout changes its amplification), that
    points to the detector; if it is the same in all parts, it does not.
(3) The same split for electron pairs, which use the same calorimeter.
Writes migration_185_to_195.json"""
import os, glob, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto"); E = np.arange(139.5, 330.6, 1.); M = .5 * (E[1:] + E[:-1]); U = (np.log(M) - np.log(M).mean()) / np.log(M).std(); X = np.vander(U, 5, increasing=True); J = {}
def smooth(h):
    p = np.zeros(5); p[0] = np.log(max(h.mean(), 1e-3))
    for _ in range(80):
        mu = np.exp(X @ p); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(5), X.T @ (h - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(X @ p)
def table(d, need):
    R = []
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if all(k in c for k in need): R.append(np.stack([r[:, c[k]] for k in need], 1).astype(float))
    r = np.concatenate(R); return {k: r[:, i] for i, k in enumerate(need)}
def show(name, mass):
    h = np.histogram(mass, E)[0].astype(float); b = smooth(h); f = lambda lo, hi: (h[(M >= lo) & (M <= hi)].sum(), b[(M >= lo) & (M <= hi)].sum()); a, c_, t = f(183, 188), f(189, 201), f(183, 201)
    J[name] = dict(missing_183_188=round(float(a[0] - a[1]), 1), extra_189_201=round(float(c_[0] - c_[1]), 1), net_183_201=round(float(t[0] - t[1]), 1), net_sigma=round(float((t[0] - t[1]) / np.sqrt(t[1])), 2), pairs_183_201=int(t[0]))
    print("%-52s 183-188: %5d / %7.1f (%+5.0f, %+4.1fσ) | 189-201: %5d / %7.1f (%+5.0f, %+4.1fσ) | together 183-201: %+5.0f pairs, %+4.1fσ" % (name, a[0], a[1], a[0] - a[1], (a[0] - a[1]) / np.sqrt(a[1]), c_[0], c_[1], c_[0] - c_[1], (c_[0] - c_[1]) / np.sqrt(c_[1]), t[0] - t[1], (t[0] - t[1]) / np.sqrt(t[1])))
A = table("atlas_gamgam", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run"]); m = A["mass"]; sA = (A["ptpair"] < 5) & (A["pt1"] > .35 * m) & (A["pt2"] > .25 * m) & (A["pt1"] > 25) & (A["pt2"] > 25) & (A["run"] >= 290000)
C = table("cms_gamgam", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "trig"]); m = C["mass"]; sC = (C["ptpair"] < 5) & (C["trig"] != 0) & (C["pt1"] > m / 3) & (C["pt2"] > m / 4)
print("(1) IS THE NUMBER OF PAIRS CONSERVED?  two photons, pair momentum below 5 GeV"); show("ATLAS 2016", A["mass"][sA]); show("CMS 2016", C["mass"][sC]); show("ATLAS 2016 + CMS 2016", np.r_[A["mass"][sA], C["mass"][sC]])
print("\n(2) SPLIT BY THE HIGHEST PHOTON ENERGY IN THE PAIR (at 190 GeV: E = about 95 GeV x cosh(eta))")
for nm, t, s in (("ATLAS 2016", A, sA), ("CMS 2016", C, sC)):
    em = np.maximum(t["pt1"] * np.cosh(t["eta1"]), t["pt2"] * np.cosh(t["eta2"])); am = np.maximum(abs(t["eta1"]), abs(t["eta2"]))
    for lab, k in (("highest photon energy below 120 GeV", em < 120), ("120 to 160 GeV", (em >= 120) & (em < 160)), ("160 to 250 GeV", (em >= 160) & (em < 250)), ("above 250 GeV", em >= 250), ("both photons central (|eta| < 1.4)", am < 1.4), ("one photon forward (|eta| > 1.5)", am > 1.5)): show("%s, %s" % (nm, lab), t["mass"][s & k])
print("\n(3) ELECTRON PAIRS, same calorimeters, pair momentum below 5 GeV and all")
for nm, d in (("ATLAS electron pairs", "atlas_ee"), ("CMS electron pairs", "cms_ee")):
    t = table(d, ["mass", "ptpair"]); show(nm + ", below 5 GeV", t["mass"][t["ptpair"] < 5]); show(nm + ", all pair momenta", t["mass"])
json.dump(J, open(os.path.join(H, "migration_185_to_195.json"), "w"), indent=1)
