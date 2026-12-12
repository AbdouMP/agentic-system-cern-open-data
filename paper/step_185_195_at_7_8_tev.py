"""Does the step seen at 13 TeV (low at 183-188 GeV, high at 192-201 GeV, pair momentum below 5 GeV) repeat at 8 and 7 TeV?
CMS 2012 B-D, CMS 2012 A, CMS 2011; first selection and the photons-only selection of the fixed reading; real data.
Each region against ONE smooth curve fitted to the whole range 140-330 GeV of that sample (no level from neighbouring bins),
in separate 1 GeV bins. For comparison the same numbers for ATLAS 2016 and CMS 2016. Bands: below 5 GeV, and 5 to 20 GeV.
Writes step_185_195_at_7_8_tev.json"""
import os, sys, glob, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import make_csv_all_unsmoothed as A
E = np.arange(139.5, 330.6, 1.); M = .5 * (E[1:] + E[:-1]); U = (np.log(M) - np.log(M).mean()) / np.log(M).std(); X = np.vander(U, 5, increasing=True); J = {}
def smooth(h):
    p = np.zeros(5); p[0] = np.log(max(h.mean(), 1e-3))
    for _ in range(80):
        mu = np.exp(X @ p); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(5), X.T @ (h - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(X @ p)
def show(name, mass):
    h = np.histogram(mass, E)[0].astype(float); b = smooth(h); out = {}
    for lab, lo, hi in (("183-188", 183, 188), ("192-201", 192, 201)):
        k = (M >= lo) & (M <= hi); o, e = h[k].sum(), b[k].sum(); out[lab] = dict(observed=int(o), expected=round(float(e), 1), sigma=round(float((o - e) / np.sqrt(e)), 2), bins_above=int((h[k] > b[k]).sum()), bins=int(k.sum()))
    step = out["192-201"]["sigma"] - out["183-188"]["sigma"]; J[name] = out
    print("%-58s 183-188: %6d / %8.1f %+5.1fσ (%d of 6 bins above) | 192-201: %6d / %8.1f %+5.1fσ (%2d of 10 above) | step %+5.1f" % (name, out["183-188"]["observed"], out["183-188"]["expected"], out["183-188"]["sigma"], out["183-188"]["bins_above"], out["192-201"]["observed"], out["192-201"]["expected"], out["192-201"]["sigma"], out["192-201"]["bins_above"], step))
BANDS = (("below 5 GeV", 0, 5), ("5 to 20 GeV", 5, 20))
print("13 TeV, for comparison")
for nm in ("ATLAS 2016", "CMS 2016"):
    a = A.S[nm][0]
    for lab, lo, hi in BANDS: show("%s, %s" % (nm, lab), a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0])
print("\n8 and 7 TeV, first selection")
for nm in ("CMS 2012 B-D", "CMS 2012 A", "CMS 2011"):
    a = A.S[nm][0]
    for lab, lo, hi in BANDS: show("%s (%d files), %s" % (nm, A.N[nm], lab), a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0])
print("\n8 and 7 TeV, photons-only selection")
need = ["mass", "ptpair", "pt1", "pt2", "eta1", "eta2", "sieie1", "sieie2", "phoiso1", "phoiso2", "hoe1", "hoe2", "dr1", "dr2", "hcaliso1", "hcaliso2"]
for nm, d in (("CMS 2012 B-D", "cms12_gamgam_v4"), ("CMS 2012 A", "cms12a_gamgam_v4"), ("CMS 2011", "cms11_gamgam_v4")):
    R = []
    for f in sorted(glob.glob(os.path.join(A.AUTO, d, "*.npz"))):
        try: z = np.load(f, allow_pickle=True); r = z["rows"]; c = {str(k): i for i, k in enumerate(z["cols"])}
        except Exception: continue
        if len(r) and all(k in c for k in need): R.append(np.stack([r[:, c[k]] for k in need], 1).astype(float))
    r = np.concatenate(R); g = lambda k: r[:, need.index(k)]; eb1, eb2 = abs(g("eta1")) < 1.4442, abs(g("eta2")) < 1.4442
    sel = (g("dr1") >= .1) & (g("dr2") >= .1) & (g("hoe1") < .05) & (g("hoe2") < .05) & (g("sieie1") < np.where(eb1, .011, .031)) & (g("sieie2") < np.where(eb2, .011, .031)) & (g("phoiso1") < 6 + .006 * g("pt1")) & (g("phoiso2") < 6 + .006 * g("pt2")) & (g("hcaliso1") < 4 + .0025 * g("pt1")) & (g("hcaliso2") < 4 + .0025 * g("pt2"))
    for lab, lo, hi in BANDS: show("%s (%d files), photons only, %s" % (nm, len(R), lab), g("mass")[sel & (g("ptpair") >= lo) & (g("ptpair") < hi)])
json.dump(J, open(os.path.join(H, "step_185_195_at_7_8_tev.json"), "w"), indent=1)
