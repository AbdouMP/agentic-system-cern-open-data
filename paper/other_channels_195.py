"""Does the 195 GeV region show up in OTHER decay channels, as the Higgs boson did (two photons AND four leptons)?
Channels already on disk, all from the 13 TeV open data:
  four leptons (two Z bosons)      ATLAS 2015-16, 1786 events, with the ATLAS simulation of the known processes for the expected shape
  Z boson + photon (mu mu gamma)   CMS 2016, m(mu mu) within 80-100 GeV
  electron pairs                   ATLAS 2015-16 and CMS 2016
  muon pairs                       ATLAS 2015-16 and CMS 2016
For each: observed events at 190-201 GeV, and expected from the neighbouring masses of the same channel (165-187 and 205-228 GeV,
smooth curve), in separate 1 GeV bins; for the lepton pairs also with pair momentum below 5 GeV.
Four leptons: the neighbours cannot be used on the low side (two real Z bosons only become possible at about 182 GeV, so the
spectrum rises sharply there); the expected number comes from the simulation, scaled to the data over 182-400 GeV outside 188-203 GeV.
The Higgs boson is checked the same way in four leptons as a reference. Writes other_channels_195.json"""
import os, glob, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto"); J = {}
def cols(d, need, cut=None):
    R = {k: [] for k in need}
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if not all(k in c for k in need): continue
        m = r[:, c[need[0]]]; s = (m > 140) & (m < 270) if cut is None else cut(r, c)
        for k in need: R[k].append(r[s, c[k]].astype(float))
    return {k: np.concatenate(v) for k, v in R.items()}
E = np.arange(149.5, 260.6, 1.); M = .5 * (E[1:] + E[:-1])
def side(mass, lo=190, hi=201):
    h = np.histogram(mass, E)[0].astype(float); rg = (M >= lo) & (M <= hi); sb = ((M >= 165) & (M <= 187)) | ((M >= 205) & (M <= 228)); u = (M - 195.) / 35.; X = np.vander(u, 3, increasing=True); p = np.zeros(3); p[0] = np.log(max(h[sb].mean(), 1e-3))
    for _ in range(60):
        mu = np.exp(X[sb] @ p); A = X[sb].T @ (mu[:, None] * X[sb]) + 1e-9 * np.eye(3); d = np.linalg.solve(A, X[sb].T @ (h[sb] - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    mr = np.exp(X[rg] @ p); b = mr.sum(); g = mr @ X[rg]; vb = g @ np.linalg.inv(A) @ g; o = h[rg].sum(); return int(o), float(b), float((o - b) / np.sqrt(b + vb)), int((h[rg] > mr).sum()), int(rg.sum())
def show(name, r, extra=""): J[name] = dict(observed=r[0], expected=round(r[1], 1), sigma=round(r[2], 2), bins_above=r[3], bins=r[4]); print("%-58s %8d / %10.1f events | %+5.1f sigma | %2d of %d bins above the level %s" % (name, r[0], r[1], r[2], r[3], r[4], extra))
print("190-201 GeV in other channels (observed / expected from the neighbouring masses)")
# ---- four leptons, ATLAS
d = cols("atlas_4l", ["mass", "pt4", "run"], cut=lambda r, c: r[:, c["mass"]] > 0); m4 = d["mass"]; mc = np.load(os.path.join(AUTO, "mc_atlas_4l.npz"), allow_pickle=True)["rows"]; mm, mw = mc[:, 0], mc[:, 1]
def four(lo, hi, nlo, nhi, ex):
    o = int(((m4 >= lo - .5) & (m4 < hi + .5)).sum()); norm_k = (m4 >= nlo) & (m4 < nhi) & ~((m4 >= ex[0]) & (m4 < ex[1])); mk = (mm >= nlo) & (mm < nhi) & ~((mm >= ex[0]) & (mm < ex[1])); sc = norm_k.sum() / mw[mk].sum()
    b = sc * mw[(mm >= lo - .5) & (mm < hi + .5)].sum(); vb = b * b / norm_k.sum(); return o, float(b), float((o - b) / np.sqrt(b + vb)), float(sc)
r = four(190, 201, 182, 400, (188, 203)); J["four leptons ATLAS 190-201"] = dict(observed=r[0], expected=round(r[1], 1), sigma=round(r[2], 2), simulation_scale=round(r[3], 3))
print("%-58s %8d / %10.1f events | %+5.1f sigma | simulation scaled by %.2f to the data at 182-400 GeV" % ("four leptons (two Z bosons), ATLAS 2015-16", r[0], r[1], r[2], r[3]))
r2 = four(190, 201, 182, 400, (188, 203)); sub = [(g, int(((m4 >= g - .5) & (m4 < g + .5)).sum()), r[3] * mw[(mm >= g - .5) & (mm < g + .5)].sum()) for g in range(186, 206)]
print("   bin by bin 186-205 GeV, observed (expected): " + " ".join("%d(%.1f)" % (o, b) for g, o, b in sub))
rh = four(122, 128, 105, 160, (120, 130)); J["four leptons ATLAS Higgs 122-128"] = dict(observed=rh[0], expected=round(rh[1], 1), sigma=round(rh[2], 2))
print("%-58s %8d / %10.1f events | %+5.1f sigma   <- reference: the Higgs boson in four leptons (simulation without the Higgs boson? see note)" % ("   Higgs boson region 122-128 GeV, four leptons", rh[0], rh[1], rh[2]))
k = (m4 >= 110) & (m4 < 140); print("   four leptons per 2 GeV, 110-140 GeV: " + " ".join("%d" % v for v in np.histogram(m4, np.arange(110, 141, 2))[0]))
# ---- Z + photon, CMS
d = cols("cms_mumugamma", ["m_llg", "m_ll", "pt_g", "dr_min"], cut=lambda r, c: (r[:, c["m_llg"]] > 140) & (r[:, c["m_llg"]] < 270) & (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > 0.4)); show("Z boson + photon (mu mu gamma), CMS 2016", side(d["m_llg"]))
# ---- lepton pairs
for nm, folder in (("electron pairs, ATLAS 2015-16", "atlas_ee"), ("muon pairs, ATLAS 2015-16", "atlas_mumu"), ("electron pairs, CMS 2016", "cms_ee"), ("muon pairs, CMS 2016", "cms_mumu")):
    d = cols(folder, ["mass", "ptpair"]); show(nm + ", all pair momenta", side(d["mass"])); show(nm + ", pair momentum below 5 GeV", side(d["mass"][d["ptpair"] < 5]))
# reference in the same code: two photons
import csv
R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))]
for nm in ("ATLAS 2016", "CMS 2016"):
    for cut in ("below 5 GeV", "all pair momenta"):
        mass = np.repeat([float(r["mass (GeV)"]) for r in R], [int(float(r["%s, pair momentum %s: observed (pairs)" % (nm, cut)])) for r in R]); show("two photons, %s, %s (for comparison)" % (nm, cut), side(mass))
json.dump(J, open(os.path.join(H, "other_channels_195.json"), "w"), indent=1)
