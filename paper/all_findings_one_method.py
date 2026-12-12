"""All samples and channels measured again with ONE method, on real data only, so the numbers can be put side by side.
Method: separate 1 GeV bins; the level of each bin from the same sample's own neighbouring masses (4.3% to 15% away on each side);
regions 190-201 GeV, 275-283 GeV and, as the reference, the Higgs boson 122-128 GeV where the sample reaches that low.
Samples: two photons at 13 TeV (ATLAS 2015, ATLAS 2016, CMS 2015, CMS 2016), at 8 TeV (CMS 2012 B-D, 2012 A) and 7 TeV (CMS 2011),
each for pair momentum below 5 GeV, 5-20 GeV, above 20 GeV and all; lepton pairs, Z + photon and four leptons at 13 TeV.
Writes all_findings_one_method.json and all_findings_one_method.csv"""
import os, sys, glob, io, json, csv, contextlib, runpy, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); AS = os.path.join(H, "..", "autosearch"); sys.path.insert(0, H); sys.path.insert(0, AS)
import make_csv_all_unsmoothed as A
AUTO = A.AUTO; E = np.arange(104.5, 330.6, 1.); M = .5 * (E[1:] + E[:-1]); OUT = []; J = {}
def level(h, g):
    sb = ((M / g - 1 < -.043) & (M / g - 1 > -.15)) | ((M / g - 1 > .043) & (M / g - 1 < .15)); u = (M - g) / (.15 * g); X = np.vander(u, 3, increasing=True); y = h[sb]; p = np.zeros(3); p[0] = np.log(max(y.mean(), 1e-3)); npar = 3 if y.sum() >= 80 else 2; X = X[:, :npar]; p = p[:npar]
    for _ in range(40):
        mu = np.exp(np.clip(X[sb] @ p, -30, 30)); Am = X[sb].T @ (mu[:, None] * X[sb]) + 1e-8 * np.eye(npar); d = np.linalg.solve(Am, X[sb].T @ (y - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return float(np.exp(p[0]))
def region(h, lo, hi):
    g = np.arange(lo, hi + 1.); o = sum(h[int(np.where(M == x)[0][0])] for x in g); bl = [level(h, x) for x in g]; b = sum(bl); up = sum(h[int(np.where(M == x)[0][0])] > v for x, v in zip(g, bl)); return int(o), float(b), float((o - b) / np.sqrt(max(b, 1e-9))), int(up), len(g)
def add(group, name, h, lowest=110):
    row = [group, name]
    for lab, lo, hi in (("Higgs 122-128", 122, 128), ("190-201", 190, 201), ("275-283", 275, 283)):
        if lo / 1.15 < lowest: row += ["", "", "", ""]; continue
        o, b, z, up, n = region(h, lo, hi); row += [o, round(b, 1), round(z, 2), "%d of %d" % (up, n)]; J.setdefault(name, {})[lab] = dict(observed=o, level=round(b, 1), sigma=round(z, 2), bins_above=up, bins=n)
    OUT.append(row); f = lambda i: ("%7s / %9s %+5.1fσ %8s" % (row[i], row[i + 1], row[i + 2], row[i + 3])) if row[i] != "" else "%34s" % "not reached"
    print("%-46s | %s | %s | %s" % (name, f(2), f(6), f(10)))
print("%-46s | %-34s | %-34s | %-34s" % ("sample", "Higgs boson 122-128 GeV", "190-201 GeV", "275-283 GeV")); S = A.S; N = A.N
BANDS = (("below 5 GeV", 0, 5), ("5 to 20 GeV", 5, 20), ("above 20 GeV", 20, 1e9), ("all pair momenta", 0, 1e9))
for nm, low in (("ATLAS 2016", 106), ("CMS 2016", 106), ("ATLAS 2015", 106), ("CMS 2015", 140), ("CMS 2012 B-D", 106), ("CMS 2012 A", 106), ("CMS 2011", 106)):
    a = S[nm][0]; note = "" if nm not in N else " (%d files)" % N[nm]
    for lab, lo, hi in BANDS: add("two photons", "two photons, %s%s, %s" % (nm, note, lab), np.histogram(a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0], E)[0].astype(float), lowest=low)
def hist(d, mcol, cut):
    h = np.zeros(len(M))
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if mcol in c: h += np.histogram(r[cut(r, c), c[mcol]], E)[0]
    return h
one = lambda r, c: np.ones(len(r), bool); opp = lambda r, c: r[:, c["qprod"]] < 0
for nm, d, cut in (("electron pairs, ATLAS 2015-16", "atlas_ee", one), ("muon pairs, ATLAS 2015-16", "atlas_mumu", one), ("electron pairs, CMS 2016", "cms_ee", opp), ("muon pairs, CMS 2016", "cms_mumu", opp)):
    add("lepton pairs", nm + ", all pair momenta", hist(d, "mass", cut), lowest=150); add("lepton pairs", nm + ", below 5 GeV", hist(d, "mass", lambda r, c, cut=cut: cut(r, c) & (r[:, c["ptpair"]] < 5)), lowest=150)
add("other", "Z boson + photon, CMS 2016", hist("cms_mumugamma", "m_llg", lambda r, c: (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > .4)), lowest=150)
add("other", "four leptons, ATLAS 2015-16", hist("atlas_4l", "mass", one), lowest=106)
json.dump(J, open(os.path.join(H, "all_findings_one_method.json"), "w"), indent=1)
with open(os.path.join(H, "all_findings_one_method.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["group", "sample"] + [x for r in ("Higgs boson 122-128 GeV", "190-201 GeV", "275-283 GeV") for x in (r + ": observed (events)", r + ": level (events)", r + ": significance (sigma)", r + ": bins above the level")]); w.writerows(OUT)
