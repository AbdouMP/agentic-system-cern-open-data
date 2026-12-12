"""Calibration of the one-method table: is a "3 sigma" in a sample really rare? For every independent sample the same 12-bin test
is made at ten other, non-overlapping mass regions between 142 and 285 GeV (not 190-201). If the method is right the ten values
scatter with a spread of 1. A larger spread means the level is less well known than the counting scatter says (large samples are
sensitive to small errors in the shape), and the significances of that sample must be divided by that spread.
Then: the calibrated significances at 190-201 GeV, their combination, and the same combination at each of the other regions.
Writes all_findings_calibrated.json"""
import os, json, numpy as np
import all_findings_one_method as F
S = F.A.S; E, M = F.E, F.M; one, opp, hist = F.one, F.opp, F.hist
SAMP = {}
for nm in ("ATLAS 2016", "CMS 2016", "ATLAS 2015", "CMS 2015", "CMS 2012 B-D", "CMS 2012 A", "CMS 2011"):
    a = S[nm][0]
    for lab, lo, hi in (("below 5 GeV", 0, 5), ("5 to 20 GeV", 5, 20), ("above 20 GeV", 20, 1e9)): SAMP["two photons, %s, %s" % (nm, lab)] = np.histogram(a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0], E)[0].astype(float)
for nm, d, cut in (("electron pairs, ATLAS", "atlas_ee", one), ("muon pairs, ATLAS", "atlas_mumu", one), ("electron pairs, CMS", "cms_ee", opp), ("muon pairs, CMS", "cms_mumu", opp)): SAMP[nm] = hist(d, "mass", cut)
SAMP["Z boson + photon, CMS"] = hist("cms_mumugamma", "m_llg", lambda r, c: (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > .4)); SAMP["four leptons, ATLAS"] = hist("atlas_4l", "mass", one)
OTHER = [(142, 153), (154, 165), (166, 177), (178, 189), (202, 213), (214, 225), (226, 237), (238, 249), (250, 261), (262, 273)]
J = {}; Z195 = {}; ZO = {}
print("%-44s %9s | %-26s | %7s | %s" % ("sample", "190-201", "10 other regions: spread", "calibr.", "the ten other values"))
for nm, h in SAMP.items():
    z = F.region(h, 190, 201)[2]; zo = np.array([F.region(h, a, b)[2] for a, b in OTHER]); sp = float(np.sqrt((zo ** 2).mean())); k = max(sp, 1.0); Z195[nm] = z / k; ZO[nm] = zo / k
    J[nm] = dict(sigma_190_201=round(z, 2), spread_elsewhere=round(sp, 2), calibrated_sigma=round(z / k, 2)); print("%-44s %+8.1fσ | %-26s | %+6.1fσ | %s" % (nm, z, "%.2f%s" % (sp, "  <- larger than 1" if sp > 1.3 else ""), z / k, " ".join("%+.1f" % v for v in zo)))
names = list(SAMP); zc = np.array([Z195[n] for n in names]); n = len(zc); print("\n190-201 GeV, %d independent samples, calibrated: sum/sqrt(n) = %+.1fσ | samples above +2σ: %s | below -2σ: %s" % (n, zc.sum() / np.sqrt(n), [x for x, v in zip(names, zc) if v > 2], [x for x, v in zip(names, zc) if v < -2]))
disc = ["two photons, ATLAS 2016, below 5 GeV", "two photons, CMS 2016, below 5 GeV"]; rest = np.array([Z195[x] for x in names if x not in disc]); print("without the two samples in which the excess was found (%d samples): sum/sqrt(n) = %+.1fσ, %d of %d above zero" % (len(rest), rest.sum() / np.sqrt(len(rest)), (rest > 0).sum(), len(rest)))
comb = np.array([[ZO[x][i] for x in names] for i in range(len(OTHER))]); print("the same combination of all %d samples at the ten other regions: %s" % (n, " ".join("%d-%d: %+.1f" % (a, b, v) for (a, b), v in zip(OTHER, comb.sum(1) / np.sqrt(n)))))
restO = np.array([[ZO[x][i] for x in names if x not in disc] for i in range(len(OTHER))]); print("and without the two discovery samples: %s" % " ".join("%+.1f" % v for v in restO.sum(1) / np.sqrt(len(rest))))
g13 = [x for x in names if any(t in x for t in ("2016", "2015", "ATLAS", "CMS 2016")) and "2012" not in x and "2011" not in x]; g78 = [x for x in names if "2012" in x or "2011" in x]
for lab, grp in (("13 TeV, all channels", g13), ("13 TeV, two photons only", [x for x in g13 if x.startswith("two photons")]), ("13 TeV, leptons, Z+photon, four leptons", [x for x in g13 if not x.startswith("two photons")]), ("7 and 8 TeV, two photons", g78)):
    v = np.array([Z195[x] for x in grp]); print("   %-42s %2d samples: sum/sqrt(n) = %+.1fσ, %d above zero" % (lab, len(v), v.sum() / np.sqrt(len(v)), (v > 0).sum()))
J["combination"] = dict(all=round(float(zc.sum() / np.sqrt(n)), 2), without_discovery=round(float(rest.sum() / np.sqrt(len(rest))), 2)); json.dump(J, open(os.path.join(F.H, "all_findings_calibrated.json"), "w"), indent=1)
