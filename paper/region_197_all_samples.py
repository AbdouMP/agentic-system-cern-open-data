"""The 197 GeV point in every sample and channel we have, real data, one method: the single 1 GeV bin at 197 GeV and the five bins
195-199 GeV, against the level from the sample's own neighbouring masses (4.3% to 15% away). Writes region_197_all_samples.csv"""
import os, sys, io, csv, contextlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
with contextlib.redirect_stdout(io.StringIO()): import all_findings_one_method as F
S = F.A.S; N = F.A.N; E, M = F.E, F.M; one, opp, hist = F.one, F.opp, F.hist; rows = []
def show(name, h):
    o1, b1, z1, _, _ = F.region(h, 197, 197); o5, b5, z5, up, n = F.region(h, 195, 199); rows.append([name, o1, round(b1, 1), round(z1, 2), o5, round(b5, 1), round(z5, 2), "%d of %d" % (up, n)])
    print("%-58s 197 GeV bin: %6d / %8.1f %+5.1fσ | 195-199 GeV: %7d / %9.1f %+5.1fσ, %d of 5 bins above" % (name, o1, b1, z1, o5, b5, z5, up))
for nm in ("ATLAS 2016", "CMS 2016", "ATLAS 2015", "CMS 2015", "CMS 2012 B-D", "CMS 2012 A", "CMS 2011"):
    a = S[nm][0]; e = {"ATLAS 2016": "13 TeV", "CMS 2016": "13 TeV", "ATLAS 2015": "13 TeV", "CMS 2015": "13 TeV", "CMS 2012 B-D": "8 TeV", "CMS 2012 A": "8 TeV", "CMS 2011": "7 TeV"}[nm]
    for lab, lo, hi in (("below 5 GeV", 0, 5), ("5 to 20 GeV", 5, 20), ("above 20 GeV", 20, 1e9), ("all pair momenta", 0, 1e9)): show("two photons, %s (%s), %s" % (nm, e, lab), np.histogram(a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0], E)[0].astype(float))
for nm, d, cut in (("electron pairs, ATLAS 2015-16 (13 TeV)", "atlas_ee", one), ("muon pairs, ATLAS 2015-16 (13 TeV)", "atlas_mumu", one), ("electron pairs, CMS 2016 (13 TeV)", "cms_ee", opp), ("muon pairs, CMS 2016 (13 TeV)", "cms_mumu", opp)): show(nm, hist(d, "mass", cut))
show("Z boson + photon, CMS 2016 (13 TeV)", hist("cms_mumugamma", "m_llg", lambda r, c: (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > .4))); show("four leptons, ATLAS 2015-16 (13 TeV)", hist("atlas_4l", "mass", one))
with open(os.path.join(H, "region_197_all_samples.csv"), "w", newline="") as f: w = csv.writer(f); w.writerow(["sample", "197 GeV bin observed (events)", "197 GeV bin level (events)", "197 GeV bin significance (sigma)", "195-199 GeV observed (events)", "195-199 GeV level (events)", "195-199 GeV significance (sigma)", "bins above the level"]); w.writerows(rows)
z = np.array([r[6] for r in rows if "all pair momenta" not in r[0]]); print("\n%d independent samples at 195-199 GeV: %d above zero, %d above +2σ, %d below -2σ, sum/sqrt(n) = %+.1fσ (not calibrated)" % (len(z), (z > 0).sum(), (z > 2).sum(), (z < -2).sum(), z.sum() / np.sqrt(len(z))))
