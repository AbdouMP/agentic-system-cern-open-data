"""Every further table on the SSD examined at 190-201 GeV (and 275-283 GeV, and the Higgs boson where reachable), real data only,
same method as all_findings_one_method (separate 1 GeV bins, level from the sample's own neighbouring masses), with each sample
calibrated on ten other mass regions (spread of the same test elsewhere; significances divided by it when it exceeds 1).
New here:
  two photons at 8 and 7 TeV with the FULL photon selection of the fixed reading (electron veto, hadronic leakage, shower shape,
     detector isolation): CMS 2012 B-D, CMS 2012 A, CMS 2011, in bands of pair momentum
  two photons at 13 TeV with something else in the event (CMS 2016): no jet, at least one jet, a lepton, large missing momentum
  electron + muon pairs (CMS 2016), three leptons (ATLAS), lepton pairs with two jets and missing momentum (ATLAS)
Writes explore_everything.json and explore_everything.csv"""
import os, sys, glob, json, csv, io, contextlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
with contextlib.redirect_stdout(io.StringIO()): import all_findings_one_method as F
AUTO = F.AUTO; E, M = F.E, F.M; OTHER = [(142, 153), (154, 165), (166, 177), (178, 189), (202, 213), (214, 225), (226, 237), (238, 249), (250, 261), (262, 273)]; J = {}; OUT = []
def table(d, need):
    R = []
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        try: z = np.load(f, allow_pickle=True); r = z["rows"]; c = {str(k): i for i, k in enumerate(z["cols"])}
        except Exception: continue
        if len(r) and all(k in c for k in need): R.append(np.stack([r[:, c[k]] for k in need], 1).astype(float))
    r = np.concatenate(R); return {k: r[:, i] for i, k in enumerate(need)}, len(R)
def study(name, mass, higgs=False):
    h = np.histogram(mass, E)[0].astype(float); o, b, z, up, n = F.region(h, 190, 201); zo = np.array([F.region(h, a, c)[2] for a, c in OTHER]); sp = float(np.sqrt((zo ** 2).mean())); k = max(sp, 1.); o2, b2, z2, up2, n2 = F.region(h, 275, 283); hg = F.region(h, 122, 128) if higgs else None
    J[name] = dict(observed=o, level=round(b, 1), sigma=round(z, 2), spread_elsewhere=round(sp, 2), calibrated=round(z / k, 2), bins_above=up, r278=dict(observed=o2, level=round(b2, 1), calibrated=round(z2 / k, 2)), higgs=None if hg is None else dict(observed=hg[0], level=round(hg[1], 1), sigma=round(hg[2], 2)))
    OUT.append([name, o, round(b, 1), round(z, 2), round(sp, 2), round(z / k, 2), "%d of %d" % (up, n), o2, round(b2, 1), round(z2 / k, 2)] + (["", "", ""] if hg is None else [hg[0], round(hg[1], 1), round(hg[2], 2)]))
    print("%-62s 190-201: %7d / %9.1f %+5.1fσ, spread elsewhere %.2f -> %+5.1fσ, %2d of 12 above | 275-283: %6d / %8.1f %+5.1fσ%s" % (name, o, b, z, sp, z / k, up, o2, b2, z2 / k, "" if hg is None else " | Higgs boson: %d / %.1f %+.1fσ" % hg[:3]))
print("TWO PHOTONS AT 8 AND 7 TeV, FULL PHOTON SELECTION")
need = ["mass", "ptpair", "pt1", "pt2", "eta1", "eta2", "sieie1", "sieie2", "phoiso1", "phoiso2", "hoe1", "hoe2", "dr1", "dr2", "hcaliso1", "hcaliso2"]
for nm, d in (("CMS 2012 B-D", "cms12_gamgam_v4"), ("CMS 2012 A", "cms12a_gamgam_v4"), ("CMS 2011", "cms11_gamgam_v4")):
    t, nf = table(d, need); g = lambda k: t[k]; eb1, eb2 = abs(g("eta1")) < 1.4442, abs(g("eta2")) < 1.4442
    sel = (g("dr1") >= .1) & (g("dr2") >= .1) & (g("hoe1") < .05) & (g("hoe2") < .05) & (g("sieie1") < np.where(eb1, .011, .031)) & (g("sieie2") < np.where(eb2, .011, .031)) & (g("phoiso1") < 6 + .006 * g("pt1")) & (g("phoiso2") < 6 + .006 * g("pt2")) & (g("hcaliso1") < 4 + .0025 * g("pt1")) & (g("hcaliso2") < 4 + .0025 * g("pt2"))
    ele = (g("dr1") < .1) & (g("dr2") < .1)
    for lab, lo, hi in (("below 5 GeV", 0, 5), ("5 to 20 GeV", 5, 20), ("above 20 GeV", 20, 1e9), ("all pair momenta", 0, 1e9)): study("two photons, %s (%d files), photons only, %s" % (nm, nf, lab), g("mass")[sel & (g("ptpair") >= lo) & (g("ptpair") < hi)], higgs=True)
    study("   control: both matched to electrons, %s, all" % nm, g("mass")[ele])
print("\nTWO PHOTONS AT 13 TeV WITH SOMETHING ELSE IN THE EVENT (CMS 2016)")
t, nf = table("cms_gamgam2", ["mass", "pt1", "pt2", "ptpair", "trig", "met", "nmu", "nel", "njet30", "nphot", "npv", "r9min"]); m = t["mass"]; s = (t["trig"] != 0) & (t["pt1"] > m / 3) & (t["pt2"] > m / 4)
for lab, k in (("no jet above 30 GeV", t["njet30"] == 0), ("at least one jet above 30 GeV", t["njet30"] >= 1), ("at least two jets above 30 GeV", t["njet30"] >= 2), ("an electron or a muon in the event", (t["nel"] + t["nmu"]) >= 1), ("missing momentum above 50 GeV", t["met"] > 50), ("both photons very clean (R9 > 0.94)", t["r9min"] > .94), ("few collision vertices (below 16)", t["npv"] < 16), ("many collision vertices (16 or more)", t["npv"] >= 16), ("no jet and pair momentum below 10 GeV", (t["njet30"] == 0) & (t["ptpair"] < 10))):
    study("two photons, CMS 2016, " + lab, m[s & k], higgs=True)
print("\nOTHER FINAL STATES AT 13 TeV")
t, nf = table("cms_emu", ["mass", "ptpair", "qprod", "nbjet", "met", "njet_c"]); opp = t["qprod"] < 0
for lab, k in (("opposite charges", opp), ("opposite charges, no b jet", opp & (t["nbjet"] == 0)), ("opposite charges, no b jet, missing momentum below 40 GeV", opp & (t["nbjet"] == 0) & (t["met"] < 40)), ("same charges (control)", ~opp)): study("electron + muon, CMS 2016, " + lab, t["mass"][k])
t, nf = table("atlas_3lep", ["m3l", "m_sf", "m_emu", "met", "njet", "nbjet", "qsum"]); study("three leptons, ATLAS, mass of the three", t["m3l"]); study("three leptons, ATLAS, mass of the same-flavour pair", t["m_sf"]); study("three leptons, ATLAS, mass of the three, no b jet", t["m3l"][t["nbjet"] == 0])
t, nf = table("atlas_2l2j", ["m_sf", "m_emu", "met", "njet", "nbjet"]); study("two leptons + two jets + missing momentum, ATLAS, same-flavour pair", t["m_sf"][t["m_sf"] > 0]); study("two leptons + two jets + missing momentum, ATLAS, electron + muon", t["m_emu"][t["m_emu"] > 0]); study("   the same, no b jet, same-flavour pair", t["m_sf"][(t["m_sf"] > 0) & (t["nbjet"] == 0)])
json.dump(J, open(os.path.join(H, "explore_everything.json"), "w"), indent=1)
with open(os.path.join(H, "explore_everything.csv"), "w", newline="") as f: w = csv.writer(f); w.writerow(["sample", "190-201 observed (events)", "190-201 level (events)", "190-201 significance (sigma)", "spread of the test at ten other regions", "190-201 calibrated significance (sigma)", "bins above the level", "275-283 observed (events)", "275-283 level (events)", "275-283 calibrated significance (sigma)", "Higgs 122-128 observed (events)", "Higgs level (events)", "Higgs significance (sigma)"]); w.writerows(OUT)
zc = np.array([v["calibrated"] for k, v in J.items() if "control" not in k and "all pair momenta" not in k]); print("\n%d new samples (controls and the summed 'all pair momenta' rows left out; some overlap with each other): above +2σ: %d, below -2σ: %d, mean %+.2f" % (len(zc), (zc > 2).sum(), (zc < -2).sum(), zc.mean()))
