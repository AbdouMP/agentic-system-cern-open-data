"""Is the 195 GeV region (or the 278 GeV region) different from other mass regions in the properties of its pairs?
The comparison of excess_events_vs_neighbours, repeated for 27 regions from 125 to 385 GeV (the Higgs boson region included),
ATLAS 2016 and CMS 2016, final selection, pair momentum below 5 GeV. Region: centre +-2.6%; neighbours: from 4.3% to 15% away on
each side, the two sides weighted equally. Tables that cover the whole mass range: atlas_gamgam, cms_gamgam2, cms16_wide.
For each property and region: (value in region - value in neighbours) in sigma. Writes regions_scan_properties.json/.csv"""
import os, glob, json, csv, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto")
def load(d, need):
    R = {k: [] for k in need}
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if not all(k in c for k in need): continue
        for k in need: R[k].append(r[:, c[k]].astype(float))
    return {k: np.concatenate(v) for k, v in R.items()}
def cut(t, s): return {k: v[s] for k, v in t.items()}
A = load("atlas_gamgam", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run"]); m = A["mass"]; A = cut(A, (A["ptpair"] < 5) & (A["pt1"] > .35 * m) & (A["pt2"] > .25 * m) & (A["pt1"] > 25) & (A["pt2"] > 25) & (A["run"] >= 290000))
C = load("cms_gamgam2", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "trig", "r9min", "met", "dphi", "njet30", "npv", "isomax"]); m = C["mass"]; C = cut(C, (C["ptpair"] < 5) & (C["trig"] != 0) & (C["pt1"] > m / 3) & (C["pt2"] > m / 4))
T = load("cms16_wide", ["mass", "pt1", "pt2", "ptpair", "trig", "pix1", "pix2", "veto1", "veto2"]); m = T["mass"]; T = cut(T, (T["ptpair"] < 5) & (T["trig"] != 0) & (T["pt1"] > m / 3) & (T["pt2"] > m / 4))
print("pairs: ATLAS %d, CMS %d, CMS photon-type table %d (mass %.0f-%.0f GeV)" % (len(A["mass"]), len(C["mass"]), len(T["mass"]), T["mass"].min(), T["mass"].max()))
def P(t, kind):
    d = {}
    if kind != "T":
        d["cos θ*"] = np.abs(np.tanh(.5 * (t["eta1"] - t["eta2"]))); d["both central"] = ((np.abs(t["eta1"]) < 1.4) & (np.abs(t["eta2"]) < 1.4)).astype(float); d["pair rapidity"] = np.abs(.5 * (t["eta1"] + t["eta2"])); d["pair momentum"] = t["ptpair"]
    if kind == "C": d["acoplanarity"] = 1 - np.abs(t["dphi"]) / np.pi; d["R9 (clean photon)"] = t["r9min"]; d["isolation (larger)"] = t["isomax"]; d["pile-up"] = t["npv"]; d["jets"] = t["njet30"]; d["missing momentum"] = t["met"]
    if kind == "T": d["electron-like share (track seed)"] = ((t["pix1"] > 0) | (t["pix2"] > 0)).astype(float)
    return d
def z(x, m, c):
    R = x[abs(m / c - 1) < .026]; L = x[(m / c - 1 < -.043) & (m / c - 1 > -.15)]; U = x[(m / c - 1 > .043) & (m / c - 1 < .15)]; R, L, U = R[np.isfinite(R)], L[np.isfinite(L)], U[np.isfinite(U)]
    if len(R) < 15 or len(L) < 15 or len(U) < 15: return np.nan, len(R)
    return float((R.mean() - .5 * (L.mean() + U.mean())) / np.sqrt(R.var() / len(R) + .25 * (L.var() / len(L) + U.var() / len(U)) + 1e-30)), len(R)
CEN = [c for c in list(range(125, 266, 10)) + [278] + list(range(295, 386, 10))]; CEN = [125, 135, 145, 155, 165, 175, 185, 195, 205, 215, 225, 235, 245, 255, 265, 278, 295, 305, 315, 325, 335, 345, 355, 365, 375, 385]
SETS = [("ATLAS 2016", A, P(A, "A")), ("CMS 2016", C, P(C, "C")), ("CMS 2016", T, P(T, "T"))]; cols = [(nm, lab, t, x) for nm, t, pp in SETS for lab, x in pp.items()]
Z = np.array([[z(x, t["mass"], c)[0] for (nm, lab, t, x) in cols] for c in CEN]); NA = [z(A["mass"], A["mass"], c)[1] for c in CEN]; NC = [z(C["mass"], C["mass"], c)[1] for c in CEN]
print("\n%-6s %6s %6s | %s | flags" % ("centre", "ATLAS", "CMS", " ".join("%7s" % ("A:" if nm.startswith("ATLAS") else "C:") for nm, lab, t, x in cols)))
print("%-6s %6s %6s | %s |" % ("GeV", "pairs", "pairs", " ".join("%7s" % lab[:7] for nm, lab, t, x in cols)))
for i, c in enumerate(CEN): print("%-6d %6d %6d | %s | %d of %d at 2 sigma or more%s" % (c, NA[i], NC[i], " ".join("%+7.1f" % v if np.isfinite(v) else "%7s" % "-" for v in Z[i]), int(np.nansum(abs(Z[i]) >= 2)), int(np.isfinite(Z[i]).sum()), "   <== candidate" if c in (195, 278) else ("   (Higgs boson)" if c == 125 else "")))
print("\nper property over the regions: spread of the sigma values, and where 195 and 278 GeV rank (1 = most extreme of %d regions)" % len(CEN))
for j, (nm, lab, t, x) in enumerate(cols):
    v = Z[:, j]; ok = np.isfinite(v); rank = lambda c: int((abs(v[ok]) >= abs(v[CEN.index(c)])).sum()) if np.isfinite(v[CEN.index(c)]) else -1
    print("  %-11s %-34s spread %.2f | 195 GeV %+5.1f sigma (rank %d) | 278 GeV %s | 125 GeV %+5.1f sigma" % (nm, lab, np.nanstd(v), v[CEN.index(195)], rank(195), ("%+5.1f sigma (rank %d)" % (v[CEN.index(278)], rank(278))) if np.isfinite(v[CEN.index(278)]) else "too few pairs", v[CEN.index(125)]))
q = np.nansum(Z ** 2, axis=1); n = np.isfinite(Z).sum(1); print("\noverall oddness of each region (sum of sigma squared / number of properties; 1 = ordinary):"); print("  " + "  ".join("%d: %.2f" % (c, q[i] / n[i]) for i, c in enumerate(CEN)))
json.dump(dict(centres=CEN, properties=["%s: %s" % (nm, lab) for nm, lab, t, x in cols], sigma=[[None if not np.isfinite(v) else round(float(v), 2) for v in r] for r in Z], pairs_ATLAS=NA, pairs_CMS=NC), open(os.path.join(H, "regions_scan_properties.json"), "w"), indent=0)
with open(os.path.join(H, "regions_scan_properties.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["region centre (GeV)", "ATLAS 2016 pairs in region", "CMS 2016 pairs in region"] + ["%s: %s, region minus neighbours (sigma)" % (nm, lab) for nm, lab, t, x in cols])
    for i, c in enumerate(CEN): w.writerow([c, NA[i], NC[i]] + ["" if not np.isfinite(v) else round(float(v), 2) for v in Z[i]])
