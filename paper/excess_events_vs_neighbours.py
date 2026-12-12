"""Do the pairs in the excess region look different from their neighbours?  The test "from the data itself".
ATLAS 2016 and CMS 2016, final selection, pair momentum below 5 GeV.
Excess region: 191.5-201.5 GeV (349 ATLAS pairs, 216 CMS pairs).  Neighbours: 165-188 GeV and 205-228 GeV, the two sides given equal
weight so that a slow change with mass cancels.  The same comparison is made for the Higgs boson region as a known reference is NOT
possible here (the detailed tables cover 150-260 GeV only), so a control region with no excess, 215-225 GeV against 205-215 and
225-235 GeV, is run through the same code to show what "no difference" looks like.
For each property: value in the region, value in the neighbours, difference in sigma. For runs and detector position: a chi-square
probability that the region is distributed like the neighbours. Tables: atlas_gamgam3, cms_gamgam3, cms_gamgam2, cms16_types.
Writes excess_events_vs_neighbours.json"""
import os, glob, json, numpy as np
from scipy.stats import chi2 as CHI2
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto")
def load(d):
    R = []; keys = None
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = [str(k) for k in z["cols"]]
        if keys is None: keys = c
        if c == keys: R.append(r)
    r = np.concatenate(R); return {k: r[:, i].astype(float) for i, k in enumerate(keys)}
def sel(t, atlas):
    m = t["mass"]; s = (t["ptpair"] < 5)
    return s & ((t["pt1"] > .35 * m) & (t["pt2"] > .25 * m) & (t["pt1"] > 25) & (t["pt2"] > 25) & (t["run"] >= 290000) if atlas else (t["trig"] != 0) & (t["pt1"] > m / 3) & (t["pt2"] > m / 4))
def compare(x, m, reg, left, right, frac=False):
    R = x[(m >= reg[0]) & (m < reg[1])]; L = x[(m >= left[0]) & (m < left[1])]; Rr = x[(m >= right[0]) & (m < right[1])]
    R, L, Rr = R[np.isfinite(R)], L[np.isfinite(L)], Rr[np.isfinite(Rr)]
    nb = .5 * (L.mean() + Rr.mean()); vb = .25 * (L.var() / len(L) + Rr.var() / len(Rr)); z = (R.mean() - nb) / np.sqrt(R.var() / len(R) + vb + 1e-30)
    return dict(region=float(R.mean()), neighbours=float(nb), sigma=float(z), n_region=int(len(R)), n_neighbours=int(len(L) + len(Rr)))
def chitest(k, m, reg, left, right, minexp=5.):
    """k = integer category per pair (run, or detector cell): is the region distributed over the categories like the neighbours?"""
    R = k[(m >= reg[0]) & (m < reg[1])]; N = k[((m >= left[0]) & (m < left[1])) | ((m >= right[0]) & (m < right[1]))]; cats, cn = np.unique(N, return_counts=True); e = cn / cn.sum() * len(R); o = np.array([(R == c).sum() for c in cats], float); other = len(R) - o.sum()
    order = np.argsort(-e); e, o = e[order], o[order]; ge, go = [], []; ae = ao = 0.
    for a, b in zip(e, o):
        ae += a; ao += b
        if ae >= minexp: ge.append(ae); go.append(ao); ae = ao = 0.
    if ae > 0 or other > 0:
        if ge: ge[-1] += ae; go[-1] += ao + other
    ge, go = np.array(ge), np.array(go); c2 = float(((go - ge) ** 2 / ge).sum()); ndf = len(ge) - 1
    # error of the neighbours' proportions is small compared with the region (4 to 5 times more pairs) but not zero: scale chi2 by 1/(1 + n_region/n_neighbours)
    c2 /= (1 + len(R) / len(N)); return dict(chi2=round(c2, 1), ndf=int(ndf), probability=float(CHI2.sf(c2, ndf)), largest_cell_observed=int(go.max()), largest_cell_expected=round(float(ge[go.argmax()]), 1))
def props(t, atlas, extra):
    m = t["mass"]; P = {}
    P["|cos θ*| (angle to the beam; 0 = sideways, 1 = forward)"] = np.abs(np.tanh(.5 * (t["eta1"] - t["eta2"])))
    P["share with both photons in the central part (|eta| < 1.4)"] = ((np.abs(t["eta1"]) < 1.4) & (np.abs(t["eta2"]) < 1.4)).astype(float)
    P["|rapidity of the pair|"] = np.abs(.5 * (t["eta1"] + t["eta2"]))
    if "phi1" in t: d = np.abs(np.mod(t["phi1"] - t["phi2"] + np.pi, 2 * np.pi) - np.pi); P["acoplanarity 1 − Δφ/π (0 = exactly back to back)"] = 1 - d / np.pi
    P["pair momentum (GeV)"] = t["ptpair"]; P["momentum of the softer photon / mass"] = t["pt2"] / m
    for k, lab in extra:
        if k in t: P[lab] = t[k]
    return P
REG = dict(excess=((191.5, 201.5), (165., 188.), (205., 228.)), control=((215., 225.), (205., 215.), (225., 235.))); J = {}
def cells(t): return (np.digitize(t["eta1"], np.linspace(-2.5, 2.5, 7)) * 100 + np.digitize(t["phi1"], np.linspace(-np.pi, np.pi, 9))), (np.digitize(t["eta2"], np.linspace(-2.5, 2.5, 7)) * 100 + np.digitize(t["phi2"], np.linspace(-np.pi, np.pi, 9)))
A = load("atlas_gamgam3"); sA = sel(A, True); A = {k: v[sA] for k, v in A.items()}
C = load("cms_gamgam3"); sC = sel(C, False); C = {k: v[sC] for k, v in C.items()}
C2 = load("cms_gamgam2"); s2 = sel(C2, False) & (C2["mass"] > 150) & (C2["mass"] < 260); C2 = {k: v[s2] for k, v in C2.items()}
CT = load("cms16_types"); sT = sel(CT, False) & (CT["mass"] > 150) & (CT["mass"] < 260); CT = {k: v[sT] for k, v in CT.items()}
A["iso_track"] = A["ptcone1"] + A["ptcone2"]; A["iso_calo"] = A["etcone1"] + A["etcone2"]; C["r9min"] = np.minimum(C["r9_1"], C["r9_2"]); C["sieiemax"] = np.maximum(C["sieie1"], C["sieie2"]); C["hoemax"] = np.maximum(C["hoe1"], C["hoe2"]); C["isosum"] = C["iso1"] + C["iso2"]
CT["anypix"] = ((CT["pix1"] > 0) | (CT["pix2"] > 0)).astype(float); CT["anyveto"] = ((CT["veto1"] == 0) | (CT["veto2"] == 0)).astype(float)
SETS = [("ATLAS 2016", A, True, [("iso_track", "track activity around the photons, summed (GeV)"), ("iso_calo", "calorimeter energy around the photons, summed (GeV)"), ("nphot", "number of photons in the event"), ("njet", "number of jets in the event"), ("met", "missing momentum (GeV)"), ("nlep", "number of leptons in the event")]),
        ("CMS 2016", C, False, [("r9min", "shower compactness R9, smaller of the two (1 = clean photon)"), ("sieiemax", "shower width, larger of the two"), ("hoemax", "hadronic / electromagnetic energy, larger of the two"), ("isosum", "isolation of the two photons, summed"), ("npv", "number of collision vertices (pile-up)")]),
        ("CMS 2016 (event table)", C2, False, [("njet30", "number of jets above 30 GeV"), ("met", "missing momentum (GeV)"), ("nphot", "number of photons in the event"), ("nel", "number of electrons in the event"), ("nmu", "number of muons in the event")]),
        ("CMS 2016 (photon-type table)", CT, False, [("anypix", "share of pairs where a photon has a pixel seed (electron-like)"), ("anyveto", "share of pairs where a photon fails the electron veto")])]
for rname, (reg, left, right) in REG.items():
    J[rname] = {}; print("\n================ %s region %.1f-%.1f GeV against %.0f-%.0f and %.0f-%.0f GeV ================" % (rname.upper(), *reg, *left, *right))
    for nm, t, atlas, extra in SETS:
        P = props(t, atlas, extra); J[rname][nm] = {}
        if nm.endswith("table)"): P = {lab: t[k] for k, lab in extra if k in t}
        for lab, x in P.items():
            r = compare(x, t["mass"], reg, left, right); J[rname][nm][lab] = r
            print("%-30s %-62s region %8.3f | neighbours %8.3f | %+5.1f sigma%s" % (nm, lab[:62], r["region"], r["neighbours"], r["sigma"], "   <==" if abs(r["sigma"]) >= 2 else ""))
        if "phi1" in t:
            r = chitest(t["run"].astype(int), t["mass"], reg, left, right); J[rname][nm]["runs"] = r; print("%-30s %-62s chi2 %.1f for %d groups | probability %.0f%% that the region follows the neighbours%s" % (nm, "spread over the runs of 2016", r["chi2"], r["ndf"], 100 * r["probability"], "   <==" if r["probability"] < .05 else ""))
            c1, c2 = cells(t)
            for cc, lab in ((c1, "position in the detector, leading photon (48 cells)"), (c2, "position in the detector, second photon (48 cells)")):
                r = chitest(cc, t["mass"], reg, left, right); J[rname][nm][lab] = r; print("%-30s %-62s chi2 %.1f for %d groups | probability %.0f%% | fullest cell %d pairs against %.1f expected%s" % (nm, lab, r["chi2"], r["ndf"], 100 * r["probability"], r["largest_cell_observed"], r["largest_cell_expected"], "   <==" if r["probability"] < .05 else ""))
json.dump(J, open(os.path.join(H, "excess_events_vs_neighbours.json"), "w"), indent=1)
