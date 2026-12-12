"""Compare the official CMS software output (cmssw/out/*.root) with the fixed reader (out/auto/cms12_gamgam_v4), pair by pair.
Official 2012 cut-based photon identification (EGamma group, cone 0.3, rho-corrected particle-flow isolation)."""
import os, sys, glob, json, numpy as np, uproot, awkward as ak
HERE = os.path.dirname(os.path.abspath(__file__)); V4 = os.path.join(HERE, "..", "out", "auto", "cms12_gamgam_v4")
EA = [(1.0, .012, .030, .148), (1.479, .010, .057, .130), (2.0, .014, .039, .112), (2.2, .012, .015, .216), (2.3, .016, .024, .262), (2.4, .020, .039, .260), (9, .012, .072, .266)]
CUT = {"loose": ((.012, 2.6, 3.5, 1.3), (.034, 2.3, 2.9, 1e9)), "medium": ((.011, 1.5, 1.0, .7), (.033, 1.2, 1.5, 1.0)), "tight": ((.011, .7, .4, .5), (.031, .5, 1.5, 1.0))}
def ident(p, rho, wp):
    a = abs(p["sceta"]); ea = next(e for e in EA if a < e[0]); c = CUT[wp][0 if a < 1.479 else 1]
    ch = max(p["pfch"] - rho * ea[1], 0); ne = max(p["pfne"] - rho * ea[2], 0); ph = max(p["pfph"] - rho * ea[3], 0)
    return bool(p["htoe"] < .05 and p["sieie"] < c[0] and ch < c[1] and ne < c[2] + .04 * p["pt"] and ph < c[3] + .005 * p["pt"])
def mass(p, q, ek):
    s = lambda x: x[ek] / x["e"]
    return float(np.sqrt(max(2 * p["pt"] * s(p) * q["pt"] * s(q) * (np.cosh(p["eta"] - q["eta"]) - np.cos(p["phi"] - q["phi"])), 0)))
rows = []
files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "out", "22Jan*.root")))
for f in files:
    name = os.environ.get("V4NAME") or os.path.basename(f)[:-5]
    v = os.path.join(V4, name + ".npz")
    if not os.path.exists(v): continue
    d = np.load(v, allow_pickle=True); r = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}
    a = uproot.open(f)["val/t"].arrays(library="ak"); ev = ak.to_list(a)
    idx = {}
    for i, e in enumerate(ev):
        for j, (et, ph) in enumerate(zip(e["eta"], e["phi"])): idx.setdefault((round(et, 3), round(ph, 3)), []).append((i, j))
    def find(et, ph):
        for de in (0, .001, -.001):
            for dp in (0, .001, -.001):
                k = (round(float(et) + de, 3), round(float(ph) + dp, 3))
                for i, j in idx.get(k, []):
                    if abs(ev[i]["eta"][j] - et) < 2e-4 and abs(ev[i]["phi"][j] - ph) < 2e-4: return i, j
        return None
    for x in r:
        A = find(x[c["eta1"]], x[c["phi1"]]); B = find(x[c["eta2"]], x[c["phi2"]])
        o = {"file": name, "m_v4": float(x[c["mass"]]), "ptpair": float(x[c["ptpair"]]), "dr1": float(x[c["dr1"]]), "dr2": float(x[c["dr2"]]), "found": bool(A and B and A[0] == B[0])}
        if o["found"]:
            e = ev[A[0]]; P = {k: e[k][A[1]] for k in e if isinstance(e[k], list)}; Q = {k: e[k][B[1]] for k in e if isinstance(e[k], list)}
            o.update(run=e["run"], lumi=e["lumi"], event=e["event"], m=mass(P, Q, "e"), m_reg=mass(P, Q, "er2"), m_std=mass(P, Q, "estd"),
                     pix=[P["pix"], Q["pix"]], veto=[P["veto"], Q["veto"]], q=[P["eq"], Q["eq"]], emiss=[P["emiss"], Q["emiss"]], samesc=[P["esamesc"], Q["esamesc"]],
                     r9=[P["r9"], Q["r9"]], sceta=[P["sceta"], Q["sceta"]], pt=[P["pt"], Q["pt"]],
                     **{w: [ident(P, e["rho"], w), ident(Q, e["rho"], w)] for w in CUT}, trig=e["trig"])
        rows.append(o)
json.dump(rows, open(os.path.join(HERE, "compare_rows.json"), "w"))
R = [o for o in rows]; F = [o for o in R if o["found"]]
print(len(files), "files;", len(R), "pairs of the fixed reader;", len(F), "found by the official software")
if F:
    dm = np.array([o["m"] - o["m_v4"] for o in F]); print("mass, official default minus fixed reader: median %.4f, largest |diff| %.3f GeV" % (np.median(dm), np.abs(dm).max()))
    print("regression / default mass ratio: median %.4f" % np.median([o["m_reg"] / o["m"] for o in F]))
    for lab, sel in [("Z window 86-96 default", lambda o: 86 < o["m"] < 96), ("Z window, both electron-matched", lambda o: 86 < o["m"] < 96 and o["dr1"] < .1 and o["dr2"] < .1)]:
        S = [o for o in F if sel(o)]
        if S: print("%s: %d pairs; median mass default %.2f, standard %.2f, regression %.2f" % (lab, len(S), np.median([o["m"] for o in S]), np.median([o["m_std"] for o in S]), np.median([o["m_reg"] for o in S])))
    def table(S, lab):
        n = len(S)
        if not n: print(lab, "0 pairs"); return
        both = lambda k: sum(all(o[k]) for o in S)
        print("%-44s n=%4d | both pass electron veto %4d | both no pixel seed %4d | loose %4d | medium %4d | medium+veto %4d | opposite charge %4d" % (
            lab, n, both("veto"), sum(not any(o["pix"]) for o in S), both("loose"), both("medium"), sum(all(o["medium"]) and all(o["veto"]) for o in S), sum(o["q"][0] * o["q"][1] < 0 for o in S)))
    low = [o for o in F if o["ptpair"] < 5]
    table(F, "all pairs"); table(low, "pair momentum < 5")
    for lo, hi in [(120, 130), (180, 210), (190, 199)]:
        S = [o for o in low if lo < o["m_v4"] < hi]
        table(S, "low momentum, %d-%d GeV" % (lo, hi))
        table([o for o in S if o["dr1"] < .1 and o["dr2"] < .1], "   both electron-matched (fixed reader)")
        table([o for o in S if o["dr1"] >= .1 and o["dr2"] >= .1], "   neither matched (fixed reader)")
