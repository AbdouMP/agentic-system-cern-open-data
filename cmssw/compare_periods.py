"""Compare the official CMS software output (cmssw/out/*.root) with the fixed reader, pair by pair, for the files of
files_all_periods.txt (2012 A, C, D and 2011 A, B). Same matching as compare.py (photon direction within 2e-4), one result per period.
Writes validation_summary_all_periods.json and compare_rows_all_periods.json. Nothing of the period-B comparison is overwritten."""
import os, json, numpy as np, uproot, awkward as ak
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto")
FOLDERS = ["cms12_gamgam_v4", "cms12a_gamgam_v4", "cms11_gamgam_v4"]
def mass(p, q):
    return float(np.sqrt(max(2 * p["pt"] * q["pt"] * (np.cosh(p["eta"] - q["eta"]) - np.cos(p["phi"] - q["phi"])), 0)))
rows = []; nfiles = {}; waiting = []
for line in open(os.path.join(HERE, "files_all_periods.txt")):
    name, url = line.split(); period = url.split("/cms/")[1].split("/")[0]
    f = os.path.join(HERE, "out", name + ".root")
    v = next((os.path.join(AUTO, d, name + ".npz") for d in FOLDERS if os.path.exists(os.path.join(AUTO, d, name + ".npz"))), None)
    if not os.path.exists(f) or v is None: waiting.append(name); continue
    nfiles[period] = nfiles.get(period, 0) + 1
    d = np.load(v, allow_pickle=True); r = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
    a = uproot.open(f)["val/t"].arrays(["run", "lumi", "event", "pt", "eta", "phi", "veto"], library="ak"); ev = ak.to_list(a)
    idx = {}
    for i, e in enumerate(ev):
        for j, (et, ph) in enumerate(zip(e["eta"], e["phi"])): idx.setdefault((round(et, 3), round(ph, 3)), []).append((i, j))
    def find(et, ph):
        for de in (0, .001, -.001):
            for dp in (0, .001, -.001):
                for i, j in idx.get((round(float(et) + de, 3), round(float(ph) + dp, 3)), []):
                    if abs(ev[i]["eta"][j] - et) < 2e-4 and abs(ev[i]["phi"][j] - ph) < 2e-4: return i, j
        return None
    for x in r:
        A = find(x[c["eta1"]], x[c["phi1"]]); B = find(x[c["eta2"]], x[c["phi2"]])
        o = {"period": period, "file": name, "m_reader": float(x[c["mass"]]), "ptpair": float(x[c["ptpair"]]), "found": bool(A and B and A[0] == B[0])}
        if o["found"]:
            e = ev[A[0]]; P = {k: e[k][A[1]] for k in ("pt", "eta", "phi", "veto")}; Q = {k: e[k][B[1]] for k in ("pt", "eta", "phi", "veto")}
            o.update(m_official=mass(P, Q), veto=[bool(P["veto"]), bool(Q["veto"])], run=e["run"], lumi=e["lumi"])
        rows.append(o)
json.dump(rows, open(os.path.join(HERE, "compare_rows_all_periods.json"), "w"))
def summary(S, n):
    F = [o for o in S if o["found"]]; U = [o for o in S if not o["found"]]
    dm = np.array([o["m_official"] - o["m_reader"] for o in F]) if F else np.zeros(1)
    return {"files": n, "pairs": len(S), "matched_pairs": len(F), "unmatched_pairs": len(U), "unmatched_pairs_below_85_GeV": sum(o["m_reader"] < 85 for o in U),
            "unmatched_pairs_at_or_above_85_GeV": sum(o["m_reader"] >= 85 for o in U),
            "largest_mass_difference_GeV": float(np.abs(dm).max()), "median_mass_difference_GeV": float(np.median(dm)),
            "matched_pairs_190_203_GeV_momentum_below_5_GeV": sum(190 <= o["m_reader"] < 203 and o["ptpair"] < 5 for o in F),
            "of_these_both_pass_electron_veto": sum(190 <= o["m_reader"] < 203 and o["ptpair"] < 5 and all(o["veto"]) for o in F)}
out = {p: summary([o for o in rows if o["period"] == p], nfiles[p]) for p in sorted(nfiles)}
out["total"] = summary(rows, sum(nfiles.values())); out["files_not_yet_available"] = len(waiting)
json.dump(out, open(os.path.join(HERE, "validation_summary_all_periods.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
