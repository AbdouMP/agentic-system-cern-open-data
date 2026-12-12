"""Validation of the ATLAS two-photon table against the ATLAS research release (DAOD_PHYSLITE), event by event, for complete runs.
Research files: out/auto/atlas_physlite_gg (atlas_physlite_run.py). Selection rebuilt as in our ntuple reader (reducers.atlas_gamgam):
the two leading photons that pass Tight identification and FixedCutTight isolation (topoetcone40 < 0.022 pT + 2.45 GeV and
ptcone20 < 0.05 pT), |eta| < 2.37 outside 1.37-1.52; then pT1 > 0.35 m, pT2 > 0.25 m, both above 25 GeV, as in the paper.
Ntuple: the 2025 GamGam ntuples of the same periods, re-read here with their event numbers.
Matching by (run, event). Reports: pairs selected in both, only in one, the mass difference, and the low-momentum pairs near 197 and
278 GeV in both. usage: atlas_physlite_validate.py [runs, default 306448,305727,307354]   writes atlas_physlite_validation.json"""
import os, sys, glob, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import awkward as ak, uproot
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "autosearch")); from gentle_open import gopen
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto")
RUNS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "306448,305727,307354").split(",")]
units = [u for u in json.load(open(os.path.join(HERE, "..", "autosearch", "units_atlas_physlite.json"))) if u["run"] in RUNS]


def pair_table(pt, eta, phi, ok):
    """two leading photons among ok (arrays: events x photons), the cuts of the paper; returns mask, mass, pt1, pt2, pair momentum"""
    pt = np.where(ok, pt, -1.0); o = np.argsort(-pt, axis=1); take = lambda x: np.take_along_axis(x, o, axis=1)
    pt, eta, phi = take(pt), take(eta), take(phi); has = pt[:, 1] > 0
    p1, p2 = pt[:, 0], pt[:, 1]; m = np.sqrt(np.maximum(2 * p1 * p2 * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = p1 * np.cos(phi[:, 0]) + p2 * np.cos(phi[:, 1]); py = p1 * np.sin(phi[:, 0]) + p2 * np.sin(phi[:, 1])
    sel = has & (p1 > .35 * m) & (p2 > .25 * m) & (p1 > 25) & (p2 > 25); return sel, m, p1, p2, np.hypot(px, py)


# ---------------- research files
D = []; missing = 0
for u in units:
    f = os.path.join(AUTO, "atlas_physlite_gg", u["url"].split("/")[-1] + ".npz")
    if not os.path.exists(f): missing += 1; continue
    d = np.load(f, allow_pickle=True)
    if "run" in d: D.append({k: d[k] for k in ("pt", "eta", "phi", "tight", "ptcone20", "topoetcone40", "run", "event")})
print("research files of runs %s: %d of %d read" % (RUNS, len(units) - missing, len(units)))
R = {k: np.concatenate([x[k] for x in D]) for k in D[0]}
ae = np.abs(R["eta"]); okR = (R["tight"] > 0) & (R["topoetcone40"] < 0.022 * R["pt"] + 2.45) & (R["ptcone20"] < 0.05 * R["pt"]) & (ae < 2.37) & ~((ae > 1.37) & (ae < 1.52)) & np.isfinite(R["pt"])
sR, mR, aR, bR, qR = pair_table(np.nan_to_num(R["pt"], nan=-1.0), np.nan_to_num(R["eta"]), np.nan_to_num(R["phi"]), okR)
keyR = {(int(r), int(e)): (m, q) for r, e, m, q, s in zip(R["run"], R["event"], mR, qR, sR) if s}

# ---------------- ntuple, the same runs
PER = {"G": (305380, 306451), "I": (307126, 308084), "F": (303943, 304494), "L": (310015, 311481), "K": (309311, 309759), "D": (302737, 303560), "B": (300345, 300908), "A": (296939, 300287), "C": (301912, 302393), "E": (303638, 303892)}
pers = sorted({p for r in RUNS for p, (lo, hi) in PER.items() if lo <= r <= hi}); keyN = {}
for p in pers:
    t = gopen("https://opendata.cern.ch/eos/opendata/atlas/rucio/opendata/ODEO_FEB2025_v0_GamGam_data16_period%s.GamGam.root" % p)["analysis"]
    for a in t.iterate(["runNumber", "eventNumber", "photon_pt", "photon_eta", "photon_phi", "photon_isTightID", "photon_isTightIso"], cut="(runNumber == %s)" % ") | (runNumber == ".join(str(r) for r in RUNS), step_size="15 MB", library="ak"):
        if len(a) == 0: continue
        pad = lambda x, fill: ak.to_numpy(ak.fill_none(ak.pad_none(x, 6, clip=True), fill)).astype(float)
        e_ = np.abs(pad(a.photon_eta, 0.)); ok = (pad(a.photon_isTightID, 0) > 0) & (pad(a.photon_isTightIso, 0) > 0)
        ok = ok & (e_ < 2.37) & ~((e_ > 1.37) & (e_ < 1.52)) & (pad(a.photon_pt, -1.) > 0)
        s, m, p1, p2, q = pair_table(pad(a.photon_pt, -1.), pad(a.photon_eta, 0.), pad(a.photon_phi, 0.), ok)
        for r, e, mm, qq, ss in zip(ak.to_numpy(a.runNumber), ak.to_numpy(a.eventNumber), m, q, s):
            if ss: keyN[(int(r), int(e))] = (mm, qq)
evR = set(zip(R['run'].astype(int).tolist(), R['event'].astype(int).tolist()))   # every event kept from the research files read
both = sorted(set(keyR) & set(keyN)); onlyR = set(keyR) - set(keyN); onlyN = set(keyN) - set(keyR); onlyN_read = onlyN & evR
dm = np.array([keyR[k][0] - keyN[k][0] for k in both]); rel = np.array([(keyR[k][0] - keyN[k][0]) / keyN[k][0] for k in both])
w = lambda tab, lo, hi, qmax: sum(1 for (m, q) in tab.values() if lo <= m <= hi and q < qmax)
out = dict(runs=RUNS, research_files_read=len(units) - missing, research_files=len(units), pairs_research=len(keyR), pairs_ntuple=len(keyN), pairs_both=len(both), only_research=len(onlyR), only_ntuple=len(onlyN), only_ntuple_event_present_in_read_research_files=len(onlyN_read),
           mass_difference_GeV=dict(median=float(np.median(dm)) if len(dm) else None, mean=float(dm.mean()) if len(dm) else None, rms_relative=float(rel.std()) if len(rel) else None, max_abs=float(abs(dm).max()) if len(dm) else None),
           windows={lab: dict(research=w(keyR, lo, hi, q), ntuple=w(keyN, lo, hi, q)) for lab, lo, hi, q in (("150-260 GeV, all momenta", 150, 260, 1e9), ("190-202 GeV, below 5 GeV", 190, 202, 5), ("272-284 GeV, below 5 GeV", 272, 284, 5), ("150-260 GeV, below 5 GeV", 150, 260, 5))})
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "atlas_physlite_validation.json"), "w"), indent=1)
