"""Are the 2012 'electron pairs' near 190-200 GeV true electrons or converted photons? Re-read the period B files that contain
both-matched pairs at 180-210 GeV (pair momentum < 5 GeV) and keep, for the electron matched to each photon object: charge,
conversion-partner distance (dist, dcot), conversion radius, cluster energy over track momentum, and bremsstrahlung fraction.
Same pair selection as cms12_v4.py. Pairs kept from 70 GeV, so Z electrons in the same files serve as the reference for true
electrons. Output out/auto/cms12_echeck/<name>.npz. One request at a time with retries."""
import os, sys, json, time, glob
import numpy as np, awkward as ak, uproot
HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "..", "out", "auto"); DEST = os.path.join(O, "cms12_echeck"); os.makedirs(DEST, exist_ok=True)
P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"; Q = "recoGsfElectrons_gsfElectrons__RECO./recoGsfElectrons_gsfElectrons__RECO.obj/recoGsfElectrons_gsfElectrons__RECO.obj"
PB = {"pt": ".pt_", "eta": ".eta_", "phi": ".phi_", "sieie": ".showerShapeBlock_.sigmaIetaIeta", "trk": ".isolationR04_.trkSumPtHollowCone"}
EB = {"ept": ".pt_", "eeta": ".eta_", "ephi": ".phi_", "q": ".qx3_", "dist": ".conversionRejection_.dist", "dcot": ".conversionRejection_.dcot", "rad": ".conversionRejection_.radius", "eop": ".trackClusterMatching_.eSuperClusterOverP", "fbrem": ".classVariables_.trackFbrem"}
COLS = ["mass", "ptpair", "pt1", "pt2", "eta1", "eta2", "dr1", "dr2", "q1", "q2", "dist1", "dist2", "dcot1", "dcot2", "rad1", "rad2", "eop1", "eop2", "fbrem1", "fbrem2"]
U = {u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_"): u["url"] for u in json.load(open(os.path.join(HERE, "units_cms12.json")))}
todo = []
for f in sorted(glob.glob(os.path.join(O, "cms12_gamgam_v4", "*.npz"))):
    n = os.path.basename(f)[:-4]
    if n not in U or "Run2012B" not in U[n]: continue
    d = np.load(f, allow_pickle=True); r = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}
    if len(r) and (((r[:, c["dr1"]] < 0.1) & (r[:, c["dr2"]] < 0.1) & (r[:, c["ptpair"]] < 5) & (r[:, c["mass"]] > 180) & (r[:, c["mass"]] < 210)).any()): todo.append(n)
print(len(todo), "period B files contain both-matched pairs at 180-210 GeV", flush=True)
def read(url):
    t = uproot.open(url, timeout=150, handler=uproot.source.http.HTTPSource, num_workers=2)["Events"]; a = t.arrays([P + s for s in PB.values()] + [Q + s for s in EB.values()], library="ak")
    g = lambda k: a[(P + PB[k]) if k in PB else (Q + EB[k])]; ae = abs(g("eta")); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
    good = (g("pt") > 20) & (eb | ee) & ((eb & (g("sieie") < 0.012)) | (ee & (g("sieie") < 0.034))) & ((eb & (g("trk") < 2.6)) | (ee & (g("trk") < 2.3)))
    ek = g("ept") > 10; E = {k: g(k)[ek] for k in EB}
    pe = ak.cartesian([g("eta"), E["eeta"]], nested=True); pf = ak.cartesian([g("phi"), E["ephi"]], nested=True); dr = np.hypot(pe["0"] - pe["1"], (pf["0"] - pf["1"] + np.pi) % (2 * np.pi) - np.pi)
    imin = ak.argmin(dr, axis=2); mdr = ak.fill_none(ak.min(dr, axis=2), 9.0); att = {k: ak.fill_none(E[k][imin], -99.0) for k in ("q", "dist", "dcot", "rad", "eop", "fbrem")}
    ev = ak.sum(good, axis=1) >= 2
    if not int(ak.sum(ev)): return np.zeros((0, len(COLS))), t.num_entries
    o = ak.argsort(g("pt")[good][ev], ascending=False); two = lambda x: ak.to_numpy(x[good][ev][o][:, :2]).astype(float)
    pt, eta, phi = two(g("pt")), two(g("eta")), two(g("phi")); m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]); D = two(mdr); A = {k: two(v) for k, v in att.items()}
    rows = np.stack([m, np.hypot(px, py), pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], D[:, 0], D[:, 1]] + [A[k][:, i] for k in ("q", "dist", "dcot", "rad", "eop", "fbrem") for i in (0, 1)], axis=1)
    return rows[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (pt[:, 1] > 25) & (m > 70)], t.num_entries
if os.environ.get("REV"): todo = todo[::-1]
lim = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9; done = 0
for n in todo:
    dest = os.path.join(DEST, n + ".npz")
    if os.path.exists(dest): continue
    for attempt in range(6):
        try:
            rows, ne = read(U[n]); np.savez_compressed(dest, rows=rows.astype(np.float32), cols=COLS, n_events=ne); print(n, ne, "events", len(rows), "pairs", flush=True); done += 1; break
        except Exception as exc: print(n, "attempt", attempt + 1, "failed", type(exc).__name__, str(exc)[:100], flush=True); time.sleep(30)
    if done >= lim: break
print("ECHECK_DONE", flush=True)
