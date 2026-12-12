"""CMS 2016 at 13 TeV: many MORE detector quantities for every selected pair, read again from the NanoAOD files (XRootD route).
Same pair selection as cms16_wide (photon candidates with the 90% identification, pT > 20 GeV, in the calorimeter acceptance,
pT1 > m/3, pT2 > m/4), kept for 100 < m < 450 GeV and pair momentum below 12 GeV. Photon-like and electron-like pairs are both kept
(pixel seed and electron veto stored). Output folder out/auto/cms16_detector, one file per input file; nothing is removed.
Per photon (1, 2): identification score, shower compactness R9, shower width, hadronic/electromagnetic ratio, isolation (all,
charged), energy uncertainty, energy correction, readout gain of the seed crystal, barrel flag, linked jet, electron veto, pixel seed.
Per event: vertices (number, good ones, z, quality), energy density rho, missing momentum (three kinds) and summed energies, soft
track activity (HT and number of soft track-jets), isolated tracks, jets, electrons, muons, secondary vertices, trigger objects,
forward protons in the PPS detector (if present), detector-noise filters, run, luminosity block, event number.
usage: cms16_detector.py K N [limit]"""
import os, sys, json, time
import numpy as np, awkward as ak
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault("ALP_XROOTD", "1"); os.environ.setdefault("ALP_XROOTD_TIMEOUT", "300")
from gentle_open import gopen
OUT = os.path.join(HERE, "..", "out", "auto", "cms16_detector"); os.makedirs(OUT, exist_ok=True); TK = "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90"
PH = ["pt", "eta", "phi", "mvaID", "r9", "sieie", "hoe", "pfRelIso03_all", "pfRelIso03_chg", "energyErr", "eCorr", "seedGain", "isScEtaEB", "jetIdx", "electronVeto", "pixelSeed", "cutBased"]
EV = ["run", "luminosityBlock", "event", "nPhoton", "PV_npvs", "PV_npvsGood", "PV_z", "PV_ndof", "PV_score", "fixedGridRhoFastjetAll", "MET_pt", "MET_sumEt", "MET_significance", "TkMET_pt", "TkMET_sumEt", "CaloMET_sumEt",
      "SoftActivityJetHT", "SoftActivityJetHT2", "SoftActivityJetNjets2", "SoftActivityJetNjets5", "nIsoTrack", "nJet", "nElectron", "nMuon", "nSV", "nOtherPV", "nTrigObj", "nProton_singleRP", "nProton_multiRP",
      "Flag_goodVertices", "Flag_HBHENoiseFilter", "Flag_HBHENoiseIsoFilter", "Flag_EcalDeadCellTriggerPrimitiveFilter", "Flag_eeBadScFilter", "Flag_globalSuperTightHalo2016Filter", "Flag_BadPFMuonFilter", TK]
COLS = ["mass", "ptpair"] + [k + s for k in PH for s in ("_1", "_2")] + EV
def chunk(a, keys):
    ae = abs(a.Photon_eta); g = a.Photon_mvaID_WP90 & (a.Photon_pt > 20) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5))); ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; g = g[ev]; P = {k: ak.to_numpy(a["Photon_" + k][g][:, :2]).astype(float) for k in PH}; pt, eta, phi = P["pt"], P["eta"], P["phi"]
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0)); pp = np.hypot(pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]), pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]))
    E = [ak.to_numpy(a[k]).astype(float) if k in keys else np.full(len(m), np.nan) for k in EV]
    r = np.stack([m, pp] + [P[k][:, i] for k in PH for i in (0, 1)] + E, axis=1); return r[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (m > 100) & (m < 450) & (pp < 12)]
if __name__ == "__main__":
    K, N = int(sys.argv[1]), int(sys.argv[2]); limit = int(sys.argv[3]) if len(sys.argv) > 3 else None; units = json.load(open(os.path.join(HERE, "units_cms_gg3.json"))); fails = 0
    for i, u in enumerate(units):
        if i % N != K: continue
        if fails >= 3: sys.exit(3)
        name = os.path.basename(u["url"]); dest = os.path.join(OUT, name + ".npz")
        if os.path.exists(dest): continue
        rows, t0 = [], time.time()
        try:
            f = gopen(u["url"]); t = f["Events"]; keys = set(t.keys()); br = [b for b in ["Photon_mvaID_WP90"] + ["Photon_" + k for k in PH] + EV if b in keys]; tot = t.num_entries
            for a in t.iterate(br, step_size=150_000, library="ak", entry_stop=limit):
                r = chunk(a, keys)
                if r is not None and len(r): rows.append(r.astype(np.float64))
            r = np.concatenate(rows) if rows else np.zeros((0, len(COLS)))
            if limit: print("TEST", len(r), "kept of", limit, "events", round(time.time() - t0), "s"); print(dict(zip(COLS, np.round(r[0], 3)))); sys.exit()
            np.savez_compressed(dest, rows=r, cols=COLS, n_events=tot, source=u["url"]); print(time.strftime("%H:%M"), "done", name, tot, "events", len(r), "kept", round(time.time() - t0), "s", flush=True); fails = 0; f.close()
        except Exception as exc: fails += 1; print(time.strftime("%H:%M"), "failed", name, type(exc).__name__, str(exc)[:160], flush=True); time.sleep(20)
    print("worker", K, "finished", flush=True)
