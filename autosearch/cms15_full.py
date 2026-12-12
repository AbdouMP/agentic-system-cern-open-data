"""FULL-SPECTRUM reading (all masses, Z boson included). Copy of cms15_run.py with only the mass limit removed; output cms15_gamgam_full.
CMS 2015 period D at 13 TeV (DoubleEG, MiniAOD, CERN record 24132): photon pairs, read column-only over HTTPS.
An independent 13 TeV sample for the candidate near 195-197 GeV. Two tables per file:
  rows_gg  the two leading candidates that pass the electron veto and have no pixel seed (photon pairs, as for 2016)
  rows     the two leading candidates without any veto requirement (all types), with the veto and pixel-seed flags
Loose preselection at reading (pt > 20 GeV, acceptance, H/E < 0.1, shower width < 0.0115 barrel / 0.031 endcap);
isolation and tighter identification are stored and applied in the analysis. Run and luminosity block come from the raw event header.
usage: cms15_run.py K N [MAXFILES]   (worker K of N; no lock files, nothing is removed)"""
import os, sys, json, time
import numpy as np, awkward as ak, uproot
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out", "auto", "cms15_gamgam_full"); os.makedirs(OUT, exist_ok=True)
P = "patPhotons_slimmedPhotons__RECO./patPhotons_slimmedPhotons__RECO.obj/patPhotons_slimmedPhotons__RECO.obj"
B = {"pt": ".m_state.p4Polar_.fCoordinates.fPt", "eta": ".m_state.p4Polar_.fCoordinates.fEta", "phi": ".m_state.p4Polar_.fCoordinates.fPhi", "veto": ".passElectronVeto_", "pix": ".hasPixelSeed_",
     "sieie": ".full5x5_showerShapeBlock_.sigmaIetaIeta", "h1": ".showerShapeBlock_.hcalDepth1OverEcal", "h2": ".showerShapeBlock_.hcalDepth2OverEcal",
     "ch": ".pfIsolation_.chargedHadronIso", "nh": ".pfIsolation_.neutralHadronIso", "ph": ".pfIsolation_.photonIso"}
RHO = "double_fixedGridRhoFastjetAll__RECO./double_fixedGridRhoFastjetAll__RECO.obj"
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "ptpair", "run", "lumi", "rho", "veto1", "veto2", "pix1", "pix2", "sieie1", "sieie2", "hoe1", "hoe2", "ch1", "ch2", "nh1", "nh2", "ph1", "ph2"]
def pairs(a, good, run, lumi, rho):
    ev = ak.sum(good, axis=1) >= 2
    if not int(ak.sum(ev)): return np.zeros((0, len(COLS)), np.float32)
    o = ak.argsort(a["pt"][good][ev], ascending=False); two = lambda k: ak.to_numpy(a[k][good][ev][o][:, :2]).astype(float)
    pt, eta, phi = two("pt"), two("eta"), two("phi"); m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    pp = np.hypot(pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]), pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1])); e = ak.to_numpy(ev)
    X = [two(k) for k in ("veto", "pix", "sieie", "hoe", "ch", "nh", "ph")]
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], phi[:, 0], phi[:, 1], pp, run[e], lumi[e], rho[e]] + [x[:, i] for x in X for i in (0, 1)], axis=1)
    return r[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4)].astype(np.float32)   # FULL spectrum: no lower mass limit
def read(url):
    for attempt in range(5):
        try:
            t = uproot.open(url, timeout=150, handler=uproot.source.http.HTTPSource, num_workers=4)["Events"]; n = t.num_entries
            raw = t.arrays([P + v for v in B.values()] + [RHO], library="ak"); b = t["EventAuxiliary"]; d = np.concatenate([np.frombuffer(b.basket(i).data, dtype=np.uint8) for i in range(b.num_baskets)]); break
        except Exception:
            if attempt == 4: raise
            time.sleep(15 * (attempt + 1))
    L = len(d) // n; rec = d[:n * L].reshape(n, L).astype(np.uint32); be = lambda o: ((rec[:, o] << 24) | (rec[:, o + 1] << 16) | (rec[:, o + 2] << 8) | rec[:, o + 3]).astype(float)
    run, lumi = be(35), be(39)
    if not (250000 < run.min() and run.max() < 262000): run = np.zeros(n); lumi = np.zeros(n)        # header layout not as expected
    a = {k: raw[P + v] for k, v in B.items()}; a["hoe"] = a["h1"] + a["h2"]; rho = ak.to_numpy(raw[RHO]).astype(float)
    ae = abs(a["eta"]); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
    loose = (a["pt"] > 20) & (eb | ee) & (a["hoe"] < 0.1) & ((eb & (a["sieie"] < 0.0115)) | (ee & (a["sieie"] < 0.031)))
    return pairs(a, loose, run, lumi, rho), pairs(a, loose & (a["veto"] == 1) & (a["pix"] == 0), run, lumi, rho), n
if __name__ == "__main__":
    K, N = int(sys.argv[1]), int(sys.argv[2]); mx = int(sys.argv[3]) if len(sys.argv) > 3 else None; done = 0
    for i, u in enumerate(json.load(open(os.path.join(HERE, "units_cms15.json")))):
        if i % N != K: continue
        name = "_".join(u["url"].split("/")[-2:]); dest = os.path.join(OUT, name + ".npz")
        if os.path.exists(dest): continue
        t0 = time.time()
        try:
            r, g, n = read(u["url"]); np.savez_compressed(dest, rows=r, rows_gg=g, cols=COLS, n_events=n, source=u["url"])
            print(time.strftime("%H:%M"), "done", name, n, "events", len(r), "pairs,", len(g), "photon pairs", round(time.time() - t0), "s", flush=True)
        except Exception as exc: print(time.strftime("%H:%M"), "failed", name, type(exc).__name__, str(exc)[:140], flush=True)
        done += 1
        if mx and done >= mx: break
    print("worker", K, "finished", flush=True)
