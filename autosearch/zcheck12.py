"""Energy-scale check of the CMS 2012 photon objects used by cms12_run.py: electrons from Z decays reconstructed as photons
(same recoPhotons, same pt_ energy, but WITH a pixel seed). The Z peak position measures the photon energy scale.
Reads a few files spread over the list; writes out/auto/cms12_zcheck/<name>.npz (mass, eta1, eta2, pt1, pt2). usage: zcheck12.py part nparts nfiles"""
import os, sys, json, time
import numpy as np, awkward as ak, uproot
HERE = os.path.dirname(os.path.abspath(__file__)); DEST = os.path.join(HERE, "..", "out", "auto", "cms12_zcheck"); os.makedirs(DEST, exist_ok=True)
P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"
BR = {"pt": ".pt_", "eta": ".eta_", "phi": ".phi_", "sieie": ".showerShapeBlock_.sigmaIetaIeta", "chiso": ".pfIsolation_.chargedHadronIso", "pix": ".pixelSeed_"}
units = json.load(open(os.path.join(HERE, "units_cms12.json"))); part, nparts, nfiles = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
pick = [units[i] for i in np.linspace(40, len(units) - 40, nfiles).astype(int)][part::nparts]
for u in pick:
    name = u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_"); dest = os.path.join(DEST, name + ".npz")
    if os.path.exists(dest): continue
    t0 = time.time()
    try:
        t = uproot.open(u["url"], timeout=150, handler=uproot.source.http.HTTPSource, num_workers=4)["Events"]; a = t.arrays([P + s for s in BR.values()], library="ak"); g = lambda k: a[P + BR[k]]
        ae = abs(g("eta")); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
        good = (g("pt") > 25) & (eb | ee) & ((eb & (g("sieie") < 0.012)) | (ee & (g("sieie") < 0.034))) & ((eb & (g("chiso") < 2.6)) | (ee & (g("chiso") < 2.3)))
        ev = ak.sum(good, axis=1) >= 2; o = ak.argsort(g("pt")[good][ev], ascending=False); two = lambda k: ak.to_numpy(g(k)[good][ev][o][:, :2]).astype(float)
        pt, eta, phi = two("pt"), two("eta"), two("phi"); m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0)); k = (m > 60) & (m < 120)
        np.savez_compressed(dest, mass=m[k], eta1=eta[k, 0], eta2=eta[k, 1], pt1=pt[k, 0], pt2=pt[k, 1], n_events=t.num_entries); print(name, int(k.sum()), "pairs", round(time.time() - t0), "s", flush=True)
    except Exception as exc: print(name, "failed", type(exc).__name__, str(exc)[:120], flush=True)
print("ZCHECK_DONE", flush=True)
