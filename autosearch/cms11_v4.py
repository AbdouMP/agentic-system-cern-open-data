"""Copy of cms12_v4.py (the SECOND 2012 selection, with electron matching), unchanged except: file list = CMS 2011 photon streams at 7 TeV (records 29 and 282), output cms11_gamgam_v4.
FIXED reader (v4): as v2 (electron matching) but with the DETECTOR-BASED isolation, because the particle-flow isolation stored in
the 2012 AOD is zero for every photon. chiso = track isolation (hollow cone 0.4), phoiso = ECAL isolation, hcaliso = HCAL isolation;
the track isolation cut (2.6 / 2.3 GeV) is applied at reading, the others are stored for the analysis. List read FORWARD (period B first).
Output cms12_gamgam_v4. Earlier text follows.
CORRECTED reader (v2) with electron matching: min delta R of each photon to a gsfElectron with pt > 10 GeV (dr1, dr2; 9 = none).
Reads the file list from the END backwards (Run2012D first), so its first files are ones the first reader has not reached.
Pairs kept from 70 GeV (Z peak for the energy scale). Output out/auto/cms12_gamgam_v2. Original text follows.
CMS 2012 (8 TeV) two-photon stream in the AOD format, read column-only: an independent data set for the two-photon scan.
Only six to nine small columns of each 1-4 GB file are transferred. One reduced table per file; lock files; ledger.
usage: cms12_run.py [max_files]"""
import os, sys, json, time, urllib.request
import numpy as np, awkward as ak, uproot
from gentle_open import gopen
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto"); DEST = os.path.join(OUT, "cms11_gamgam_v4"); os.makedirs(DEST, exist_ok=True)
UNITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "units_cms11.json")
P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"
BR = {"pt": ".pt_", "eta": ".eta_", "phi": ".phi_", "sieie": ".showerShapeBlock_.sigmaIetaIeta", "chiso": ".isolationR04_.trkSumPtHollowCone", "phoiso": ".isolationR04_.ecalRecHitSumEt", "hcal": ".isolationR04_.hcalTowerSumEt", "pix": ".pixelSeed_", "hoe": ".showerShapeBlock_.hcalDepth1OverEcal"}
Q = "recoGsfElectrons_gsfElectrons__RECO./recoGsfElectrons_gsfElectrons__RECO.obj/recoGsfElectrons_gsfElectrons__RECO.obj"
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "ptpair", "run", "lumi", "sieie1", "sieie2", "chiso1", "chiso2", "phoiso1", "phoiso2", "hoe1", "hoe2", "dr1", "dr2", "hcaliso1", "hcaliso2"]
if not os.path.exists(UNITS):
    u = []
    for rid in (29, 282):
        m = json.load(urllib.request.urlopen(f"https://opendata.cern.ch/api/records/{rid}", timeout=90))["metadata"]
        for ix in m["_file_indices"]:
            for f in ix["files"]: u.append(dict(url=f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/"), size=f["size"]))
    json.dump(u, open(UNITS, "w"))
units = json.load(open(UNITS))[::(-1 if os.environ.get("REV") else 1)]; limit = int(sys.argv[1]) if len(sys.argv) > 1 else None; done = 0
FAILS = [0]
for u in units:
    if FAILS[0] >= 3: sys.exit(3)   # connection broken (for example after the Mac slept): stop; keep_reader.sh starts a fresh process
    name = u["url"].split("/cms/")[-1].split("/")[0] + "_" + u["url"].split("/Photon/AOD/")[-1].replace("/", "_"); dest = os.path.join(DEST, name + ".npz"); lock = dest + ".lk5"   # new suffix: the old stale .lock files are left untouched and no longer block
    if os.path.exists(dest): continue
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: continue
    t0 = time.time(); e = None
    try:
        for attempt in range(4):
            try:
                f = gopen(u["url"]); t = f["Events"]; keys = set(t.keys(recursive=True))
                want = {k: P + s for k, s in BR.items() if P + s in keys}; a = t.arrays(list(want.values()) + [Q + ".pt_", Q + ".eta_", Q + ".phi_"], library="ak"); n = t.num_entries
                run = lumi = None
                break
            except Exception as exc:
                if attempt == 3: raise
                time.sleep((120 if '429' in str(exc) else 10) * (attempt + 1))   # 429 = the server asks us to slow down
        g = lambda k: a[want[k]]
        ae = abs(g("eta")); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
        good = (g("pt") > 20) & (eb | ee) & ((eb & (g("sieie") < 0.012)) | (ee & (g("sieie") < 0.034))) & ((eb & (g("chiso") < 2.6)) | (ee & (g("chiso") < 2.3)))
        ek = a[Q + ".pt_"] > 10; pe = ak.cartesian([g("eta"), a[Q + ".eta_"][ek]], nested=True); pf = ak.cartesian([g("phi"), a[Q + ".phi_"][ek]], nested=True)
        mdr = ak.fill_none(ak.min(np.hypot(pe["0"] - pe["1"], (pf["0"] - pf["1"] + np.pi) % (2 * np.pi) - np.pi), axis=2), 9.0)
        ev = ak.sum(good, axis=1) >= 2; rows = np.zeros((0, len(COLS)))
        if int(ak.sum(ev)):
            o = ak.argsort(g("pt")[good][ev], ascending=False)
            def two(k): return ak.to_numpy(g(k)[good][ev][o][:, :2]).astype(float) if k in want else np.zeros((int(ak.sum(ev)), 2))
            pt, eta, phi = two("pt"), two("eta"), two("phi"); m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
            px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]); evn = ak.to_numpy(ev)
            rr = run[evn] if run is not None else np.zeros(len(m)); ll = lumi[evn] if lumi is not None else np.zeros(len(m)); s, c_, p_, h_ = two("sieie"), two("chiso"), two("phoiso"), two("hoe"); dr_ = ak.to_numpy(mdr[good][ev][o][:, :2]).astype(float); hc_ = two("hcal")
            rows = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], phi[:, 0], phi[:, 1], np.hypot(px, py), rr, ll, s[:, 0], s[:, 1], c_[:, 0], c_[:, 1], p_[:, 0], p_[:, 1], h_[:, 0], h_[:, 1], dr_[:, 0], dr_[:, 1], hc_[:, 0], hc_[:, 1]], axis=1)
            rows = rows[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (pt[:, 1] > 25) & (m > 70)]
        np.savez_compressed(dest, rows=rows.astype(np.float32), cols=COLS, n_events=n, source=u["url"], has_run=run is not None)
        FAILS[0] = 0; e = dict(channel="cms11_gamgam_v4", file=name, status="done", events=int(n), kept=int(len(rows)), method="remote columns", seconds=round(time.time() - t0), run_info=run is not None, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception as exc:
        FAILS[0] += 1; e = dict(channel="cms11_gamgam_v4", file=name, status="remote_failed", error=f"{type(exc).__name__}: {str(exc)[:160]}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
    finally:
        try: f.close()                                          # close the file: its HTTP connections are released
        except Exception: pass
        if os.path.exists(lock): os.remove(lock)
    with open(os.path.join(OUT, "ledger.jsonl"), "a") as fl: fl.write(json.dumps(e) + "\n")
    print(json.dumps(e), flush=True); done += 1
    if limit and done >= limit: break
print("CMS12V4_DONE", flush=True)
