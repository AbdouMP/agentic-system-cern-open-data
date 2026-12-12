"""FULL-SPECTRUM reading (all masses, Z boson included; electron-like pairs kept, pixel seed in columns pix1, pix2). Copy of cms11_first.py with only those changes; output cms11_gamgam_full.
Copy of cms12_run.py (the FIRST 2012 selection), unchanged except: file list = CMS 2011 photon streams at 7 TeV (records 29 and 282, 4540 files), output cms11_gamgam.
CMS 2012 (8 TeV) two-photon stream in the AOD format, read column-only: an independent data set for the two-photon scan.
Only six to nine small columns of each 1-4 GB file are transferred. One reduced table per file; lock files; ledger.
usage: cms12_run.py [max_files]"""
import os, sys, json, time, urllib.request
import numpy as np, awkward as ak, uproot
from gentle_open import gopen
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto"); DEST = os.path.join(OUT, "cms11_gamgam_full"); os.makedirs(DEST, exist_ok=True)
UNITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "units_cms11.json")
P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"
BR = {"pt": ".pt_", "eta": ".eta_", "phi": ".phi_", "sieie": ".showerShapeBlock_.sigmaIetaIeta", "chiso": ".pfIsolation_.chargedHadronIso", "phoiso": ".pfIsolation_.photonIso", "pix": ".pixelSeed_", "hoe": ".showerShapeBlock_.hcalDepth1OverEcal"}
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "ptpair", "run", "lumi", "sieie1", "sieie2", "chiso1", "chiso2", "phoiso1", "phoiso2", "hoe1", "hoe2", "pix1", "pix2"]
if not os.path.exists(UNITS):
    u = []
    for rid in (29, 282):
        m = json.load(urllib.request.urlopen(f"https://opendata.cern.ch/api/records/{rid}", timeout=90))["metadata"]
        for ix in m["_file_indices"]:
            for f in ix["files"]: u.append(dict(url=f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/"), size=f["size"]))
    json.dump(u, open(UNITS, "w"))
units = json.load(open(UNITS)); limit = int(sys.argv[1]) if len(sys.argv) > 1 else None; done = 0
FAILS = [0]
for u in units:
    if FAILS[0] >= 3: sys.exit(3)   # connection broken (for example after the Mac slept): stop; keep_reader.sh starts a fresh process
    name = u["url"].split("/cms/")[-1].split("/")[0] + "_" + u["url"].split("/Photon/AOD/")[-1].replace("/", "_"); dest = os.path.join(DEST, name + ".npz"); lock = dest + ".lk4"   # new suffix: the old stale .lock files are left untouched and no longer block
    if os.path.exists(dest): continue
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: continue
    t0 = time.time(); e = None
    try:
        for attempt in range(4):
            try:
                f = gopen(u["url"]); t = f["Events"]; keys = set(t.keys(recursive=True))
                want = {k: P + s for k, s in BR.items() if P + s in keys}; a = t.arrays(list(want.values()), library="ak"); n = t.num_entries
                run = lumi = None
                try:
                    aux = t["EventAuxiliary"].array(library="ak"); run = ak.to_numpy(aux["id_"]["run_"]).astype(float); lumi = ak.to_numpy(aux["id_"]["luminosityBlock_"]).astype(float)
                except Exception: pass
                break
            except Exception as exc:
                if attempt == 3: raise
                time.sleep((120 if '429' in str(exc) else 10) * (attempt + 1))   # 429 = the server asks us to slow down
        g = lambda k: a[want[k]]
        ae = abs(g("eta")); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
        good = (g("pt") > 20) & (eb | ee) & ((eb & (g("sieie") < 0.012)) | (ee & (g("sieie") < 0.034))) & ((eb & (g("chiso") < 2.6)) | (ee & (g("chiso") < 2.3)))
        ev = ak.sum(good, axis=1) >= 2; rows = np.zeros((0, len(COLS)))
        if int(ak.sum(ev)):
            o = ak.argsort(g("pt")[good][ev], ascending=False)
            def two(k): return ak.to_numpy(g(k)[good][ev][o][:, :2]).astype(float) if k in want else np.zeros((int(ak.sum(ev)), 2))
            pt, eta, phi = two("pt"), two("eta"), two("phi"); m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
            px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]); evn = ak.to_numpy(ev)
            rr = run[evn] if run is not None else np.zeros(len(m)); ll = lumi[evn] if lumi is not None else np.zeros(len(m)); s, c_, p_, h_ = two("sieie"), two("chiso"), two("phoiso"), two("hoe"); x_ = two("pix")
            rows = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], phi[:, 0], phi[:, 1], np.hypot(px, py), rr, ll, s[:, 0], s[:, 1], c_[:, 0], c_[:, 1], p_[:, 0], p_[:, 1], h_[:, 0], h_[:, 1], x_[:, 0], x_[:, 1]], axis=1)
            rows = rows[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (pt[:, 1] > 25)]   # FULL spectrum: no lower mass limit
        np.savez_compressed(dest, rows=rows.astype(np.float32), cols=COLS, n_events=n, source=u["url"], has_run=run is not None)
        FAILS[0] = 0; e = dict(channel="cms11_gamgam_full", file=name, status="done", events=int(n), kept=int(len(rows)), method="remote columns", seconds=round(time.time() - t0), run_info=run is not None, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception as exc:
        FAILS[0] += 1; e = dict(channel="cms11_gamgam_full", file=name, status="remote_failed", error=f"{type(exc).__name__}: {str(exc)[:160]}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
    finally:
        try: f.close()                                          # close the file: its HTTP connections are released
        except Exception: pass
        if os.path.exists(lock): os.remove(lock)
    with open(os.path.join(OUT, "ledger.jsonl"), "a") as fl: fl.write(json.dumps(e) + "\n")
    print(json.dumps(e), flush=True); done += 1
    if limit and done >= limit: break
print("CMS12_DONE", flush=True)
