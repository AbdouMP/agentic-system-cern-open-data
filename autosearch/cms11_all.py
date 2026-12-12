"""ALL-PARAMETERS reading: every mass, and every simple quantity the file stores for each of the two photons (about 100 per photon:
shower shapes, all isolation sums, energy corrections and errors, positions, flags), plus run, luminosity block, event number, energy
density rho and the number of photon candidates. Same loose preselection as the full-spectrum reading; output cms11_gamgam_all2.
Also the nearest reconstructed electron to each photon (distance, momentum, charge, conversion and track-match quantities): the electron flag.
FULL-SPECTRUM reading (all masses, Z boson included; electron-like pairs kept, pixel seed in columns pix1, pix2). Copy of cms11_first.py with only those changes; output cms11_gamgam_full.
Copy of cms12_run.py (the FIRST 2012 selection), unchanged except: file list = CMS 2011 photon streams at 7 TeV (records 29 and 282, 4540 files), output cms11_gamgam.
CMS 2012 (8 TeV) two-photon stream in the AOD format, read column-only: an independent data set for the two-photon scan.
Only six to nine small columns of each 1-4 GB file are transferred. One reduced table per file; lock files; ledger.
usage: cms12_run.py [max_files]"""
import os, sys, json, time, urllib.request
import numpy as np, awkward as ak, uproot
from gentle_open import gopen
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto"); DEST = os.path.join(OUT, "cms11_gamgam_all2"); os.makedirs(DEST, exist_ok=True)
SSD_DEST = DEST; LOCAL = os.environ.get("ALP_LOCAL_OUT")   # when set, new tables are written to the Mac's own disk (less load on the external SSD); mover script takes them to the SSD later
if LOCAL: DEST = os.path.join(LOCAL, os.path.basename(SSD_DEST)); os.makedirs(DEST, exist_ok=True)
UNITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "units_cms11.json")
P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"
BR = {"pt": ".pt_", "eta": ".eta_", "phi": ".phi_", "sieie": ".showerShapeBlock_.sigmaIetaIeta", "chiso": ".pfIsolation_.chargedHadronIso", "phoiso": ".pfIsolation_.photonIso", "pix": ".pixelSeed_", "hoe": ".showerShapeBlock_.hcalDepth1OverEcal"}
Q = "recoGsfElectrons_gsfElectrons__RECO./recoGsfElectrons_gsfElectrons__RECO.obj/recoGsfElectrons_gsfElectrons__RECO.obj"
EB = {"ept": ".pt_", "eeta": ".eta_", "ephi": ".phi_", "q": ".qx3_", "dist": ".conversionRejection_.dist", "dcot": ".conversionRejection_.dcot", "rad": ".conversionRejection_.radius", "eop": ".trackClusterMatching_.eSuperClusterOverP", "fbrem": ".classVariables_.trackFbrem"}
RHOK = "double_fixedGridRhoFastjetAll__RECO./double_fixedGridRhoFastjetAll__RECO.obj"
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
    if os.path.exists(dest) or os.path.exists(os.path.join(SSD_DEST, name + ".npz")): continue
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: continue
    t0 = time.time(); e = None
    try:
        for attempt in range(4):
            try:
                f = gopen(u["url"]); t = f["Events"]; keys = set(t.keys(recursive=True))
                want = {k: P + s for k, s in BR.items() if P + s in keys}; flat = sorted(k for k in keys if k.startswith(P + ".") and "P4.fCoordinates" not in k and str(t[k].interpretation).startswith("AsJagged(AsDtype")); ek = {k: Q + s_ for k, s_ in EB.items() if Q + s_ in keys}; a = t.arrays(flat + ([RHOK] if RHOK in keys else []) + list(ek.values()), library="ak"); n = t.num_entries
                run = lumi = evno = None
                try:
                    rawa = ak.to_numpy(t["EventAuxiliary"].array(interpretation=uproot.AsJagged(uproot.AsDtype("u1")), library="ak")[:, :48]).astype(np.uint32); be = lambda o_: ((rawa[:, o_] << 24) | (rawa[:, o_ + 1] << 16) | (rawa[:, o_ + 2] << 8) | rawa[:, o_ + 3]).astype(float)
                    run, lumi, evno = be(35), be(39), be(43)   # raw event header: run, luminosity block, event number
                    if not (100000 < run.min() and run.max() < 300000): run = lumi = evno = None
                except Exception: pass
                break
            except Exception as exc:
                if attempt == 3: raise
                time.sleep((120 if '429' in str(exc) else 10) * (attempt + 1))   # 429 = the server asks us to slow down
        g = lambda k: a[want[k]]
        ae = abs(g("eta")); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
        good = (g("pt") > 20) & (eb | ee) & ((eb & (g("sieie") < 0.012)) | (ee & (g("sieie") < 0.034))) & ((eb & (g("chiso") < 2.6)) | (ee & (g("chiso") < 2.3)))
        EL = None
        if len(ek) == len(EB):   # nearest reconstructed electron to each photon candidate: this is the electron flag (the pixelSeed_ leaf is empty in these files)
            E_ = {k: a[v] for k, v in ek.items()}; pe = ak.cartesian([g("eta"), E_["eeta"]], nested=True); pf = ak.cartesian([g("phi"), E_["ephi"]], nested=True); dr = np.hypot(pe["0"] - pe["1"], (pf["0"] - pf["1"] + np.pi) % (2 * np.pi) - np.pi)
            imin = ak.argmin(dr, axis=2); EL = {"dr": ak.fill_none(ak.min(dr, axis=2), 9.0)}; EL.update({k: ak.fill_none(E_[k][imin], -99.0) for k in ("ept", "q", "dist", "dcot", "rad", "eop", "fbrem")})
        ev = ak.sum(good, axis=1) >= 2; rows = np.zeros((0, len(COLS))); cols_out = COLS
        if int(ak.sum(ev)):
            o = ak.argsort(g("pt")[good][ev], ascending=False)
            def two(k): return ak.to_numpy(g(k)[good][ev][o][:, :2]).astype(float) if k in want else np.zeros((int(ak.sum(ev)), 2))
            pt, eta, phi = two("pt"), two("eta"), two("phi"); m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
            px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]); evn = ak.to_numpy(ev)
            z0 = np.zeros(len(m)); rr = run[evn] if run is not None else z0; ll = lumi[evn] if lumi is not None else z0; en = evno[evn] if evno is not None else z0
            rho = ak.to_numpy(a[RHOK])[evn].astype(float) if RHOK in keys else z0; ng = ak.to_numpy(ak.sum(good, axis=1))[evn].astype(float); nall = ak.to_numpy(ak.num(g("pt"), axis=1))[evn].astype(float)
            X = [ak.to_numpy(a[k][good][ev][o][:, :2]).astype(float) for k in flat]; names = [k[len(P) + 1:].replace("_.", "_").replace(".", "_").rstrip("_") for k in flat]
            if EL is not None: X += [ak.to_numpy(EL[k][good][ev][o][:, :2]).astype(float) for k in EL]; names += ["ele_" + k for k in EL]
            cols_out = ["mass", "ptpair", "run", "lumi", "event_hi", "event_lo", "rho", "ngood", "nphotons"] + [nm + "_%d" % i for nm in names for i in (1, 2)]
            rows = np.stack([m, np.hypot(px, py), rr, ll, np.floor(en / 65536.), en % 65536., rho, ng, nall] + [x[:, i] for x in X for i in (0, 1)], axis=1)
            rows = rows[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (pt[:, 1] > 25)]   # FULL spectrum: no lower mass limit
        np.savez_compressed(dest, rows=rows.astype(np.float32), cols=cols_out, n_events=n, source=u["url"], has_run=run is not None)
        FAILS[0] = 0; e = dict(channel="cms11_gamgam_all2", file=name, status="done", events=int(n), kept=int(len(rows)), method="remote columns", seconds=round(time.time() - t0), run_info=run is not None, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception as exc:
        FAILS[0] += 1; e = dict(channel="cms11_gamgam_all2", file=name, status="remote_failed", error=f"{type(exc).__name__}: {str(exc)[:160]}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
    finally:
        try: f.close()                                          # close the file: its HTTP connections are released
        except Exception: pass
        if os.path.exists(lock): os.remove(lock)
    with open(os.path.join(LOCAL or OUT, "ledger.jsonl"), "a") as fl: fl.write(json.dumps(e) + "\n")
    print(json.dumps(e), flush=True); done += 1
    if limit and done >= limit: break
print("CMS12_DONE", flush=True)
