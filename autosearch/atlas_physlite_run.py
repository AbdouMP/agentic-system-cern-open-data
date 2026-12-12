"""ATLAS research release, DAOD_PHYSLITE 2015-2016 (CERN Open Data records 80000 and 80001, 55620 files): the photons with the
calibration and identification of the collaboration, read column-only over HTTPS (13 small columns of each file).
Kept: events with at least two photons that pass the loose identification, the cleaning, pT > 20 GeV and |eta| < 2.37 outside
1.37-1.52, and whose two leading such photons have a mass above 95 GeV. Stored for the three leading such photons: pT, eta, phi
(GeV), the Tight identification flag and the isolation variables ptcone20, topoetcone20, topoetcone40 (GeV), and run, event
and luminosity block. The selections (ntuple-like: Tight + FixedCutTight; published search: Tight + FixedCutLoose) are applied
afterwards. Lock files and the common ledger as in the CMS readers. Output out/auto/atlas_physlite_gg.
usage: atlas_physlite_run.py [max_files]      environment: RUNS=run1,run2,... reads only these runs; REV=1 reads the list backwards"""
import os, sys, json, time
import numpy as np, awkward as ak, uproot
from gentle_open import gopen
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out", "auto"); DEST = os.path.join(OUT, "atlas_physlite_gg"); os.makedirs(DEST, exist_ok=True)
units = json.load(open(os.path.join(HERE, "units_atlas_physlite.json")))
RUNS = [int(x) for x in os.environ.get("RUNS", "").split(",") if x.strip()]
if RUNS: units = [u for u in units if u["run"] in RUNS]
FIRST = {306448, 305727, 307354}                                    # validation runs first
units = sorted(units, key=lambda u: (u["run"] not in FIRST, u["year"] != 2016, u["run"]))
if os.environ.get("REV"): units = units[::-1]
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None; done = 0
P = "AnalysisPhotonsAuxDyn."; E = "EventInfoAuxDyn."
BR = [P + x for x in ("pt", "eta", "phi", "DFCommonPhotonsIsEMLoose", "DFCommonPhotonsIsEMTight", "DFCommonPhotonsCleaning", "ptcone20", "topoetcone20", "topoetcone40")] + [E + "runNumber", E + "eventNumber", E + "lumiBlock"]
PH = ["pt", "eta", "phi", "tight", "ptcone20", "topoetcone20", "topoetcone40"]
FAILS = [0]
for u in units:
    if FAILS[0] >= 3: sys.exit(3)   # connection broken (for example after the Mac slept): stop; keep_reader.sh starts a fresh process
    name = u["url"].split("/")[-1]; dest = os.path.join(DEST, name + ".npz"); lock = dest + ".lk4"   # new suffix: the old stale .lock files are left untouched and no longer block
    if os.path.exists(dest): continue
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: continue
    t0 = time.time(); e = None
    try:
        for attempt in range(4):
            try:
                f = gopen(u["url"]); t = f["CollectionTree"]; a = t.arrays(BR, library="ak"); n = t.num_entries; break
            except Exception as exc:
                if attempt == 3: raise
                time.sleep((120 if '429' in str(exc) else 10) * (attempt + 1))   # 429 = the server asks us to slow down
        pt = a[P + "pt"] / 1000.; eta = a[P + "eta"]; ae = abs(eta)
        good = (pt > 20) & (ae < 2.37) & ~((ae > 1.37) & (ae < 1.52)) & (a[P + "DFCommonPhotonsIsEMLoose"] > 0) & (a[P + "DFCommonPhotonsCleaning"] > 0)
        ev = ak.sum(good, axis=1) >= 2; ph = {}; rows = None
        if int(ak.sum(ev)):
            o = ak.argsort(pt[good][ev], ascending=False)
            def top3(x): y = ak.pad_none(x[good][ev][o][:, :3], 3, clip=True); return ak.to_numpy(ak.fill_none(y, np.nan)).astype(np.float32)
            ph = {"pt": top3(pt), "eta": top3(eta), "phi": top3(a[P + "phi"]), "tight": top3(a[P + "DFCommonPhotonsIsEMTight"]),
                  "ptcone20": top3(a[P + "ptcone20"] / 1000.), "topoetcone20": top3(a[P + "topoetcone20"] / 1000.), "topoetcone40": top3(a[P + "topoetcone40"] / 1000.)}
            p1, p2 = ph["pt"][:, 0], ph["pt"][:, 1]; d_eta = ph["eta"][:, 0] - ph["eta"][:, 1]; d_phi = ph["phi"][:, 0] - ph["phi"][:, 1]
            m = np.sqrt(np.maximum(2 * p1 * p2 * (np.cosh(d_eta) - np.cos(d_phi)), 0)); keep = m > 95
            evn = ak.to_numpy(ev); ph = {k: v[keep] for k, v in ph.items()}
            ph["run"] = ak.to_numpy(a[E + "runNumber"])[evn][keep].astype(np.int64); ph["event"] = ak.to_numpy(a[E + "eventNumber"])[evn][keep].astype(np.int64); ph["lumi"] = ak.to_numpy(a[E + "lumiBlock"])[evn][keep].astype(np.int64)
        kept = len(ph.get("run", []))
        np.savez_compressed(dest, n_events=n, source=u["url"], file_run=u["run"], year=u["year"], **({k: ph[k] for k in PH + ["run", "event", "lumi"]} if kept else {}))
        FAILS[0] = 0; e = dict(channel="atlas_physlite_gg", file=name, run=u["run"], status="done", events=int(n), kept=int(kept), method="remote columns", seconds=round(time.time() - t0), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception as exc:
        FAILS[0] += 1; e = dict(channel="atlas_physlite_gg", file=name, run=u["run"], status="remote_failed", error=f"{type(exc).__name__}: {str(exc)[:160]}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
    finally:
        try: f.close()                                          # close the file: its HTTP connections are released
        except Exception: pass
        if os.path.exists(lock): os.remove(lock)
    with open(os.path.join(OUT, "ledger.jsonl"), "a") as fl: fl.write(json.dumps(e) + "\n")
    print(json.dumps(e), flush=True); done += 1
    if limit and done >= limit: break
print("ATLAS_PHYSLITE_DONE", flush=True)
