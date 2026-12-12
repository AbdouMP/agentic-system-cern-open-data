"""Third pass of the ATLAS two-photon files: for pairs of low pair momentum between 150 and 260 GeV keep where each photon
went, its isolation, and what else is in the event. Column-only, one file per call, resumable by file.
usage: atlas_gg3.py   (loops over all 16 files)"""
import os, json, time
import numpy as np, awkward as ak
import remote
from reducers import _p4, _mass, _lead
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto", "atlas_gamgam3"); os.makedirs(OUT, exist_ok=True)
BR = ["photon_pt", "photon_eta", "photon_phi", "photon_e", "photon_isTightID", "photon_isTightIso", "photon_ptcone20", "photon_topoetcone40", "photon_n",
      "trigP", "runNumber", "eventNumber", "lep_n", "met", "jet_n"]
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "ptpair", "run", "event_lo", "event_hi", "trig", "ptcone1", "ptcone2", "etcone1", "etcone2", "nphot", "nlep", "met", "njet"]
for u in [x for x in json.load(open("units_atlas.json")) if x["channel"] == "atlas_gamgam"]:
    name = os.path.basename(u["url"]); dest = os.path.join(OUT, name + ".npz"); lock = dest + ".lock"
    if os.path.exists(dest): continue
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: continue
    rows, tot, t0 = [], 0, time.time()
    try:
        for a, keys, pos, tot in remote.iterate(u["url"], "analysis", BR, step=60_000, timeout=150):
            ae = abs(a.photon_eta)
            g = a.photon_isTightID & a.photon_isTightIso & (ae < 2.37) & ~((ae > 1.37) & (ae < 1.52))
            ev = ak.sum(g, axis=1) >= 2
            if not int(ak.sum(ev)): continue
            v = [a[k][g][ev] for k in ("photon_pt", "photon_eta", "photon_phi", "photon_e", "photon_ptcone20", "photon_topoetcone40")]
            o = ak.argsort(v[0], ascending=False)
            pt, eta, phi, e, pc, ec = _lead([x[o] for x in v], 2)
            p = _p4(pt, eta, phi, e); t4 = p.sum(axis=1); m = _mass(t4); pp = np.hypot(t4[:, 0], t4[:, 1]); evn = ak.to_numpy(a.eventNumber[ev]).astype(np.int64)
            r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], phi[:, 0], phi[:, 1], pp, ak.to_numpy(a.runNumber[ev]).astype(float), (evn % 1000000).astype(float), (evn // 1000000).astype(float),
                          ak.to_numpy(a.trigP[ev]).astype(float), pc[:, 0], pc[:, 1], ec[:, 0], ec[:, 1], ak.to_numpy(a.photon_n[ev]).astype(float),
                          ak.to_numpy(a.lep_n[ev]).astype(float), ak.to_numpy(a.met[ev]).astype(float), ak.to_numpy(a.jet_n[ev]).astype(float)], axis=1)
            k = (pt[:, 0] > 0.35 * m) & (pt[:, 1] > 0.25 * m) & (pt[:, 1] > 25) & (m > 150) & (m < 260) & (pp < 12)
            rows.append(r[k].astype(np.float64))
        r = np.concatenate(rows) if rows else np.zeros((0, len(COLS)))
        np.savez_compressed(dest, rows=r, cols=COLS, n_events=tot, source=u["url"]); print(name, tot, "events", len(r), "kept", round(time.time() - t0), "s", flush=True)
    except Exception as exc:
        print(name, "FAILED", type(exc).__name__, str(exc)[:150], flush=True)
    finally:
        if os.path.exists(lock): os.remove(lock)
print("ATLAS_GG3_DONE", flush=True)
