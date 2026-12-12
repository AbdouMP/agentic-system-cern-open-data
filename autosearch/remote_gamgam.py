"""Two-photon reduction of one ATLAS file by remote column reading (no full download). Same output as
reducers.atlas_gamgam, written to out/auto/atlas_gamgam/<file>.npz. Progress is checkpointed, so it resumes.
usage: remote_gamgam.py <period, e.g. data16_periodL>"""
import os, sys, json, time
import numpy as np, awkward as ak
import remote
from reducers import _p4, _mass, _lead
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto")
os.makedirs(os.path.join(OUT, "_ckpt"), exist_ok=True)   # checkpoints live apart from finished tables
period = sys.argv[1]
name = f"ODEO_FEB2025_v0_GamGam_{period}.GamGam.root"
url = "https://opendata.cern.ch/eos/opendata/atlas/rucio/opendata/" + name
dest = os.path.join(OUT, "atlas_gamgam", name + ".npz"); ck = os.path.join(OUT, "_ckpt", os.path.basename(dest) + ".partial.npz"); lock = dest + ".lock"
if os.path.exists(dest): sys.exit()
open(lock, "w").close()
rows, start = [], 0
if os.path.exists(ck):
    d = np.load(ck); rows = [d["rows"]]; start = int(d["pos"])
BR = ["photon_pt", "photon_eta", "photon_phi", "photon_e", "photon_isTightID", "photon_isTightIso", "trigP", "runNumber", "lep_n", "met", "jet_n", "jet_btag_quantile"]
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "trig", "nlep", "met", "njet", "nbjet"]
t0 = time.time(); tot = 0
for a, keys, pos, tot in remote.iterate(url, "analysis", BR, step=60_000, start=start, timeout=150):
    ae = abs(a.photon_eta)
    g = a.photon_isTightID & a.photon_isTightIso & (ae < 2.37) & ~((ae > 1.37) & (ae < 1.52))
    ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)):
        pt, eta, phi, e = (a[k][g][ev] for k in ("photon_pt", "photon_eta", "photon_phi", "photon_e"))
        o = ak.argsort(pt, ascending=False)
        pt, eta, phi, e = _lead([pt[o], eta[o], phi[o], e[o]], 2)
        p = _p4(pt, eta, phi, e); t4 = p.sum(axis=1)
        rows.append(np.stack([_mass(t4), pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(t4[:, 0], t4[:, 1]),
                              ak.to_numpy(a.runNumber[ev]).astype(float), ak.to_numpy(a.trigP[ev]).astype(float),
                              ak.to_numpy(a.lep_n[ev]).astype(float), ak.to_numpy(a.met[ev]).astype(float), ak.to_numpy(a.jet_n[ev]).astype(float),
                              ak.to_numpy(ak.sum(a.jet_btag_quantile[ev] >= 4, axis=1)).astype(float)], axis=1).astype(np.float32))
    done = pos + len(a)
    np.savez(ck, rows=np.concatenate(rows) if rows else np.zeros((0, 12), np.float32), pos=done)
    print(f"{period}: {done}/{tot} events, {time.time() - t0:.0f} s", flush=True)
r = np.concatenate(rows) if rows else np.zeros((0, 12), np.float32)
np.savez_compressed(dest, rows=r, cols=COLS, n_events=tot, source=url)
os.remove(ck); os.remove(lock)
with open(os.path.join(OUT, "ledger.jsonl"), "a") as f:
    f.write(json.dumps(dict(channel="atlas_gamgam", file=name, status="done", events=int(tot), kept=int(len(r)), gb=0.0, method="remote columns", time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
print("REMOTE_DONE", period, tot, len(r))
