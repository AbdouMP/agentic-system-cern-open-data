"""Standard Model prediction for the ATLAS four-lepton spectrum from ATLAS's own simulated samples
(record 93928, exactly4lep skim): same selection as the data, each event weighted by
   mcWeight x cross-section x k-factor x filter efficiency x scale factors x luminosity / sum of weights.
Downloads each small file, reduces it, deletes it. Writes out/auto/mc_atlas_4l.npz (mass, weight, sample id)."""
import os, sys, json, subprocess, urllib.request, time
import numpy as np, uproot, awkward as ak
from reducers import _p4, _mass, _lead, _leptons
LUMI_PB = 36100.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto")
SCR = "/path/to/local_scratch"
m = json.load(urllib.request.urlopen(urllib.request.Request("https://opendata.cern.ch/api/records/93928", headers={"User-Agent": "literature-review-client", "Accept": "application/json"}), timeout=90))["metadata"]
files = [f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/") for f in m["files"] if f["uri"].endswith(".root")]
CACHE = os.path.join(OUT, "mc4l_cache"); os.makedirs(CACHE, exist_ok=True)   # one small table per file, so a restart resumes
rows = []
nfail = 0
for k, url in enumerate(files):
    cfile = os.path.join(CACHE, os.path.basename(url) + ".npy")
    if os.path.exists(cfile):
        a_ = np.load(cfile)
        if len(a_): rows.append(a_)
        continue
    local = os.path.join(SCR, "mc4l__" + os.path.basename(url))
    try:
        got = False
        for attempt in range(300):      # resume from the partial file on every attempt
            rc = subprocess.run(["curl", "-sL", "--fail", "-C", "-", "--speed-limit", "20000", "--speed-time", "25",
                                 "--connect-timeout", "30", "-m", "7200", "-o", local, url]).returncode
            if rc == 0:
                got = True; break
            if rc == 33 or rc == 22:    # server refused the resume or the request: start this file again
                if os.path.exists(local): os.remove(local)
            time.sleep(4)
        if not got:
            print("download failed", os.path.basename(url), flush=True); nfail += 1; continue
        t = uproot.open(local)["analysis"]
        if t.num_entries == 0:
            np.save(cfile, np.zeros((0, 3))); continue
        keys = set(t.keys())
        br = [b for b in ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_type", "lep_charge", "lep_isMediumID", "lep_isLooseIso", "mcWeight", "xsec", "kfac",
                          "filteff", "sum_of_weights", "ScaleFactor_PILEUP", "ScaleFactor_ELE", "ScaleFactor_MUON", "ScaleFactor_LepTRIGGER", "channelNumber"] if b in keys]
        a = t.arrays(br)
        g = _leptons(a, keys); ev = ak.sum(g, axis=1) >= 4
        if int(ak.sum(ev)) == 0:
            np.save(cfile, np.zeros((0, 3))); continue
        pt, eta, phi, e, q, ty = (a[x][g][ev] for x in ("lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge", "lep_type"))
        o = ak.argsort(pt, ascending=False)
        pt, eta, phi, e, q, ty = _lead([pt[o], eta[o], phi[o], e[o], q[o], ty[o]], 4)
        p = _p4(pt, eta, phi, e); m4 = _mass(p.sum(axis=1))
        ok = np.zeros(len(m4), bool)
        for (i, j), (kk, l) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
            ok |= (q[:, i] * q[:, j] < 0) & (q[:, kk] * q[:, l] < 0) & (abs(ty[:, i]) == abs(ty[:, j])) & (abs(ty[:, kk]) == abs(ty[:, l]))
        keep = ok & (q.sum(axis=1) == 0)
        w = np.ones(int(ak.sum(ev)))
        for b in ("mcWeight", "xsec", "kfac", "filteff", "ScaleFactor_PILEUP", "ScaleFactor_ELE", "ScaleFactor_MUON", "ScaleFactor_LepTRIGGER"):
            if b in keys: w = w * ak.to_numpy(a[b][ev]).astype(float)
        w = w * LUMI_PB / ak.to_numpy(a["sum_of_weights"][ev]).astype(float)
        dsid = ak.to_numpy(a["channelNumber"][ev]).astype(float)
        rows.append(np.stack([m4, w, dsid], axis=1)[keep]); np.save(cfile, rows[-1])
    except Exception as exc:
        print("failed", os.path.basename(url), type(exc).__name__, str(exc)[:100], flush=True)
        if "not found" in str(exc): np.save(cfile, np.zeros((0, 3)))      # file without the event tree: nothing to keep
    finally:
        if os.path.exists(local): os.remove(local)
    if k % 40 == 0: print(k, "of", len(files), flush=True)
r = np.concatenate(rows)
np.savez_compressed(os.path.join(OUT, "mc_atlas_4l.npz"), rows=r.astype(np.float64), cols=["mass", "weight", "dsid"], n_failed=nfail)
print("MC_DONE", len(files), "files,", nfail, "download failures,", len(r), "simulated events, total predicted", round(r[:, 1].sum(), 1))
