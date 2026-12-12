"""Column-only remote processing of ATLAS files for the lepton channels. One worker claims files from a units list
(same lock files as run.py), reads only the columns it needs piece by piece, checkpoints, and writes the same
reduced tables as the download runner.
usage: remote_run.py <units.json> [channel ...]"""
import os, sys, json, time
import numpy as np, awkward as ak
import remote
from reducers import _p4, _mass
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto")
os.makedirs(os.path.join(OUT, "_ckpt"), exist_ok=True)   # checkpoints live apart from finished tables
LEP = ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_type", "lep_charge", "lep_isMediumID", "lep_isLooseIso", "runNumber"]


def _good(a, keys, flavour=None):
    g = (abs(a.lep_type) == flavour) if flavour else (abs(a.lep_type) > 0)
    for k in ("lep_isMediumID", "lep_isLooseIso"):
        if k in keys: g = g & a[k]
    return g


def _pad(x, n):
    return ak.to_numpy(ak.fill_none(ak.pad_none(x, n, clip=True), 0)).astype(float)


def chunk_dilepton(a, keys, flavour):
    g = _good(a, keys, flavour); ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    pt, eta, phi, e, q = (a[k][g][ev] for k in ("lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge"))
    o = ak.argsort(pt, ascending=False)
    pt, eta, phi, e, q = (_pad(x[o], 2) for x in (pt, eta, phi, e, q))
    p = _p4(pt, eta, phi, e); t = p.sum(axis=1); keep = q[:, 0] * q[:, 1] < 0
    return np.stack([_mass(t), pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(t[:, 0], t[:, 1]), ak.to_numpy(a.runNumber[ev]).astype(float)], axis=1)[keep]


def chunk_multilep(a, keys):
    g = _good(a, keys); ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    pt, eta, phi, e, q, ty = (a[k][g][ev] for k in ("lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge", "lep_type"))
    o = ak.argsort(pt, ascending=False)
    pt, eta, phi, e, q, ty = (_pad(x[o], 4) for x in (pt, eta, phi, e, q, ty))
    p = _p4(pt, eta, phi, e)
    nel = (np.abs(ty) == 11).sum(axis=1); nmu = (np.abs(ty) == 13).sum(axis=1)
    msf = np.zeros(len(pt)); memu = np.zeros(len(pt))
    for i in range(4):
        for j in range(i + 1, 4):
            okp = (pt[:, i] > 0) & (pt[:, j] > 0) & (q[:, i] * q[:, j] < 0); mij = _mass(p[:, i] + p[:, j])
            sf = okp & (np.abs(ty[:, i]) == np.abs(ty[:, j])); better = sf & ((msf == 0) | (np.abs(mij - 91.2) < np.abs(msf - 91.2)))
            msf[better] = mij[better]
            df = okp & (np.abs(ty[:, i]) != np.abs(ty[:, j])) & (memu == 0); memu[df] = mij[df]
    m3 = np.where(pt[:, 2] > 0, _mass(p[:, 0] + p[:, 1] + p[:, 2]), 0.0)
    return np.stack([nel, nmu, q.sum(axis=1), pt[:, 0], pt[:, 1], pt[:, 2], msf, memu, m3, ak.to_numpy(a.met[ev]).astype(float),
                     ak.to_numpy(a.jet_n[ev]).astype(float), ak.to_numpy(ak.sum(a.jet_btag_quantile[ev] >= 4, axis=1)).astype(float),
                     ak.to_numpy(ak.sum(a.jet_pt[ev], axis=1)).astype(float), ak.to_numpy(a.runNumber[ev]).astype(float)], axis=1)


DI = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run"]
ML = ["nel", "nmu", "qsum", "pt1", "pt2", "pt3", "m_sf", "m_emu", "m3l", "met", "njet", "nbjet", "ht", "run"]
CH = {"atlas_mumu": (LEP, DI, lambda a, k: chunk_dilepton(a, k, 13)), "atlas_ee": (LEP, DI, lambda a, k: chunk_dilepton(a, k, 11)),
      "atlas_3lep": (LEP + ["met", "jet_n", "jet_pt", "jet_btag_quantile"], ML, chunk_multilep),
      "atlas_2l2j": (LEP + ["met", "jet_n", "jet_pt", "jet_btag_quantile"], ML, chunk_multilep)}

if __name__ == "__main__":
    units = json.load(open(sys.argv[1])); want = set(sys.argv[2:])
    for u in units:
        ch = u["channel"]
        if ch not in CH or (want and ch not in want): continue
        name = os.path.basename(u["url"]); dest = os.path.join(OUT, ch, name + ".npz")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest): continue
        lock = dest + ".lock"; ck = os.path.join(OUT, "_ckpt", os.path.basename(dest) + ".partial.npz")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        br, cols, fn = CH[ch]; rows, start, tot, t0 = [], 0, 0, time.time()
        if os.path.exists(ck):
            d = np.load(ck); rows = [d["rows"]]; start = int(d["pos"])
        try:
            for a, keys, pos, tot in remote.iterate(u["url"], "analysis", br, step=50_000, start=start, timeout=150):
                r = fn(a, keys)
                if r is not None and len(r): rows.append(r.astype(np.float32))
                np.savez(ck, rows=np.concatenate(rows) if rows else np.zeros((0, len(cols)), np.float32), pos=pos + len(a))
            r = np.concatenate(rows) if rows else np.zeros((0, len(cols)), np.float32)
            np.savez_compressed(dest, rows=r, cols=cols, n_events=tot, source=u["url"])
            if os.path.exists(ck): os.remove(ck)
            e = dict(channel=ch, file=name, status="done", events=int(tot), kept=int(len(r)), gb=0.0, method="remote columns", seconds=round(time.time() - t0), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        except Exception as exc:
            e = dict(channel=ch, file=name, status="remote_failed", error=f"{type(exc).__name__}: {str(exc)[:160]}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
        finally:
            if os.path.exists(lock): os.remove(lock)
        with open(os.path.join(OUT, "ledger.jsonl"), "a") as f: f.write(json.dumps(e) + "\n")
        print(json.dumps(e), flush=True)
    print("REMOTE_RUN_DONE", flush=True)
