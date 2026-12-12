"""Wide-mass version of cms16_types.py: the same reading, but keeping pairs from 100 to 800 GeV with pair momentum below 20 GeV,
so that the certified-run list and the pair type can be applied at 278 GeV and above. Output folder cms16_wide.
CMS 2016 at 13 TeV: every pair of photon candidates WITHOUT the electron veto, to see what type the pairs are.
For each candidate keep the electron veto, the pixel seed, and the charge, lost hits and conversion veto of the linked electron.
usage: cms16_wide.py K N   (worker K of N; no lock files, nothing is removed)"""
import os, sys, json, time
import numpy as np, awkward as ak
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import remote
OUT = os.path.join(HERE, "..", "out", "auto", "cms16_wide"); os.makedirs(OUT, exist_ok=True)
BR = ["run", "luminosityBlock", "Photon_pt", "Photon_eta", "Photon_phi", "Photon_mvaID_WP90", "Photon_electronVeto", "Photon_pixelSeed", "Photon_r9", "Photon_electronIdx",
      "Electron_charge", "Electron_lostHits", "Electron_convVeto", "Electron_pt", "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90"]
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "lumi", "trig", "veto1", "veto2", "pix1", "pix2", "q1", "q2", "lost1", "lost2", "cv1", "cv2", "r9_1", "r9_2"]
def chunk(a, keys):
    ae = abs(a.Photon_eta)
    g = a.Photon_mvaID_WP90 & (a.Photon_pt > 20) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5)))
    ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; g = g[ev]
    idx = a.Photon_electronIdx; has = idx >= 0; safe = ak.where(has, idx, 0); ne = ak.num(a.Electron_pt)
    def el(k, fill):
        x = ak.pad_none(a["Electron_" + k], 1, clip=False); v = x[ak.where(has & (safe < ne), safe, 0)]
        return ak.fill_none(ak.where(has & (safe < ne), v, fill), fill)
    X = {"pt": a.Photon_pt, "eta": a.Photon_eta, "phi": a.Photon_phi, "r9": a.Photon_r9, "veto": a.Photon_electronVeto, "pix": a.Photon_pixelSeed,
         "q": el("charge", 0), "lost": el("lostHits", -1), "cv": el("convVeto", -1)}
    P = {k: ak.to_numpy(v[g][:, :2]).astype(float) for k, v in X.items()}
    pt, eta, phi = P["pt"], P["eta"], P["phi"]
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    pp = np.hypot(pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]), pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]))
    tk = "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90"; trig = ak.to_numpy(a[tk]).astype(float) if tk in keys else np.full(len(m), -1.0)
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], pp, ak.to_numpy(a.run).astype(float), ak.to_numpy(a.luminosityBlock).astype(float), trig,
                  P["veto"][:, 0], P["veto"][:, 1], P["pix"][:, 0], P["pix"][:, 1], P["q"][:, 0], P["q"][:, 1], P["lost"][:, 0], P["lost"][:, 1], P["cv"][:, 0], P["cv"][:, 1], P["r9"][:, 0], P["r9"][:, 1]], axis=1)
    return r[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (m > 100) & (m < 800) & (pp < 20)]
if __name__ == "__main__":
    K, N = int(sys.argv[1]), int(sys.argv[2]); limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    units = json.load(open(os.path.join(HERE, "units_cms_gg3.json")))
    for i, u in enumerate(units):
        if i % N != K: continue
        name = os.path.basename(u["url"]); dest = os.path.join(OUT, name + ".npz")
        if os.path.exists(dest): continue
        rows, tot, t0 = [], 0, time.time()
        try:
            for a, keys, pos, tot in remote.iterate(u["url"], "Events", BR, step=100_000, start=0, timeout=150):
                r = chunk(a, keys)
                if r is not None and len(r): rows.append(r.astype(np.float32))
                if limit and pos + len(a) >= limit: print("TEST", pos + len(a), "events", sum(len(x) for x in rows), "kept", round(time.time() - t0), "s", flush=True); print(np.concatenate(rows)[:5]); sys.exit()
            r = np.concatenate(rows) if rows else np.zeros((0, len(COLS)), np.float32)
            np.savez_compressed(dest, rows=r, cols=COLS, n_events=tot, source=u["url"]); print(time.strftime("%H:%M"), "done", name, tot, "events", len(r), "kept", round(time.time() - t0), "s", flush=True)
        except Exception as exc: print(time.strftime("%H:%M"), "failed", name, type(exc).__name__, str(exc)[:160], flush=True)
    print("worker", K, "finished", flush=True)
