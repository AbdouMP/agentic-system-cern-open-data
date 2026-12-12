"""ATLAS four-lepton open data again, this time keeping the transverse momentum of the FOUR-LEPTON SYSTEM (the stored pt4 was
the momentum of the softest lepton). Same selection as reducers.atlas_4l. Output out/auto/atlas_4l_sys/<name>.npz
with columns mass, ptsys, mpair_hi, mpair_lo, ptsoft, run. One request at a time with slow retries (the portal limits requests)."""
import os, json, time, numpy as np, awkward as ak, uproot
import reducers as R
HERE = os.path.dirname(os.path.abspath(__file__)); DEST = os.path.join(HERE, "..", "out", "auto", "atlas_4l_sys"); os.makedirs(DEST, exist_ok=True)
U = [u for u in json.load(open(os.path.join(HERE, "units_atlas.json"))) if u.get("channel") == "atlas_4l"]


def read(url):
    t = uproot.open(url, timeout=150, handler=uproot.source.http.HTTPSource, num_workers=1)["analysis"]; keys = set(t.keys())
    br = [b for b in ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_type", "lep_charge", "lep_isMediumID", "lep_isLooseIso", "runNumber"] if b in keys]; out = []; n = 0
    for a in t.iterate(br, step_size="300 MB"):
        n += len(a); g = R._leptons(a, keys); ev = ak.sum(g, axis=1) >= 4
        pt, eta, phi, e, q, ty = (a[k][g][ev] for k in ("lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge", "lep_type")); o = ak.argsort(pt, ascending=False)
        pt, eta, phi, e, q, ty = R._lead([pt[o], eta[o], phi[o], e[o], q[o], ty[o]], 4); p = R._p4(pt, eta, phi, e); m4 = R._mass(p.sum(axis=1))
        px = (pt * np.cos(phi)).sum(axis=1); py = (pt * np.sin(phi)).sum(axis=1); best = np.full((len(m4), 2), -1.0)
        for (i, j), (k, l) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
            ok = (q[:, i] * q[:, j] < 0) & (q[:, k] * q[:, l] < 0) & (abs(ty[:, i]) == abs(ty[:, j])) & (abs(ty[:, k]) == abs(ty[:, l])); ma = R._mass(p[:, i] + p[:, j]); mb = R._mass(p[:, k] + p[:, l])
            better = ok & ((best[:, 0] < 0) | (np.abs(ma - mb) < np.abs(best[:, 0] - best[:, 1]))); best[better, 0] = np.maximum(ma, mb)[better]; best[better, 1] = np.minimum(ma, mb)[better]
        keep = (q.sum(axis=1) == 0) & (best[:, 0] > 0)
        out.append(np.stack([m4, np.hypot(px, py), best[:, 0], best[:, 1], pt[:, 3], ak.to_numpy(a.runNumber[ev]).astype(float)], axis=1)[keep])
    return (np.concatenate(out) if out else np.zeros((0, 6))), n


for u in U:
    name = u["url"].split("/")[-1]; dest = os.path.join(DEST, name + ".npz")
    if os.path.exists(dest): continue
    for attempt in range(8):
        try:
            rows, n = read(u["url"])
            np.savez_compressed(dest, rows=rows.astype(np.float32), cols=["mass", "ptsys", "mpair_hi", "mpair_lo", "ptsoft", "run"], n_events=n, source=u["url"])
            print(name, n, "events", len(rows), "candidates", flush=True); break
        except Exception as exc:
            print(name, "attempt", attempt + 1, "failed", type(exc).__name__, str(exc)[:80], flush=True); time.sleep(40)
print("DONE", flush=True)
