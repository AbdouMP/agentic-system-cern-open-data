"""New, independent muon pairs: CMS 2012 proton-proton collisions at 8 TeV, periods B and C, the public reduced file
Run2012BC_DoubleMuParked_Muons.root (61.5 million events, muons only; CERN Open Data, derived from the DoubleMuParked sample).
For every event with at least two muons: the two muons of highest momentum, each with pT > 20 GeV and |eta| < 2.4.
Kept: pairs with mass above 100 GeV. Columns: mass, pt1, pt2, eta1, eta2, ptpair, qprod (product of the charges).
Read in pieces over XRootD; a piece that fails is tried again. Output: out/auto/cms12_dimuon_open/part_<n>.npz (nothing removed).
usage: cms12_dimuon_open.py"""
import os, sys, time
import numpy as np, awkward as ak, uproot
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out", "auto", "cms12_dimuon_open"); os.makedirs(OUT, exist_ok=True)
URL = "root://eospublic.cern.ch//eos/opendata/cms/derived-data/AOD2NanoAODOutreachTool/Run2012BC_DoubleMuParked_Muons.root"; STEP = 250_000; COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "qprod"]


def piece(t, a, b):
    x = t.arrays(["Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge"], entry_start=a, entry_stop=b, library="ak"); g = (x.Muon_pt > 20) & (abs(x.Muon_eta) < 2.4); ev = ak.sum(g, axis=1) >= 2; x = x[ev]; g = g[ev]
    if len(x) == 0: return np.zeros((0, len(COLS)), np.float32)
    o = ak.argsort(x.Muon_pt[g], ascending=False); f = lambda k: ak.to_numpy(x[k][g][o][:, :2]).astype(float); pt, eta, phi, q = f("Muon_pt"), f("Muon_eta"), f("Muon_phi"), f("Muon_charge")
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0)); pp = np.hypot(pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]), pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]))
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], pp, q[:, 0] * q[:, 1]], axis=1); return r[m > 100].astype(np.float32)


if __name__ == "__main__":
    t = None; n = 61540413; fails = 0; K, N = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    for i, a in enumerate(range(0, n, STEP)):
        if i % N != K: continue
        dest = os.path.join(OUT, "part_%03d.npz" % i)
        if os.path.exists(dest): continue
        for attempt in range(8):
            try:
                if t is None: t = uproot.open(URL, timeout=300, handler=uproot.source.xrootd.XRootDSource)["Events"]
                t0 = time.time(); r = piece(t, a, min(a + STEP, n)); np.savez_compressed(dest, rows=r, cols=COLS, n_events=min(a + STEP, n) - a, source=URL); print(time.strftime("%H:%M"), "done part", i, "of", (n - 1) // STEP + 1, "| events", min(a + STEP, n) - a, "| kept", len(r), "|", round(time.time() - t0), "s", flush=True); break
            except Exception as exc:
                print(time.strftime("%H:%M"), "failed part", i, "attempt", attempt, type(exc).__name__, str(exc)[:120], flush=True); t = None; time.sleep(30 * (attempt + 1))
    print("finished", flush=True)
