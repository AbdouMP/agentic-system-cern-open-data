"""Particle-level stand-in for the DELPHI detector, producing the same event table as delphi_data.py,
for the comparison with the DELPHI 1994 data and for a first signal efficiency.

This is NOT the DELPHI detector simulation (that exists in the DELPHI software and is the next step).
Acceptance and resolutions are round numbers for DELPHI:
  charged particles  p > 0.4 GeV, |cos theta| < 0.94, momentum exact
  photons            E > 0.5 GeV in the barrel calorimeter HPC (|cos| < 0.73, sigma_E/E = 32%/sqrt(E) (+) 4.3%)
                     or the forward calorimeter FEMC (0.80 < |cos| < 0.985, 12%/sqrt(E) (+) 3%);
                     photons closer than 20 mrad are one cluster
  neutral hadrons    E > 1 GeV, |cos| < 0.98, sigma_E/E = 112%/sqrt(E)
Hadronic selection: at least 5 charged particles and charged energy above 12% of the collision energy.

usage: delphi_sim.py bkg <nevents> <seed> <out.npz>
       delphi_sim.py sig <ma> <gg|bb> <nevents> <seed> <out.npz>
"""
import os, sys, math
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import delphi_data as dd
from gen import write_lhe, make_pythia
from fastjet import _swig as fj

ECM = 91.28
MERGE = 0.020


def detector(ev, rng):
    ch, ph, nh = [], [], []
    for i in range(ev.size()):
        q = ev[i]
        if not q.isFinal():
            continue
        ida = q.idAbs()
        if ida in (12, 14, 16):
            continue
        pa = q.pAbs()
        if pa <= 0:
            continue
        cos = q.pz() / pa
        if q.charge() != 0:
            if pa > 0.4 and abs(cos) < 0.94:
                ch.append((q.px(), q.py(), q.pz(), q.e(), q.charge(), 0.0, 0.0, 0.0, 0.0, 0.0))
        elif q.id() == 22:
            if q.e() > 0.3 and (abs(cos) < 0.73 or 0.80 < abs(cos) < 0.985):
                ph.append((q.px(), q.py(), q.pz(), q.e()))
        else:
            if q.e() > 1.0 and abs(cos) < 0.98:
                e = q.e(); es = max(rng.normal(e, 1.12 * math.sqrt(e)), 0.0)
                if es > 0.5:
                    f = es / e
                    nh.append((q.px() * f, q.py() * f, q.pz() * f, es, 0.0, 0.0, 0.0, 0.0, es, 0.0))
    rows = ch + nh
    if ph:
        a = np.array(ph); order = np.argsort(-a[:, 3]); a = a[order]
        d = a[:, :3] / np.linalg.norm(a[:, :3], axis=1)[:, None]
        used = np.zeros(len(a), bool)
        for k in range(len(a)):
            if used[k]:
                continue
            close = (~used) & (d @ d[k] > math.cos(MERGE)); used |= close
            tot = a[close].sum(axis=0); e = tot[3]
            cos = tot[2] / max(np.linalg.norm(tot[:3]), 1e-9)
            barrel = abs(cos) < 0.73
            res = math.hypot(0.32 / math.sqrt(e), 0.043) if barrel else math.hypot(0.12 / math.sqrt(e), 0.03)
            es = max(rng.normal(e, res * e), 0.0)
            if es < 0.5:
                continue
            v = tot[:3] / max(np.linalg.norm(tot[:3]), 1e-9) * es
            rows.append((v[0], v[1], v[2], es, 0.0, 21.0, 0.0 if barrel else es, es if barrel else 0.0, 0.0, 0.0))
    return np.array(rows, dtype=np.float32).reshape(-1, 10)


def run(py, n, rng):
    jetdef = fj.JetDefinition(fj.ee_kt_algorithm)
    rows, ngen, nhad = [], 0, 0
    while ngen < n:
        if not py.next():
            if py.infoPython().atEndOfFile():
                break
            continue
        ngen += 1
        p = detector(py.event, rng)
        chg = p[:, 4] != 0
        if chg.sum() < 5 or p[chg, 3].sum() < 0.12 * ECM:
            continue
        nhad += 1
        if not ((p[:, 4] == 0) & (p[:, 3] > 4)).any():
            continue
        r = dd.candidate_row(None, np.array([ECM], dtype=np.float32), p, fj, jetdef)
        if r is not None:
            rows.append(r)
    return np.array(rows, dtype=np.float32).reshape(-1, len(dd.COLS)), ngen, nhad


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "bkg":
        n, seed, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        rng = np.random.default_rng(seed)
        py = make_pythia("bkg", seed)
        py.readString(f"Beams:eCM = {ECM}")
        rows, ngen, nhad = run(py, n, rng)
        np.savez_compressed(out, rows=rows, ngen=ngen, n_hadronic=nhad, cols=dd.COLS)
    else:
        ma, mode, n, seed, out = float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        rng = np.random.default_rng(seed)
        lhe = out.replace(".npz", ".lhe")
        write_lhe(lhe, ma, mode, n, rng, sqrts=ECM)
        py = make_pythia("sig", seed, lhe)
        rows, ngen, nhad = run(py, n, rng)
        os.remove(lhe)
        np.savez_compressed(out, rows=rows, ngen=ngen, n_hadronic=nhad, cols=dd.COLS, ma=ma, mode=mode)
    print(f"{out}: generated {ngen}, hadronic {nhad}, candidates {len(rows)}")
