"""Topic 2 on real data: isolated photons in hadronic Z decays from the DELPHI 1994 open data.

Input: the reduced binary files written by the DELPHI skelana job (delphi/alpjob/alp.car):
  per event  6 x int32  (run, event, hadronic tag, team-4 charged multiplicity, n particles, n charged)
             4 x float32 (centre-of-mass energy, charged energy, neutral e.m. energy, neutral hadronic energy)
  per particle 10 x float32 (px, py, pz, E, charge, mass code, FEMC energy, HPC energy, HAC energy, HPC shower spread)
Mass code 21 = photon.

For each event one photon candidate is built and reduced to a row:
  egam    calorimeter energy of the candidate
  cosg    cos(polar angle)
  iso     energy of all other particles within ISO_DEG degrees / egam
  nch     number of charged particles
  eang    photon energy from energy-momentum conservation using the photon and jet directions and the
          jet velocities, 0 when not available; this does not use the calorimeter energy
  mrest   mass of the rest of the event
  ecm     centre-of-mass energy
  det     1 barrel calorimeter (HPC), 2 forward calorimeter (FEMC)
  y23     Durham resolution where the rest of the event goes from 3 to 2 jets

usage: delphi_data.py reduce <folder with .bin> <out.npz>
"""
import os, sys, glob, math
import numpy as np

ISO_DEG = 20.0
E_MIN = 5.0


def read_events(path):
    b = open(path, "rb").read()
    off, n = 0, len(b)
    while off + 40 <= n:
        ih = np.frombuffer(b, dtype="<i4", count=6, offset=off)
        rh = np.frombuffer(b, dtype="<f4", count=4, offset=off + 24)
        off += 40
        npart = int(ih[4])
        if off + 40 * npart > n:
            break
        p = np.frombuffer(b, dtype="<f4", count=10 * npart, offset=off).reshape(npart, 10)
        off += 40 * npart
        yield ih, rh, p


def photon_from_angles(g, j1, j2, ecm):
    """Photon energy from energy-momentum conservation, using only the directions of the photon and of
    the two jets and the jet velocities (p/E as measured): solve
        E_g n_g + p_1 n_1 + p_2 n_2 = 0,   E_g + p_1/beta_1 + p_2/beta_2 = ecm
    for (E_g, p_1, p_2) by least squares. The calorimeter energy of the photon is not used."""
    def unit(a):
        n = np.linalg.norm(a[:3])
        return a[:3] / n if n > 0 else None
    ng, n1, n2 = unit(g), unit(j1), unit(j2)
    if ng is None or n1 is None or n2 is None:
        return 0.0
    b1 = np.linalg.norm(j1[:3]) / max(j1[3], 1e-9); b2 = np.linalg.norm(j2[:3]) / max(j2[3], 1e-9)
    b1 = min(max(b1, 0.3), 1.0); b2 = min(max(b2, 0.3), 1.0)
    A = np.zeros((4, 3)); A[:3, 0] = ng; A[:3, 1] = n1; A[:3, 2] = n2
    A[3] = (1.0, 1.0 / b1, 1.0 / b2)
    A[3] *= 1.0; rhs = np.array([0.0, 0.0, 0.0, ecm])
    sol, res, rank, sv = np.linalg.lstsq(A, rhs, rcond=None)
    if rank < 3 or sol[0] <= 0 or sol[1] <= 0 or sol[2] <= 0:
        return 0.0
    # reject events that are far from momentum balance (not a three-body topology)
    if np.linalg.norm(A[:3] @ sol) > 0.15 * ecm:
        return 0.0
    return float(sol[0])


def candidate_row(ih, rh, p, fj, jetdef):
    ecm = float(rh[0])
    E = p[:, 3]; chg = p[:, 4]
    pabs = np.linalg.norm(p[:, :3], axis=1)
    ok = pabs > 0
    dirs = np.zeros((len(p), 3)); dirs[ok] = p[ok, :3] / pabs[ok, None]
    isph = (chg == 0) & (np.abs(p[:, 5] - 21.0) < 0.5) & (E > E_MIN) & ((p[:, 6] > 0) | (p[:, 7] > 0))
    cand = np.where(isph)[0]
    if len(cand) == 0:
        return None
    cmin = math.cos(math.radians(ISO_DEG))
    best = None
    for i in cand[np.argsort(-E[cand])][:2]:
        inside = dirs @ dirs[i] > cmin
        inside[i] = False
        iso = E[inside].sum() / E[i]
        if best is None or iso < best[1]:
            best = (i, iso)
    i, iso = best
    if iso > 0.3:
        return None
    rest_idx = np.array([k for k in range(len(p)) if k != i and E[k] > 0.1])
    if len(rest_idx) < 2:
        return None
    rest = p[rest_idx, :4].astype(float)
    tot = rest.sum(axis=0)
    mrest = math.sqrt(max(tot[3] ** 2 - tot[:3] @ tot[:3], 0.0))
    eang, y23 = 0.0, 0.0
    try:
        pjs = [fj.PseudoJet(*map(float, v)) for v in rest]
        cs = fj.ClusterSequence(pjs, jetdef)
        y23 = cs.exclusive_ymerge(2)
        j = cs.exclusive_jets(2)
        if len(j) == 2:
            j1 = np.array([j[0].px(), j[0].py(), j[0].pz(), j[0].e()]); j2 = np.array([j[1].px(), j[1].py(), j[1].pz(), j[1].e()])
            eang = photon_from_angles(p[i, :4].astype(float), j1, j2, ecm)
    except Exception:
        pass
    det = 1 if p[i, 7] > 0 else 2
    return (float(E[i]), float(dirs[i, 2]), float(iso), int((chg != 0).sum()), eang, mrest, ecm, det, y23, float(p[i, 9]))


COLS = ["egam", "cosg", "iso", "nch", "eang", "mrest", "ecm", "det", "y23", "spread"]


def reduce(folder, out):
    from fastjet import _swig as fj
    jetdef = fj.JetDefinition(fj.ee_kt_algorithm)
    rows, nall, nhad, nfiles = [], 0, 0, 0
    for f in sorted(glob.glob(os.path.join(folder, "*.bin"))):
        c = f[:-4] + ".counts"
        if not os.path.exists(c):
            continue
        a, h, _ = [int(x) for x in open(c).read().split()]
        nall += a; nhad += h; nfiles += 1
        for ih, rh, p in read_events(f):
            r = candidate_row(ih, rh, p, fj, jetdef)
            if r is not None:
                rows.append(r)
    np.savez_compressed(out, rows=np.array(rows, dtype=np.float32).reshape(-1, len(COLS)), cols=COLS, n_all=nall, n_hadronic=nhad, n_files=nfiles)
    print(f"{out}: {nfiles} files, {nall} events, {nhad} hadronic, {len(rows)} with an isolated photon candidate")


if __name__ == "__main__":
    if sys.argv[1] == "reduce":
        reduce(sys.argv[2], sys.argv[3])
