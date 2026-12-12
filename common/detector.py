"""Parametrised detector response in the spirit of the IDEA concept with a crystal ECAL.

This is a fast simulation (resolution smearing + acceptance + angular merging of photons).
Numbers are round values taken from the IDEA crystal-option design targets:
  ECAL  sigma_E/E = 3%/sqrt(E) (+) 0.5%
  HCAL  sigma_E/E = 30%/sqrt(E) (+) 2%   (neutral hadrons)
  tracks: momentum taken as exact (resolution ~1e-3 is negligible here)
  acceptance |cos(theta)| < 0.99; photons used in the analysis |cos(theta)| < 0.95
  two photons closer than MERGE_RAD are one calorimeter cluster.
"""
import numpy as np

ECAL_A, ECAL_C = 0.03, 0.005
HCAL_A, HCAL_C = 0.30, 0.02
ACC_COS = 0.99
MERGE_RAD = 0.010      # 2 cm at 2 m: two 1 cm crystals
E_MIN = 0.2


def ecal_sigma(E):
    return E * np.sqrt(ECAL_A ** 2 / np.maximum(E, 1e-6) + ECAL_C ** 2)


def hcal_sigma(E):
    return E * np.sqrt(HCAL_A ** 2 / np.maximum(E, 1e-6) + HCAL_C ** 2)


def final_state(event):
    """Pythia event -> arrays for visible final particles: p4 (n,4: px,py,pz,E), pid, charge, idx."""
    rows, pid, chg, idx = [], [], [], []
    for i in range(event.size()):
        p = event[i]
        if not p.isFinal():
            continue
        ida = p.idAbs()
        if ida in (12, 14, 16):
            continue
        rows.append((p.px(), p.py(), p.pz(), p.e()))
        pid.append(p.id())
        chg.append(p.charge())
        idx.append(i)
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros(0, int)
    return np.array(rows), np.array(pid), np.array(chg), np.array(idx)


def reconstruct(p4, pid, chg, rng, merge_rad=MERGE_RAD):
    """Apply acceptance and smearing.

    Returns dict with:
      vis   (n,4)  smeared four-vectors of all accepted particles (photons already clustered)
      kind  (n,)   0 charged, 1 photon cluster, 2 neutral hadron
      nph   (n,)   number of true photons inside a photon cluster (0 for the rest)
      src   list   indices (into the input arrays) of the photons in each cluster, [] otherwise
    """
    E = p4[:, 3]
    pabs = np.linalg.norm(p4[:, :3], axis=1)
    cos = np.divide(p4[:, 2], pabs, out=np.zeros_like(pabs), where=pabs > 0)
    ok = (np.abs(cos) < ACC_COS) & (E > E_MIN)
    isph = (pid == 22) & ok
    isch = (chg != 0) & ok
    isnh = (chg == 0) & (pid != 22) & ok

    out_p4, kind, nph, src = [], [], [], []
    # charged: exact
    for i in np.where(isch)[0]:
        out_p4.append(p4[i]); kind.append(0); nph.append(0); src.append([])
    # neutral hadrons: HCAL smearing, direction kept
    for i in np.where(isnh)[0]:
        e = E[i]
        es = max(rng.normal(e, hcal_sigma(e)), 0.0)
        out_p4.append(p4[i] * (es / e)); kind.append(2); nph.append(0); src.append([])
    # photons: greedy angular clustering seeded by energy
    ph = np.where(isph)[0]
    if len(ph):
        order = ph[np.argsort(-E[ph])]
        dirs = p4[order, :3] / pabs[order, None]
        used = np.zeros(len(order), bool)
        cmin = np.cos(merge_rad)
        for a in range(len(order)):
            if used[a]:
                continue
            close = (~used) & (dirs @ dirs[a] > cmin)
            used |= close
            members = order[close]
            tot = p4[members].sum(axis=0)
            e = tot[3]
            es = max(rng.normal(e, ecal_sigma(e)), 0.0)
            v = tot[:3] / max(np.linalg.norm(tot[:3]), 1e-9) * es   # cluster treated as massless
            out_p4.append(np.array([v[0], v[1], v[2], es])); kind.append(1)
            nph.append(len(members)); src.append(list(members))
    if not out_p4:
        return {"vis": np.zeros((0, 4)), "kind": np.zeros(0, int), "nph": np.zeros(0, int), "src": []}
    return {"vis": np.array(out_p4), "kind": np.array(kind), "nph": np.array(nph), "src": src}


def mass(p):
    m2 = p[..., 3] ** 2 - p[..., 0] ** 2 - p[..., 1] ** 2 - p[..., 2] ** 2
    return np.sqrt(np.maximum(m2, 0.0))


def cone_energy(vis, i, half_angle):
    """Energy of all other objects inside a cone around object i."""
    d = vis[:, :3] / np.maximum(np.linalg.norm(vis[:, :3], axis=1), 1e-9)[:, None]
    inside = d @ d[i] > np.cos(half_angle)
    inside[i] = False
    return vis[inside, 3].sum()
