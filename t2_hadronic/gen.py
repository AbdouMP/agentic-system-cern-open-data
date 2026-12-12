"""Topic 2: e+e- -> Z -> gamma a, a -> gg or b bbar, at the Z pole.

Signal: the hard process is written by us as a Les Houches event (angular distribution 1+cos^2 for
Z -> gamma a, isotropic ALP decay), Pythia8 does the parton shower and hadronisation.
Background: e+e- -> gamma*/Z -> q qbar with initial- and final-state photon radiation in Pythia8.

Each event is passed through the fast detector model and reduced to one row:
  egam  energy of the best isolated photon candidate
  cosg  its cos(theta)
  iso   energy in a 0.35 rad cone around it / egam
  nph   number of true photons in the candidate cluster
  prompt 1 if the leading photon of the cluster is not from a hadron decay
  mrest invariant mass of everything else (visible)
  erest energy of everything else
  nch   number of charged particles
  flav  flavour of the hadronic system (1..5 quark flavour from the Z, 21 = gluons from the ALP)
  nbh   number of b hadrons in the event (for parametrised b tagging)

usage: gen.py bkg <nevents> <seed> <out.npz>
       gen.py sig <ma> <gg|bb> <nevents> <seed> <out.npz>
"""
import os, sys, math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import detector as det
from common.alp import MZ
import pythia8mc as pythia8

EG_KEEP = 4.0      # keep events with a photon candidate above this energy
COS_PH = 0.95
CONE = 0.35


def write_lhe(path, ma, mode, n, rng, sqrts=MZ):
    """e+ e- -> gamma a(-> gg | b bbar) as an LHE file."""
    eb = sqrts / 2
    mb = 4.8
    with open(path, "w") as f:
        f.write('<LesHouchesEvents version="1.0">\n<init>\n')
        f.write(f" 11 -11 {eb:.6e} {eb:.6e} 0 0 0 0 3 1\n 1.0 0.0 1.0 1\n</init>\n")
        for _ in range(n):
            # photon polar angle: 1 + cos^2
            while True:
                c = rng.uniform(-1, 1)
                if rng.uniform(0, 2) < 1 + c * c:
                    break
            phi = rng.uniform(0, 2 * math.pi)
            s = math.sqrt(1 - c * c)
            eg = (sqrts ** 2 - ma ** 2) / (2 * sqrts)
            pg = np.array([eg * s * math.cos(phi), eg * s * math.sin(phi), eg * c, eg])
            pa = np.array([-pg[0], -pg[1], -pg[2], sqrts - eg])
            # ALP decay, isotropic in its rest frame
            md = 0.0 if mode == "gg" else mb
            pstar = math.sqrt(max(ma * ma / 4 - md * md, 0.0))
            c2 = rng.uniform(-1, 1); ph2 = rng.uniform(0, 2 * math.pi); s2 = math.sqrt(1 - c2 * c2)
            d = np.array([pstar * s2 * math.cos(ph2), pstar * s2 * math.sin(ph2), pstar * c2])
            beta = pa[:3] / pa[3]
            b2 = beta @ beta
            gam = 1 / math.sqrt(1 - b2)

            def boost(p3, e):
                bp = beta @ p3
                k = (gam - 1) * bp / b2 + gam * e if b2 > 0 else 0.0
                return np.array([*(p3 + k * beta), gam * (e + bp)])
            ed = ma / 2
            d1 = boost(d, ed); d2 = boost(-d, ed)
            if mode == "gg":
                id1, id2, c1, c2_ = 21, 21, (501, 502), (502, 501)
            else:
                id1, id2, c1, c2_ = 5, -5, (501, 0), (0, 501)
            f.write("<event>\n")
            f.write(f" 5 1 1.0 {ma:.6e} 7.297e-03 1.18e-01\n")
            f.write(f" 11 -1 0 0 0 0 0.0 0.0 {eb:.9e} {eb:.9e} 0.0 0.0 9.0\n")
            f.write(f" -11 -1 0 0 0 0 0.0 0.0 {-eb:.9e} {eb:.9e} 0.0 0.0 9.0\n")
            f.write(f" 22 1 1 2 0 0 {pg[0]:.9e} {pg[1]:.9e} {pg[2]:.9e} {pg[3]:.9e} 0.0 0.0 9.0\n")
            f.write(f" {id1} 1 1 2 {c1[0]} {c1[1]} {d1[0]:.9e} {d1[1]:.9e} {d1[2]:.9e} {d1[3]:.9e} {md:.4e} 0.0 9.0\n")
            f.write(f" {id2} 1 1 2 {c2_[0]} {c2_[1]} {d2[0]:.9e} {d2[1]:.9e} {d2[2]:.9e} {d2[3]:.9e} {md:.4e} 0.0 9.0\n")
            f.write("</event>\n")
        f.write("</LesHouchesEvents>\n")


def make_pythia(kind, seed, lhe=None):
    p = pythia8.Pythia("", False)
    for s in ["Next:numberCount = 0", "Next:numberShowInfo = 0", "Next:numberShowProcess = 0",
              "Next:numberShowEvent = 0", "Init:showProcesses = off", "Init:showChangedSettings = off",
              "Init:showChangedParticleData = off", "Init:showMultipartonInteractions = off",
              "Random:setSeed = on", f"Random:seed = {seed}", "Print:quiet = on"]:
        p.readString(s)
    if kind in ("bkg", "tau"):
        dec = "1 2 3 4 5" if kind == "bkg" else "15"
        for s in ["Beams:idA = 11", "Beams:idB = -11", f"Beams:eCM = {MZ}", "PDF:lepton = on",
                  "WeakSingleBoson:ffbar2gmZ = on", "23:onMode = off", f"23:onIfAny = {dec}"]:
            p.readString(s)
    else:
        for s in ["Beams:frameType = 4", f"Beams:LHEF = {lhe}", "PDF:lepton = off"]:
            p.readString(s)
    if not p.init():
        raise RuntimeError("Pythia init failed")
    return p


B_HADRONS = {5}


def n_b_hadrons(event):
    n = 0
    for i in range(event.size()):
        p = event[i]
        ida = p.idAbs()
        if ida < 100:
            continue
        # b hadron: a digit 5 in the flavour content; count only the last copy before decay
        s = str(ida)
        isb = ("5" in s[-4:-1]) if len(s) >= 3 else False
        if not isb:
            continue
        d1, d2 = p.daughter1(), p.daughter2()
        still_b = False
        for j in range(d1, d2 + 1):
            if j > 0:
                sj = str(event[j].idAbs())
                if len(sj) >= 3 and "5" in sj[-4:-1]:
                    still_b = True
        if not still_b:
            n += 1
    return n


def process(pythia, n, rng, flav_fixed=None):
    rows = []
    ngen = 0
    while ngen < n:
        if not pythia.next():
            if pythia.infoPython().atEndOfFile():
                break
            continue
        ngen += 1
        ev = pythia.event
        p4, pid, chg, idx = det.final_state(ev)
        if len(p4) == 0:
            continue
        rec = det.reconstruct(p4, pid, chg, rng)
        vis, kind = rec["vis"], rec["kind"]
        if len(vis) == 0:
            continue
        pabs = np.linalg.norm(vis[:, :3], axis=1)
        cos = vis[:, 2] / np.maximum(pabs, 1e-9)
        cand = np.where((kind == 1) & (np.abs(cos) < COS_PH) & (vis[:, 3] > EG_KEEP))[0]
        if len(cand) == 0:
            continue
        # most isolated among the two most energetic candidates, else the hardest
        cand = cand[np.argsort(-vis[cand, 3])][:2]
        isos = [det.cone_energy(vis, i, CONE) / vis[i, 3] for i in cand]
        k = int(np.argmin(isos)) if min(isos) < 0.1 else 0
        ig = cand[k]; iso = isos[k]
        if iso > 0.3:
            continue
        rest = np.delete(vis, ig, axis=0).sum(axis=0)
        # truth of the candidate
        lead = rec["src"][ig][0]
        mother = ev[int(idx[lead])].mother1()
        prompt = 0 if ev[mother].idAbs() > 100 else 1
        if flav_fixed is None:
            flav = 0
            for i in range(ev.size()):
                if ev[i].idAbs() == 23:
                    d = ev[ev[i].iBotCopy()].daughter1()
                    flav = ev[d].idAbs()
                    break
        else:
            flav = flav_fixed
        nbh = n_b_hadrons(ev) if flav in (5, 21) else 0
        rows.append((vis[ig, 3], cos[ig], iso, rec["nph"][ig], prompt, det.mass(rest), rest[3],
                     int((kind == 0).sum()), flav, nbh))
    return np.array(rows, dtype=np.float32).reshape(-1, 10), ngen


COLS = ["egam", "cosg", "iso", "nph", "prompt", "mrest", "erest", "nch", "flav", "nbh"]

if __name__ == "__main__":
    kind = sys.argv[1]
    if kind in ("bkg", "tau"):
        n, seed, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        rng = np.random.default_rng(seed)
        py = make_pythia(kind, seed)
        rows, ngen = process(py, n, rng)
        xsec_mb = py.infoPython().sigmaGen()
        np.savez_compressed(out, rows=rows, ngen=ngen, cols=COLS, xsec_mb=xsec_mb)
    else:
        ma, mode, n, seed, out = float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        rng = np.random.default_rng(seed)
        lhe = out.replace(".npz", ".lhe")
        write_lhe(lhe, ma, mode, n, rng)
        py = make_pythia("sig", seed, lhe)
        rows, ngen = process(py, n, rng, flav_fixed=21 if mode == "gg" else 5)
        os.remove(lhe)
        np.savez_compressed(out, rows=rows, ngen=ngen, cols=COLS, ma=ma, mode=mode)
    print(f"{out}: generated {ngen}, kept {len(rows)}")
