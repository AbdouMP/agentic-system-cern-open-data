"""Topic 3: exotic Higgs decays h -> a a at the ZH run (sqrt(s) = 240 GeV), Pythia8 + fast detector.

Two reductions are filled for every event:

 "ph" (h -> aa -> 4 photons, any Z decay): isolated photon clusters with E > 5 GeV.
     kept if >= 2 clusters and the mass of the (up to four) leading clusters is in [95, 155] GeV
     columns: ncl, msys, mrec, e1..e4, nph1..nph4, mpa, mpb, nch
       msys  mass of the leading clusters, mrec recoil mass against them
       mpa/mpb  the two pair masses of the pairing with the smallest difference (ncl >= 4), else 0
       nphX  number of true photons merged in cluster X

 "had" (h -> aa -> 4 gluons, Z -> ee or mumu): lepton pair with 81 < mll < 101 GeV and recoil mass
     in [115, 145] GeV; the rest of the event is clustered with the Durham algorithm.
     columns: mll, mrec, mhad, nch, nbh, y23, y34, mj1, mj2, mpa, mpb, ntrk1, ntrk2
       mj1/mj2  jet masses for exactly two jets (light ALPs: one jet per ALP)
       mpa/mpb  pair masses for exactly four jets, pairing with the smallest difference

usage: gen.py <process> <nevents> <seed> <out.npz> [ma] [decay]
  process: sig (needs ma and decay = gamgam | gg), zh, zh_ll, zh_gamgam, zgam, zz, ww, qq, gamgam
"""
import os, sys, math, itertools
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import detector as det
from common.alp import MH
import pythia8mc as pythia8
from fastjet import _swig as fj

SQRTS = 240.0
QUIET = ["Next:numberCount = 0", "Next:numberShowInfo = 0", "Next:numberShowProcess = 0",
         "Next:numberShowEvent = 0", "Init:showProcesses = off", "Init:showChangedSettings = off",
         "Init:showChangedParticleData = off", "Init:showMultipartonInteractions = off", "Print:quiet = on"]


def make_pythia(proc, seed, ma=None, decay=None, zll=False):
    p = pythia8.Pythia("", False)
    for s in QUIET + ["Random:setSeed = on", f"Random:seed = {seed}", "Beams:idA = 11", "Beams:idB = -11",
                      f"Beams:eCM = {SQRTS}", "PDF:lepton = on", f"25:m0 = {MH}"]:
        p.readString(s)
    if proc in ("zh", "zh_ll", "zh_gamgam"):
        p.readString("HiggsSM:ffbar2HZ = on")
    if proc == "zh_gamgam":
        p.readString("25:onMode = off"); p.readString("25:onIfMatch = 22 22")
    if proc == "zgam":
        # Z plus a hard wide-angle photon from the matrix element (radiative return and beyond)
        p.readString("WeakBosonAndParton:ffbar2gmZgm = on"); p.readString("PhaseSpace:pTHatMin = 10.")
    if proc == "zh_ll" or zll:
        p.readString("23:onMode = off"); p.readString("23:onIfAny = 11 13")
    if proc == "sig":
        # The SM Higgs resonance class closes channels it does not know, so the signal uses the second
        # scalar of Pythia's two-doublet set-up with SM-like ZZh coupling and the mass of the 125 GeV Higgs;
        # the ALP (id 36) is an ordinary particle with one decay channel (gg showers and hadronises).
        chan = "0 22 22" if decay == "gamgam" else "91 21 21"
        for s in ["Higgs:useBSM = on", "HiggsBSM:ffbar2H2Z = on", f"35:m0 = {MH}", "35:mWidth = 0.0041",
                  "35:doForceWidth = on", "HiggsH2:coup2Z = 1", "HiggsH2:coup2A3A3 = 1", "35:onMode = off",
                  "35:onIfMatch = 36 36", f"36:m0 = {ma}", "36:mWidth = 0", "36:mMin = 0", "36:mMax = 0",
                  "36:isResonance = false", "36:mayDecay = on", "36:tau0 = 0", f"36:oneChannel = 1 1.0 {chan}"]:
            if not p.readString(s):
                raise RuntimeError("bad setting " + s)
    elif proc == "zz":
        p.readString("WeakDoubleBoson:ffbar2gmZgmZ = on")
    elif proc == "ww":
        p.readString("WeakDoubleBoson:ffbar2WW = on")
    elif proc == "qq":
        p.readString("WeakSingleBoson:ffbar2gmZ = on"); p.readString("23:onMode = off"); p.readString("23:onIfAny = 1 2 3 4 5")
    elif proc == "gamgam":
        p.readString("PromptPhoton:ffbar2gammagamma = on"); p.readString("PhaseSpace:pTHatMin = 20.")
    if not p.init():
        raise RuntimeError("Pythia init failed")
    return p


def n_b_hadrons(ev):
    n = 0
    for i in range(ev.size()):
        s = str(ev[i].idAbs())
        if len(s) < 3 or "5" not in s[-4:-1]:
            continue
        d1, d2 = ev[i].daughter1(), ev[i].daughter2()
        again = any(len(str(ev[j].idAbs())) >= 3 and "5" in str(ev[j].idAbs())[-4:-1] for j in range(d1, d2 + 1) if j > 0)
        n += 0 if again else 1
    return n


def recoil_mass(p):
    m2 = SQRTS ** 2 + (p[3] ** 2 - p[:3] @ p[:3]) - 2 * SQRTS * p[3]
    return math.sqrt(max(m2, 0.0))


def best_pairing(p4s):
    best = None
    for (a, b), (c, d) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        m1 = det.mass(p4s[a] + p4s[b]); m2 = det.mass(p4s[c] + p4s[d])
        if best is None or abs(m1 - m2) < best[0]:
            best = (abs(m1 - m2), max(m1, m2), min(m1, m2))
    return best[1], best[2]


JETDEF = fj.JetDefinition(fj.ee_kt_algorithm)


def photon_row(vis, kind, nph):
    pabs = np.linalg.norm(vis[:, :3], axis=1)
    cos = vis[:, 2] / np.maximum(pabs, 1e-9)
    cand = np.where((kind == 1) & (np.abs(cos) < 0.95) & (vis[:, 3] > 5.0))[0]
    if len(cand) < 2:
        return None
    nonph = vis[kind != 1]
    keep = []
    if len(nonph):
        dn = nonph[:, :3] / np.maximum(np.linalg.norm(nonph[:, :3], axis=1), 1e-9)[:, None]
    for i in cand:
        if len(nonph):
            inside = dn @ (vis[i, :3] / pabs[i]) > math.cos(0.3)
            if nonph[inside, 3].sum() > 0.1 * vis[i, 3]:
                continue
        keep.append(i)
    if len(keep) < 2:
        return None
    keep = sorted(keep, key=lambda i: -vis[i, 3])[:4]
    sysp = vis[keep].sum(axis=0)
    msys = det.mass(sysp)
    if not (95 < msys < 155):
        return None
    e = [vis[i, 3] for i in keep] + [0] * (4 - len(keep))
    n = [nph[i] for i in keep] + [0] * (4 - len(keep))
    mpa, mpb = best_pairing(vis[keep]) if len(keep) == 4 else (0.0, 0.0)
    return [len(keep), msys, recoil_mass(sysp), *e, *n, mpa, mpb, int((kind == 0).sum())]


def hadronic_row(p4, pid, chg, vis, kind, ev):
    # leptons from the truth list (track = exact), electrons and muons
    lep = np.where(((np.abs(pid) == 11) | (np.abs(pid) == 13)) & (p4[:, 3] > 10))[0]
    best = None
    for i, j in itertools.combinations(lep, 2):
        if pid[i] != -pid[j]:
            continue
        pair = p4[i] + p4[j]
        mll = det.mass(pair)
        if 81 < mll < 101 and (best is None or abs(mll - 91.19) < abs(best[0] - 91.19)):
            best = (mll, pair, i, j)
    if best is None:
        return None
    mll, pair, i, j = best
    mrec = recoil_mass(pair)
    if not (115 < mrec < 145):
        return None
    # remove the two leptons from the reconstructed list (charged objects are exact copies)
    rest = []
    for v, k in zip(vis, kind):
        if k == 0 and (np.allclose(v, p4[i], atol=1e-6) or np.allclose(v, p4[j], atol=1e-6)):
            continue
        rest.append((v, k))
    if len(rest) < 4:
        return None
    pjs = []
    for n_, (v, k) in enumerate(rest):
        pj = fj.PseudoJet(float(v[0]), float(v[1]), float(v[2]), float(v[3])); pj.set_user_index(int(k)); pjs.append(pj)
    cs = fj.ClusterSequence(pjs, JETDEF)
    tot = np.sum([v for v, _ in rest], axis=0)
    y23 = cs.exclusive_ymerge(2); y34 = cs.exclusive_ymerge(3)
    j2 = cs.exclusive_jets(2)
    j2 = sorted(j2, key=lambda x: -x.e())
    ntrk = [sum(1 for c in jj.constituents() if c.user_index() == 0) for jj in j2]
    mpa = mpb = 0.0
    if len(rest) >= 4:
        j4 = cs.exclusive_jets(4)
        arr = np.array([[x.px(), x.py(), x.pz(), x.e()] for x in j4])
        mpa, mpb = best_pairing(arr)
    return [mll, mrec, det.mass(tot), len([1 for _, k in rest if k == 0]), n_b_hadrons(ev), y23, y34,
            j2[0].m(), j2[1].m(), mpa, mpb, ntrk[0], ntrk[1]]


PH_COLS = ["ncl", "msys", "mrec", "e1", "e2", "e3", "e4", "nph1", "nph2", "nph3", "nph4", "mpa", "mpb", "nch"]
HAD_COLS = ["mll", "mrec", "mhad", "nch", "nbh", "y23", "y34", "mj1", "mj2", "mpa", "mpb", "ntrk1", "ntrk2"]

if __name__ == "__main__":
    proc, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    ma = float(sys.argv[5]) if len(sys.argv) > 5 else None
    decay = sys.argv[6] if len(sys.argv) > 6 else None
    rng = np.random.default_rng(seed)
    py = make_pythia(proc, seed, ma, decay, zll=(decay == "gg"))
    ph, had, ngen, nfail = [], [], 0, 0
    while ngen < n:
        if not py.next():
            nfail += 1
            if nfail > 1000 + n:
                raise RuntimeError("too many failed events")
            continue
        ngen += 1
        ev = py.event
        p4, pid, chg, idx = det.final_state(ev)
        if len(p4) < 2:
            continue
        rec = det.reconstruct(p4, pid, chg, rng)
        vis, kind = rec["vis"], rec["kind"]
        if len(vis) < 2:
            continue
        if decay != "gg":
            r = photon_row(vis, kind, rec["nph"])
            if r is not None:
                ph.append(r)
        if decay != "gamgam":
            r = hadronic_row(p4, pid, chg, vis, kind, ev)
            if r is not None:
                had.append(r)
    np.savez_compressed(out, ph=np.array(ph, dtype=np.float32).reshape(-1, len(PH_COLS)),
                        had=np.array(had, dtype=np.float32).reshape(-1, len(HAD_COLS)), ngen=ngen,
                        xsec_mb=py.infoPython().sigmaGen(), ph_cols=PH_COLS, had_cols=HAD_COLS,
                        proc=proc, ma=ma if ma else 0, decay=decay or "")
    print(f"{out}: generated {ngen}, photon rows {len(ph)}, hadronic rows {len(had)}, xsec {py.infoPython().sigmaGen() * 1e12:.4g} fb")
