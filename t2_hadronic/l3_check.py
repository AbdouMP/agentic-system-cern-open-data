"""Real-data check for topic 2: reproduce the L3 isolated-photon selection in hadronic Z decays
(L3, Phys. Lett. B 388 (1996) 409) with our Pythia8 background and compare with what L3 observed.

L3 numbers (data): 2.8 million hadronic Z decays -> 11538 events with an isolated photon candidate;
their simulation attributes 77% to final-state radiation, 11% to initial-state radiation, 12% to
neutral hadrons. Fig. 3 of the paper gives the recoil-mass spectrum of the data.

Selection applied here at particle level (as close to L3's text as a generator study allows):
  photon candidate: electromagnetic cluster (photons within MERGE rad are one cluster), E > 5 GeV,
     polar angle in 17-35, 45-135 or 145-163 degrees, no charged particle within 2 degrees
  isolation: no other calorimeter cluster above 40 MeV within 15 degrees (any particle: hadrons also
     leave clusters in the BGO)
  shower-shape network: 90% efficiency for single photons, 35% pass rate for multi-photon clusters
     (L3 quotes 55-70% rejection of neutral hadrons)

usage: l3_check.py gen <nevents> <seed> <out.npz>     |     l3_check.py compare
"""
import os, sys, glob, math, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.alp import MZ

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "t2")
MERGE = 0.04          # BGO crystals of about 2 x 2 cm at about 0.5 m
COS15, COS2 = math.cos(math.radians(15)), math.cos(math.radians(2))
L3_DATA = dict(n_hadronic=2.8e6, n_events=11538, fsr=0.77, isr=0.11, hadron=0.12)
# Fig. 3 of the L3 paper, read by eye from the fitted curve: events per bin at a given recoil mass
L3_FIG3A = {20: 17, 30: 27, 40: 43, 50: 62, 60: 95}        # events / 0.7 GeV
L3_FIG3B = {62: 42, 66: 50, 70: 62, 74: 82, 78: 125}       # events / 0.3 GeV


def in_acceptance(cos):
    th = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    return (17 <= th <= 35) or (45 <= th <= 135) or (145 <= th <= 163)


def origin(ev, i):
    """'hadron' if the photon comes from a hadron decay, else 'isr' or 'fsr'."""
    m = ev[i].mother1()
    if ev[m].idAbs() > 100:
        return "hadron"
    j = i
    for _ in range(200):
        m = ev[j].mother1()
        if m <= 0:
            return "isr"
        ida = ev[m].idAbs()
        if ida == 11:
            return "isr"
        if ida <= 6 or ida == 21 or ida == 23:
            return "fsr" if ida != 23 else "isr"
        j = m
    return "fsr"


def generate(n, seed, out):
    import pythia8mc as pythia8
    p = pythia8.Pythia("", False)
    for s in ["Print:quiet = on", "Next:numberCount = 0", "Random:setSeed = on", f"Random:seed = {seed}",
              "Beams:idA = 11", "Beams:idB = -11", "Beams:eCM = 91.25", "PDF:lepton = on",
              "WeakSingleBoson:ffbar2gmZ = on", "23:onMode = off", "23:onIfAny = 1 2 3 4 5"]:
        p.readString(s)
    p.init()
    rows, ngen = [], 0
    while ngen < n:
        if not p.next():
            continue
        ngen += 1
        ev = p.event
        em, ch, oth = [], [], []
        for i in range(ev.size()):
            q = ev[i]
            if not q.isFinal():
                continue
            pa = q.pAbs()
            if pa <= 0:
                continue
            d = (q.px() / pa, q.py() / pa, q.pz() / pa)
            if q.id() == 22 or q.idAbs() == 11:
                em.append((q.e(), d, i, q.id() == 22))
            else:
                oth.append((q.e(), d))           # every other particle also leaves a cluster in the BGO
            if q.charge() != 0:
                ch.append(d)
        if not em:
            continue
        em.sort(key=lambda x: -x[0])
        dirs = np.array([e[1] for e in em]); en = np.array([e[0] for e in em])
        used = np.zeros(len(em), bool); clusters = []
        for a in range(len(em)):
            if used[a]:
                continue
            close = (~used) & (dirs @ dirs[a] > math.cos(MERGE))
            used |= close
            mem = np.where(close)[0]
            clusters.append((en[mem].sum(), dirs[a], [em[k] for k in mem]))
        cdirs = np.array([c[1] for c in clusters]); cen = np.array([c[0] for c in clusters])
        chd = np.array(ch) if ch else np.zeros((0, 3))
        odirs = np.array([o[1] for o in oth]) if oth else np.zeros((0, 3)); oen = np.array([o[0] for o in oth])
        for ci, (e, d, mem) in enumerate(clusters):
            if e < 5.0 or not in_acceptance(d[2]) or not mem[0][3]:
                continue
            if len(chd) and (chd @ d > COS2).any():
                continue
            near = (cdirs @ d > COS15) & (cen > 0.04)
            near[ci] = False
            if near.any():
                continue
            if len(odirs) and ((odirs @ d > COS15) & (oen > 0.04)).any():
                continue
            nph = sum(1 for m_ in mem if m_[3])
            org = origin(ev, mem[0][2])
            rows.append((e, d[2], nph, {"fsr": 0, "isr": 1, "hadron": 2}[org]))
    np.savez_compressed(out, rows=np.array(rows, dtype=np.float32).reshape(-1, 4), ngen=ngen)
    print(f"{out}: generated {ngen}, candidates {len(rows)}")


def compare():
    rows, ngen = [], 0
    for f in glob.glob(os.path.join(OUT, "l3check_*.npz")):
        d = np.load(f); rows.append(d["rows"]); ngen += int(d["ngen"])
    r = np.concatenate(rows)
    rng = np.random.default_rng(5)
    single = (r[:, 2] == 1) & (r[:, 3] != 2)
    w = np.where(single, 0.90, 0.35)                       # shower-shape network
    scale = L3_DATA["n_hadronic"] * 0.98 / ngen
    npred = w.sum() * scale
    comp = {k: float(w[r[:, 3] == i].sum() / w.sum()) for k, i in (("fsr", 0), ("isr", 1), ("hadron", 2))}
    print(f"simulated hadronic Z decays: {ngen:.3g}")
    print(f"isolated-photon events per 2.8 million hadronic Z:  L3 data {L3_DATA['n_events']}   this simulation {npred:.0f}   ratio data/simulation {L3_DATA['n_events'] / npred:.2f}")
    print(f"composition       L3 (their simulation)   this simulation")
    for k in ("fsr", "isr", "hadron"):
        print(f"  {k:8s} {L3_DATA[k]:10.2f} {comp[k]:22.2f}")
    e = r[:, 0] + rng.normal(0, 1, len(r)) * 0.02 * r[:, 0]  # BGO resolution, < 2%
    m2 = MZ ** 2 - 2 * e * MZ
    m = np.sqrt(np.maximum(m2, 0))
    print("\nrecoil-mass spectrum (events per bin for 2.8 million hadronic Z)")
    print(f"{'M (GeV)':>8s} {'bin':>5s} {'L3 data (fit curve)':>20s} {'this simulation':>16s} {'ratio':>6s}")
    out = []
    for table, width in ((L3_FIG3A, 0.7), (L3_FIG3B, 0.3)):
        for mass, nd in table.items():
            sel = (m > mass - 2) & (m < mass + 2)             # average over 4 GeV to beat MC statistics
            ns = w[sel].sum() * scale * width / 4.0
            out.append(dict(mass=mass, bin=width, l3=nd, sim=float(ns)))
            print(f"{mass:8d} {width:5.1f} {nd:20d} {ns:16.1f} {nd / ns if ns > 0 else float('nan'):6.2f}")
    json.dump(dict(ngen=ngen, n_pred=float(npred), l3=L3_DATA, composition=comp, spectrum=out,
                   note="L3 spectrum values read by eye from the fitted curve of Fig. 3 (about 15% reading accuracy)"),
              open(os.path.join(OUT, "l3_check.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        generate(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        compare()
