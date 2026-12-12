"""Pythia 8 simulation of a 195 GeV axion-like particle (pseudoscalar) decaying to two photons in proton-proton collisions at 13 TeV.
Purpose: the SHAPE of the pair transverse momentum for different ways of making the particle (not the rate).
Production modes:
  elastic    photon + photon -> a, both photons radiated by intact protons (Budnev flux)
  inelastic  photon + photon -> a, photons taken from inside the protons (NNPDF2.3 QCD+QED), with initial-state radiation
  gluon      gluon + gluon -> a, with initial-state radiation (how the Higgs boson is mostly made)
The particle is Pythia's pseudoscalar A3 (id 36) with mass 195 GeV and a narrow width, forced to decay to two photons.
Hadronisation and multiple interactions are switched off (only the two decay photons are used).
Saves the true four-momenta of the two photons. usage: gen.py <mode> <nevents> <seed> <out.npz> [mass]"""
import sys, numpy as np
import pythia8mc as p8
mode, nev, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; MA = float(sys.argv[5]) if len(sys.argv) > 5 else 195.0
p = p8.Pythia("", False); rs = p.readString
for s in ["Beams:idA = 2212", "Beams:idB = 2212", "Beams:eCM = 13000.", "Random:setSeed = on", "Random:seed = %d" % seed, "Next:numberCount = 0", "Next:numberShowEvent = 0", "Next:numberShowProcess = 0", "Next:numberShowInfo = 0",
          "Higgs:useBSM = on", "36:m0 = %g" % MA, "36:mWidth = 0.05", "36:doForceWidth = on", "36:mMin = %g" % (MA - 2), "36:mMax = %g" % (MA + 2), "36:onMode = off", "36:onIfMatch = 22 22",
          "HadronLevel:all = off", "PartonLevel:MPI = off", "PartonLevel:FSR = off"]: assert rs(s), s
if mode == "gluon": cfg = ["HiggsBSM:gg2A3 = on"]
elif mode == "inelastic": cfg = ["PDF:pSet = 13", "HiggsBSM:gmgm2A3 = on"]
elif mode == "elastic": cfg = ["PDF:beamA2gamma = on", "PDF:beamB2gamma = on", "PDF:proton2gammaSet = 2", "PDF:beam2gammaApprox = 2", "Photon:ProcessType = 4", "Photon:sampleQ2 = on", "HiggsBSM:gmgm2A3 = on", "PartonLevel:ISR = off"]
else: raise SystemExit("unknown mode")
for s in cfg: assert rs(s), s
assert p.init(), "Pythia init failed"
R = []; tries = 0
while len(R) < nev and tries < 20 * nev:
    tries += 1
    if not p.next(): continue
    ev = p.event; ia = [i for i in range(ev.size()) if ev[i].id() == 36]
    if not ia: continue
    a = ev[ia[-1]]; d = [ev[j] for j in range(a.daughter1(), a.daughter2() + 1) if ev[j].id() == 22]
    if len(d) != 2: continue
    R.append([d[0].px(), d[0].py(), d[0].pz(), d[0].e(), d[1].px(), d[1].py(), d[1].pz(), d[1].e()])
np.savez_compressed(out, photons=np.array(R, np.float32), mode=mode, mass=MA, sigma_mb=p.infoPython().sigmaGen() if hasattr(p, "infoPython") else -1.0, tried=tries)
print(mode, "events", len(R), "tried", tries)
