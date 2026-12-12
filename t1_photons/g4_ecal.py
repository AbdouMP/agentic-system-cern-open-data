"""Topic 1: Geant4 simulation of a segmented crystal ECAL hit by the two photons of a light ALP.

Set-up (assumptions written here so they can be changed in one place):
  * N x N lead-tungstate crystals, CELL x CELL mm2 front face, two depth segments (FRONT + REAR mm);
    this follows the crystal ECAL option of the IDEA concept (1 cm cells, about 6 + 16 radiation lengths).
  * The ALP flies along +z towards a random point of the central crystal and decays at the
    interaction point, R_CALO mm in front of the calorimeter face. No material in front of the crystals.
  * Electromagnetic physics only (G4EmStandardPhysics); energy deposits are scored per crystal.

Samples:
  single   one photon of energy E
  alp      a -> gamma gamma, fixed mass
  alpflat  a -> gamma gamma, mass uniform in [0.02, mmax] (for mass regression)

usage: g4_ecal.py <single|alp|alpflat> <mass_GeV> <E_GeV> <nevents> <seed> <out.npz>
"""
import os, sys, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G4DATA = os.path.join(HERE, "..", "g4data")
os.environ.setdefault("GEANT4_DATA_DIR", G4DATA)
os.environ.setdefault("G4LEDATA", os.path.join(G4DATA, "G4EMLOW8.8"))
os.environ.setdefault("G4ENSDFSTATEDATA", os.path.join(G4DATA, "G4ENSDFSTATE3.0"))
os.environ.setdefault("G4LEVELGAMMADATA", os.path.join(G4DATA, "PhotonEvaporation6.1.2"))

from geant4_pybind import *  # noqa: E402

N = 25            # crystals per side
CELL = 10.0       # mm
FRONT = 50.0      # mm
REAR = 150.0      # mm
R_CALO = 2000.0   # mm, distance from the interaction point to the crystal face


class Detector(G4VUserDetectorConstruction):
    def Construct(self):
        nist = G4NistManager.Instance()
        air = nist.FindOrBuildMaterial("G4_AIR")
        pwo = nist.FindOrBuildMaterial("G4_PbWO4")
        half = N * CELL / 2
        wsol = G4Box("world", half + 100, half + 100, R_CALO + 400)
        self.wlog = G4LogicalVolume(wsol, air, "world")
        wphys = G4PVPlacement(None, G4ThreeVector(), self.wlog, "world", None, False, 0, False)
        self.flog = G4LogicalVolume(G4Box("front", CELL / 2, CELL / 2, FRONT / 2), pwo, "front")
        self.rlog = G4LogicalVolume(G4Box("rear", CELL / 2, CELL / 2, REAR / 2), pwo, "rear")
        self.keep = []
        for iy in range(N):
            for ix in range(N):
                x = (ix - (N - 1) / 2) * CELL
                y = (iy - (N - 1) / 2) * CELL
                c = iy * N + ix
                self.keep.append(G4PVPlacement(None, G4ThreeVector(x, y, FRONT / 2), self.flog, "front", self.wlog, False, c, False))
                self.keep.append(G4PVPlacement(None, G4ThreeVector(x, y, FRONT + REAR / 2), self.rlog, "rear", self.wlog, False, c, False))
        return wphys

    def ConstructSDandField(self):
        sdm = G4SDManager.GetSDMpointer()
        self.sds = []
        for name, log in (("front", self.flog), ("rear", self.rlog)):
            mfd = G4MultiFunctionalDetector(name)
            sdm.AddNewDetector(mfd)
            sc = G4PSEnergyDeposit("edep")
            mfd.RegisterPrimitive(sc)
            self.SetSensitiveDetector(log, mfd)
            self.sds.append((mfd, sc))


class Physics(G4VModularPhysicsList):
    def __init__(self):
        super().__init__()
        self.em = G4EmStandardPhysics()
        self.RegisterPhysics(self.em)


def alp_photons(ma, ea, rng):
    """Two photon four-momenta (GeV) for an ALP of mass ma and energy ea flying along +z."""
    c = rng.uniform(-1, 1); phi = rng.uniform(0, 2 * math.pi); s = math.sqrt(1 - c * c)
    gam = ea / ma; bet = math.sqrt(1 - 1 / gam ** 2); e0 = ma / 2
    out = []
    for sign in (1, -1):
        px, py, pz = sign * e0 * s * math.cos(phi), sign * e0 * s * math.sin(phi), sign * e0 * c
        out.append((px, py, gam * (pz + bet * e0), gam * (e0 + bet * pz)))
    return out


class Gun(G4VUserPrimaryGeneratorAction):
    def __init__(self, mode, mass, energy, rng, store):
        super().__init__()
        self.mode, self.mass, self.energy, self.rng, self.store = mode, mass, energy, rng, store
        self.gun = G4ParticleGun(1)
        self.gun.SetParticleDefinition(G4ParticleTable.GetParticleTable().FindParticle("gamma"))

    def GeneratePrimaries(self, event):
        rng = self.rng
        x0 = rng.uniform(-CELL / 2, CELL / 2); y0 = rng.uniform(-CELL / 2, CELL / 2)
        if self.mode == "single":
            ma = 0.0
            phs = [(0.0, 0.0, self.energy, self.energy)]
        else:
            ma = self.mass if self.mode == "alp" else rng.uniform(0.02, self.mass)
            phs = alp_photons(ma, self.energy, rng)
        truth = [ma, x0, y0]
        for px, py, pz, e in phs:
            self.gun.SetParticlePosition(G4ThreeVector(x0, y0, -R_CALO))
            self.gun.SetParticleMomentumDirection(G4ThreeVector(px / e, py / e, pz / e))
            self.gun.SetParticleEnergy(e * GeV)
            self.gun.GeneratePrimaryVertex(event)
            truth += [e, x0 + px / pz * R_CALO, y0 + py / pz * R_CALO]
        if len(phs) == 1:
            truth += [0.0, 0.0, 0.0]
        self.store["truth"].append(truth)


class EventAction(G4UserEventAction):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.ids = None

    def EndOfEventAction(self, event):
        if self.ids is None:
            sdm = G4SDManager.GetSDMpointer()
            self.ids = (sdm.GetCollectionID("front/edep"), sdm.GetCollectionID("rear/edep"))
        hce = event.GetHCofThisEvent()
        img = np.zeros((2, N * N), dtype=np.float32)
        for layer, cid in enumerate(self.ids):
            for copy, val in hce.GetHC(cid):
                img[layer, copy] = val / MeV
        self.store["img"].append(img.reshape(2, N, N))


class Actions(G4VUserActionInitialization):
    def __init__(self, mode, mass, energy, rng, store):
        super().__init__()
        self.args = (mode, mass, energy, rng, store)
        self.store = store

    def Build(self):
        self.SetUserAction(Gun(*self.args))
        self.SetUserAction(EventAction(self.store))


if __name__ == "__main__":
    mode, mass, energy, nev, seed, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    rng = np.random.default_rng(seed)
    store = {"img": [], "truth": []}
    G4Random.setTheSeed(seed)
    rm = G4RunManagerFactory.CreateRunManager(G4RunManagerType.Serial)
    rm.SetVerboseLevel(0)
    rm.SetUserInitialization(Detector())
    rm.SetUserInitialization(Physics())
    rm.SetUserInitialization(Actions(mode, mass, energy, rng, store))
    rm.Initialize()
    rm.BeamOn(nev)
    np.savez_compressed(out, img=np.array(store["img"], dtype=np.float32), truth=np.array(store["truth"], dtype=np.float32),
                        mode=mode, mass=mass, energy=energy,
                        truth_cols=["ma", "x0", "y0", "e1", "x1", "y1", "e2", "x2", "y2"], cell_mm=CELL, n=N, r_calo_mm=R_CALO)
    print(f"{out}: {len(store['img'])} events")
