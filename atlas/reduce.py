"""ATLAS 13 TeV open data (2015+2016, "education and outreach" ROOT ntuples, beta release):
read the files over the network and keep only a small table per channel.

  gamgam  two leading photons passing tight identification and tight isolation,
          |eta| < 2.37 outside the calorimeter crack (1.37-1.52), photon trigger
          columns: mass, pt1, pt2, eta1, eta2, pt of the pair, run
  mumu    two leading muons of opposite charge passing medium identification and loose isolation
          columns: mass, pt1, pt2, eta1, eta2, pt of the pair, run

Nothing is stored except the reduced table (out/atlas/<channel>.npz).
Energies are converted to GeV if the file stores MeV (decided from the data).

usage: reduce.py gamgam | mumu
"""
import os, sys, json, time
import numpy as np
import uproot, awkward as ak

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "atlas")
SKIM = {"gamgam": "GamGam", "mumu": "2muons"}


def p4(pt, eta, phi, e):
    return pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), e


def pair_mass(a, b):
    px = a[0] + b[0]; py = a[1] + b[1]; pz = a[2] + b[2]; e = a[3] + b[3]
    m2 = e * e - px * px - py * py - pz * pz
    return np.sqrt(np.maximum(m2, 0)), np.hypot(px, py)


def run(channel):
    files = json.load(open(os.path.join(OUT, "file_lists.json")))[SKIM[channel]]
    rows, ntot, t0 = [], 0, time.time()
    for uri, size in files:
        url = uri.replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/")
        name = os.path.basename(uri)
        for attempt in range(3):
            try:
                tree = uproot.open(url, timeout=120)["analysis"]
                if channel == "gamgam":
                    br = ["photon_pt", "photon_eta", "photon_phi", "photon_e", "photon_isTightID", "photon_isTightIso", "trigP", "runNumber"]
                else:
                    br = ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_type", "lep_charge", "lep_isMediumID", "lep_isLooseIso", "trigM", "trigDM", "runNumber"]
                    br = [b for b in br if b in tree.keys()]
                nfile, kept = 0, 0
                for arr in tree.iterate(br, step_size="200 MB"):
                    nfile += len(arr)
                    if channel == "gamgam":
                        good = arr.photon_isTightID & arr.photon_isTightIso & (abs(arr.photon_eta) < 2.37) & ~((abs(arr.photon_eta) > 1.37) & (abs(arr.photon_eta) < 1.52))
                        pt, eta, phi, e = arr.photon_pt[good], arr.photon_eta[good], arr.photon_phi[good], arr.photon_e[good]
                        ev = (ak.num(pt) >= 2) & arr.trigP
                    else:
                        good = (abs(arr.lep_type) == 13)
                        if "lep_isMediumID" in br: good = good & arr.lep_isMediumID
                        if "lep_isLooseIso" in br: good = good & arr.lep_isLooseIso
                        pt, eta, phi, e, q = arr.lep_pt[good], arr.lep_eta[good], arr.lep_phi[good], arr.lep_e[good], arr.lep_charge[good]
                        ev = ak.num(pt) >= 2
                    pt, eta, phi, e = pt[ev], eta[ev], phi[ev], e[ev]
                    order = ak.argsort(pt, ascending=False)
                    pt, eta, phi, e = pt[order], eta[order], phi[order], e[order]
                    a = [ak.to_numpy(x[:, 0]).astype(float) for x in (pt, eta, phi, e)]
                    b = [ak.to_numpy(x[:, 1]).astype(float) for x in (pt, eta, phi, e)]
                    keep = np.ones(len(a[0]), bool)
                    if channel == "mumu":
                        qq = q[ev][order]
                        keep = ak.to_numpy(qq[:, 0] * qq[:, 1]) < 0
                    m, ptp = pair_mass(p4(*a), p4(*b))
                    runs = ak.to_numpy(arr.runNumber[ev]).astype(float)
                    rows.append(np.stack([m, a[0], b[0], a[1], b[1], ptp, runs], axis=1)[keep])
                    kept += int(keep.sum())
                ntot += nfile
                print(f"{name}: {nfile} events, {kept} pairs kept, {time.time() - t0:.0f} s", flush=True)
                break
            except Exception as exc:
                print(f"{name}: attempt {attempt + 1} failed: {type(exc).__name__}: {str(exc)[:150]}", flush=True)
                time.sleep(20)
    r = np.concatenate(rows) if rows else np.zeros((0, 7))
    if len(r) and np.median(r[:, 1]) > 1000:      # MeV -> GeV
        r[:, [0, 1, 2, 5]] /= 1000.0
    np.savez_compressed(os.path.join(OUT, f"{channel}.npz"), rows=r.astype(np.float32), n_events=ntot,
                        cols=["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run"])
    print(f"REDUCE_DONE {channel}: {ntot} events read, {len(r)} pairs")


if __name__ == "__main__":
    run(sys.argv[1])
