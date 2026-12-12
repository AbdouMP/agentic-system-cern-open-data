"""Second search in the DELPHI data already on disk (no download): two isolated photons in hadronic Z decays.
A light particle X radiated in Z -> q qbar X with X -> gamma gamma would give a peak in the two-photon mass.
Validation built in: the neutral pion and eta meson must appear as peaks at 0.135 and 0.548 GeV in ordinary
(non-isolated) photon pairs.

Per year: reads the reduced DELPHI files (all particles of hadronic events with a neutral above 4 GeV) and writes
  pairs   isolated pairs: mass, E1, E2, iso1, iso2, opening angle (deg), n charged, collision energy, run
  lowmass histogram of the mass of all photon pairs below 1 GeV (each photon above 1 GeV), for the meson peaks
usage: delphi_diphoton.py reduce <year> | scan
"""
import os, sys, glob, math, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "autosearch"))
import delphi_data as dd

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "delphi")
D = "/Volumes/alpwork/delphi"
CONE = math.cos(math.radians(15.0))
LOWBINS = np.linspace(0, 1.0, 101)


def reduce(year):
    folder = os.path.join(D, "out" + year)
    rows, low, nhad = [], np.zeros(len(LOWBINS) - 1), 0
    for c in sorted(glob.glob(os.path.join(folder, "*.counts"))):
        nhad += int(open(c).read().split()[1])
        for ih, rh, p in dd.read_events(c[:-7] + ".bin"):
            E = p[:, 3]; pabs = np.linalg.norm(p[:, :3], axis=1)
            ok = pabs > 0
            d = np.zeros((len(p), 3)); d[ok] = p[ok, :3] / pabs[ok, None]
            ph = np.where((p[:, 4] == 0) & (np.abs(p[:, 5] - 21.0) < 0.5) & ((p[:, 6] > 0) | (p[:, 7] > 0)) & (E > 1.0))[0]
            if len(ph) < 2:
                continue
            ph = ph[np.argsort(-E[ph])][:6]
            for a in range(len(ph)):
                for b in range(a + 1, len(ph)):
                    i, j = ph[a], ph[b]
                    cosij = float(d[i] @ d[j])
                    m = math.sqrt(max(2 * E[i] * E[j] * (1 - cosij), 0.0))
                    if m < 1.0:
                        k = int(m / 0.01)
                        if k < len(low): low[k] += 1
                    if E[i] < 5.0 or E[j] < 3.0:
                        continue
                    iso = []
                    for k_, o in ((i, j), (j, i)):
                        ins = d @ d[k_] > CONE
                        ins[k_] = False; ins[o] = False
                        iso.append(float(E[ins].sum()))
                    if max(iso) > 2.0:
                        continue
                    rows.append((m, E[i], E[j], iso[0], iso[1], math.degrees(math.acos(max(-1, min(1, cosij)))), float((p[:, 4] != 0).sum()), float(rh[0]), float(ih[0])))
    np.savez_compressed(os.path.join(OUT, f"diphoton{year}.npz"), rows=np.array(rows, dtype=np.float32).reshape(-1, 9), low=low, n_hadronic=nhad,
                        cols=["mass", "e1", "e2", "iso1", "iso2", "angle", "nch", "ecm", "run"])
    print(f"year {year}: {nhad} hadronic Z, {len(rows)} isolated photon pairs, {int(low.sum())} low-mass pairs", flush=True)


def scan():
    import scan as sc
    from scipy.stats import norm
    rows, low, nhad = [], 0, 0
    for f in sorted(glob.glob(os.path.join(OUT, "diphoton9?.npz"))):
        d = np.load(f); rows.append(d["rows"]); low = low + d["low"]; nhad += int(d["n_hadronic"])
    r = np.concatenate(rows)
    print(f"DELPHI 1992-95: {nhad} hadronic Z decays; {len(r)} isolated photon pairs (E1 > 5, E2 > 3 GeV, cone energy < 2 GeV)")
    cen = 0.5 * (LOWBINS[1:] + LOWBINS[:-1])
    for name, m0, w in (("neutral pion", 0.135, 0.05), ("eta meson", 0.548, 0.08)):
        s = np.abs(cen - m0) < w; sb = (np.abs(cen - m0) > w) & (np.abs(cen - m0) < 2.5 * w)
        base = low[sb].mean() * s.sum(); exc = low[s].sum() - base
        print(f"  validation, {name}: peak bin at {cen[s][low[s].argmax()]:.3f} GeV (true {m0}); {exc:.0f} pairs above the sidebands ({exc / math.sqrt(max(base, 1)):.0f} sigma)")
    tight = r[(r[:, 3] < 0.5) & (r[:, 4] < 0.5) & (r[:, 6] >= 5)]
    for label, t in (("loose isolation (< 2 GeV)", r[r[:, 6] >= 5]), ("tight isolation (< 0.5 GeV)", tight)):
        m = t[:, 0]; runs = t[:, 8]
        print(f"\n  {label}: {len(t)} pairs; mass histogram 0-2-5-10-20-30-40-50-60-80 GeV: {np.histogram(m, [0, 2, 5, 10, 20, 30, 40, 50, 60, 80])[0].tolist()}")
        rng = np.random.default_rng(3); sc.ORDER, sc.WIN = 2, 8.0
        res = lambda x: 0.035 * x + 0.3            # DELPHI calorimeter: a few per cent on the pair mass
        pts, x = [], 3.0
        while x < 70:
            p = sc.local_z(x, m, res, rng, boot=False)
            if p: pts.append(p)
            x += 0.5 * res(x)
        if not pts:
            print("   too few pairs to scan"); continue
        z = np.array([p["z"] for p in pts]); spread = max(np.std(z), 1.0)
        best = sorted(pts, key=lambda p: -p["z"])[:3]
        print(f"   scanned {len(pts)} masses from 3 to 70 GeV; spread of significances {np.std(z):.2f}")
        for p in best:
            h = [sc.local_z(p["m"], m[(runs % 2) == k], res, rng, boot=False) for k in (0, 1)]
            print(f"   excess at {p['m']:5.1f} GeV: observed {p['obs']:.0f}, background {p['bkg']:.1f}, Z {p['z']:.2f} (calibrated {p['z'] / spread:.2f}); halves {h[0]['z'] if h[0] else float('nan'):.2f} / {h[1]['z'] if h[1] else float('nan'):.2f}")
    json.dump(dict(n_hadronic=nhad, pairs=int(len(r)), tight=int(len(tight))), open(os.path.join(OUT, "diphoton_scan.json"), "w"))


if __name__ == "__main__":
    if sys.argv[1] == "reduce": reduce(sys.argv[2])
    else: scan()
