"""Third search in the DELPHI data on disk: a particle decaying to a photon and a jet (for example an
excited quark, Z -> q + q*, q* -> q gamma). Same events as the photon + jets search; the rest of the event
is clustered into two jets, energies are fixed by energy-momentum conservation from the directions and jet
velocities (as in delphi_data.photon_from_angles), and the two photon-jet masses are computed.

usage: delphi_photonjet.py reduce <year> | scan
"""
import os, sys, glob, math, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "autosearch"))
import delphi_data as dd
OUT = os.path.join(os.path.dirname(__file__), "..", "out", "delphi")
D = "/Volumes/alpwork/delphi"
ISO = math.cos(math.radians(20.0))


def solve(g, j1, j2, ecm):
    def unit(a):
        n = np.linalg.norm(a[:3]); return a[:3] / n if n > 0 else None
    ng, n1, n2 = unit(g), unit(j1), unit(j2)
    if ng is None or n1 is None or n2 is None: return None
    b1 = min(max(np.linalg.norm(j1[:3]) / max(j1[3], 1e-9), 0.3), 1.0); b2 = min(max(np.linalg.norm(j2[:3]) / max(j2[3], 1e-9), 0.3), 1.0)
    A = np.zeros((4, 3)); A[:3, 0] = ng; A[:3, 1] = n1; A[:3, 2] = n2; A[3] = (1.0, 1 / b1, 1 / b2)
    sol, _, rank, _ = np.linalg.lstsq(A, np.array([0, 0, 0, ecm]), rcond=None)
    if rank < 3 or min(sol) <= 0 or np.linalg.norm(A[:3] @ sol) > 0.15 * ecm: return None
    eg, p1, p2 = sol
    out = []
    for p, n, b in ((p1, n1, b1), (p2, n2, b2)):
        e = p / b; tot = eg * ng + p * n
        out.append(math.sqrt(max((eg + e) ** 2 - tot @ tot, 0.0)))
    return eg, out[0], out[1], p1 / b1, p2 / b2


def reduce(year):
    from fastjet import _swig as fj
    jd = fj.JetDefinition(fj.ee_kt_algorithm)
    rows, nhad = [], 0
    for c in sorted(glob.glob(os.path.join(D, "out" + year, "*.counts"))):
        nhad += int(open(c).read().split()[1])
        for ih, rh, p in dd.read_events(c[:-7] + ".bin"):
            E = p[:, 3]; pabs = np.linalg.norm(p[:, :3], axis=1); ok = pabs > 0
            d = np.zeros((len(p), 3)); d[ok] = p[ok, :3] / pabs[ok, None]
            cand = np.where((p[:, 4] == 0) & (np.abs(p[:, 5] - 21.0) < 0.5) & (E > 5.0) & ((p[:, 6] > 0) | (p[:, 7] > 0)))[0]
            best = None
            for i in cand[np.argsort(-E[cand])][:2]:
                ins = d @ d[i] > ISO; ins[i] = False
                iso = E[ins].sum() / E[i]
                if best is None or iso < best[1]: best = (i, iso)
            if best is None or best[1] > 0.05 or (p[:, 4] != 0).sum() < 5: continue
            i = best[0]
            rest = [p[k, :4].astype(float) for k in range(len(p)) if k != i and E[k] > 0.1]
            if len(rest) < 2: continue
            cs = fj.ClusterSequence([fj.PseudoJet(*map(float, v)) for v in rest], jd)
            j = cs.exclusive_jets(2)
            if len(j) != 2: continue
            y23 = cs.exclusive_ymerge(2)
            ja = [np.array([q.px(), q.py(), q.pz(), q.e()]) for q in j]
            s = solve(p[i, :4].astype(float), ja[0], ja[1], float(rh[0]))
            if s is None: continue
            eg, m1, m2, e1, e2 = s
            if not (0.5 < E[i] / eg < 1.6): continue
            rows.append((max(m1, m2), min(m1, m2), eg, e1, e2, d[i, 2], y23, float(rh[0]), float(ih[0])))
    np.savez_compressed(os.path.join(OUT, f"photonjet{year}.npz"), rows=np.array(rows, dtype=np.float32).reshape(-1, 9), n_hadronic=nhad,
                        cols=["m_hi", "m_lo", "egam", "ejet1", "ejet2", "cosg", "y23", "ecm", "run"])
    print(f"year {year}: {nhad} hadronic Z, {len(rows)} photon + two-jet events", flush=True)


def scan():
    import scan as sc
    rows, nhad = [], 0
    for f in sorted(glob.glob(os.path.join(OUT, "photonjet9?.npz"))):
        d = np.load(f); rows.append(d["rows"]); nhad += int(d["n_hadronic"])
    r = np.concatenate(rows); runs = r[:, 8]
    print(f"DELPHI 1992-95: {nhad} hadronic Z; {len(r)} photon + two-jet events")
    rng = np.random.default_rng(6); sc.ORDER, sc.WIN = 3, 8.0
    out = {}
    for label, m in (("larger photon-jet mass", r[:, 0]), ("smaller photon-jet mass", r[:, 1])):
        res = lambda x: 0.03 * x + 0.8
        lo, hi = np.quantile(m, 0.03), np.quantile(m, 0.97)
        pts, x = [], lo + 8 * res(lo)
        while x < hi - 8 * res(hi):
            p = sc.local_z(x, m, res, rng, boot=False)
            if p: pts.append(p)
            x += 0.5 * res(x)
        good = np.array([p["z"] for p in pts if p["smooth"]])
        spread = max(1.4826 * np.median(np.abs(good - np.median(good))), 1.0) if len(good) > 8 else 1.0
        print(f"\n  {label}: range scanned {pts[0]['m']:.0f}-{pts[-1]['m']:.0f} GeV, {len(pts)} masses, {sum(not p['smooth'] for p in pts)} rejected (background not smooth), robust spread {spread:.2f}")
        best = sorted([p for p in pts if p["smooth"]], key=lambda p: -p["z"])[:3]
        for p in best:
            h = [sc.local_z(p["m"], m[(runs % 2) == k], res, rng, boot=False) for k in (0, 1)]
            print(f"   {p['m']:5.1f} GeV: observed {p['obs']:.0f}, background {p['bkg']:.1f}, Z raw {p['z']:.2f}, calibrated {p['z'] / spread:.2f}; halves {h[0]['z'] if h[0] else float('nan'):.2f} / {h[1]['z'] if h[1] else float('nan'):.2f}")
        out[label] = [dict(m=p["m"], z=p["z"] / spread) for p in best]
    json.dump(out, open(os.path.join(OUT, "photonjet_scan.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "reduce": reduce(sys.argv[2])
    else: scan()
