"""Independent test, with DELPHI open data, of the 30 GeV muon-pair excess reported in a reanalysis of ALEPH
data (A. Heister, 2016: Z -> b bbar mu+ mu-, peak near 30.4 GeV, width about 1.8 GeV, branching ratio about
1.1e-5 of Z decays).

Input: files written by the DELPHI job delphi/mujob/mu.car (every event with two or more muon-tagged tracks).
  header  6 x int32 (run, event, hadronic tag, n charged, n muons, n particles)
          12 x float32 (collision energy, charged E, neutral e.m. E, neutral hadronic E,
                        b-tag probability hemisphere 1, hemisphere 2, whole event  [tracks with positive impact parameter],
                        thrust axis x, y, z, b-tag probability all tracks, negative tracks)
  muons   6 x float32 (px, py, pz, E, charge, DELPHI muon tag word)
A small b-tag probability means the tracks are unlikely to come all from the collision point: a b-quark event.

Selections, from loose to tight (the test is defined before looking at 30 GeV):
  A  hadronic event, opposite-sign pair of muon-tagged tracks, each above 2.5 GeV
  B  A + both muons carry the "standard" tag bit
  C  B + b-tag probability of the whole event below 0.01
The spectrum of each is scanned with a sideband fit; the result at 30.4 GeV is the test.

usage: delphi_dimuon.py [folder]     (default /Volumes/alpwork/delphi/mu_out)
"""
import os, sys, glob, json, math
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "autosearch"))
import scan as sc

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "delphi")
STD_BIT = 4
M0, W0 = 30.4, 1.8


def read(folder):
    rows, nall, nhad, nfiles = [], 0, 0, 0
    for c in sorted(glob.glob(os.path.join(folder, "*.counts"))):
        f = c[:-7] + ".bin"
        if not os.path.exists(f):
            continue
        a, h, _ = [int(x) for x in open(c).read().split()]
        nall += a; nhad += h; nfiles += 1
        b = open(f, "rb").read(); off = 0
        while off + 72 <= len(b):
            ih = np.frombuffer(b, "<i4", 6, off); rh = np.frombuffer(b, "<f4", 12, off + 24); off += 72
            n = int(ih[4]); p = np.frombuffer(b, "<f4", 6 * n, off).reshape(n, 6); off += 24 * n
            if ih[2] != 1:
                continue
            best = None
            for i in range(n):
                for j in range(i + 1, n):
                    if p[i, 4] * p[j, 4] >= 0:
                        continue
                    t = p[i, :4].astype(float) + p[j, :4].astype(float)
                    m = math.sqrt(max(t[3] ** 2 - (t[:3] ** 2).sum(), 0.0))
                    if best is None or m > best[0]:
                        std = int(int(p[i, 5]) & STD_BIT > 0) + int(int(p[j, 5]) & STD_BIT > 0)
                        best = (m, std, min(p[i, 3], p[j, 3]))
            if best:
                rows.append((best[0], best[1], best[2], rh[6], rh[10], rh[0], ih[0], ih[3]))
    return np.array(rows, dtype=np.float64).reshape(-1, 8), nall, nhad, nfiles


def test(m, label, runs):
    rng = np.random.default_rng(2)
    res = lambda x: W0
    out = dict(label=label, n=int(len(m)))
    if ((m > M0 - 12 * W0) & (m < M0 + 12 * W0)).sum() < 60:
        out["note"] = "too few events to fit"; return out
    zs = []
    for order in (1, 2, 3):
        for win in (6.0, 8.0, 10.0):
            sc.ORDER, sc.WIN = order, win
            p = sc.local_z(M0, m, res, rng, boot=False)
            if p:
                zs.append((p["z"], p["obs"], p["bkg"]))
    sc.ORDER, sc.WIN = 2, 8.0
    p = sc.local_z(M0, m, res, rng, boot=True)
    if p is None or not zs:
        out["note"] = "too few events in the sidebands to fit"; return out
    halves = [sc.local_z(M0, m[(runs % 2) == k], res, rng, boot=False) for k in (0, 1)]
    out.update(obs=p["obs"], bkg=p["bkg"], dbkg=p["dbkg"], z=p["z"], z_range=[min(z[0] for z in zs), max(z[0] for z in zs)],
               z_even=halves[0]["z"] if halves[0] else None, z_odd=halves[1]["z"] if halves[1] else None)
    # scan of the whole range for the largest excess anywhere
    best, x = None, 12.0
    while x < 70:
        q = sc.local_z(x, m, res, rng, boot=False)
        if q and (best is None or q["z"] > best["z"]):
            best = q
        x += 0.9
    out["largest_anywhere"] = dict(mass=best["m"], z=best["z"]) if best else None
    return out


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/alpwork/delphi/mu_out"
    r, nall, nhad, nfiles = read(folder)
    n_z = nhad / (0.6991 * 0.95)
    print(f"{nfiles} files, {nall} events, {nhad} hadronic Z ({n_z:.3g} Z decays); {len(r)} hadronic events with an opposite-sign muon-tagged pair")
    print(f"if the ALEPH rate (1.1e-5 of Z decays) held, about {1.1e-5 * n_z:.0f} such decays were produced in this sample, before efficiency")
    m, std, pmin, btag, runs = r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 6]
    sels = [("A  any muon tags", np.ones(len(r), bool)), ("B  both standard muons", std == 2), ("C  standard muons + b tag", (std == 2) & (btag < 0.01))]
    results = []
    print(f"\n{'selection':28s} {'pairs':>7s} {'obs at 30.4':>11s} {'bkg':>8s} {'Z':>6s} {'Z range':>13s} {'Z even':>7s} {'Z odd':>6s}  largest excess anywhere")
    for label, s in sels:
        t = test(m[s], label, runs[s]); results.append(t)
        if "z" not in t:
            print(f"{label:28s} {t['n']:7d}   {t.get('note', '')}"); continue
        la = t["largest_anywhere"]
        print(f"{label:28s} {t['n']:7d} {t['obs']:11.0f} {t['bkg']:8.1f} {t['z']:6.2f} {t['z_range'][0]:6.2f}..{t['z_range'][1]:<5.2f} "
              f"{(t['z_even'] if t['z_even'] is not None else float('nan')):7.2f} {(t['z_odd'] if t['z_odd'] is not None else float('nan')):6.2f}  "
              f"{la['z']:.2f} at {la['mass']:.1f} GeV")
    json.dump(dict(files=nfiles, events=nall, hadronic=nhad, n_z=n_z, results=results), open(os.path.join(OUT, "dimuon30.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (label, s) in zip(ax, sels):
        a.hist(m[s], bins=np.arange(10, 70.1, 1.5), histtype="step", color="k")
        a.axvline(M0, color="gray", lw=0.8, ls="--"); a.set_title(label, fontsize=9); a.set_xlabel("muon-pair mass (GeV)"); a.set_xticks([10, 40, 70])
    ax[0].set_ylabel("pairs / 1.5 GeV"); fig.suptitle(f"DELPHI open data, {nhad:,} hadronic Z decays; dashed line: 30.4 GeV", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "dimuon30.png"), dpi=150)


if __name__ == "__main__":
    main()
