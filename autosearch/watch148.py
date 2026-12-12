"""Rescan summary for the two-photon channel, run automatically whenever a new file lands:
the Higgs (reference) and 148 GeV, in all events and split central / endcap, with the Higgs region removed
from the 148 GeV sidebands."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan as sc
cfg = sc.CHANNELS["atlas_gamgam"]; r, c, nev, nf = sc.load("atlas_gamgam"); r = r[cfg["cut"](r, c)]; m = r[:, c["mass"]]


def fit(mm, m0, order=3, win=12.0, mask=None):
    s = cfg["res"](m0); e = np.arange(m0 - win * s, m0 + win * s + s / 2, s / 2); n, _ = np.histogram(mm, bins=e); n = n.astype(float); x = 0.5 * (e[1:] + e[:-1])
    sig = np.abs(x - m0) < 1.5 * s; side = ~sig
    if mask: side &= ~((x > mask[0]) & (x < mask[1]))
    sc.ORDER = order; pred = sc.fit_sideband(x, n, side); b = pred[sig].sum(); o = n[sig].sum()
    return o, b, (o - b) / np.sqrt(b)


cen = (np.abs(r[:, c["eta1"]]) < 1.37) & (np.abs(r[:, c["eta2"]]) < 1.37)
print(f"two photons: {nf} of 16 files, {len(r)} selected pairs")
for name, m0, mask in (("Higgs 125.2", 125.2, None), ("148.0", 148.0, (120, 130))):
    for lab, s in (("all", np.ones(len(r), bool)), ("central", cen), ("endcap", ~cen)):
        zs = [fit(m[s], m0, o, w, mask)[2] for o in (2, 3, 4) for w in (8.0, 10.0, 12.0, 16.0)]
        o, b, z = fit(m[s], m0, 3, 12.0, mask)
        print(f"  {name:12s} {lab:8s} observed {o:7.0f} background {b:9.1f} excess {o - b:6.0f}  Z {z:5.2f}  (range over 12 fits {min(zs):.2f} to {max(zs):.2f})")
