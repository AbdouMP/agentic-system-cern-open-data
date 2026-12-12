"""Test of the published claim of a scalar near 152 GeV produced together with other particles:
two photons plus (a) a lepton, (b) a b-tagged jet, (c) large missing momentum, (d) any of these.
Uses every two-photon file that carries the extra columns (first-pass files are replaced by their second pass).
For each category and each assumed mass from 140 to 156 GeV: events in a window of +-1.5 resolutions against
a background from an exponential fitted to the sidebands (110-120 and 130-180 GeV, Higgs region left out)."""
import os, sys, glob, json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson, norm
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto")
tabs = {}
for ch in ("atlas_gamgam", "atlas_gamgamx"):
    for f in glob.glob(os.path.join(OUT, ch, "*.npz")):
        d = np.load(f, allow_pickle=True); cols = [str(x) for x in d["cols"]]
        if "nlep" in cols:
            tabs[os.path.basename(f)] = (d["rows"], cols)
if not tabs:
    print("no file with the extra columns yet"); sys.exit()
c = {k: i for i, k in enumerate(next(iter(tabs.values()))[1])}
r = np.concatenate([t[0] for t in tabs.values()])
m = r[:, c["mass"]]
r = r[(r[:, c["pt1"]] > 0.35 * m) & (r[:, c["pt2"]] > 0.25 * m) & (r[:, c["pt1"]] > 25) & (r[:, c["pt2"]] > 25)]; m = r[:, c["mass"]]
print(f"{len(tabs)} of 16 files with extra columns, {len(r)} selected photon pairs")
cats = {"+ lepton": r[:, c["nlep"]] >= 1, "+ b-jet": r[:, c["nbjet"]] >= 1, "+ missing momentum > 90 GeV": r[:, c["met"]] > 90}
cats["+ any of the three"] = cats["+ lepton"] | cats["+ b-jet"] | cats["+ missing momentum > 90 GeV"]
cats["inclusive"] = np.ones(len(r), bool)
res = lambda x: 0.016 * x


def bkg_fit(mm):
    lo, hi = 110.0, 180.0
    sb = mm[((mm > lo) & (mm < 120)) | ((mm > 130) & (mm < hi))]
    def nll(p):
        a, b = p
        f = lambda x: np.exp(a + b * (x - 145) / 35.0)
        xs = np.linspace(lo, hi, 281); w = f(xs); mask = (xs < 120) | (xs > 130)
        return float(np.trapz(np.where(mask, w, 0), xs) - np.log(f(sb)).sum())
    p = minimize(nll, [np.log(max(len(sb), 1) / 60.0), -1.0], method="Nelder-Mead").x
    return lambda a_, b_: float(np.trapz(np.exp(p[0] + p[1] * (np.linspace(a_, b_, 41) - 145) / 35.0), np.linspace(a_, b_, 41)))


out = {}
masses = np.arange(140, 156.1, 2.0)
print(f"{'category':30s} {'pairs':>7s} | " + " ".join(f"{x:5.0f}" for x in masses) + "   (local Z at each assumed mass; observed/expected at 148 and 152)")
for name, s in cats.items():
    mm = m[s]
    if ((mm > 110) & (mm < 180)).sum() < 25:
        print(f"{name:30s} {int(s.sum()):7d} | too few events"); continue
    B = bkg_fit(mm); zs = []; det = {}
    for x in masses:
        w = 1.5 * res(x); o = int(((mm > x - w) & (mm < x + w)).sum()); b = B(x - w, x + w)
        p = poisson.sf(o - 1, b) if o > b else 1 - poisson.sf(o, b)
        z = float(norm.isf(min(max(p, 1e-12), 1 - 1e-12))) if o > b else -float(norm.isf(min(max(p, 1e-12), 1 - 1e-12)))
        zs.append(z); det[float(x)] = (o, round(b, 1))
    print(f"{name:30s} {int(s.sum()):7d} | " + " ".join(f"{z:5.1f}" for z in zs) + f"   148: {det[148.0][0]}/{det[148.0][1]}  152: {det[152.0][0]}/{det[152.0][1]}")
    out[name] = dict(z=dict(zip(map(float, masses), zs)), counts=det)
json.dump(dict(files=len(tabs), results=out), open(os.path.join(OUT, "gamgam_plus_x.json"), "w"), indent=1)
