"""Noise measured in the real data itself, without any random numbers.
The same likelihood fit as in methods_table.py is run at every mass from 140 to 400 GeV in the real spectra,
in the low-momentum slice and in control slices of higher pair transverse momentum (same detectors, same selection).
Question: how often do the real data, at masses and slices where no signal is claimed, give a value as large as the candidate?"""
import os, sys, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import methods_table as M
HERE = os.path.dirname(os.path.abspath(__file__))
MASS = np.arange(140., 400.01, 1.); HALF = 40.
SL = [("below 5 GeV", 0, 5), ("5-10 GeV", 5, 10), ("10-20 GeV", 10, 20), ("20-40 GeV", 20, 40), ("above 40 GeV", 40, 1e9)]
def scan(m, res):
    q = []
    for m0 in MASS:
        F = M.Fit(m0 - HALF, m0 + HALF, 1.0, res); h, _ = np.histogram(m, F.e); b, _ = F.bkg(h); mu = np.exp(F.X @ b); fb = (mu - h * np.log(np.maximum(mu, 1e-300))).sum()
        p, fs = F.sig(h, F.template(m0), b); q.append(max(2 * (fb - fs), 0))
    return np.array(q)
D = {}
for s in ("atlas", "cms16"):
    m, pp, _ = M.sample(s, "higgs")           # full mass range; CMS 2016 with all runs that pass the trigger
    for lab, lo, hi in SL: D[(s, lab)] = scan(m[(pp >= lo) & (pp < hi)], M.RES[s]); print(s, lab, "done", flush=True)
out = {"mass": MASS.tolist()}
def peaks(z, thr):
    """separate maxima at or above thr (maxima closer than 8 GeV count once)"""
    idx = [i for i in range(len(z)) if z[i] >= thr and z[i] == z[max(0, i - 8):i + 9].max()]; return [(float(MASS[i]), round(float(z[i]), 2)) for i in idx]
for lab, lo, hi in SL:
    za, zc = np.sqrt(D[("atlas", lab)]), np.sqrt(D[("cms16", lab)]); zj = np.sqrt(D[("atlas", lab)] + D[("cms16", lab)])
    both = np.where((za > 0) & (zc > 0), zj, 0)       # a joint excess needs both experiments positive
    out[lab] = dict(atlas=za.round(2).tolist(), cms16=zc.round(2).tolist(), joint=both.round(2).tolist())
    print("\npair momentum %s: joint ATLAS + CMS 2016, both positive" % lab)
    print("   largest values: " + ", ".join("%.0f GeV %.2f sigma" % p for p in sorted(peaks(both, 2.0), key=lambda t: -t[1])[:8]))
    print("   ATLAS alone above 2.4 sigma: " + ", ".join("%.0f GeV %.2f sigma" % p for p in peaks(za, 2.4)))
    print("   CMS alone above 2.1 sigma:   " + ", ".join("%.0f GeV %.2f sigma" % p for p in peaks(zc, 2.1)))
json.dump(out, open(os.path.join(HERE, "data_null.json"), "w"))
cand = max(out["below 5 GeV"]["joint"][int(180 - 140):int(210 - 140) + 1]); print("\ncandidate (joint, 180-210 GeV, below 5 GeV): %.2f sigma" % cand)
tot = 0; hit = 0
for lab, lo, hi in SL:
    z = np.array(out[lab]["joint"]); ok = np.ones(len(MASS), bool)
    if lab == "below 5 GeV": ok = (MASS < 180) | (MASS > 210)
    w = [z[ok & (MASS >= a) & (MASS < a + 30)].max() for a in np.arange(140, 400, 30) if (ok & (MASS >= a) & (MASS < a + 30)).sum() >= 20]
    tot += len(w); hit += sum(x >= cand for x in w); print("  %-13s 30 GeV ranges of real data: %d, with a joint value >= candidate: %d (largest %.2f sigma)" % (lab, len(w), sum(x >= cand for x in w), max(w)))
print("ALL: %d of %d ranges of real data without a claimed signal reach the candidate's value" % (hit, tot))
