"""Do the waves follow a regular pattern, and is it the same pattern in independent samples?  Unsmoothed 1 GeV bins, pair momentum
below 5 GeV, 141-400 GeV (two_photon_unsmoothed_all_data.csv). Residual per bin r = (observed - expected) / sqrt(expected).
Test 1 (regular spacing): strongest periodic component of r (Lomb-Scargle power) in mass, in mass squared and in log(mass), for
          periods of 8 to 120 GeV at 200 GeV; compared with 5000 simulated noise-only spectra (Poisson around the expected pairs).
Test 2 (same waves in independent samples): correlation of the residuals of two independent samples, bin by bin and after adding
          bins in groups of 5 GeV; compared with the same simulated spectra.
Limit: the simulated spectra keep the expected curve fixed; the expected curve of the data is a local fit (+-40 GeV), which already
removes waves longer than about 40 GeV from the data. Writes waves_periodicity_test.json"""
import os, csv, json, numpy as np
from scipy.signal import lombscargle
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); R = [r for r in R if float(r["mass (GeV)"]) >= 141]
M = np.array([float(r["mass (GeV)"]) for r in R]); rng = np.random.default_rng(11); NT = 5000; out = {}
def get(nm):
    k = "%s, pair momentum below 5 GeV: " % nm; return np.array([float(r[k + "observed (pairs)"]) for r in R]), np.array([float(r[k + "expected (pairs)"]) for r in R])
res = lambda o, b: (o - b) / np.sqrt(b)
SP = {"mass": M, "mass squared": M ** 2 / 400., "log(mass)": np.log(M) * 200.}     # scaled so that one unit is 1 GeV at 200 GeV
PER = np.linspace(8, 120, 225)
def maxpow(x, r):
    r = r - r.mean(axis=-1, keepdims=True); w = 2 * np.pi / PER
    if r.ndim == 1: p = lombscargle(x, r, w, normalize=True); return float(p.max()), float(PER[p.argmax()])
    return np.array([lombscargle(x, q, w, normalize=True).max() for q in r])
NAMES = ["ATLAS 2016", "CMS 2016", "CMS 2012 B-D", "CMS 2011", "13 TeV samples added", "CMS 7+8 TeV samples added", "all seven samples added"]
D = {nm: get(nm) for nm in NAMES}; T = {nm: res(rng.poisson(D[nm][1], size=(NT, len(M))).astype(float), D[nm][1]) for nm in NAMES}
print("TEST 1 - regular spacing: strongest periodic component, and how often pure noise gives one at least as strong")
for nm in NAMES:
    o, b = D[nm]; r = res(o, b); row = {}
    for sp, x in SP.items():
        p, per = maxpow(x, r); frac = float((maxpow(x, T[nm][:1500]) >= p).mean()); row[sp] = dict(period_GeV_at_200GeV=round(per, 1), power=round(p, 3), noise_fraction=round(frac, 3))
    out[nm] = row; print("  %-26s " % nm + " | ".join("%s: period %.0f GeV, noise gives as strong in %.0f%% of spectra" % (sp, v["period_GeV_at_200GeV"], 100 * v["noise_fraction"]) for sp, v in row.items()))
print("TEST 2 - same waves in two independent samples: correlation of the residuals (+1 = same waves, 0 = unrelated)")
g5 = lambda a: a[..., :len(M) // 5 * 5].reshape(a.shape[:-1] + (-1, 5)).sum(-1)
def corr(a, b): a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True); return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
out["correlations"] = {}
for a, b_ in (("ATLAS 2016", "CMS 2016"), ("ATLAS 2016", "CMS 2012 B-D"), ("CMS 2016", "CMS 2012 B-D"), ("13 TeV samples added", "CMS 7+8 TeV samples added"), ("CMS 2012 B-D", "CMS 2011")):
    (oa, ba), (ob, bb) = D[a], D[b_]; c1 = float(corr(res(oa, ba), res(ob, bb))); c5 = float(corr(res(g5(oa), g5(ba)), res(g5(ob), g5(bb))))
    ta = rng.poisson(ba, size=(NT, len(M))).astype(float); tb = rng.poisson(bb, size=(NT, len(M))).astype(float)
    f1 = float((corr(res(ta, ba), res(tb, bb)) >= c1).mean()); f5 = float((corr(res(g5(ta), g5(ba)), res(g5(tb), g5(bb))) >= c5).mean())
    out["correlations"]["%s vs %s" % (a, b_)] = dict(r_1GeV=round(c1, 3), noise_fraction_1GeV=round(f1, 3), r_5GeV=round(c5, 3), noise_fraction_5GeV=round(f5, 3))
    print("  %-52s 1 GeV bins (%d): r = %+.2f, noise gives this or more in %.0f%% | 5 GeV groups (%d): r = %+.2f, noise gives this or more in %.0f%%" % (a + " vs " + b_, len(M), c1, 100 * f1, len(M) // 5, c5, 100 * f5))
json.dump(out, open(os.path.join(H, "waves_periodicity_test.json"), "w"), indent=1)
