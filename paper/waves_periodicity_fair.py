"""Fair version of test 1 of waves_periodicity_test: each simulated noise-only spectrum gets its expected pairs from the SAME local fit
as the data (+-40 GeV, bins within +-2 resolutions left out), so any wave that the method itself creates is also in the simulation.
ATLAS 2016 and CMS 2016, pair momentum below 5 GeV, residuals over 150-360 GeV, simulated spectra drawn over 110-400 GeV from the
expected pairs of the data. 240 simulated spectra per sample. Writes waves_periodicity_fair.json"""
import os, csv, json, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.signal import lombscargle
H = os.path.dirname(os.path.abspath(__file__)); XC = np.arange(110., 400.01, 1.); TEST = np.arange(150., 360.01, 1.); PER = np.linspace(8, 120, 225)
def expected(h, res, g):
    a, b = max(g - 40, 110.), min(g + 40, 400.); k = (XC >= a) & (XC <= b) & (abs(XC - g) >= 2 * res * g); x = XC[k]; y = h[k]; u = (x - .5 * (a + b)) / (.5 * (b - a)); ug = (g - .5 * (a + b)) / (.5 * (b - a))
    start = np.array([np.log(max(y.mean(), 1e-3))])
    for order in (1, 2, 3):
        X = np.vander(u, order + 1, increasing=True); p0 = np.r_[start, 0.0]
        f = lambda p: float((np.exp(np.clip(X @ p, -40, 40)) - y * np.clip(X @ p, -40, 40)).sum()); gr = lambda p: X.T @ (np.exp(np.clip(X @ p, -40, 40)) - y)
        r = minimize(f, p0, jac=gr, method="BFGS")
        if not np.isfinite(r.fun) or abs(r.x).max() > 30: break
        start = r.x
    return float(np.exp(np.vander([ug], len(start), increasing=True) @ start)[0])
def stats(t):
    h, res = t; b = np.array([expected(h, res, g) for g in TEST]); o = h[(XC >= 150) & (XC <= 360)]; r = (o - b) / np.sqrt(b); r = r - r.mean(); out = []
    for x in (TEST, TEST ** 2 / 400., np.log(TEST) * 200.):
        p = lombscargle(x, r, 2 * np.pi / PER, normalize=True); out += [float(p.max()), float(PER[p.argmax()])]
    return out + [float(r.std())]
if __name__ == "__main__":
    R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); rng = np.random.default_rng(5); J = {}
    for nm, res in (("ATLAS 2016", .016), ("CMS 2016", .012)):
        k = "%s, pair momentum below 5 GeV: " % nm; o = np.array([float(r[k + "observed (pairs)"]) for r in R]); b = np.array([float(r[k + "expected (pairs)"]) for r in R])
        with Pool(6) as pool: S = np.array(pool.map(stats, [(o, res)] + [(rng.poisson(b).astype(float), res) for _ in range(240)]))
        d, T = S[0], S[1:]; J[nm] = {}
        print("%s (scatter of the residuals: data %.2f, simulated noise %.2f)" % (nm, d[6], T[:, 6].mean()))
        for i, sp in enumerate(("mass", "mass squared", "log(mass)")):
            frac = float((T[:, 2 * i] >= d[2 * i]).mean()); J[nm][sp] = dict(period_GeV=round(d[2 * i + 1], 1), power=round(d[2 * i], 3), noise_fraction=round(frac, 3), noise_median_period_GeV=round(float(np.median(T[:, 2 * i + 1])), 1))
            print("   %-13s strongest period %.0f GeV | noise processed the same way gives one as strong in %.0f%% of spectra (their typical strongest period: %.0f GeV)" % (sp, d[2 * i + 1], 100 * frac, np.median(T[:, 2 * i + 1])))
    json.dump(J, open(os.path.join(H, "waves_periodicity_fair.json"), "w"), indent=1)
