"""Re-analysis with the procedure that finds the Higgs boson: at every mass from 115 to 390 GeV, fit the separate 1 GeV bins within
+-30 GeV with a smooth falling curve PLUS a narrow peak of the detector resolution at that mass (the peak is part of the fit, so it
is not measured against its neighbours and cannot ring). Significance = how much the peak improves the fit, with its sign.
ATLAS 2016 and CMS 2016, all pair momenta and pair momentum below 5 GeV; the two experiments combined at each mass.
Real data only (two_photon_unsmoothed_all_data.csv). Writes bump_hunt_like_higgs.json/.csv"""
import os, csv, json, numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); M = np.array([float(r["mass (GeV)"]) for r in R]); G = np.arange(115., 390.01, 1.)
def get(nm, cut): return np.array([float(r["%s, pair momentum %s: observed (pairs)" % (nm, cut)]) for r in R])
def fit(t):
    h, res, g = t; k = abs(M - g) <= 30; x = M[k]; y = h[k]; u = (x - g) / 30.; X = np.vander(u, 3, increasing=True); s = res * g; pk = np.exp(-.5 * ((x - g) / s) ** 2); pk /= pk.sum()
    p = np.zeros(3); p[0] = np.log(max(y.mean(), 1e-3))
    for _ in range(60):
        mu = np.exp(X @ p); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(3), X.T @ (y - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-10: break
    nll = lambda mu: float((mu - y * np.log(mu)).sum()); f0 = nll(np.exp(X @ p))
    def f(q):
        mu = np.exp(X @ q[:3]) + q[3] * pk
        return 1e30 if (mu <= 1e-9).any() else nll(mu)
    best = None
    for s0 in (0., 3 * np.sqrt(y.mean()), -2 * np.sqrt(y.mean())):
        r = minimize(f, np.r_[p, s0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=8000, maxfev=8000))
        if best is None or r.fun < best.fun: best = r
    return float(np.sign(best.x[3]) * np.sqrt(max(2 * (f0 - best.fun), 0))), float(best.x[3])
if __name__ == "__main__":
    J = {}; cols = {}
    for cut in ("all pair momenta", "below 5 GeV"):
        a, c = get("ATLAS 2016", cut), get("CMS 2016", cut)
        with Pool(6) as pool: FA = pool.map(fit, [(a, .016, g) for g in G]); FC = pool.map(fit, [(c, .012, g) for g in G])
        za, na = np.array([v[0] for v in FA]), np.array([v[1] for v in FA]); zc, nc = np.array([v[0] for v in FC]), np.array([v[1] for v in FC]); zz = (za + zc) / np.sqrt(2); cols[cut] = (za, na, zc, nc, zz)
        def tops(v, n=7, sign=1):
            out = []
            for i in np.argsort(-sign * v):
                if all(abs(G[i] - G[j]) > 10 for j in out): out.append(i)
                if len(out) == n: break
            return out
        print("\n== %s | scatter of the combined significance over all masses: %.2f" % (cut, zz.std()))
        print("   highest peaks (both experiments combined):"); J[cut] = dict(peaks=[], dips=[])
        for i in tops(zz): J[cut]["peaks"].append(dict(mass_GeV=int(G[i]), ATLAS_sigma=round(float(za[i]), 2), ATLAS_pairs=round(float(na[i])), CMS_sigma=round(float(zc[i]), 2), CMS_pairs=round(float(nc[i])), combined=round(float(zz[i]), 2))); print("      %3d GeV: ATLAS %+5.1fσ (%+5.0f pairs) | CMS %+5.1fσ (%+5.0f pairs) | combined %+5.1fσ" % (G[i], za[i], na[i], zc[i], nc[i], zz[i]))
        print("   deepest dips:")
        for i in tops(zz, 4, -1): J[cut]["dips"].append(dict(mass_GeV=int(G[i]), combined=round(float(zz[i]), 2))); print("      %3d GeV: ATLAS %+5.1fσ | CMS %+5.1fσ | combined %+5.1fσ" % (G[i], za[i], zc[i], zz[i]))
        for g in (125, 195, 197, 279): i = int(np.where(G == g)[0][0]); print("   at %d GeV: ATLAS %+.1fσ (%+.0f pairs), CMS %+.1fσ (%+.0f pairs), combined %+.1fσ" % (g, za[i], na[i], zc[i], nc[i], zz[i]))
    json.dump(J, open(os.path.join(H, "bump_hunt_like_higgs.json"), "w"), indent=1)
    with open(os.path.join(H, "bump_hunt_like_higgs.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["mass (GeV)"] + [x for cut in cols for x in ("ATLAS 2016 peak significance (sigma), " + cut, "ATLAS 2016 peak size (pairs), " + cut, "CMS 2016 peak significance (sigma), " + cut, "CMS 2016 peak size (pairs), " + cut, "combined significance (sigma), " + cut)])
        for i, g in enumerate(G): w.writerow([int(g)] + [round(float(v[i]), 2) for cut in cols for v in cols[cut]])
