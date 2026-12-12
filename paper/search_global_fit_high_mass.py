"""Extension of search_global_fit to higher masses: 380 to 1600 GeV, ATLAS 2016 and CMS 2016, one smooth background curve per
experiment (exponential of a polynomial of order 4 in log(mass)), bins of 0.8% of the mass (about half the resolution).
Peak scan 400-1500 GeV, combined significance, and 3000 refitted noise-only simulations for the look-elsewhere effect.
Cuts: pair momentum below 5 GeV, below 10 GeV, all. Writes search_global_fit_high_mass.json"""
import os, json, numpy as np
import make_csv_all_unsmoothed as A
H = A.HERE; E = 380. * 1.008 ** np.arange(0, 181); E = E[E <= 1610]; M = np.sqrt(E[1:] * E[:-1]); DW = np.diff(E); G = M[(M >= 400) & (M <= 1500)]; rng = np.random.default_rng(29); NT = 3000; ORDER = 4
U = (np.log(M) - np.log(M).mean()) / np.log(M).std(); X = np.vander(U, ORDER + 1, increasing=True)
def fit(h):
    h = np.atleast_2d(h); p = np.zeros((h.shape[0], ORDER + 1)); p[:, 0] = np.log(np.maximum(h.mean(1), 1e-3))
    for _ in range(80):
        mu = np.exp(np.clip(p @ X.T, -30, 30)); Am = np.einsum("ni,ij,ik->njk", mu, X, X) + 1e-9 * np.eye(ORDER + 1); d = np.linalg.solve(Am, ((h - mu) @ X)[..., None])[..., 0]; p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(p @ X.T)
def templ(res): T = np.exp(-.5 * ((M[None, :] - G[:, None]) / (res * G[:, None])) ** 2) * DW[None, :]; return T / T.sum(1, keepdims=True)
TA, TC = templ(.016), templ(.012)
scan = lambda h, b, T: ((h - b) @ T.T) / np.sqrt(b @ (T ** 2).T)
J = {}
for cut, lab in ((5., "below 5 GeV"), (10., "below 10 GeV"), (1e9, "all pair momenta")):
    ha = np.histogram(A.S["ATLAS 2016"][0][A.S["ATLAS 2016"][0][:, 1] < cut, 0], E)[0].astype(float); hc = np.histogram(A.S["CMS 2016"][0][A.S["CMS 2016"][0][:, 1] < cut, 0], E)[0].astype(float)
    ba, bc = fit(ha)[0], fit(hc)[0]; za, zc = scan(ha, ba, TA), scan(hc, bc, TC); wa, wc = np.sqrt(ba @ TA.T), np.sqrt(bc @ TC.T); zz = (wa * za + wc * zc) / np.hypot(wa, wc)
    ta, tc = rng.poisson(ba, size=(NT, len(M))).astype(float), rng.poisson(bc, size=(NT, len(M))).astype(float); tzz = (wa * scan(ta, fit(ta), TA) + wc * scan(tc, fit(tc), TC)) / np.hypot(wa, wc); tmax = tzz.max(1)
    tops = []
    for i in np.argsort(-zz):
        if all(abs(np.log(G[i] / G[j])) > 0.06 for j in tops): tops.append(i)
        if len(tops) == 4: break
    J[lab] = dict(pairs_ATLAS=int(ha.sum()), pairs_CMS=int(hc.sum()), noise_median_highest_sigma=round(float(np.median(tmax)), 2), peaks=[dict(mass_GeV=int(round(G[i])), ATLAS_sigma=round(float(za[i]), 2), CMS_sigma=round(float(zc[i]), 2), combined_sigma=round(float(zz[i]), 2), noise_somewhere_fraction=round(float((tmax >= zz[i]).mean()), 3)) for i in tops])
    print("== %s, 380-1600 GeV | ATLAS %d pairs, CMS %d pairs | noise: typical highest peak %+.1f sigma" % (lab, ha.sum(), hc.sum(), np.median(tmax)))
    for d in J[lab]["peaks"]: print("     %d GeV: ATLAS %+.1f sigma, CMS %+.1f sigma, combined %+.1f sigma | noise gives this anywhere in %.0f%%" % (d["mass_GeV"], d["ATLAS_sigma"], d["CMS_sigma"], d["combined_sigma"], 100 * d["noise_somewhere_fraction"]))
json.dump(J, open(os.path.join(H, "search_global_fit_high_mass.json"), "w"), indent=1)
