"""Search for a narrow two-photon peak with ONE smooth background curve per experiment over the whole range (no local fit, so the
method creates no waves). ATLAS 2016 and CMS 2016, 135-400 GeV, separate 1 GeV bins (two_photon_unsmoothed_all_data.csv).
Background: exponential of a polynomial in log(mass), fitted to all bins of the experiment (orders 3, 4 and 5 are all reported, to see
whether the result depends on the choice).  Peak: Gaussian of the detector resolution (ATLAS 1.6%, CMS 1.2% of the mass).
For every mass 140-395 GeV: significance of a peak in ATLAS, in CMS, and combined (same mass in both, weights from the background).
Look-elsewhere: 3000 simulated noise-only spectra per experiment, each REFITTED with the same smooth curve, give how often noise makes
a combined peak at least as high anywhere in 140-395 GeV. Cuts: pair momentum below 3, 5, 10 GeV and all.
Writes search_global_fit.json and search_global_fit.csv"""
import os, csv, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv"))) if float(r["mass (GeV)"]) >= 135]
M = np.array([float(r["mass (GeV)"]) for r in R]); G = np.arange(140., 395.01, 1.); rng = np.random.default_rng(17); NT = 3000
U = (np.log(M) - np.log(M).mean()) / np.log(M).std()
def fit(h, order):
    X = np.vander(U, order + 1, increasing=True); h = np.atleast_2d(h); p = np.zeros((h.shape[0], order + 1)); p[:, 0] = np.log(h.mean(1))
    for _ in range(60):
        mu = np.exp(np.clip(p @ X.T, -30, 30)); A = np.einsum("ni,ij,ik->njk", mu, X, X) + 1e-9 * np.eye(order + 1); d = np.linalg.solve(A, ((h - mu) @ X)[..., None])[..., 0]; p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(p @ X.T)
def templ(res): T = np.exp(-.5 * ((M[None, :] - G[:, None]) / (res * G[:, None])) ** 2); return T / T.sum(1, keepdims=True)
TA, TC = templ(.016), templ(.012)
def scan(h, b, T): return ((h - b) @ T.T) / np.sqrt(b @ (T ** 2).T), (h - b) @ (T / (T ** 2).sum(1, keepdims=True)).T      # significance, and extra pairs under the peak
def get(nm, cut): return np.array([float(r["%s, pair momentum %s: observed (pairs)" % (nm, cut)]) for r in R])
J = {}; rows = {}
for cut in ("below 3 GeV", "below 5 GeV", "below 10 GeV", "all pair momenta"):
    a, c = get("ATLAS 2016", cut), get("CMS 2016", cut); J[cut] = {}
    for order in (3, 4, 5):
        ba, bc = fit(a, order)[0], fit(c, order)[0]; za, na = scan(a, ba, TA); zc, nc = scan(c, bc, TC); wa, wc = np.sqrt(ba @ TA.T), np.sqrt(bc @ TC.T); zz = (wa * za + wc * zc) / np.hypot(wa, wc)
        g5 = lambda x: x[: len(M) // 5 * 5].reshape(-1, 5).sum(1); chi = lambda h, b: float((((g5(h) - g5(b)) ** 2) / g5(b)).sum()); ndf = len(M) // 5 - order - 1
        ta, tc = rng.poisson(ba, size=(NT, len(M))).astype(float), rng.poisson(bc, size=(NT, len(M))).astype(float); tza = scan(ta, fit(ta, order), TA)[0]; tzc = scan(tc, fit(tc, order), TC)[0]; tzz = (wa * tza + wc * tzc) / np.hypot(wa, wc); tmax = tzz.max(1); tmin = np.minimum(tza, tzc).max(1)
        tops = []
        for i in np.argsort(-zz):
            if all(abs(G[i] - G[j]) > 12 for j in tops): tops.append(i)
            if len(tops) == 5: break
        J[cut]["order %d" % order] = dict(chi2_per_ndf_ATLAS=round(chi(a, ba) / ndf, 2), chi2_per_ndf_CMS=round(chi(c, bc) / ndf, 2), noise_median_highest_sigma=round(float(np.median(tmax)), 2),
            peaks=[dict(mass_GeV=int(G[i]), ATLAS_sigma=round(float(za[i]), 2), ATLAS_extra_pairs=round(float(na[i]), 1), CMS_sigma=round(float(zc[i]), 2), CMS_extra_pairs=round(float(nc[i]), 1), combined_sigma=round(float(zz[i]), 2), noise_somewhere_fraction=round(float((tmax >= zz[i]).mean()), 4), both_high_noise_fraction=round(float((tmin >= min(za[i], zc[i])).mean()), 4)) for i in tops],
            lowest=dict(mass_GeV=int(G[zz.argmin()]), combined_sigma=round(float(zz.min()), 2)))
        if order == 4: rows[cut] = (za, zc, zz)
        print("== %s | order %d | fit quality chi2/ndf: ATLAS %.2f, CMS %.2f | noise: typical highest peak anywhere %+.1f sigma | deepest dip %+.1f sigma at %d GeV" % (cut, order, chi(a, ba) / ndf, chi(c, bc) / ndf, np.median(tmax), zz.min(), G[zz.argmin()]))
        for d in J[cut]["order %d" % order]["peaks"]: print("     %d GeV: ATLAS %+.1f sigma (%+.0f pairs), CMS %+.1f sigma (%+.0f pairs), combined %+.1f sigma | noise gives this anywhere in %.1f%% | both this high anywhere in %.1f%%" % (d["mass_GeV"], d["ATLAS_sigma"], d["ATLAS_extra_pairs"], d["CMS_sigma"], d["CMS_extra_pairs"], d["combined_sigma"], 100 * d["noise_somewhere_fraction"], 100 * d["both_high_noise_fraction"]))
json.dump(J, open(os.path.join(H, "search_global_fit.json"), "w"), indent=1)
with open(os.path.join(H, "search_global_fit.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mass (GeV)"] + [x for cut in rows for x in ("ATLAS 2016 peak significance (sigma), " + cut, "CMS 2016 peak significance (sigma), " + cut, "combined peak significance (sigma), " + cut)])
    for i, g in enumerate(G): w.writerow([int(g)] + [round(float(v[i]), 2) for cut in rows for v in rows[cut]])
