"""The modelling method used in this study ("fair method").

1. Separate bins of 1 GeV in pair mass. No sliding or overlapping windows.
2. One smooth curve per sample: exp(polynomial of degree 4 in log mass), fitted to the counts by Poisson likelihood.
3. Counting test: observed pairs in a mass window against the curve in the same window.
4. Peak scan: at each test mass a narrow Gaussian peak (width = detector resolution x mass) is added to the curve and
   everything is refitted; 2 x the gain in log-likelihood is q, and sqrt(q) is the LOCAL significance in sigma.
5. Two experiments together: q values at the same mass are added.
6. Look-elsewhere: noise-only pseudo-experiments drawn from the fitted curve are scanned in exactly the same way; the share of
   them whose largest value reaches the observed one is the chance of such a peak anywhere in the scanned range.

Resolutions used: ATLAS 1.6% of the mass, CMS 1.2% of the mass.
"""
import numpy as np
from scipy.optimize import minimize

RESOLUTION = {"atlas": 0.016, "cms": 0.012}


def _nll(p, x, n, t):
    mu = np.exp(np.polyval(p[:-1], x)) + p[-1] * t
    return 1e9 if np.any(mu <= 0) else float(np.sum(mu - n * np.log(mu)))


def fit_curve(centres, counts, degree=4):
    """Smooth curve: Poisson fit of exp(polynomial in log(mass / 200 GeV)). Returns (expected pairs per bin, parameters, -log L)."""
    x = np.log(np.asarray(centres, float) / 200.0); n = np.asarray(counts, float)
    p0 = np.polyfit(x, np.log(np.maximum(n, 0.5)), degree)
    b = minimize(lambda p: _nll(np.r_[p, 0.0], x, n, 0 * x), p0, method="BFGS")
    return np.exp(np.polyval(b.x, x)), b.x, float(b.fun)


def window_count(centres, counts, low, high, degree=4):
    """Counting test: observed and expected pairs with low <= mass < high, and (observed - expected) / sqrt(expected) in sigma."""
    centres = np.asarray(centres, float); curve, _, _ = fit_curve(centres, counts, degree); w = (centres >= low) & (centres < high)
    obs = float(np.asarray(counts)[w].sum()); exp = float(curve[w].sum())
    return {"observed_pairs": obs, "expected_pairs": round(exp, 1), "sigma": round(float((obs - exp) / np.sqrt(exp)), 2)}


def peak_scan(centres, counts, test_masses, resolution, degree=4):
    """Narrow-peak scan. Returns (q, peak size in pairs) for each test mass; signed local significance = sign(size) * sqrt(q)."""
    cc = np.asarray(centres, float); x = np.log(cc / 200.0); n = np.asarray(counts, float); width = cc[1] - cc[0]
    _, p_bkg, l0 = fit_curve(cc, n, degree); out = []
    for m0 in test_masses:
        w = resolution * m0; t = width * np.exp(-0.5 * ((cc - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi))
        q = minimize(_nll, np.r_[p_bkg, 10.0], args=(x, n, t), method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-4, fatol=1e-6))
        q = minimize(_nll, q.x, args=(x, n, t), method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-4, fatol=1e-6))
        out.append((max(2 * (l0 - q.fun), 0.0), q.x[-1]))
    return np.array(out)


def signed_sigma(scan):
    return np.sign(scan[:, 1]) * np.sqrt(scan[:, 0])


def combine(*scans):
    """Several experiments, one common mass: add q of the upward peaks. Returns the combined local significance per test mass."""
    return np.sqrt(sum(np.where(s[:, 1] > 0, s[:, 0], 0.0) for s in scans))


def look_elsewhere(samples, test_masses, observed_sigma, n_toys=200, degree=4, seed=1):
    """samples: list of (centres, counts, resolution). Noise-only pseudo-experiments from each fitted curve, scanned the same way.
    Returns the share of pseudo-experiments whose largest combined significance reaches observed_sigma (the global chance)."""
    rng = np.random.default_rng(seed); curves = [fit_curve(c, n, degree)[0] for c, n, _ in samples]; hits = 0
    for _ in range(n_toys):
        scans = [peak_scan(c, rng.poisson(mu), test_masses, r, degree) for (c, _, r), mu in zip(samples, curves)]
        hits += combine(*scans).max() >= observed_sigma
    return hits / n_toys
