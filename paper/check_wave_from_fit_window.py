"""Check of the statement "the slow waves come from the local fit": if it is true, changing the width of the local fit must change
the length of the waves in pure noise. 80 simulated noise-only spectra (ATLAS 2016 size, pair momentum below 5 GeV) are processed
with a local fit of +-20, +-40 and +-60 GeV, and also with ONE smooth curve fitted over the whole range (no local fit at all).
Reported: the typical length of the strongest wave (15 to 120 GeV) and how much of the scatter it carries. Writes check_wave_from_fit_window.json"""
import os, csv, json, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
H = os.path.dirname(os.path.abspath(__file__)); XC = np.arange(110., 400.01, 1.); TEST = np.arange(150., 360.01, 1.); PER = np.linspace(15, 120, 421); E = np.exp(-1j * np.outer(2 * np.pi / PER, TEST))
def local(h, g, W, res=.016):
    a, b = max(g - W, 110.), min(g + W, 400.); k = (XC >= a) & (XC <= b) & (abs(XC - g) >= 2 * res * g); x = XC[k]; y = h[k]; u = (x - .5 * (a + b)) / (.5 * (b - a)); ug = (g - .5 * (a + b)) / (.5 * (b - a)); start = np.array([np.log(max(y.mean(), 1e-3))])
    for order in (1, 2, 3):
        X = np.vander(u, order + 1, increasing=True); f = lambda p: float((np.exp(np.clip(X @ p, -40, 40)) - y * np.clip(X @ p, -40, 40)).sum()); gr = lambda p: X.T @ (np.exp(np.clip(X @ p, -40, 40)) - y)
        r = minimize(f, np.r_[start, 0.0], jac=gr, method="BFGS")
        if not np.isfinite(r.fun) or abs(r.x).max() > 30: break
        start = r.x
    return float(np.exp(np.vander([ug], len(start), increasing=True) @ start)[0])
def glob(h, order=4):
    u = (np.log(XC) - np.log(XC).mean()) / np.log(XC).std(); X = np.vander(u, order + 1, increasing=True); p = np.zeros(order + 1); p[0] = np.log(h.mean())
    for _ in range(100):
        mu = np.exp(np.clip(X @ p, -30, 30)); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(order + 1), X.T @ (h - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(X @ p)
def one(t):
    h, W = t; k = (XC >= 150) & (XC <= 360); b = glob(h)[k] if W == 0 else np.array([local(h, g, W) for g in TEST]); r = (h[k] - b) / np.sqrt(b); r = r - r.mean(); p = np.abs(E @ r) ** 2 / (len(r) ** 2 * r.var() / 2.) ; return float(PER[p.argmax()]), float(p.max())
if __name__ == "__main__":
    R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); b = glob(np.array([float(r["ATLAS 2016, pair momentum below 5 GeV: expected (pairs)"]) for r in R])); rng = np.random.default_rng(9); T = [rng.poisson(b).astype(float) for _ in range(80)]; J = {}
    for W in (20, 40, 60, 0):
        with Pool(6) as pool: S = np.array(pool.map(one, [(t, W) for t in T]))
        nm = "one smooth curve over the whole range" if W == 0 else "local fit +-%d GeV" % W; J[nm] = dict(median_period_GeV=round(float(np.median(S[:, 0])), 1), period_16_84=[round(float(np.percentile(S[:, 0], q)), 1) for q in (16, 84)], median_share_of_scatter=round(float(np.median(S[:, 1])), 3))
        print("%-40s strongest wave in pure noise: typical length %.0f GeV (middle 68%%: %.0f to %.0f GeV), carrying %.1f%% of the scatter" % (nm, J[nm]["median_period_GeV"], *J[nm]["period_16_84"], 100 * J[nm]["median_share_of_scatter"]))
    json.dump(J, open(os.path.join(H, "check_wave_from_fit_window.json"), "w"), indent=1)
