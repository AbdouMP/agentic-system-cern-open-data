"""Can a true peak at 195-197 GeV show its counting maximum at 193 GeV in a sample with the size and background of CMS 2012
(2,192 files)? Counting scan on a 1 GeV grid 187-203 GeV for pseudo-experiments with a simulated narrow peak injected.
Background shape from the 496 explored files, scaled. Exploratory; frozen test untouched. usage: shift12.py [n]"""
import os, sys, json, warnings, zlib
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import joint3 as J, inject as I
G = np.arange(187, 203.1, 1.0); RES = 1.57
def work(a):
    mu, mt, n, seed, nt = a; rng = np.random.default_rng(seed); g = np.exp(-0.5 * ((I.FX - mt) / RES) ** 2); g /= g.sum(); lam = mu + n * g; out = []
    for _ in range(nt):
        k = rng.poisson(lam); mm = np.repeat(I.FX, k) + rng.uniform(-0.125, 0.125, int(k.sum()))
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); out.append([I.count(mm, 0.012 * x, float(x)) for x in G])
    return np.array(out, dtype=np.float32)
if __name__ == "__main__":
    N = int(ARG[0]) if ARG else 2000; S, _ = J.load(); m = S["CMS 2012"][0]; h = np.histogram(m, I.FE)[0].astype(float); P = lambda p: p[0] + p[1] * I.FU + p[2] * I.FU ** 2 + p[3] * I.FU ** 3
    r = minimize(lambda p: float((np.exp(P(p)) - h * P(p)).sum()), [np.log(h.mean()), -1, 0, 0], method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000)); mu = np.exp(P(r.x)) * 2192 / 496.0; R = {}
    with Pool(2) as pool:
        for mt, n in ((0, 0), (195, 8), (196, 8), (197, 8), (195, 30), (196, 30), (197, 30)):
            Z = np.concatenate(pool.map(work, [(mu, mt or 197, n, zlib.crc32(f"{mt}{n}{i}".encode()), 100) for i in range(N // 100)])); am = G[Z.argmax(1)]; zmax = Z.max(1)
            R[f"{mt}_{n}"] = d = dict(true_mass=mt, pairs=n, n=len(Z), p_max_at_or_below_193=float((am <= 193).mean()), p_max_at_193=float((am == 193).mean()), mean_max_mass=float(am.mean()), sd_max_mass=float(am.std()), p_zmax_ge_2p8=float((zmax >= 2.8).mean()), p_max_le_193_and_z_ge_2p8=float(((am <= 193) & (zmax >= 2.8)).mean()), mean_z=[round(float(z), 2) for z in Z.mean(0)])
            print(f"true mass {mt or 'none'}, {n} pairs: counting maximum at or below 193 GeV in {100*d['p_max_at_or_below_193']:.1f}%; mean position {d['mean_max_mass']:.1f} +- {d['sd_max_mass']:.1f} GeV; maximum >= 2.8 sigma in {100*d['p_zmax_ge_2p8']:.1f}%; both in {100*d['p_max_le_193_and_z_ge_2p8']:.1f}%", flush=True)
    json.dump(R, open(os.path.join(J.HERE, "shift12.json"), "w"), indent=1)
