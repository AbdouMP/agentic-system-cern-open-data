"""Signal-injection pseudo-experiments for the low pair-momentum two-photon spectrum (exploratory; frozen test untouched).
Scenarios: S0 smooth background; S1 background with a step at 197 GeV; S2 narrow peak at 197 GeV; S3 narrow peak with
interference; S4 step + peak. Every pseudo-experiment gets BOTH the counting test (same algorithm as where148.test, with an
analytic gradient) on 185-209 GeV and the full-range likelihood fit (170-230 GeV, 1 GeV bins, mass grid 188-206 GeV).
Recorded per pseudo-experiment: counting Z per mass; likelihood best mass, pairs, improvement; the same at 197 GeV.
usage: inject.py [n per scenario] [processes]"""
import os, sys, json, time, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import dawsn
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import joint3 as J
OUTD = os.path.join(HERE, "inject"); os.makedirs(OUTD, exist_ok=True)
GRID = np.arange(185, 209.1, 2.0); FE = np.arange(150, 260 + 1e-9, 0.25); FX = .5 * (FE[1:] + FE[:-1]); FU = (FX - 200) / 50; I0 = int(round((170 - 150) / 0.25)); I1 = int(round((230 - 150) / 0.25))
def count(m, res, m0, nw=2):
    edges = np.arange(m0 - 12 * res, m0 + 12 * res + 1e-9, res / 2); h, _ = np.histogram(m, edges); x = .5 * (edges[1:] + edges[:-1]); sig = abs(x - m0) < nw * res; z = []
    for o in (2, 3, 4):
        u = (x - x.mean()) / (x.max() - x.min()); A = np.vander(u, o + 1, increasing=True); As = A[~sig]; hs = h[~sig]
        f = lambda p: (np.exp(As @ p) - hs * (As @ p)).sum(); g = lambda p: As.T @ (np.exp(As @ p) - hs)
        p0 = np.zeros(o + 1); p0[0] = np.log(max(h.mean(), 1)); p = minimize(f, p0, jac=g, method="BFGS").x; mu = np.exp(A[sig] @ p).sum(); z.append((h[sig].sum() - mu) / np.sqrt(mu))
    return float(np.median(z))
def shape(kind, n, res, rho=1.0, depth=0.2):
    """expected extra pairs per fine bin; the step multiplies the background (returned separately)"""
    g = np.exp(-0.5 * ((FX - 197.0) / res) ** 2); g /= g.sum(); d = -dawsn((FX - 197.0) / (np.sqrt(2) * res)); d /= abs(d).max() / g.max()
    add = np.zeros_like(FX); mult = np.ones_like(FX)
    if kind in ("S2", "S3", "S4"): add += n * g
    if kind == "S3": add += rho * n * d                       # more pairs below the mass, fewer above
    if kind in ("S1", "S4"): mult = 1 - depth / (1 + np.exp(-(FX - 197.0) / 1.0))
    return add, mult
import scan as _scan, zlib
RESF = {"ATLAS 2015-16": _scan.CHANNELS["atlas_gamgam"]["res"], "CMS 2016": _scan.CHANNELS["cms_gamgam"]["res"], "CMS 2012": _scan.CHANNELS["cms_gamgam"]["res"]}
def work(a):
    name, mu, res, kind, n, seed, nt = a; resf = RESF[name]; rng = np.random.default_rng(seed); add, mult = shape(kind, n, res); lam = np.maximum(mu * mult + add, 0); out = []
    for _ in range(nt):
        k = rng.poisson(lam); mm = np.repeat(FX, k) + rng.uniform(-0.125, 0.125, int(k.sum()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); zc = [count(mm, resf(float(g)), float(g)) for g in GRID]
        h = k[I0:I1].reshape(-1, 4).sum(1).astype(float); b = J.fit0(h); F = [J.fit1(h, J.gs(m, res), b.x) for m in J.MG]; q = np.array([2 * (b.fun - r.fun) for r in F]); j = int(q.argmax()); i7 = int(np.argmin(abs(J.MG - 197)))
        out.append(np.r_[zc, J.MG[j], F[j].x[3], q[j], F[i7].x[3], q[i7]])
    return np.array(out, dtype=np.float32)
if __name__ == "__main__":
    N = int(ARG[0]) if ARG else 10000; NP = int(ARG[1]) if len(ARG) > 1 else 6; import scan
    RA = scan.CHANNELS["atlas_gamgam"]["res"]; RC = scan.CHANNELS["cms_gamgam"]["res"]; S, nf12 = J.load(); files_now = len(os.listdir(os.path.join(J.OUT, "cms12_gamgam")))
    SCALE = {"ATLAS 2015-16": 1.0, "CMS 2016": 1.0, "CMS 2012": 2192 / 496.0}; RF = {"ATLAS 2015-16": RA, "CMS 2016": RC, "CMS 2012": RC}; NOM = {"ATLAS 2015-16": 40, "CMS 2016": 27, "CMS 2012": 20}
    MU = {}
    for nm, (m, res) in S.items():
        h = np.histogram(m, FE)[0].astype(float); P = lambda p: p[0] + p[1] * FU + p[2] * FU ** 2 + p[3] * FU ** 3
        r = minimize(lambda p: float((np.exp(P(p)) - h * P(p)).sum()), [np.log(h.mean()), -1, 0, 0], method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000)); MU[nm] = np.exp(P(r.x)) * SCALE[nm]
    # check the fast counting against the original on data
    from where148 import test
    for nm, (m, res) in S.items(): print(nm, "counting check at 197: original", round(test(m, RF[nm](197.0), 197.0)[2], 3), "fast", round(count(m, RF[nm](197.0), 197.0), 3), flush=True)
    CFG = [("S0", 0), ("S2", "nom"), ("S1", 0), ("S3", "nom"), ("S4", "nom"), ("S2", 80), ("S2", 10), ("S2", 20), ("S2", 5), ("S2", 100), ("S2", 50), ("S3", 80)]
    t0 = time.time()
    with Pool(NP) as pool:
        for kind, n in CFG:
            for nm, (m, res) in S.items():
                nn = NOM[nm] if n == "nom" else n; tag = f"{nm.replace(' ', '_')}_{kind}_{nn}"; fn = os.path.join(OUTD, tag + ".npz")
                if os.path.exists(fn): continue
                ch = 250; jobs = [(nm, MU[nm], res, kind, nn, zlib.crc32(f"{tag}{i}".encode()), ch) for i in range(N // ch)]
                T = np.concatenate(pool.map(work, jobs, chunksize=1)); np.savez_compressed(fn, T=T, grid=GRID, mg=J.MG, cols=["z_count x13", "mass", "pairs", "q", "pairs197", "q197"], kind=kind, n=nn, sample=nm)
                print(f"{time.strftime('%H:%M')} {tag}: {len(T)} done; count Z197 mean {T[:, 6].mean():+.2f} sd {T[:, 6].std():.2f}; fit mass mean {T[:, 13].mean():.1f}; pairs197 {T[:, 16].mean():.1f}; elapsed {time.time()-t0:.0f}s", flush=True)
    print("all done")
