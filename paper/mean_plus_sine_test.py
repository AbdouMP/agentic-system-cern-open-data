"""Is the 13 TeV photon-pair spectrum 'a mean plus a sine'? Pair momentum below 5 GeV (and all pair momenta), 152-258 GeV, separate
1 GeV bins. Mean = one smooth curve per experiment (exp of degree-5 polynomial in log mass). Sine = the same fractional wave in
ATLAS and CMS: n = mean x (1 + a sin(2 pi m / P) + b cos(2 pi m / P)), a and b common to both experiments, period P scanned from
8 to 70 GeV. Gain = fall in chi2 from adding the wave. Noise-only samples drawn from the curves are refitted and scanned
identically; 'chance from noise' = share whose best gain at any period is at least the observed one."""
import os, glob, json, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto"); NT = int(os.environ.get("NT", 400)); rng = np.random.default_rng(5)
def load(folder, keys):
    out = []
    for f in sorted(glob.glob(os.path.join(AUTO, folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): j for j, k in enumerate(d["cols"])}
        except Exception: continue
        if len(r): out.append(np.stack([r[:, c[k]] for k in keys], axis=1))
    return np.concatenate(out)
E = np.arange(152, 259, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.); PS = np.arange(8, 70.5, 1.0)
def curve(n):
    nll = lambda p: np.sum(np.exp(np.clip(np.polyval(p, x), -50, 50)) - n * np.polyval(p, x)); p0 = np.polyfit(x, np.log(np.maximum(n, .5)), 5); q = minimize(nll, p0, method="BFGS")
    return np.exp(np.polyval(q.x if np.isfinite(q.fun) and q.fun <= nll(p0) else p0, x))
def gains(ns, mus=None):
    mus = [curve(n) for n in ns] if mus is None else mus; out = []
    for P in PS:
        s = np.sin(2 * np.pi * cc / P); c = np.cos(2 * np.pi * cc / P); A = np.zeros((2, 2)); b = np.zeros(2)
        for n, mu in zip(ns, mus):
            X = np.stack([mu * s, mu * c], 1); A += X.T @ (X / mu[:, None]); b += X.T @ ((n - mu) / mu)
        co = np.linalg.solve(A, b); out.append((b @ co, np.hypot(*co), co))
    return out, mus
a = load("atlas_gamgam", ["mass", "pt1", "pt2", "ptpair"]); m = a[:, 0]; a = a[(a[:, 1] > .35 * m) & (a[:, 2] > .25 * m) & (a[:, 1] > 25) & (a[:, 2] > 25)]
c = load("cms_gamgam3", ["mass", "pt1", "pt2", "ptpair", "run", "lumi", "trig"]); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); c = c[np.array([any(u <= int(l) <= v for u, v in G.get(str(int(ru)), ())) for ru, l in zip(c[:, 4], c[:, 5])], bool)]
for lab, cut in (("pair momentum below 5 GeV", 5), ("all pair momenta", 1e9)):
    nA = np.histogram(a[a[:, 3] < cut, 0], E)[0].astype(float); nC = np.histogram(c[c[:, 3] < cut, 0], E)[0].astype(float)
    g, mus = gains([nA, nC]); gv = np.array([q[0] for q in g]); i = np.argmax(gv); best = []
    for _ in range(NT): t, _ = gains([rng.poisson(mus[0]).astype(float), rng.poisson(mus[1]).astype(float)]); best.append(max(q[0] for q in t))
    p = (np.sum(np.array(best) >= gv[i]) + 1) / (NT + 1); co = g[i][2]; ph = (PS[i] / (2 * np.pi)) * np.arctan2(co[0], co[1]); tops = sorted(set(round(float(ph + k * PS[i]), 1) for k in range(-10, 40) if 152 <= ph + k * PS[i] <= 258)); dips = sorted(set(round(float(ph + (k + .5) * PS[i]), 1) for k in range(-10, 40) if 152 <= ph + (k + .5) * PS[i] <= 258))
    gA, _ = gains([nA], [mus[0]]); gC, _ = gains([nC], [mus[1]])
    print("\n" + lab + ": best common period %d GeV, wave size %.1f%% of the mean, chi2 gain %.1f (2 free numbers) | chance from noise at any period %.0f%%" % (PS[i], 100 * g[i][1], gv[i], 100 * p))
    print("   tops of the wave at %s GeV | bottoms at %s GeV" % (tops, dips)); print("   ATLAS alone prefers %d GeV (gain %.1f), CMS alone prefers %d GeV (gain %.1f); at the common period: ATLAS gain %.1f, CMS gain %.1f" % (PS[np.argmax([q[0] for q in gA])], max(q[0] for q in gA), PS[np.argmax([q[0] for q in gC])], max(q[0] for q in gC), gA[i][0], gC[i][0]))
    print("   period GeV: gain  " + " ".join("%d:%.1f" % (P, v) for P, v in zip(PS, gv) if P % 4 == 0))
