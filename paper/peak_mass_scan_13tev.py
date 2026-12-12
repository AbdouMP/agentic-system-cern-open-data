"""Where is the centre of the 190-201 GeV excess? One narrow peak (detector resolution: ATLAS 1.6%, CMS 1.2% of the mass) on one
smooth curve, pair momentum below 5 GeV, separate 1 GeV bins. The mass is scanned in 0.5 GeV steps from 186 to 206 GeV; at each
mass the curve and the peak size are refitted. The 1-sigma range of the mass is where 2 x log-likelihood falls by 1 from its best."""
import sys, os, glob, json, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto")
def load(folder, keys):
    out = []
    for f in sorted(glob.glob(os.path.join(AUTO, folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): j for j, k in enumerate(d["cols"])}
        except Exception: continue
        if len(r): out.append(np.stack([r[:, c[k]] for k in keys], axis=1))
    return np.concatenate(out)
a = load("atlas_gamgam", ["mass", "pt1", "pt2", "ptpair"]); m = a[:, 0]; a = a[(a[:, 1] > .35 * m) & (a[:, 2] > .25 * m) & (a[:, 1] > 25) & (a[:, 2] > 25) & (a[:, 3] < 5)]
c = load("cms_gamgam3", ["mass", "pt1", "pt2", "ptpair", "run", "lumi", "trig"]); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4) & (c[:, 3] < 5)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); c = c[np.array([any(x <= int(l) <= y for x, y in G.get(str(int(ru)), ())) for ru, l in zip(c[:, 4], c[:, 5])], bool)]
MS = np.arange(186, 206.01, .5)
def scan(mass, LO, res):
    E = np.arange(LO, 261, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.); n = np.histogram(mass, E)[0].astype(float)
    def nll(p, t):
        mu = np.exp(np.polyval(p[:5], x)) + p[5] * t; return 1e9 if np.any(mu <= 0) else np.sum(mu - n * np.log(mu))
    p0 = np.r_[np.polyfit(x, np.log(np.maximum(n, .5)), 4), 0.]; b = minimize(lambda p: nll(np.r_[p, 0.], 0 * x), p0[:5], method="BFGS"); L0 = b.fun; out = []
    for m0 in MS:
        w = res * m0; t = np.exp(-.5 * ((cc - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi)); q = minimize(nll, np.r_[b.x, 10.], args=(t,), method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-4, fatol=1e-6)); q = minimize(nll, q.x, args=(t,), method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-4, fatol=1e-6))
        out.append((2 * (L0 - q.fun), q.x[5]))
    return np.array(out)
def report(name, g):
    q = np.where(g[:, 1] > 0, g[:, 0], 0); i = np.argmax(q); ok = MS[q >= q[i] - 1]
    print("%s: best mass %.1f GeV, peak size %+.0f pairs, %+.1f sigma local | 1-sigma range of the mass %.1f to %.1f GeV" % (name, MS[i], g[i, 1], np.sqrt(max(q[i], 0)), ok.min(), ok.max())); return q
gA = scan(a[:, 0], 140, .016); gC = scan(c[:, 0], 152, .012)
qA = report("ATLAS 2015+2016", gA); qC = report("CMS 2016 G+H", gC); qT = qA + qC; i = np.argmax(qT); ok = MS[qT >= qT[i] - 1]
print("ATLAS + CMS, one common mass: best mass %.1f GeV, %+.1f sigma local | 1-sigma range of the mass %.1f to %.1f GeV" % (MS[i], np.sqrt(qT[i]), ok.min(), ok.max()))
print("\nmass GeV | ATLAS sigma, peak size pairs | CMS sigma, peak size pairs | both together sigma")
for k, m0 in enumerate(MS):
    if m0 == int(m0): print("%d | %+.1f, %+.0f | %+.1f, %+.0f | %.1f" % (m0, np.sign(gA[k, 1]) * np.sqrt(max(gA[k, 0], 0)), gA[k, 1], np.sign(gC[k, 1]) * np.sqrt(max(gC[k, 0], 0)), gC[k, 1], np.sqrt(qT[k])))
