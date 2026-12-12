"""Where do ATLAS and CMS (13 TeV) deviate TOGETHER? Joint scan of every final state both experiments have on the SSD:
two photons (all pair momenta, below 5 GeV, 5 GeV and above; 152-258 GeV because the CMS certified table ends at 260 GeV),
electron pairs and muon pairs (120-600 GeV).
Separate 1 GeV bins, no smoothing. One smooth curve per sample over the whole range (exp of a degree-5 polynomial in log mass).
At each mass a peak of the detector resolution is tested in each experiment (score test against the curve), giving sigma_ATLAS and
sigma_CMS. Joint = (sigma_ATLAS + sigma_CMS)/sqrt(2), counted only where both have the same sign.
Look-elsewhere: noise-only samples drawn from the two curves, refitted and scanned identically; 'chance from noise' = share of
noise-only pairs of samples whose largest joint value anywhere in the channel is at least the observed one."""
import os, glob, json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto"); NT = int(os.environ.get("NT", 300)); rng = np.random.default_rng(11)
def load(folder, keys):
    out = []
    for f in sorted(glob.glob(os.path.join(AUTO, folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): j for j, k in enumerate(d["cols"])}
        except Exception: continue
        if len(r): out.append(np.stack([r[:, c[k]] for k in keys], axis=1))
    return np.concatenate(out)
def curve(n, x):
    nll = lambda p: np.sum(np.exp(np.clip(np.polyval(p, x), -50, 50)) - n * np.polyval(p, x)); p0 = np.polyfit(x, np.log(np.maximum(n, .5)), 5); q = minimize(nll, p0, method="BFGS")
    return np.exp(np.polyval(q.x if np.isfinite(q.fun) and q.fun <= nll(p0) else p0, x))
class Chan:
    def __init__(s, lo, hi, resA, resC):
        s.E = np.arange(lo, hi + 1, 1.0); s.c = .5 * (s.E[1:] + s.E[:-1]); s.x = np.log(s.c / (.5 * (lo + hi))); s.M = np.arange(lo + 6, hi - 5, 1.0)
        s.T = [np.array([np.exp(-.5 * ((s.c - m) / (r * m)) ** 2) for m in s.M]) for r in (resA, resC)]
    def z(s, n, k):
        mu = curve(n, s.x); T = s.T[k]; return (T @ ((n - mu))) / np.sqrt((T ** 2) @ mu), mu
def joint(zA, zC): return np.where(zA * zC > 0, (zA + zC) / np.sqrt(2), 0.)
def run(name, mA, mC, lo, hi, resA, resC):
    ch = Chan(lo, hi, resA, resC); nA = np.histogram(mA, ch.E)[0].astype(float); nC = np.histogram(mC, ch.E)[0].astype(float); zA, muA = ch.z(nA, 0); zC, muC = ch.z(nC, 1); j = joint(zA, zC)
    sA = np.sqrt(np.mean((nA - muA) ** 2 / muA)); sC = np.sqrt(np.mean((nC - muC) ** 2 / muC)); corr = np.corrcoef(zA, zC)[0, 1]
    mx = []; mn = []; cr = []
    for _ in range(NT):
        a, _ = ch.z(rng.poisson(muA).astype(float), 0); b, _ = ch.z(rng.poisson(muC).astype(float), 1); q = joint(a, b); mx.append(q.max()); mn.append(q.min()); cr.append(np.corrcoef(a, b)[0, 1])
    mx = np.array(mx); mn = np.array(mn)
    print("\n=== %s | %d-%d GeV | ATLAS %d pairs, CMS %d pairs | scatter of bins around the curve: ATLAS %.2f, CMS %.2f (1 = pure counting noise)" % (name, lo, hi, nA.sum(), nC.sum(), sA, sC))
    print("correlation of the ATLAS and CMS scans over the whole range: %+.2f (noise alone gives %+.2f +- %.2f)" % (corr, np.mean(cr), np.std(cr)))
    def peaks(v, sign):
        out = []; w = sign * v.copy()
        for _ in range(4):
            i = np.argmax(w)
            if w[i] <= 0: break
            out.append(i); w[np.abs(ch.M - ch.M[i]) < 12] = 0
        return out
    res = []
    for lab, sign, ref in (("EXCESS in both", 1, mx), ("DEFICIT in both", -1, -mn)):
        for i in peaks(j, sign):
            p = (np.sum(ref >= sign * j[i]) + 1) / (NT + 1); w = np.abs(ch.c - ch.M[i]) < 2 * resA * ch.M[i]
            print("%s at %d GeV: ATLAS %+.1f sigma (%d / %.1f pairs), CMS %+.1f sigma (%d / %.1f pairs), joint %+.1f sigma | chance from noise anywhere in this channel %.0f%%" % (lab, ch.M[i], zA[i], nA[w].sum(), muA[w].sum(), zC[i], nC[w].sum(), muC[w].sum(), j[i], 100 * p)); res.append((name, lab, ch.M[i], zA[i], zC[i], j[i], p))
    for m0 in (125, 196, 278):
        if lo + 6 <= m0 < hi - 5: i = int(np.argmin(np.abs(ch.M - m0))); print("   for reference at %d GeV: ATLAS %+.1f sigma, CMS %+.1f sigma" % (m0, zA[i], zC[i]))
    return res
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
a = load("atlas_gamgam", ["mass", "pt1", "pt2", "ptpair"]); m = a[:, 0]; a = a[(a[:, 1] > .35 * m) & (a[:, 2] > .25 * m) & (a[:, 1] > 25) & (a[:, 2] > 25)]
c = load("cms_gamgam3", ["mass", "pt1", "pt2", "ptpair", "run", "lumi", "trig"]); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]
c = c[np.array([any(x <= int(l) <= y for x, y in G.get(str(int(ru)), ())) for ru, l in zip(c[:, 4], c[:, 5])], bool)]
ALL = []
ALL += run("Two photons, all pair momenta", a[:, 0], c[:, 0], 152, 258, .016, .012)
ALL += run("Two photons, pair momentum below 5 GeV", a[a[:, 3] < 5, 0], c[c[:, 3] < 5, 0], 152, 258, .016, .012)
ALL += run("Two photons, pair momentum 5 GeV and above", a[a[:, 3] >= 5, 0], c[c[:, 3] >= 5, 0], 152, 258, .016, .012)
if os.environ.get("GG"): sys.exit()
ae = load("atlas_ee", ["mass"]); ce = load("cms_ee", ["mass", "qprod", "trig"]); ce = ce[(ce[:, 1] < 0) & (ce[:, 2] != 0)]
ALL += run("Electron pairs", ae[:, 0], ce[:, 0], 120, 600, .015, .015)
am = load("atlas_mumu", ["mass"]); cm = load("cms_mumu", ["mass", "qprod"]); cm = cm[cm[:, 1] < 0]
ALL += run("Muon pairs", am[:, 0], cm[:, 0], 120, 600, .03, .02)
print("\n=== RANKING of all joint deviations, most significant first ===")
for r in sorted(ALL, key=lambda r: -abs(r[5]))[:12]: print("%s | %s | %d GeV | ATLAS %+.1f | CMS %+.1f | joint %+.1f sigma | chance from noise in its channel %.0f%%" % (r[0], r[1], r[2], r[3], r[4], r[5], 100 * r[6]))
