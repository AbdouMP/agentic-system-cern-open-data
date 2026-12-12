"""Is the 190-201 GeV excess (and the 183-188 GeV dip) of the 13 TeV samples spread evenly over time or concentrated in a few periods?
Pair momentum below 5 GeV. Each sample is cut into time blocks by run number (equal numbers of pairs per block). Expected pairs in a
block = the whole-sample smooth-curve expectation x the share of that block in the sample's pairs at 140-260 GeV (CMS 2016: 152-260 GeV, its certified table starts at 150 GeV) outside 183-201 GeV
(real data, no simulation, no smoothing). Evenness test: chi2 of the block differences against one common excess fraction."""
import sys, os, json, io, contextlib, runpy, numpy as np, warnings; warnings.filterwarnings("ignore"); sys.argv = sys.argv[:1]
from scipy.optimize import minimize; from scipy.stats import chi2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.path.insert(0, HERE)
import methods_table as M
r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > .35 * m) & (r[:, 2] > .25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
A = r[:, [0, 3, 4]]
c = M.tables("cms_gamgam3"); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
c = c[np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(c[:, 4], c[:, 5])], bool)]; C16 = c[:, [0, 3, 4]]
with contextlib.redirect_stdout(io.StringIO()): K = runpy.run_path(os.path.join(HERE, "..", "autosearch", "cms15_final.py"))
def curve(n):
    nll = lambda p: np.sum(np.exp(np.polyval(p, x)) - n * np.polyval(p, x)); p0 = np.polyfit(x, np.log(np.maximum(n, .5)), 4); q = minimize(nll, p0, method="BFGS")
    return np.exp(np.polyval(q.x if np.isfinite(q.fun) and q.fun <= nll(p0) else p0, x))
def study(name, a, blocks, LO=140):
    global E, cc, x
    E = np.arange(LO, 261, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.)
    a = a[(a[:, 1] < 5) & (a[:, 0] > LO) & (a[:, 0] < 260)]; mu = curve(np.histogram(a[:, 0], E)[0].astype(float))
    ref = (a[:, 0] < 183) | (a[:, 0] > 201); print("\n" + name + " | %d pairs at %d-260 GeV below 5 GeV pair momentum" % (len(a), LO))
    print("time block (runs) | share of sample % | 183-188 GeV observed/expected pairs, sigma | 190-201 GeV observed/expected pairs, sigma")
    res = {(183, 188): [], (190, 201): []}
    for lab, lo, hi in blocks:
        w = (a[:, 2] >= lo) & (a[:, 2] <= hi); f = (w & ref).sum() / ref.sum(); row = []
        for (l, h) in res:
            o = (w & (a[:, 0] > l) & (a[:, 0] < h)).sum(); e = f * mu[(cc > l) & (cc < h)].sum(); res[(l, h)].append((o, e)); row.append("%d / %.1f, %+.1f" % (o, e, (o - e) / np.sqrt(e)))
        print("%s (%d-%d) | %.1f | %s | %s" % (lab, lo, hi, 100 * f, row[0], row[1]))
    for (l, h), v in res.items():
        o = np.array([q[0] for q in v], float); e = np.array([q[1] for q in v]); k = o.sum() / e.sum(); x2 = np.sum((o - k * e) ** 2 / (k * e)); nd = len(o) - 1
        print("TOTAL %d-%d GeV: %d / %.1f pairs, %+.1f sigma | evenness over time: chi2 %.1f for %d blocks-1, chance of this much unevenness or more from noise %.0f%% | blocks above expectation: %d of %d" % (l, h, o.sum(), e.sum(), (o.sum() - e.sum()) / np.sqrt(e.sum()), x2, nd, 100 * chi2.sf(x2, nd), (o > e).sum(), len(o)))
def eq_blocks(runs, nb, prefix):
    q = np.quantile(runs, np.linspace(0, 1, nb + 1)); ed = [runs.min()] + [runs[runs <= v].max() for v in q[1:]]; out = []
    for i in range(nb):
        lo = ed[i] if i == 0 else runs[runs > ed[i]].min(); out.append(("%s part %d of %d" % (prefix, i + 1, nb), int(lo), int(ed[i + 1])))
    return out
lowA = A[(A[:, 1] < 5) & (A[:, 0] > 140) & (A[:, 0] < 260)]; r15 = lowA[lowA[:, 2] < 290000, 2]; r16 = lowA[lowA[:, 2] >= 290000, 2]
study("ATLAS 2015+2016 (13 TeV)", A, [("2015", int(r15.min()), int(r15.max()))] + eq_blocks(r16, 8, "2016"))
lowC = C16[(C16[:, 1] < 5) & (C16[:, 0] > 152) & (C16[:, 0] < 260)]
study("CMS 2016 periods G and H, certified runs (13 TeV)", C16, eq_blocks(lowC[:, 2], 6, "2016"), 152)
k = np.c_[K["m"], K["pp"]][K["sel"]]; kk = k[(k[:, 1] < 5)]
for l, h in ((183, 188), (190, 201)): print("CMS 2015 alone (one block, small): %d-%d GeV observed %d pairs" % (l, h, ((kk[:, 0] > l) & (kk[:, 0] < h)).sum()))
