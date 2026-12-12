"""Is the dip-and-peak of the 13 TeV samples (dip 183-188 GeV, peak 190-201 GeV) present in the 7 and 8 TeV samples at a shifted mass?
Pair momentum below 5 GeV, separate 1 GeV bins (no smoothing), one smooth curve per sample over 140-260 GeV.
Template = fractional deviation of the 13 TeV total from its curve in 180-204 GeV. For each 7/8 TeV sample the template is shifted
by -12..+12 GeV, one amplitude is fitted, and the chi2 gain is compared with noise-only samples drawn from the smooth curve and
treated identically (curve refitted, all shifts scanned)."""
import sys, os, glob, io, contextlib, runpy, numpy as np, warnings; warnings.filterwarnings("ignore"); sys.argv = sys.argv[:1]
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.path.insert(0, HERE)
import methods_table as M
AUTO = os.path.join(HERE, "..", "out", "auto")
def cms_first(folder):
    P = []
    for f in glob.glob(os.path.join(AUTO, folder, "*.npz")):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        if len(r): P.append(r[:, [c["mass"], c["ptpair"]]])
    return np.concatenate(P)
S = {nm: cms_first(f) for nm, f in (("CMS 2012 B-D", "cms12_gamgam"), ("CMS 2012 A", "cms12a_gamgam"), ("CMS 2011", "cms11_gamgam"))}
with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(HERE, "..", "autosearch", "cms15_final.py"))
r = M.tables("atlas_gamgam"); mm = r[:, 0]; r = r[(r[:, 1] > .35 * mm) & (r[:, 2] > .25 * mm) & (r[:, 1] > 25) & (r[:, 2] > 25)]
mc, pc, _ = M.sample("cms16", "candidate")
S["ATLAS 2015+2016"] = r[:, [0, 3]]; S["CMS 2015+2016"] = np.r_[np.c_[C["m"], C["pp"]][C["sel"]], np.c_[mc, pc]]
E = np.arange(140, 261, 1.0); c = .5 * (E[1:] + E[:-1]); x = np.log(c / 200.)
def curve(n):
    nll = lambda p: np.sum(np.exp(np.polyval(p, x)) - n * np.polyval(p, x))
    p0 = np.polyfit(x, np.log(np.maximum(n, .5)), 4); q = minimize(nll, p0, method="BFGS")
    return np.exp(np.polyval(q.x if np.isfinite(q.fun) and q.fun <= nll(p0) else p0, x))
H = {k: np.histogram(a[a[:, 1] < 5, 0], E)[0].astype(float) for k, a in S.items()}; MU = {k: curve(n) for k, n in H.items()}
n13 = H["ATLAS 2015+2016"] + H["CMS 2015+2016"]; mu13 = MU["ATLAS 2015+2016"] + MU["CMS 2015+2016"]; d13 = (n13 - mu13) / mu13
T = (c > 180) & (c < 204); SH = np.arange(-12, 13)
def scan(n, mu, tmpl):
    out = []
    for s in SH:
        t = np.zeros_like(c); i = np.where(T)[0]; j = i + s; t[j] = tmpl[i]; v = mu * t; w = t != 0
        a = np.sum(((n - mu) * v / mu)[w]) / np.sum((v * v / mu)[w]); out.append((a * a * np.sum((v * v / mu)[w]) * np.sign(a), a))
    return np.array(out)
print("mass GeV | " + " | ".join("%s observed/curve pairs, sigma" % k for k in H) + " | 13 TeV total")
for i in range(len(c)):
    if 178 <= E[i] < 206: print("%d-%d | " % (E[i], E[i + 1]) + " | ".join("%d/%.1f %+.1f" % (H[k][i], MU[k][i], (H[k][i] - MU[k][i]) / np.sqrt(MU[k][i])) for k in H) + " | %d/%.1f %+.1f" % (n13[i], mu13[i], (n13[i] - mu13[i]) / np.sqrt(mu13[i])))
print("TOTAL 178-206 | " + " | ".join("%d/%.1f %+.1f" % (H[k][(c > 178) & (c < 206)].sum(), MU[k][(c > 178) & (c < 206)].sum(), (H[k] - MU[k])[(c > 178) & (c < 206)].sum() / np.sqrt(MU[k][(c > 178) & (c < 206)].sum())) for k in H))
rng = np.random.default_rng(7); NT = int(os.environ.get("NT", 400))
def report(name, n, mu, tmpl):
    g = scan(n, mu, tmpl); b = np.argmax(g[:, 0]); z0 = g[SH == 0][0]
    best = []
    for _ in range(NT):
        t = rng.poisson(mu).astype(float); best.append(scan(t, curve(t), tmpl)[:, 0].max())
    best = np.array(best); p = (np.sum(best >= g[b, 0]) + 1) / (NT + 1)
    print("%s: no shift: amplitude %+.2f x 13 TeV pattern, %+.1f sigma | best shift %+d GeV: amplitude %+.2f, %+.1f sigma local, chance from noise after trying 25 shifts %.1f%%" % (name, z0[1], np.sign(z0[0]) * np.sqrt(abs(z0[0])), SH[b], g[b, 1], np.sqrt(max(g[b, 0], 0)), 100 * p))
    print("   shift GeV: sigma  " + " ".join("%+d:%+.1f" % (s, np.sign(v) * np.sqrt(abs(v))) for s, v in zip(SH, g[:, 0])))
for k in ("CMS 2012 B-D", "CMS 2012 A", "CMS 2011"): report(k, H[k], MU[k], d13)
n78 = sum(H[k] for k in ("CMS 2012 B-D", "CMS 2012 A", "CMS 2011")); report("CMS 7+8 TeV total", n78, sum(MU[k] for k in ("CMS 2012 B-D", "CMS 2012 A", "CMS 2011")), d13)
dA = (H["ATLAS 2015+2016"] - MU["ATLAS 2015+2016"]) / MU["ATLAS 2015+2016"]; report("CMS 2015+2016 against the ATLAS pattern (control: the two 13 TeV experiments)", H["CMS 2015+2016"], MU["CMS 2015+2016"], dA)
for lo, hi in ((183, 188), (190, 193), (190, 201), (183, 201)):
    w = (c > lo) & (c < hi); print("REGION %d-%d GeV | " % (lo, hi) + " | ".join("%s %d/%.1f %+.1f" % (k, H[k][w].sum(), MU[k][w].sum(), (H[k] - MU[k])[w].sum() / np.sqrt(MU[k][w].sum())) for k in H) + " | 13 TeV %d/%.1f %+.1f" % (n13[w].sum(), mu13[w].sum(), (n13 - mu13)[w].sum() / np.sqrt(mu13[w].sum())))
