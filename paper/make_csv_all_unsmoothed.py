"""ALL data of the unsmoothed scan in one CSV: separate 1 GeV bins (no pair shared between rows), 110 to 400 GeV, no mass skipped.
Pair-momentum cuts: below 3 GeV, below 5 GeV, below 10 GeV, and all pair momenta.
Samples: ATLAS 2015, ATLAS 2016, CMS 2015, CMS 2016 (all runs with the trigger), CMS 2012 periods B-D, CMS 2012 period A, CMS 2011
(the last three: reading in progress, first selection), then the totals: 13 TeV samples added, CMS 7+8 TeV samples added, all seven added.
Per series and cut: observed (pairs), expected (pairs), significance (sigma).
Expected: Poisson fit of the exponential of a cubic to the 1 GeV bins within +-40 GeV, leaving out the bins within +-2 resolutions of
the bin tested (same as fig_wide_unsmoothed_below5). Significance: exact Poisson probability of the observed count, in sigma.
The CMS 7 and 8 TeV tables start at 100 GeV, so their cells are empty below 141 GeV. Writes two_photon_unsmoothed_all_data.csv/.json"""
import os, sys, glob, io, csv, json, time, contextlib, runpy, numpy as np, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.stats import poisson, norm
HERE = os.path.dirname(os.path.abspath(__file__)); AS = os.path.join(HERE, "..", "autosearch"); sys.path.insert(0, HERE); sys.path.insert(0, AS)
import methods_table as M
AUTO = os.path.join(HERE, "..", "out", "auto"); MS = np.arange(110., 400.01, 1.); EDGES = np.arange(69.5, 441.0, 1.); XC = .5 * (EDGES[1:] + EDGES[:-1])
CUTS = [("below 3 GeV", 3.), ("below 5 GeV", 5.), ("below 10 GeV", 10.), ("all pair momenta", 1e9)]


def cms_first(folder):
    P = []; n = 0
    for f in glob.glob(os.path.join(AUTO, folder, "*.npz")):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        n += 1
        if len(r): P.append(r[:, [c["mass"], c["ptpair"]]])
    return (np.concatenate(P) if P else np.zeros((0, 2))), n


def load():
    S = {}; N = {}
    r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > .35 * m) & (r[:, 2] > .25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
    S["ATLAS 2015"] = (r[r[:, 4] < 290000][:, [0, 3]], .016, 95.); S["ATLAS 2016"] = (r[r[:, 4] >= 290000][:, [0, 3]], .016, 95.)
    with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(AS, "cms15_final.py"))
    S["CMS 2015"] = (np.c_[C["m"], C["pp"]][C["sel"]], .012, 95.)
    c = M.tables("cms_gamgam"); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]; S["CMS 2016"] = (c[:, [0, 3]], .012, 95.)
    for nm, folder in (("CMS 2012 B-D", "cms12_gamgam"), ("CMS 2012 A", "cms12a_gamgam"), ("CMS 2011", "cms11_gamgam")):
        a, n = cms_first(folder); S[nm] = (a, .012, 101.); N[nm] = n
    return S, N


def expected(h, res, g, lo_data):
    a, b = max(g - 40, lo_data), g + 40; k = (XC >= a) & (XC <= b) & (abs(XC - g) >= 2 * res * g); x = XC[k]; y = h[k]; u = (x - .5 * (a + b)) / (.5 * (b - a)); ug = (g - .5 * (a + b)) / (.5 * (b - a))
    start = np.array([np.log(max(y.mean(), 1e-3))])
    for order in (1, 2, 3):
        X = np.vander(u, order + 1, increasing=True); p0 = np.r_[start, 0.0]
        f = lambda p: float((np.exp(np.clip(X @ p, -40, 40)) - y * np.clip(X @ p, -40, 40)).sum()); gr = lambda p: X.T @ (np.exp(np.clip(X @ p, -40, 40)) - y)
        r = minimize(f, p0, jac=gr, method="BFGS")
        if not np.isfinite(r.fun) or abs(r.x).max() > 30: break
        start = r.x
    return float(np.exp(np.vander([ug], len(start), increasing=True) @ start)[0])


def zscore(o, b):
    o = np.asarray(o, float); b = np.asarray(b, float); hi = o >= b
    p = np.where(hi, poisson.sf(o - 1, b), poisson.cdf(o, b)); z = np.maximum(norm.isf(np.clip(p, 1e-300, 1)), 0); return np.where(hi, z, -z)


S, N = load(); NAMES = list(S); START = {"CMS 2012 B-D": 141., "CMS 2012 A": 141., "CMS 2011": 141.}
def job(t):
    nm, cut = t; a, res, lo = S[nm]; h, _ = np.histogram(a[a[:, 1] < cut, 0], EDGES); h = h.astype(float); o = np.full(len(MS), np.nan); b = np.full(len(MS), np.nan)
    for i, g in enumerate(MS):
        if g < START.get(nm, 110.): continue
        o[i] = h[int(np.argmin(abs(XC - g)))]; b[i] = expected(h, res, g, lo)
    return o, b


if __name__ == "__main__":
    jobs = [(nm, cut) for _, cut in CUTS for nm in NAMES]
    with Pool(6) as pool: R = dict(zip(jobs, pool.map(job, jobs)))
    G13 = ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016"]; G78 = ["CMS 2012 B-D", "CMS 2012 A", "CMS 2011"]
    TOT = [("13 TeV samples added", G13), ("CMS 7+8 TeV samples added", G78), ("all seven samples added", NAMES)]
    head = ["mass (GeV)"]; cols = []
    for lab, cut in CUTS:
        ser = [(nm, R[(nm, cut)]) for nm in NAMES]
        for tn, names in TOT:
            o = np.nansum([R[(n, cut)][0] for n in names], axis=0); b = np.nansum([R[(n, cut)][1] for n in names], axis=0); none = np.all([np.isnan(R[(n, cut)][0]) for n in names], axis=0); o[none] = np.nan; b[none] = np.nan; ser.append((tn, (o, b)))
        for nm, (o, b) in ser:
            z = zscore(np.nan_to_num(o), np.nan_to_num(b, nan=1.)); z[np.isnan(o)] = np.nan
            head += ["%s, pair momentum %s: observed (pairs)" % (nm, lab), "%s, pair momentum %s: expected (pairs)" % (nm, lab), "%s, pair momentum %s: significance (sigma)" % (nm, lab)]; cols += [(o, 0), (b, 2), (z, 2)]
    with open(os.path.join(HERE, "two_photon_unsmoothed_all_data.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(head)
        for i, g in enumerate(MS): w.writerow([int(g)] + ["" if np.isnan(a[i]) else (int(a[i]) if d == 0 else round(float(a[i]), d)) for a, d in cols])
    json.dump(dict(written=time.strftime("%Y-%m-%d %H:%M"), files_read=N, files_total={"CMS 2012 B-D": 8011, "CMS 2012 A": 774, "CMS 2011": 4540}, cuts=[c[0] for c in CUTS], bin_GeV=1.0, rows=len(MS), columns=len(head)), open(os.path.join(HERE, "two_photon_unsmoothed_all_data.json"), "w"), indent=1)
    print("rows %d, columns %d | files read: %s" % (len(MS), len(head), N))
    for lab, cut in CUTS:
        for g in (197, 278):
            i = int(g - 110); print("%s, %d GeV bin: " % (lab, g) + " | ".join("%s %d / %.1f pairs" % (nm, R[(nm, cut)][0][i], R[(nm, cut)][1][i]) for nm in NAMES))
