"""CSV of the wide scans, 110 to 400 GeV in steps of 1 GeV, for pair momentum below 3, below 5 and below 10 GeV.
For every cut: each of the five samples (ATLAS 2015, ATLAS 2016, CMS 2015, CMS 2016 all runs with the trigger, CMS 2012 total)
and the two added curves of fig_wide_combined_below5 (all five samples; ATLAS and CMS at 13 TeV) with
observed pairs, expected pairs, counting significance and likelihood-fit significance.
Counting: where148.test (window +-2 resolutions, resolution 1.6% ATLAS, 1.2% CMS). Added curves: observed and expected pairs summed,
significance (sum observed - sum expected) / sqrt(sum expected). Fit: exponential of a cubic over +-40 GeV plus a peak of either sign,
on the spectrum of the sample or on the added spectra (peak width mixed by the share of pairs). CMS 2012 is counted from 118 GeV and
fitted from 141 GeV (its table starts at 100 GeV); below these masses it is empty and left out of the added curves.
All three cuts use one reading of the data. Writes two_photon_scans_below3_5_10.csv."""
import os, sys, glob, io, csv, contextlib, runpy, multiprocessing as mp, numpy as np, warnings
warnings.filterwarnings("ignore")
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); AS = os.path.join(HERE, "..", "autosearch"); sys.path.insert(0, HERE); sys.path.insert(0, AS)
import methods_table as M
from where148 import test
MS = np.arange(110., 400.01, 1.); CUTS = (3.0, 5.0, 10.0); S = {}; N12 = 0
NAMES = ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016", "CMS 2012"]; G13 = NAMES[:4]


def load():
    global N12
    r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > .35 * m) & (r[:, 2] > .25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
    S["ATLAS 2015"] = (r[r[:, 4] < 290000][:, [0, 3]], .016); S["ATLAS 2016"] = (r[r[:, 4] >= 290000][:, [0, 3]], .016)
    with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(AS, "cms15_final.py"))
    S["CMS 2015"] = (np.c_[C["m"], C["pp"]][C["sel"]], .012)
    c = M.tables("cms_gamgam"); m = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4)]; S["CMS 2016"] = (c[:, [0, 3]], .012)
    P = []
    for f_ in sorted(glob.glob(os.path.join(HERE, "..", "out", "auto", "cms12_gamgam", "*.npz"))):
        try: d_ = np.load(f_, allow_pickle=True); rr_ = d_["rows"]; c_ = {str(k): i for i, k in enumerate(d_["cols"])}
        except Exception: continue
        N12 += 1
        if len(rr_): P.append(rr_[:, [c_["mass"], c_["ptpair"]]])
    S["CMS 2012"] = (np.concatenate(P), .012)


def use(nm, g, kind): return not (nm == "CMS 2012" and g < (118 if kind == "count" else 141))


def count(t):
    nm, pt, g = t
    if not use(nm, g, "count"): return (np.nan, np.nan, np.nan)
    a, res = S[nm]; o, b, z, _, _ = test(a[a[:, 1] < pt, 0], res * g, g); return (o, b, z)


def fit(t):
    names, pt, g = t; names = [nm for nm in names if use(nm, g, "fit")]
    if not names: return np.nan
    lo, hi = max(g - 40, 95), g + 40; e = np.arange(lo, hi + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (lo + hi)) / (.5 * (hi - lo)); X = np.vander(u, 4, increasing=True)
    h = np.zeros(len(x)); tm = np.zeros(len(x)); ws = 0.
    for nm in names:
        a, res = S[nm]; mass = a[a[:, 1] < pt, 0]; hh, _ = np.histogram(mass, e); h += hh; w = float(((mass > g - 2 * res * g) & (mass < g + 2 * res * g)).sum()) + 1e-9; ws += w; s = res * g
        tm += w * np.exp(-.5 * ((x - g) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    tm /= ws; S0 = max(np.sqrt(h.sum()), 1.); bb = np.zeros(4); bb[0] = np.log(max(h.mean(), 1e-2))
    for _ in range(60):
        mu = np.exp(X @ bb); d = np.linalg.solve(X.T @ (mu[:, None] * X) + 1e-9 * np.eye(4), X.T @ (h - mu)); bb += d
        if abs(d).max() < 1e-10: break
    mu = np.exp(X @ bb); f0 = (mu - h * np.log(mu)).sum()
    def f(p):
        mu = np.exp(X @ p[:4]) + p[4] * S0 * tm
        return 1e30 if (mu <= 1e-9).any() else (mu - h * np.log(mu)).sum()
    rr = minimize(f, np.r_[bb, 0.0], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=20000, maxfev=20000)); return float(np.sign(rr.x[4]) * np.sqrt(max(2 * (f0 - rr.fun), 0)))


if __name__ == "__main__":
    load(); print("CMS 2012: %d of 8011 files" % N12, flush=True)
    GROUPS = [(nm, [nm]) for nm in NAMES] + [("all five samples added", NAMES), ("ATLAS and CMS at 13 TeV added", G13)]
    with mp.get_context("fork").Pool(6) as pool:
        CNT = dict(zip([(nm, pt, g) for nm in NAMES for pt in CUTS for g in MS], pool.map(count, [(nm, pt, g) for nm in NAMES for pt in CUTS for g in MS], chunksize=20))); print("counting done", flush=True)
        keys = [(lab, pt, g) for lab, _ in GROUPS for pt in CUTS for g in MS]
        FIT = dict(zip(keys, pool.map(fit, [(dict(GROUPS)[lab], pt, g) for lab, pt, g in keys], chunksize=20))); print("fits done", flush=True)
    lab12 = "CMS 2012 [%d of 8011 files]" % N12; nice = lambda nm: lab12 if nm == "CMS 2012" else ("CMS 2016 [all runs with the trigger]" if nm == "CMS 2016" else nm)
    head = ["mass (GeV)"]
    for pt in CUTS:
        for lab, names in GROUPS:
            L = "below %d GeV | %s" % (pt, nice(lab)); head += [L + " | observed (pairs)", L + " | expected (pairs)", L + " | counting (sigma)", L + " | fit (sigma)"]
    rows = []
    for g in MS:
        row = [int(g)]
        for pt in CUTS:
            for lab, names in GROUPS:
                if len(names) == 1: o, b, z = CNT[(names[0], pt, g)]
                else:
                    v = [CNT[(nm, pt, g)] for nm in names if use(nm, g, "count")]; o = sum(t[0] for t in v); b = sum(t[1] for t in v); z = (o - b) / np.sqrt(b)
                fz = FIT[(lab, pt, g)]
                row += ["" if np.isnan(o) else int(o), "" if np.isnan(b) else "%.1f" % b, "" if np.isnan(z) else "%.2f" % z, "" if np.isnan(fz) else "%.2f" % fz]
        rows.append(row)
    out = os.path.join(HERE, "two_photon_scans_below3_5_10.csv")
    with open(out, "w", newline="") as fh: w = csv.writer(fh); w.writerow(head); w.writerows(rows)
    print("wrote", out, "|", len(rows), "masses,", len(head), "columns")
    ix = {h: i for i, h in enumerate(head)}
    for g in (193, 197, 278):
        r = rows[int(g - 110)]
        print("%d GeV: " % g + " | ".join("below %d GeV 13 TeV added %s/%s pairs %s sigma, fit %s; all five %s/%s pairs %s sigma, fit %s" % ((pt,) + tuple(r[ix["below %d GeV | ATLAS and CMS at 13 TeV added | %s" % (pt, k)]] for k in ("observed (pairs)", "expected (pairs)", "counting (sigma)", "fit (sigma)"))
                                                                    + tuple(r[ix["below %d GeV | all five samples added | %s" % (pt, k)]] for k in ("observed (pairs)", "expected (pairs)", "counting (sigma)", "fit (sigma)"))) for pt in CUTS))
