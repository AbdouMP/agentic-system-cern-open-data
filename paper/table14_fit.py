"""Likelihood-fit significances for Table 14 (all pair transverse momenta), next to the counting method.
For each row the mass spectra of its samples are added (the same samples as the counting totals: CMS 2016 all runs that pass
the trigger, CMS 2012 from the frozen file list). Fit range +-50 GeV in 1 GeV bins; background the exponential of a cubic
polynomial; signal a Gaussian peak whose height may be negative. When ATLAS (resolution 1.6%) and CMS (1.2%) are added, the
peak is the sum of the two Gaussians weighted by the share of pairs of each in the window. Also prints chi2/ndf of the
background-only fit, as a check that the background shape describes these large spectra.
usage: table14_fit.py cms12_files_for_paper_<date>.txt     writes table14_fit.json"""
import os, sys, glob, json, io, contextlib, runpy, warnings
LIST = sys.argv[1]; sys.argv = sys.argv[:1]
import numpy as np
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); AS = os.path.join(HERE, "..", "autosearch"); AUTO = os.path.join(HERE, "..", "out", "auto"); sys.path.insert(0, AS); sys.path.insert(0, HERE)
import methods_table as M

with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(AS, "cms15_final.py"))
r = M.tables("atlas_gamgam"); mm = r[:, 0]; r = r[(r[:, 1] > .35 * mm) & (r[:, 2] > .25 * mm) & (r[:, 1] > 25) & (r[:, 2] > 25)]
S = {"ATLAS 2015": (r[r[:, 4] < 290000][:, 0], .016), "ATLAS 2016": (r[r[:, 4] >= 290000][:, 0], .016), "CMS 2015": (C["m"][C["sel"]], .012)}
r = M.tables("cms_gamgam"); mm = r[:, 0]; S["CMS 2016"] = (r[(r[:, 6] != 0) & (r[:, 1] > mm / 3) & (r[:, 2] > mm / 4)][:, 0], .012)
P, n12 = [], 0
for f in [l.strip() for l in open(LIST) if l.strip()]:
    try: d = np.load(os.path.join(AUTO, "cms12_gamgam", f), allow_pickle=True); rr = d["rows"]; cc = {str(k): i for i, k in enumerate(d["cols"])}
    except Exception: continue
    n12 += 1
    if len(rr): P.append(rr[:, cc["mass"]])
S["CMS 2012"] = (np.concatenate(P), .012); print("CMS 2012: %d files from %s" % (n12, os.path.basename(LIST)))
GROUPS = {"ATLAS, 2015 and 2016": ["ATLAS 2015", "ATLAS 2016"], "CMS at 13 TeV, 2015 and 2016": ["CMS 2015", "CMS 2016"], "CMS 2012 alone": ["CMS 2012"],
          "CMS, 2012, 2015 and 2016": ["CMS 2012", "CMS 2015", "CMS 2016"], "ATLAS and CMS at 13 TeV": ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016"],
          "All samples": ["ATLAS 2015", "ATLAS 2016", "CMS 2012", "CMS 2015", "CMS 2016"]}


def fit(names, m0):
    e = np.arange(m0 - 50, m0 + 50 + 1e-9, 1.0); xc = .5 * (e[1:] + e[:-1]); h = np.zeros(len(xc)); g = np.zeros(len(xc)); wsum = 0
    for nm in names:
        a, res = S[nm]; hh, _ = np.histogram(a, e); h += hh; w = float(((a > m0 - 2 * res * m0) & (a < m0 + 2 * res * m0)).sum()); wsum += w
        s = res * m0; g += w * np.exp(-.5 * ((xc - m0) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    g /= wsum
    u = (xc - m0) / 50.; X = np.vander(u, 4, increasing=True)
    b = np.zeros(4); b[0] = np.log(h.mean())
    for _ in range(80):
        mu = np.exp(X @ b); dlt = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (h - mu)); b = b + dlt
        if np.abs(dlt).max() < 1e-11: break
    mu = np.exp(X @ b); fb = (mu - h * np.log(mu)).sum(); chi2 = float(((h - mu) ** 2 / mu).sum()); ndf = len(h) - 4
    def f(p):
        m_ = np.exp(X @ p[:4]) + p[4] * g
        return 1e15 if (m_ <= 0).any() else (m_ - h * np.log(m_)).sum()
    best = min((minimize(f, np.r_[b, s0], method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-9, fatol=1e-11)) for s0 in (0., 50., -50.)), key=lambda q: q.fun)
    s = float(best.x[4]); z = float(np.sign(s) * np.sqrt(max(2 * (fb - best.fun), 0))); return s, z, chi2 / ndf


out = dict(cms12_files=n12, rows={})
for gname, names in GROUPS.items():
    cells = []
    for m0 in (193., 195., 197., 278.):
        s, z, c = fit(names, m0); cells.append((m0, s, z, c)); out["rows"]["%s | %d GeV" % (gname, m0)] = dict(fit_pairs=round(s, 1), fit_sigma=round(z, 2), background_chi2_per_ndf=round(c, 2))
    print("%-30s " % gname + " | ".join("%d: %+.0f pairs, %+.1f sigma (chi2/ndf %.2f)" % t for t in cells), flush=True)
json.dump(out, open(os.path.join(HERE, "table14_fit.json"), "w"), indent=1)
