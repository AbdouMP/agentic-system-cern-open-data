"""Blind validation of the 197 GeV candidate on the CMS 2012 data that had NOT been looked at when the test was fixed.
The list of files examined before the freeze is in frozen12_explored_list.json; every other file is the validation set.
Everything below was fixed on 2026-12-07 before any validation file was examined, and must not be changed.

Selection: the reader's photon selection (cms12_run.py, unchanged), pair transverse momentum below 5 GeV.
PRIMARY test: binned likelihood fit of the mass spectrum from 150 to 260 GeV in 0.5 GeV bins.
    Background: exp(p0 + p1 u + p2 u^2), u = (m - 205)/55. Signal: Gaussian at 196.0 GeV (centre of the 195-197 GeV region)
    with the CMS resolution, 1.0 GeV x m/125 = 1.57 GeV. Signal yield >= 0. Significance Z = sqrt(q0).
SECONDARY (reported, not used for the verdict):
    (a) the same with the mass free between 193 and 199 GeV and the width free between 1.57 and 6 GeV;
    (b) the same primary fit for pairs that are also back-to-back (acoplanarity below 0.005);
    (c) the counting method used during exploration (window of 2 resolution units at 197 GeV, sidebands to 12 units);
    (d) five other background functions, to show the spread.
usage: frozen12.py [explored|validation|all]"""
import os, sys, json, glob, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); which = sys.argv[1] if len(sys.argv) > 1 else "validation"; sys.argv = sys.argv[:1]
import where148 as w
D = os.path.join(HERE, "..", "out", "auto", "cms12_gamgam"); EXP = set(json.load(open(os.path.join(HERE, "frozen12_explored_list.json")))["files"])
fs = sorted(glob.glob(os.path.join(D, "*.npz"))); fs = [f for f in fs if (os.path.basename(f) in EXP) == (which == "explored")] if which != "all" else fs
rows = []; n = 0
for f in fs:
    try: d = np.load(f, allow_pickle=True); rows.append(d["rows"]); n += int(d["n_events"])
    except Exception: pass
c = {k: i for i, k in enumerate(np.load(fs[0], allow_pickle=True)["cols"])}; r = np.concatenate(rows); m = r[:, c["mass"]]; pp = r[:, c["ptpair"]]
aco = 1 - np.abs(np.mod(r[:, c["phi1"]] - r[:, c["phi2"]] + np.pi, 2 * np.pi) - np.pi) / np.pi
E = np.arange(150, 260 + 1e-9, 0.5); X = .5 * (E[1:] + E[:-1]); U = (X - 205.0) / 55.0; L = np.log(X / 200.0)
FAM = {"exp-poly2": (3, lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U)), "exp-poly3": (4, lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U + p[3] * U ** 3)), "exp-poly1": (2, lambda p: np.exp(p[0] + p[1] * U)),
       "power law": (2, lambda p: np.exp(p[0] + p[1] * L)), "power law, running": (3, lambda p: np.exp(p[0] + p[1] * L + p[2] * L * L)), "exp-poly4": (5, lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U + p[3] * U ** 3 + p[4] * U ** 4))}
def gs(mm, s): return 0.5 * (erf((E[1:] - mm) / (np.sqrt(2) * s)) - erf((E[:-1] - mm) / (np.sqrt(2) * s)))
def nll(mu, h): mu = np.maximum(mu, 1e-9); return float((mu - h * np.log(mu)).sum())
def fit(h, fam, mm, s):
    n_, f = FAM[fam]; p0 = np.zeros(n_); p0[0] = np.log(max(h.mean(), .5)); rb = minimize(lambda p: nll(f(p), h), p0, method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000)); rb = minimize(lambda p: nll(f(p), h), rb.x, method="BFGS")
    sh = gs(mm, s); mu0 = f(rb.x); s0 = max(((h - mu0) * sh / mu0).sum() / (sh * sh / mu0).sum(), 0.0); rs = minimize(lambda p: nll(f(p[:-1]) + p[-1] ** 2 * sh, h), np.r_[rb.x, np.sqrt(s0)], method="BFGS")
    y = rs.x[-1] ** 2; ys = np.linspace(max(0, y - 60), y + 60, 61); pl = np.array([2 * (minimize(lambda p: nll(f(p) + yy * sh, h), rs.x[:-1], method="BFGS").fun - rs.fun) for yy in ys]); ins = ys[pl < 1]
    return dict(z=float(np.sqrt(max(2 * (rb.fun - rs.fun), 0))), yield_=float(y), err=float((ins.max() - ins.min()) / 2) if len(ins) else float("nan"))
R = dict(set=which, files=len(fs), events=int(n), share_of_2012=round(len(fs) / 8011, 3), pairs_below_5=int((pp < 5).sum()))
h = np.histogram(m[pp < 5], E)[0].astype(float); R["primary"] = fit(h, "exp-poly2", 196.0, 1.57)
best = None
for mm in np.arange(193, 199.01, 0.5):
    for s in (1.57, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0):
        a = fit(h, "exp-poly2", mm, s)
        if best is None or a["z"] > best["z"]: best = dict(a, mass=float(mm), width=float(s))
R["free_mass_width"] = best; R["back_to_back"] = fit(np.histogram(m[(pp < 5) & (aco < 0.005)], E)[0].astype(float), "exp-poly2", 196.0, 1.57)
a = w.test(m[pp < 5], 0.012 * 197, 197.0); R["counting"] = dict(obs=a[0], bkg=round(a[1], 1), z=round(a[2], 2)); R["other_functions"] = {k: round(fit(h, k, 196.0, 1.57)["z"], 2) for k in FAM if k != "exp-poly2"}
hh = np.histogram(m, np.arange(110, 160 + 1e-9, 0.5))[0].astype(float)
def higgs():
    global E, X, U, L
    E0, X0, U0, L0 = E, X, U, L; E = np.arange(110, 160 + 1e-9, 0.5); X = .5 * (E[1:] + E[:-1]); U = (X - 135.0) / 25.0; L = np.log(X / 135.0); o = max((fit(hh, "exp-poly3", mm, 1.0 * mm / 125)["z"], mm) for mm in np.arange(123.5, 127.01, 0.5)); E, X, U, L = E0, X0, U0, L0; return o
z, mh = higgs(); R["higgs_check_all_pairs"] = dict(z=round(float(z), 2), mass=float(mh))
for k in ("primary", "free_mass_width", "back_to_back"): R[k] = {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in R[k].items()}
print(json.dumps(R, indent=1)); json.dump(R, open(os.path.join(HERE, f"frozen12_result_{which}.json"), "w"), indent=1)
