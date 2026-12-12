"""One table for the paper: the Higgs boson (confirmed) and the candidate, measured with the SAME methods in every sample.

  raw      sideband counting test (observed pairs, expected pairs, sigma), as used in the scan
  fit      full-range likelihood fit: exp(cubic) background plus a Gaussian of the sample's resolution; local sigma
  noise    the same fit on pseudo-experiments WITHOUT signal, with the mass free in a 30 GeV range:
           how often does noise alone give an excess at least as large? (global sigma)
  halves   the sample split in two independent halves (even and odd run numbers; even and odd files for 2012):
           the counting test in each half
  all data sum of the fits of the samples at one common mass, with the same noise test

Higgs boson: all pairs, mass free from 110 to 140 GeV. Candidate: pair transverse momentum below 5 GeV, mass free from 180 to 210 GeV.
usage: methods_table.py [number of pseudo-experiments, default 1000]"""
import os, sys, json, glob, warnings
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.stats import norm
warnings.filterwarnings("ignore")
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto"); sys.path.insert(0, os.path.join(HERE, "..", "autosearch"))
from where148 import test as counting
RES = {"atlas": 0.016, "cms16": 0.012, "cms12": 0.012}
NAME = {"atlas": "ATLAS 2015-16 (13 TeV)", "cms16": "CMS 2016 (13 TeV)", "cms12": "CMS 2012 (8 TeV, photons and electrons mixed)"}
TARGET = {"higgs": dict(lo=105., hi=160., step=0.5, scan=np.arange(110., 140.01, 1.), fixed={"atlas": 125., "cms16": 125., "cms12": 125.}),
          "candidate": dict(lo=160., hi=240., step=1.0, scan=np.arange(180., 210.01, 1.), fixed={"atlas": 197., "cms16": 197., "cms12": 193.})}


def tables(folder):
    out = []
    for i, f in enumerate(sorted(glob.glob(os.path.join(AUTO, folder, "*.npz")))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): j for j, k in enumerate(d["cols"])}
        except Exception: continue
        if not len(r): continue
        g = lambda k: r[:, c[k]] if k in c else np.zeros(len(r))
        out.append(np.stack([g("mass"), g("pt1"), g("pt2"), g("ptpair"), g("run"), g("lumi"), g("trig"), np.full(len(r), i)], axis=1))
    return np.concatenate(out)       # mass pt1 pt2 ptpair run lumi trig file


def sample(s, target):
    """(mass, pair momentum, half label 0/1) after the final selection of the sample"""
    if s == "atlas":
        r = tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > 0.35 * m) & (r[:, 2] > 0.25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]; half = r[:, 4] % 2
    elif s == "cms16" and target == "higgs":     # the certified table starts at 150 GeV, so the Higgs test uses all runs with the trigger
        r = tables("cms_gamgam"); m = r[:, 0]; r = r[(r[:, 6] != 0) & (r[:, 1] > m / 3) & (r[:, 2] > m / 4)]; half = r[:, 4] % 2
    elif s == "cms16":
        r = tables("cms_gamgam3"); m = r[:, 0]; r = r[(r[:, 6] != 0) & (r[:, 1] > m / 3) & (r[:, 2] > m / 4)]
        G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
        r = r[np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r[:, 4], r[:, 5])], bool)]; half = r[:, 4] % 2
    else:
        r = tables("cms12_gamgam"); half = r[:, 7] % 2
    return r[:, 0], r[:, 3], half.astype(int)


class Fit:
    """binned Poisson likelihood: exp(cubic) background plus s times a Gaussian template, s >= 0"""
    def __init__(self, lo, hi, step, res):
        self.e = np.arange(lo, hi + 1e-9, step); self.x = .5 * (self.e[1:] + self.e[:-1]); u = (self.x - .5 * (lo + hi)) / (.5 * (hi - lo))
        self.X = np.vander(u, 4, increasing=True); self.res = res; self.step = step
    def template(self, m0):
        w = self.res * m0; return self.step * np.exp(-.5 * ((self.x - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi))
    def bkg(self, h):
        """background only: Newton steps of the Poisson fit (convex), exact to machine precision"""
        b = np.zeros(4); b[0] = np.log(max(h.mean(), 1e-3))
        for _ in range(60):
            mu = np.exp(self.X @ b); d = np.linalg.solve(self.X.T @ (mu[:, None] * self.X), self.X.T @ (h - mu)); b = b + d
            if np.abs(d).max() < 1e-10: break
        mu = np.exp(self.X @ b); return b, (mu - h * np.log(mu)).sum()
    def sig(self, h, g, b0):
        """signal + background; the signal is scaled so that all parameters are of order one"""
        S = max(np.sqrt(h.sum()), 1.0); mub = np.exp(self.X @ b0); s0 = max(((h - mub) * g).sum() / (g * g).sum(), 0.0) / S
        def f(p):
            eb = np.exp(self.X @ p[:4]); mu = eb + p[4] * S * g; w = 1 - h / mu
            return (mu - h * np.log(mu)).sum(), np.r_[self.X.T @ (w * eb), (w * g).sum() * S]
        best = None
        for start in (s0, 0.5 * s0 + 0.05):
            r = minimize(f, np.r_[b0, start], jac=True, method="L-BFGS-B", bounds=[(None, None)] * 4 + [(0, None)], options=dict(ftol=1e-15, gtol=1e-10, maxiter=500))
            if best is None or r.fun < best.fun: best = r
        p = best.x.copy(); p[4] *= S; return p, best.fun
    def profile(self, h, scan):
        """q(m) = 2 ln L(signal + background) / L(background) on the mass grid, and the fitted pairs"""
        b, fb = self.bkg(h); fb0 = (np.exp(self.X @ b) - h * np.log(np.exp(self.X @ b))).sum(); q, n = [], []
        for m0 in scan:
            p, fs = self.sig(h, self.template(m0), b); q.append(max(2 * (fb0 - fs), 0)); n.append(p[4])
        return np.array(q), np.array(n), np.exp(self.X @ b)


def toys(args):
    lo, hi, step, res, scan, mu, n, seed = args; F = Fit(lo, hi, step, res); rng = np.random.default_rng(seed)
    return np.array([F.profile(rng.poisson(mu), scan)[0] for _ in range(n)])


def z_of(p, n): return float(norm.isf(p)) if p > 0 else float(norm.isf(1.0 / n))


if __name__ == "__main__":
    out = {"pseudo_experiments": NT}; pool = Pool(6)
    for tname, T in TARGET.items():
        out[tname] = {}; prof = {}; toyprof = {}; scan = T["scan"]
        print("\n==== %s: %s ====" % (tname.upper(), "all pairs, mass free 110-140 GeV" if tname == "higgs" else "pair momentum below 5 GeV, mass free 180-210 GeV"))
        for s in ("atlas", "cms16", "cms12"):
            m, pp, half = sample(s, tname); k = np.ones(len(m), bool) if tname == "higgs" else pp < 5; mm = m[k]; hh = half[k]
            F = Fit(T["lo"], T["hi"], T["step"], RES[s]); h, _ = np.histogram(mm, F.e); q, n, mu = F.profile(h, scan); i = int(np.argmax(q)); m0 = T["fixed"][s]
            o, b, z, _, _ = counting(mm, RES[s] * m0, m0)
            halves = [counting(mm[hh == j], RES[s] * m0, m0)[:3] for j in (0, 1)]
            chunks = [(T["lo"], T["hi"], T["step"], RES[s], scan, mu, NT // 6 + 1, 1000 * hash((tname, s)) % 2**31 + j) for j in range(6)]
            tq = np.concatenate(pool.map(toys, chunks))[:NT]; p = float((tq.max(axis=1) >= q[i]).mean())
            chi2 = float((((h - mu) ** 2) / np.maximum(mu, 1)).sum() / (len(h) - 4))
            R = dict(pairs_in_fit_range=int(h.sum()), raw_mass_GeV=m0, raw_observed_pairs=o, raw_expected_pairs=round(b, 1), raw_extra_pairs=round(o - b, 1), raw_sigma=round(z, 2),
                     fit_best_mass_GeV=float(scan[i]), fit_pairs=round(float(n[i]), 1), fit_local_sigma=round(float(np.sqrt(q[i])), 2),
                     fit_local_sigma_at_raw_mass=round(float(np.sqrt(q[int(np.argmin(abs(scan - m0)))])), 2),
                     noise_trials_as_large=int((tq.max(axis=1) >= q[i]).sum()), noise_p=p, global_sigma=round(z_of(p, NT), 2), global_is_lower_limit=bool(p == 0),
                     halves=[dict(observed_pairs=a, expected_pairs=round(bb, 1), sigma=round(zz, 2)) for a, bb, zz in halves], background_only_chi2_per_bin=round(chi2, 2))
            out[tname][s] = R; prof[s] = q; toyprof[s] = tq
            print("%s\n   raw counting at %.0f GeV: %d pairs observed, %.1f pairs expected, %+.1f pairs, %+.2f sigma" % (NAME[s], m0, o, b, o - b, z))
            print("   fit: best mass %.0f GeV, %.1f pairs, %.2f sigma local (%.2f sigma at %.0f GeV)" % (scan[i], n[i], np.sqrt(q[i]), R["fit_local_sigma_at_raw_mass"], m0))
            print("   noise test: %d of %d pseudo-experiments without signal are as large -> %s%.2f sigma global" % (R["noise_trials_as_large"], NT, "more than " if p == 0 else "", R["global_sigma"]))
            print("   halves (raw counting): %+.2f sigma and %+.2f sigma" % (halves[0][2], halves[1][2]))
        for lab, ss in (("ATLAS + CMS 2016", ("atlas", "cms16")), ("all three samples", ("atlas", "cms16", "cms12"))):
            q = sum(prof[s] for s in ss); tq = sum(toyprof[s] for s in ss); i = int(np.argmax(q)); p = float((tq.max(axis=1) >= q[i]).mean())
            out[tname][lab] = dict(common_mass_GeV=float(scan[i]), local_sigma=round(float(np.sqrt(q[i])), 2), noise_trials_as_large=int((tq.max(axis=1) >= q[i]).sum()), noise_p=p,
                                   global_sigma=round(z_of(p, NT), 2), global_is_lower_limit=bool(p == 0), profile={"%.0f" % a: round(float(b), 2) for a, b in zip(scan, q)})
            print("%s: common mass %.0f GeV, %.2f sigma local; noise test %d of %d -> %s%.2f sigma global" % (lab, scan[i], np.sqrt(q[i]), out[tname][lab]["noise_trials_as_large"], NT, "more than " if p == 0 else "", out[tname][lab]["global_sigma"]))
    json.dump(out, open(os.path.join(HERE, "methods_table.json"), "w"), indent=1); print("\nsaved methods_table.json")
