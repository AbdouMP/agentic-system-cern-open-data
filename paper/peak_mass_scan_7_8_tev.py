"""Same narrow-peak mass scan as peak_mass_scan_13tev.py, for the CMS 7 and 8 TeV photon-pair samples (first selection, photons and
electrons mixed), at pair momentum below 5 GeV and at all pair momenta (the published ATLAS 2012 search used all pair momenta).
Separate 1 GeV bins, one smooth curve over 140-260 GeV refitted at every mass, peak width 1.2% of the mass."""
import os, glob, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto"); MS = np.arange(186, 206.01, 1.0)
def cms_first(folder):
    P = []; n = 0
    for f in glob.glob(os.path.join(AUTO, folder, "*.npz")):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        n += 1
        if len(r): P.append(r[:, [c["mass"], c["ptpair"]]])
    return np.concatenate(P), n
def scan(mass, res=.012, LO=140):
    E = np.arange(LO, 261, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.); n = np.histogram(mass, E)[0].astype(float)
    def nll(p, t):
        mu = np.exp(np.polyval(p[:5], x)) + p[5] * t; return 1e12 if np.any(mu <= 0) else np.sum(mu - n * np.log(mu))
    b = minimize(lambda p: nll(np.r_[p, 0.], 0 * x), np.polyfit(x, np.log(np.maximum(n, .5)), 4), method="BFGS"); out = []
    for m0 in MS:
        w = res * m0; t = np.exp(-.5 * ((cc - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi)); q = minimize(nll, np.r_[b.x, 0.], args=(t,), method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-4, fatol=1e-6)); q = minimize(nll, q.x, args=(t,), method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-4, fatol=1e-6))
        out.append((np.sign(q.x[5]) * np.sqrt(max(2 * (b.fun - q.fun), 0)), q.x[5]))
    return np.array(out), n
S = {}
for nm, f in (("CMS 2012 B-D (8 TeV)", "cms12_gamgam"), ("CMS 2012 A (8 TeV)", "cms12a_gamgam"), ("CMS 2011 (7 TeV)", "cms11_gamgam")):
    a, nf = cms_first(f); S[nm] = a; print(nm, "files", nf, "| pair momentum range %.1f-%.0f GeV | pairs at 140-260 GeV: all momenta %d, below 5 GeV %d" % (a[:, 1].min(), a[:, 1].max(), ((a[:, 0] > 140) & (a[:, 0] < 260)).sum(), ((a[:, 0] > 140) & (a[:, 0] < 260) & (a[:, 1] < 5)).sum()))
S["CMS 2012 A+B-D (8 TeV)"] = np.r_[S["CMS 2012 B-D (8 TeV)"], S["CMS 2012 A (8 TeV)"]]; names = ["CMS 2012 B-D (8 TeV)", "CMS 2012 A (8 TeV)", "CMS 2012 A+B-D (8 TeV)", "CMS 2011 (7 TeV)"]
for lab, cut in (("pair momentum below 5 GeV", 5), ("all pair momenta", 1e9)):
    R = {k: scan(S[k][S[k][:, 1] < cut, 0])[0] for k in names}
    print("\n" + lab + ": sigma, peak size in pairs"); print("mass GeV | " + " | ".join(names))
    for i, m0 in enumerate(MS): print("%d | " % m0 + " | ".join("%+.1f, %+.0f" % (R[k][i, 0], R[k][i, 1]) for k in names))
    for k in names: i = np.argmax(R[k][:, 0]); j = np.argmin(R[k][:, 0]); print("   %s: highest at %d GeV (%+.1f sigma), lowest at %d GeV (%+.1f sigma)" % (k, MS[i], R[k][i, 0], MS[j], R[k][j, 0]))
