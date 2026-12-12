"""PART A - every denoising method on the slices. ATLAS 2015+2016 and CMS 2016 photon pairs, 7 slices of pair momentum, 152-258 GeV,
1 GeV bins. Each slice: pulls (observed - smooth curve)/sqrt(curve). Each denoising method is applied to every slice of each
experiment; the denoised slices are summed per experiment; joint(m) = the smaller of |ATLAS| and |CMS| (in units of the noise-only
spread) where they have the same sign. The same pipeline on noise-only samples (drawn from the curves, refitted) gives the chance.
Denoising is used here ONLY as a search tool (asked for explicitly); the plots and numbers elsewhere stay unsmoothed.
PART B - Higgs fingerprint. The Higgs boson at 125 GeV is measured in the same classes (pair momentum, angle, detector region).
For every other mass the difference per class is compared with (a) the Higgs pattern, (b) the background pattern.
All from real data."""
import os, sys, io, json, contextlib, numpy as np, pywt, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize; from scipy.signal import savgol_filter, medfilt; from scipy.ndimage import gaussian_filter1d; from scipy.stats import chi2
from skimage.restoration import denoise_tv_chambolle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
rng = np.random.default_rng(3); NT = int(os.environ.get("NT", 200))
a = T.load("atlas_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2"]); m = a[:, 0]; A = a[(a[:, 4] > .35 * m) & (a[:, 5] > .25 * m) & (a[:, 4] > 25) & (a[:, 5] > 25)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 7] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4) & np.isin(c[:, 6].astype(int), good)]
SL = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 100), (100, 1e9)]
def fit(n, x, deg=4):
    nll = lambda p: np.sum(np.exp(np.clip(np.polyval(p, x), -50, 50)) - n * np.polyval(p, x)); p0 = np.polyfit(x, np.log(np.maximum(n, .5)), deg); q = minimize(nll, p0, method="BFGS")
    return np.exp(np.polyval(q.x if np.isfinite(q.fun) and q.fun <= nll(p0) else p0, x))
# ---------------- PART A
E = np.arange(152, 259, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.)
H = {k: [np.histogram(r[(r[:, 3] >= lo) & (r[:, 3] < hi), 0], E)[0].astype(float) for lo, hi in SL] for k, r in (("A", A), ("C", C))}; MU = {k: [fit(n, x) for n in v] for k, v in H.items()}
def wav(p, w="sym4"):
    co = pywt.wavedec(p, w, mode="periodization", level=3); thr = np.sqrt(2 * np.log(len(p))); co = [co[0]] + [pywt.threshold(d, thr, "soft") for d in co[1:]]; return pywt.waverec(co, w, mode="periodization")[:len(p)]
def fourier(p):
    f = np.fft.rfft(p); f[len(f) // 6:] = 0; return np.fft.irfft(f, len(p))
METH = {"none (raw bins)": lambda p: p, "matched filter at detector resolution (3 GeV)": lambda p: gaussian_filter1d(p, 3., mode="nearest"), "median filter, 5 GeV": lambda p: medfilt(p, 5), "Savitzky-Golay, 9 GeV, order 2": lambda p: savgol_filter(p, 9, 2), "wavelet shrinkage (sym4)": wav, "total variation": lambda p: denoise_tv_chambolle(p, weight=1.0), "Fourier low-pass (periods above 12 GeV)": fourier}
def svd_den(P):     # low-rank across the 7 slices of one experiment: keep the 2 leading patterns
    U, s, V = np.linalg.svd(P, full_matrices=False); s[2:] = 0; return (U * s) @ V
def pipeline(hist, refit=True):
    out = {}
    P = {k: np.array([(n - (fit(n, x) if refit else mu)) / np.sqrt(mu) for n, mu in zip(hist[k], MU[k])]) for k in "AC"}
    P = {k: np.array([np.r_[p, 0.] for p in v]) for k, v in P.items()}        # pad to 108 bins (even length for the wavelet transform)
    for nm, f in METH.items(): out[nm] = {k: np.sum([f(p)[:len(cc)] for p in P[k]], 0) for k in "AC"}
    out["low-rank across slices (2 patterns) + matched filter"] = {k: gaussian_filter1d(svd_den(P[k]).sum(0)[:len(cc)], 3., mode="nearest") for k in "AC"}
    return out
obs = pipeline(H); toys = [pipeline({k: [rng.poisson(mu).astype(float) for mu in MU[k]] for k in "AC"}) for _ in range(NT)]
print("PART A: denoising methods, ATLAS and CMS, 7 pair-momentum slices summed, 152-258 GeV"); print("method | strongest joint EXCESS: mass, ATLAS, CMS (in noise spreads), chance from noise | strongest joint DEFICIT: mass, ATLAS, CMS, chance | value at 196 GeV: ATLAS, CMS | at 185 GeV: ATLAS, CMS")
votes = {}
for nm in obs:
    sd = {k: np.std([t[nm][k] for t in toys]) for k in "AC"}; zA = obs[nm]["A"] / sd["A"]; zC = obs[nm]["C"] / sd["C"]
    jn = lambda u, v: np.where(u * v > 0, np.sign(u) * np.minimum(np.abs(u), np.abs(v)), 0.); j = jn(zA, zC); tj = [jn(t[nm]["A"] / sd["A"], t[nm]["C"] / sd["C"]) for t in toys]
    i = np.argmax(j); d = np.argmin(j); pe = (np.sum([t.max() >= j[i] for t in tj]) + 1) / (NT + 1); pd = (np.sum([t.min() <= j[d] for t in tj]) + 1) / (NT + 1); i6 = int(np.argmin(abs(cc - 196.5))); i5 = int(np.argmin(abs(cc - 185.5)))
    votes[nm] = (cc[i], cc[d]); print("%s | %.0f GeV, %+.1f, %+.1f, %.0f%% | %.0f GeV, %+.1f, %+.1f, %.0f%% | %+.1f, %+.1f | %+.1f, %+.1f" % (nm, cc[i] - .5, zA[i], zC[i], 100 * pe, cc[d] - .5, zA[d], zC[d], 100 * pd, zA[i6], zC[i6], zA[i5], zC[i5]))
# ---------------- PART B
def classes(r):
    ct = np.abs(np.tanh((r[:, 1] - r[:, 2]) / 2)); mx = np.maximum(abs(r[:, 1]), abs(r[:, 2])); out = {}
    for lo, hi in SL: out["pair momentum %g-%s GeV" % (lo, "%g" % hi if hi < 1e8 else "up")] = (r[:, 3] >= lo) & (r[:, 3] < hi)
    for lo, hi in ((0, .15), (.15, .3), (.3, .45), (.45, .6), (.6, 1.01)): out["|cos theta*| %.2f-%.2f" % (lo, min(hi, .76))] = (ct >= lo) & (ct < hi)
    for lab, w in (("both photons |eta| below 0.8", mx < .8), ("larger |eta| 0.8-1.44", (mx >= .8) & (mx < 1.44)), ("larger |eta| above 1.44", mx >= 1.44)): out[lab] = w
    return out
GR = [("pair momentum", 0, 7), ("angle", 7, 12), ("detector region", 12, 15)]
def table(r, lo, hi, res, masses, skip=None):
    Eb = np.arange(lo, hi + 1, 1.0); cb = .5 * (Eb[1:] + Eb[:-1]); xb = np.log(cb / (.5 * (lo + hi))); cl = classes(r); D = []; Ex = []
    for k, w in cl.items():
        n = np.histogram(r[w, 0], Eb)[0].astype(float)
        if skip is None: mu = fit(n, xb)
        else:
            ok = (cb < skip[0]) | (cb > skip[1]); nll = lambda p: np.sum((np.exp(np.clip(np.polyval(p, xb), -50, 50)) - n * np.polyval(p, xb))[ok]); p0 = np.polyfit(xb[ok], np.log(np.maximum(n[ok], .5)), 4); mu = np.exp(np.polyval(minimize(nll, p0, method="BFGS").x, xb))
        D.append([n[np.abs(cb - m0) < 2 * res * m0].sum() - mu[np.abs(cb - m0) < 2 * res * m0].sum() for m0 in masses]); Ex.append([mu[np.abs(cb - m0) < 2 * res * m0].sum() for m0 in masses])
    return np.array(D), np.array(Ex), list(cl)
MS = np.arange(160, 251, 1.0); FP = {}
print("\nPART B: Higgs fingerprint (share of the Higgs excess in each class, measured at 125 GeV)")
for k, r, res in (("ATLAS", A, .016), ("CMS", C, .012)):
    dH, eH, names = table(r, 105, 160, res, [125.], skip=(120, 130)); dS, eS, _ = table(r, 140, 260, res, MS); FP[k] = (dH[:, 0], eH[:, 0], dS, eS, names)
    print(k + ": Higgs excess %+.0f pairs (%+.1f sigma) | " % (dH[:7, 0].sum(), dH[:7, 0].sum() / np.sqrt(eH[:7, 0].sum())) + "; ".join("%s %.0f%%" % (n, 100 * dH[i, 0] / dH[a0:b0, 0].sum()) for g, a0, b0 in GR for i, n in enumerate(names) if a0 <= i < b0))
def proj(d, e, t):   # amplitude of pattern t in the differences d, in sigma, and chi2 of what is left
    t = t / t.sum(); s = np.sum(d * t / e) / np.sum(t * t / e); return s * np.sqrt(np.sum(t * t / e)), np.sum((d - s * t) ** 2 / e)
print("\nmass GeV | Higgs-pattern significance ATLAS, CMS, joint | agreement with the Higgs pattern %, with the background pattern % (ATLAS+CMS, 3 groups of classes) | plain excess ATLAS, CMS sigma")
rows = []
for i, m0 in enumerate(MS):
    zH = {}; xh = xb_ = 0; nd = 0; zp = {}
    for k in ("ATLAS", "CMS"):
        dH, eH, dS, eS, names = FP[k]; z = []
        for g, a0, b0 in GR:
            th = np.maximum(dH[a0:b0], 0) + 1e-9; zz, c2 = proj(dS[a0:b0, i], eS[a0:b0, i], th); _, cb2 = proj(dS[a0:b0, i], eS[a0:b0, i], eS[a0:b0, i]); z.append(zz); xh += c2; xb_ += cb2; nd += (b0 - a0) - 1
        zH[k] = np.mean(z); zp[k] = dS[:7, i].sum() / np.sqrt(eS[:7, i].sum())
    rows.append((m0, zH["ATLAS"], zH["CMS"], (zH["ATLAS"] + zH["CMS"]) / np.sqrt(2) if zH["ATLAS"] * zH["CMS"] > 0 else 0., 100 * chi2.sf(xh, nd), 100 * chi2.sf(xb_, nd), zp["ATLAS"], zp["CMS"]))
rows = np.array(rows); order = np.argsort(-rows[:, 3]); shown = []
for i in order:
    if all(abs(rows[i, 0] - rows[j, 0]) >= 8 for j in shown): shown.append(i)
    if len(shown) == 6: break
for i in shown + [int(np.argmin(abs(MS - 185))), int(np.argmin(abs(MS - 196)))]: r_ = rows[i]; print("%d | %+.1f, %+.1f, %+.1f | %.0f%%, %.0f%% | %+.1f, %+.1f" % tuple(r_))
i = int(np.argmin(abs(MS - 196))); print("\nclass by class at 196 GeV: difference in pairs (observed - expected), ATLAS | CMS | Higgs share % ATLAS, CMS")
for q, n in enumerate(FP["ATLAS"][4]):
    g = [g_ for g_ in GR if g_[1] <= q < g_[2]][0]; print("%s | %+.0f of %.0f | %+.0f of %.0f | %.0f%%, %.0f%%" % (n, FP["ATLAS"][2][q, i], FP["ATLAS"][3][q, i], FP["CMS"][2][q, i], FP["CMS"][3][q, i], 100 * FP["ATLAS"][0][q] / FP["ATLAS"][0][g[1]:g[2]].sum(), 100 * FP["CMS"][0][q] / FP["CMS"][0][g[1]:g[2]].sum()))
