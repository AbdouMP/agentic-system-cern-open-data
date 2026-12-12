"""Muons and spin at 183-188 GeV (photon dip) and 190-201 GeV (photon excess), 13 TeV, ATLAS and CMS.
Part 1: muon pairs and electron pairs by pair momentum (below 5 GeV as for the photons, and 5 GeV and above).
Part 2: angle |cos theta*| = |tanh((eta1-eta2)/2)| of muon pairs, electron pairs and photon pairs, to compare spin shapes.
Separate 1 GeV bins, no smoothing; one smooth curve per sample over 140-260 GeV (photons in CMS from 152 GeV); expected pairs in a
class = curve x class share at neighbouring masses (165-183 and 201-225 GeV). All from real data."""
import os, glob, json, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize; from scipy.stats import chi2
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto")
def load(folder, keys):
    out = []
    for f in sorted(glob.glob(os.path.join(AUTO, folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): j for j, k in enumerate(d["cols"])}
        except Exception: continue
        if len(r): out.append(np.stack([r[:, c[k]] for k in keys], axis=1))
    return np.concatenate(out)
def curve(mass, LO):
    E = np.arange(LO, 261, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.); n = np.histogram(mass, E)[0].astype(float)
    nll = lambda p: np.sum(np.exp(np.polyval(p, x)) - n * np.polyval(p, x)); p0 = np.polyfit(x, np.log(np.maximum(n, .5)), 4); q = minimize(nll, p0, method="BFGS"); mu = np.exp(np.polyval(q.x if np.isfinite(q.fun) and q.fun <= nll(p0) else p0, x))
    return cc, n, mu, np.sqrt(np.sum((n - mu) ** 2 / mu) / (len(n) - 5))
def reg(mass, LO):
    cc, n, mu, sc = curve(mass, LO); out = []
    for l, h in ((183, 188), (190, 201)): w = (cc > l) & (cc < h); out.append("%d / %.1f, %+.1f" % (n[w].sum(), mu[w].sum(), (n[w].sum() - mu[w].sum()) / np.sqrt(mu[w].sum()) / max(sc, 1)))
    return out, sc
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
S = {}
a = load("atlas_mumu", ["mass", "eta1", "eta2", "ptpair"]); S["ATLAS muon pairs"] = (a, 140)
c = load("cms_mumu", ["mass", "eta1", "eta2", "ptpair", "qprod"]); S["CMS muon pairs"] = (c[c[:, 4] < 0], 140)
a = load("atlas_ee", ["mass", "eta1", "eta2", "ptpair"]); S["ATLAS electron pairs"] = (a, 140)
c = load("cms_ee", ["mass", "eta1", "eta2", "ptpair", "qprod", "trig"]); S["CMS electron pairs"] = (c[(c[:, 4] < 0) & (c[:, 5] != 0)], 140)
a = load("atlas_gamgam", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2"]); m = a[:, 0]; S["ATLAS photon pairs"] = (a[(a[:, 4] > .35 * m) & (a[:, 5] > .25 * m) & (a[:, 4] > 25) & (a[:, 5] > 25)], 140)
c = load("cms_gamgam3", ["mass", "eta1", "eta2", "ptpair", "pt1", "pt2", "run", "lumi", "trig"]); m = c[:, 0]; c = c[(c[:, 8] != 0) & (c[:, 4] > m / 3) & (c[:, 5] > m / 4)]
S["CMS photon pairs"] = (c[np.array([any(u <= int(l) <= v for u, v in G.get(str(int(ru)), ())) for ru, l in zip(c[:, 6], c[:, 7])], bool)], 152)
print("PART 1: by pair momentum. Cells: observed / expected pairs, sigma (divided by the sample's own scatter when above 1)")
print("sample | pair momentum | 183-188 GeV | 190-201 GeV | scatter")
for k, (r, LO) in S.items():
    for lab, w in (("below 5 GeV", r[:, 3] < 5), ("5 GeV and above", r[:, 3] >= 5), ("all", r[:, 3] > -1)):
        o, sc = reg(r[w, 0], LO); print("%s | %s | %s | %s | %.2f" % (k, lab, o[0], o[1], sc))
print("\nPART 2: angle. Cells: observed / expected pairs, sigma")
ED = np.array([0, .2, .4, .6, .8, 1.0001]); CT = .5 * (ED[1:] + ED[:-1]); W = ED[1:] - ED[:-1]
def angle(name, r, LO, cut):
    r = r[(r[:, 3] < cut) & (r[:, 0] > LO) & (r[:, 0] < 260)]; mass = r[:, 0]; ct = np.abs(np.tanh((r[:, 1] - r[:, 2]) / 2)); cc, n, mu, sc = curve(mass, LO); ref = ((mass > 165) & (mass < 183)) | ((mass > 201) & (mass < 225)); cls = np.digitize(ct, ED[1:-1]); R = {}
    print("\n" + name + (", pair momentum below %g GeV" % cut if cut < 1e8 else ", all pair momenta")); print("|cos theta*| | share at neighbouring masses % | 183-188 GeV | 190-201 GeV")
    for (l, h) in ((183, 188), (190, 201)): R[(l, h)] = []
    for q in range(5):
        w = cls == q; f = (w & ref).sum() / ref.sum(); row = []
        for (l, h) in R:
            o = (w & (mass > l) & (mass < h)).sum(); e = f * mu[(cc > l) & (cc < h)].sum(); R[(l, h)].append((o, e)); row.append("%d / %.1f, %+.1f" % (o, e, (o - e) / np.sqrt(max(e, 1e-9))))
        print("%.1f-%.1f | %.1f | %s | %s" % (ED[q], min(ED[q + 1], 1), 100 * f, row[0], row[1]))
    for (l, h), v in R.items():
        o = np.array([t[0] for t in v], float); e = np.array([t[1] for t in v]); ok = e > 5; d = (o - e)[ok]; e2 = e[ok]; T = {"same as background": e2 / e2.sum(), "flat (spin 0)": W[ok] / W[ok].sum(), "1+cos^2 (spin 1 to leptons)": (1 + CT[ok] ** 2) * W[ok], "1-3cos^2+4cos^4 (spin 2 from quarks, to leptons)": (1 - 3 * CT[ok] ** 2 + 4 * CT[ok] ** 4) * W[ok], "1-cos^4 (spin 2, gluons to leptons or quarks to photons)": (1 - CT[ok] ** 4) * W[ok]}
        txt = []
        for nm, t in T.items(): t = t / t.sum(); s = np.sum(d * t / e2) / np.sum(t * t / e2); x2 = np.sum((d - s * t) ** 2 / e2); txt.append("%s %.0f%%" % (nm, 100 * chi2.sf(x2, ok.sum() - 1)))
        print("TOTAL %d-%d GeV: %d / %.1f, %+.1f | agreement of the difference with each shape: %s" % (l, h, o.sum(), e.sum(), (o.sum() - e.sum()) / np.sqrt(e.sum()), "; ".join(txt)))
for k in ("ATLAS muon pairs", "CMS muon pairs"): angle(k, *S[k], 5); angle(k, *S[k], 1e9)
for k in ("ATLAS electron pairs", "CMS electron pairs"): angle(k, *S[k], 1e9)
