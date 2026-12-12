"""Angle test for the 183-188 GeV dip and 190-201 GeV excess in the 13 TeV samples, pair momentum below 5 GeV.
|cos theta*| = |tanh((eta1-eta2)/2)| is the angle of the photons to the beam in the pair's rest frame (exact for zero pair momentum).
The selection (leading photon above 0.35 x mass in ATLAS, mass/3 in CMS) limits |cos theta*| to below about 0.71-0.75.
Expected pairs in an angle class = whole-sample smooth-curve expectation x the class share at neighbouring masses (165-183 and
201-225 GeV): real data, separate 1 GeV bins, no smoothing. The excess per class is then compared with three shapes:
 (a) same angles as the background (what a fluctuation or a curve mismatch gives), (b) flat in |cos theta*| (spin 0, e.g. an
 axion-like particle from photon fusion or gluons), (c) 1 - cos^4 (spin 2 made by quark + antiquark)."""
import sys, os, glob, json, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize; from scipy.stats import chi2
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto")
def load(folder, keys):
    out = []
    for f in sorted(glob.glob(os.path.join(AUTO, folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): j for j, k in enumerate(d["cols"])}
        except Exception: continue
        if len(r): out.append(np.stack([r[:, c[k]] for k in keys], axis=1))
    return np.concatenate(out)
ED = np.array([0, .15, .30, .45, .60, .76]); CT = .5 * (ED[1:] + ED[:-1])
def study(name, mass, ct, LO):
    E = np.arange(LO, 261, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.); n = np.histogram(mass, E)[0].astype(float)
    nll = lambda p: np.sum(np.exp(np.polyval(p, x)) - n * np.polyval(p, x)); q = minimize(nll, np.polyfit(x, np.log(np.maximum(n, .5)), 4), method="BFGS"); mu = np.exp(np.polyval(q.x, x))
    ref = ((mass > 165) & (mass < 183)) | ((mass > 201) & (mass < 225)); cls = np.digitize(ct, ED[1:-1]); R = {}
    print("\n" + name + " | %d pairs, of which %d at neighbouring masses" % (len(mass), ref.sum())); print("|cos theta*| | share at neighbouring masses % | 183-188 GeV observed/expected pairs, sigma | 190-201 GeV observed/expected pairs, sigma")
    for (l, h) in ((183, 188), (190, 201)): R[(l, h)] = []
    for k in range(5):
        w = cls == k; f = (w & ref).sum() / ref.sum(); row = []
        for (l, h) in R:
            o = (w & (mass > l) & (mass < h)).sum(); e = f * mu[(cc > l) & (cc < h)].sum(); R[(l, h)].append((o, e)); row.append("%d / %.1f, %+.1f" % (o, e, (o - e) / np.sqrt(e)))
        print("%.2f-%.2f | %.1f | %s | %s" % (ED[k], ED[k + 1], 100 * f, row[0], row[1]))
    for (l, h), v in R.items(): o = sum(a[0] for a in v); e = sum(a[1] for a in v); print("TOTAL %d-%d GeV | 100.0 | %d / %.1f, %+.1f" % (l, h, o, e, (o - e) / np.sqrt(e)))
    return {k: (np.array([a[0] for a in v], float), np.array([a[1] for a in v])) for k, v in R.items()}
def shapes(tag, o, e):
    d = o - e; W = ED[1:] - ED[:-1]
    T = {"(a) same angles as background": e / e.sum(), "(b) flat, spin 0": W / W.sum(), "(c) 1-cos^4, spin 2 from quarks": (1 - CT ** 4) * W / np.sum((1 - CT ** 4) * W)}
    print(tag + ": difference per angle class, pairs: " + " ".join("%+.1f" % v for v in d) + " | total %+.1f" % d.sum())
    for nm, t in T.items():
        s = np.sum(d * t / e) / np.sum(t * t / e); x2 = np.sum((d - s * t) ** 2 / e); print("   %-34s fitted size %+.1f pairs, chi2 %.1f for 4, agreement %.0f%%" % (nm, s, x2, 100 * chi2.sf(x2, 4)))
a = load("atlas_gamgam", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair"]); m = a[:, 0]
a = a[(a[:, 1] > .35 * m) & (a[:, 2] > .25 * m) & (a[:, 1] > 25) & (a[:, 2] > 25) & (a[:, 5] < 5) & (m > 140) & (m < 260)]
RA = study("ATLAS 2015+2016 (13 TeV), pair momentum below 5 GeV", a[:, 0], abs(np.tanh((a[:, 3] - a[:, 4]) / 2)), 140)
c = load("cms_gamgam3", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "lumi", "trig"]); m = c[:, 0]; c = c[(c[:, 8] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4) & (c[:, 5] < 5) & (m > 152) & (m < 260)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); c = c[np.array([any(x <= int(l) <= y for x, y in G.get(str(int(ru)), ())) for ru, l in zip(c[:, 6], c[:, 7])], bool)]
RC = study("CMS 2016 G+H certified (13 TeV), pair momentum below 5 GeV", c[:, 0], abs(np.tanh((c[:, 3] - c[:, 4]) / 2)), 152)
print("\nlargest |cos theta*| kept: ATLAS %.2f, CMS %.2f" % (abs(np.tanh((a[:, 3] - a[:, 4]) / 2)).max(), abs(np.tanh((c[:, 3] - c[:, 4]) / 2)).max()))
for k, lab in (((190, 201), "PEAK 190-201 GeV"), ((183, 188), "DIP 183-188 GeV")):
    print(); shapes(lab + ", ATLAS", *RA[k]); shapes(lab + ", CMS", *RC[k]); shapes(lab + ", ATLAS + CMS", RA[k][0] + RC[k][0], RA[k][1] + RC[k][1])
