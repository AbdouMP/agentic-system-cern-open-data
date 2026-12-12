"""Does the 183-188 GeV dip / 190-201 GeV excess of the 13 TeV samples follow the detector material?
Material in front of the calorimeter grows strongly with |eta|, and in CMS a photon that interacted in material has low R9.
Pair momentum below 5 GeV. Pairs are split into classes; expected pairs in a class = whole-sample smooth-curve expectation x the
class share of the sample's pairs outside 183-201 GeV (real data, separate 1 GeV bins, no smoothing)."""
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
def study(name, mass, cls, labels, LO):
    E = np.arange(LO, 261, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.); n = np.histogram(mass, E)[0].astype(float)
    nll = lambda p: np.sum(np.exp(np.polyval(p, x)) - n * np.polyval(p, x)); q = minimize(nll, np.polyfit(x, np.log(np.maximum(n, .5)), 4), method="BFGS"); mu = np.exp(np.polyval(q.x, x))
    ref = (mass < 183) | (mass > 201); print("\n" + name); print("class | share of sample % | 183-188 GeV observed/expected pairs, sigma | 190-201 GeV observed/expected pairs, sigma"); res = {(183, 188): [], (190, 201): []}
    for k, lab in enumerate(labels):
        w = cls == k; f = (w & ref).sum() / ref.sum(); row = []
        for (l, h) in res:
            o = (w & (mass > l) & (mass < h)).sum(); e = f * mu[(cc > l) & (cc < h)].sum(); res[(l, h)].append((o, e)); row.append("%d / %.1f, %+.1f" % (o, e, (o - e) / np.sqrt(e)))
        print("%s | %.1f | %s | %s" % (lab, 100 * f, row[0], row[1]))
    for (l, h), v in res.items():
        o = np.array([a[0] for a in v], float); e = np.array([a[1] for a in v]); k = o.sum() / e.sum(); x2 = np.sum((o - k * e) ** 2 / (k * e))
        print("TOTAL %d-%d GeV: %d / %.1f pairs, %+.1f sigma | same in all classes? chance of this much difference or more from noise %.0f%%" % (l, h, o.sum(), e.sum(), (o.sum() - e.sum()) / np.sqrt(e.sum()), 100 * chi2.sf(x2, len(o) - 1)))
a = load("atlas_gamgam", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair"]); m = a[:, 0]
a = a[(a[:, 1] > .35 * m) & (a[:, 2] > .25 * m) & (a[:, 1] > 25) & (a[:, 2] > 25) & (a[:, 5] < 5) & (m > 140) & (m < 260)]; mx = np.maximum(abs(a[:, 3]), abs(a[:, 4]))
study("ATLAS 2015+2016, by the larger |eta| of the two photons (more material at larger |eta|)", a[:, 0], np.digitize(mx, [0.6, 1.37]), ["both photons |eta| below 0.6 (least material)", "larger |eta| 0.6 to 1.37", "larger |eta| above 1.37 (end-cap, most material)"], 140)
c = load("cms_gamgam3", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "lumi", "trig", "r9_1", "r9_2"]); m = c[:, 0]; c = c[(c[:, 8] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4) & (c[:, 5] < 5) & (m > 152) & (m < 260)]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); c = c[np.array([any(x <= int(l) <= y for x, y in G.get(str(int(ru)), ())) for ru, l in zip(c[:, 6], c[:, 7])], bool)]
mx = np.maximum(abs(c[:, 3]), abs(c[:, 4])); print("\nCMS |eta| quantiles 10/50/90%%: %.2f %.2f %.2f | R9 (smaller of the two) quantiles 10/50/90%%: %.2f %.2f %.2f" % (*np.quantile(mx, [.1, .5, .9]), *np.quantile(np.minimum(c[:, 9], c[:, 10]), [.1, .5, .9])))
study("CMS 2016 G+H, by the larger |eta| of the two photons", c[:, 0], np.digitize(mx, [0.8, 1.44]), ["both photons |eta| below 0.8 (least material)", "larger |eta| 0.8 to 1.44", "larger |eta| above 1.44 (end-cap, most material)"], 152)
study("CMS 2016 G+H, by R9 (low R9 = the photon interacted in material before the calorimeter)", c[:, 0], (np.minimum(c[:, 9], c[:, 10]) < 0.94).astype(int), ["both photons R9 above 0.94 (no interaction in material)", "at least one photon R9 below 0.94 (interacted in material)"], 152)
