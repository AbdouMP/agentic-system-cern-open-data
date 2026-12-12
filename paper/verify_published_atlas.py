"""Check of the sentence on the published ATLAS spectrum (Sections 10.3 and 12) at 193, 195 and 197 GeV.

The published spectrum (arXiv:2102.13405, HEPData table 11, 139 fb-1, 1 GeV bins) contains pairs of ALL transverse momenta.
It is measured here with the window of the paper (+-2 resolutions, resolution 0.016 m, the same code as make_figs.py).
Our ATLAS 2015+2016 excesses are scaled to the full data by the ratio of expected pairs at the same mass (published / open data,
all momenta), which absorbs the luminosity and the difference of selection, under the assumption that a signal is selected
with the same relative efficiency as the background. Writes verify_published_atlas.json."""
import os, sys, json, warnings
import numpy as np
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
pth = os.path.join(HERE, "..", "..", "inspire", "s152", "atlas_2102.13405_spectrum_1GeV.csv"); rows = [l.split(",") for l in open(pth) if l[0].isdigit()]
x = np.array([float(r[0]) for r in rows]); h = np.array([float(r[3]) for r in rows]); k = (x > 150) & (x < 260); x, h = x[k], h[k]


def pub(g):
    res = 0.016 * g; s = (x > max(150, g - 12 * res)) & (x < g + 12 * res); xs, hs = x[s], h[s]; sig = abs(xs - g) < 2 * res; out = []
    for o in (2, 3, 4, 5):
        u = (xs - xs.mean()) / (xs.max() - xs.min()); Am = np.vander(u, o + 1, increasing=True); f = lambda p: (np.exp(Am[~sig] @ p) - hs[~sig] * (Am[~sig] @ p)).sum()
        p0 = np.zeros(o + 1); p0[0] = np.log(hs.mean()); mu = np.exp(Am @ minimize(f, p0, method="BFGS").x); out.append((hs[sig].sum(), mu[sig].sum()))
    z = [(a - b) / np.sqrt(b) for a, b in out]; i = int(np.argsort(z)[1]); return out[i][0], out[i][1], z[i]


T = json.load(open(os.path.join(HERE, "totals_and_278.json")))["tables"]
allm = T["all momenta"]["ATLAS, 2015 and 2016"]; low = T["below 5 GeV"]["ATLAS, 2015 and 2016"]
out = {}
print("mass | published 139 fb-1: observed / expected pairs, sigma | scale | our all-momenta excess -> expected in published | our below-5-GeV excess -> expected in published")
for g in (193, 195, 197):
    ob, bk, z = pub(float(g)); a = allm["%d GeV, 0-all GeV" % g]; l = low["%d GeV, 0-5 GeV" % g]
    kf = bk / a[1]; ea = kf * (a[0] - a[1]); el = kf * (l[0] - l[1])
    out["%d GeV" % g] = dict(published_observed_pairs=int(ob), published_expected_pairs=round(float(bk), 1), published_sigma=round(float(z), 2), scale_published_over_open=round(float(kf), 3),
                             open_all_momenta_excess_pairs=round(a[0] - a[1], 1), expected_excess_in_published_pairs=round(float(ea), 0), expected_sigma_in_published=round(float(ea / np.sqrt(bk)), 2),
                             open_below5_excess_pairs=round(l[0] - l[1], 1), below5_expected_excess_in_published_pairs=round(float(el), 0), below5_expected_sigma_in_published=round(float(el / np.sqrt(bk)), 2))
    print("%d GeV | %d / %.1f pairs, %+.1f sigma | x%.2f | %+.0f pairs -> %+.0f pairs, %+.1f sigma | %+.0f pairs -> %+.0f pairs, %+.1f sigma"
          % (g, ob, bk, z, kf, a[0] - a[1], ea, ea / np.sqrt(bk), l[0] - l[1], el, el / np.sqrt(bk)))
json.dump(out, open(os.path.join(HERE, "verify_published_atlas.json"), "w"), indent=1)
