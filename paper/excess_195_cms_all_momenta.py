"""CMS 2016 photon pairs at ALL pair momenta, 183-188 and 190-201 GeV, in the same slices and with the same method as
excess_195_by_momentum_slice_same_method.py. Table out/auto/cms_gamgam (first reading: all pair momenta, trigger flag, run number;
no luminosity-block number, so runs are kept if they appear in the certified list at all - a run-level certification).
Separate 1 GeV bins, one smooth curve per slice over 140-260 GeV."""
import os, sys, io, json, contextlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "pt1", "pt2", "ptpair", "run", "trig"]); m = c[:, 0]; c = c[(c[:, 5] != 0) & (c[:, 1] > m / 3) & (c[:, 2] > m / 4) & (m > 130) & (m < 270)]
print("pairs 130-270 GeV with trigger and momentum cuts: %d | of which in runs of the certified list: %d" % (len(c), np.isin(c[:, 4].astype(int), good).sum())); c = c[np.isin(c[:, 4].astype(int), good)]
SL = [(0, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 100), (100, 1e9), (0, 5), (5, 1e9), (0, 1e9)]
print("pair momentum GeV | pairs in fit range | 183-188 GeV observed/expected, sigma | 190-201 GeV observed/expected, sigma | scatter")
for a, b in SL:
    w = (c[:, 3] >= a) & (c[:, 3] < b); o, sc = T.reg(c[w, 0], 140); print("%s | %d | %s | %s | %.2f" % ("%g-%g" % (a, b) if b < 1e8 else "%g and above" % a, (w & (c[:, 0] > 140) & (c[:, 0] < 260)).sum(), o[0], o[1], sc))
