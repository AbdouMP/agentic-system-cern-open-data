"""The two raw maps of fig_raw_together_12 written as images in CSV form: one grid per experiment, 1000 rows (pair momentum bins of
0.25 GeV, 0-250 GeV) by 3760 columns (mass bins of 0.25 GeV, 60-1000 GeV). First row = lower edge of each mass bin (GeV); first
column = lower edge of each pair-momentum bin (GeV); every other cell = observed pairs in that cell (raw count, zeros included).
Writes raw_map_image_atlas_2015_2016.csv and raw_map_image_cms_2016.csv"""
import os, sys, io, json, contextlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
a = T.load("atlas_gamgam", ["mass", "ptpair", "pt1", "pt2"]); m = a[:, 0]; A = a[(a[:, 2] > .35 * m) & (a[:, 3] > .25 * m) & (a[:, 2] > 25) & (a[:, 3] > 25)][:, :2]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "ptpair", "pt1", "pt2", "run", "trig"]); m = c[:, 0]; C = c[(c[:, 5] != 0) & (c[:, 2] > m / 3) & (c[:, 3] > m / 4) & np.isin(c[:, 4].astype(int), good)][:, :2]
NX, NY = 3760, 1000; LO, HI, PMAX = 60., 1000., 250.; ML = LO + np.arange(NX) * .25; PL = np.arange(NY) * .25
for fn, r in (("raw_map_image_atlas_2015_2016.csv", A), ("raw_map_image_cms_2016.csv", C)):
    r = r[(r[:, 0] >= LO) & (r[:, 0] < HI) & (r[:, 1] < PMAX)]; row = np.clip((r[:, 1] / PMAX * NY).astype(int), 0, NY - 1); col = np.clip(((r[:, 0] - LO) / (HI - LO) * NX).astype(int), 0, NX - 1)
    N = np.zeros((NY, NX), int); np.add.at(N, (row, col), 1)
    with open(os.path.join(HERE, fn), "w") as f:
        f.write("pair momentum bin low (GeV) \\ mass bin low (GeV)," + ",".join("%.2f" % v for v in ML) + "\n")
        for i in range(NY): f.write("%.2f," % PL[i] + ",".join(map(str, N[i])) + "\n")
    print(fn, "rows", NY, "columns", NX, "| pairs", N.sum(), "| largest cell", N.max())
