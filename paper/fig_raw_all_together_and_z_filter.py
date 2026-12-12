"""RAW maps (observed pairs only, both axes in equal steps of 0.25 GeV: mass 60-1000 GeV, pair momentum 0-250 GeV; each row has its
own colour window; no curve, no significance, no smoothing), one figure each:
  1 all ATLAS (2015 + 2016)          2 all CMS (2011 + 2012 A + 2012 B-D + 2015 + 2016)          3 ATLAS and CMS all in one
  Z filter on CMS 2016 (first reading; the only electron information is the number of electrons in the event):
     4 every pair            5 pairs from events with NO reconstructed electron          6 pairs from events with 2 or more electrons
  Z filter on the new all-parameters reading of CMS 2011 + 2012 (files read so far; nearest electron to each photon):
     7 every pair            8 neither photon is an electron            9 both photons are electrons
The older CMS 2011, 2012 and 2015 tables used in figures 2 and 3 start at 100 GeV. Writes figs/fig_raw_together_<n>_<name>.png"""
import os, sys, io, glob, json, contextlib, runpy, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); AUTO = os.path.join(HERE, "..", "out", "auto")
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
a = T.load("atlas_gamgam", ["mass", "ptpair", "pt1", "pt2"]); m = a[:, 0]; A = a[(a[:, 2] > .35 * m) & (a[:, 3] > .25 * m) & (a[:, 2] > 25) & (a[:, 3] > 25)][:, :2]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); good = np.array(sorted(int(k) for k in G))
c = T.load("cms_gamgam", ["mass", "ptpair", "pt1", "pt2", "run", "trig", "nel"]); m = c[:, 0]; c = c[(c[:, 5] != 0) & (c[:, 2] > m / 3) & (c[:, 3] > m / 4) & np.isin(c[:, 4].astype(int), good)]; C16 = c[:, :2]; NEL = c[:, 6]
sys.argv = sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()): K = runpy.run_path(os.path.join(HERE, "..", "autosearch", "cms15_final.py"))
def first(folder, keys=("mass", "ptpair")):
    P = []; n = 0
    for f in glob.glob(os.path.join(AUTO, folder, "*.npz")):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; cc = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        n += 1
        if len(r) and all(k in cc for k in keys): P.append(r[:, [cc[k] for k in keys]])
    return (np.concatenate(P) if P else np.zeros((0, len(keys)))), n
C15 = np.c_[K["m"], K["pp"]][K["sel"]]; C12, _ = first("cms12_gamgam"); C12A, _ = first("cms12a_gamgam"); C11, _ = first("cms11_gamgam"); CMS = np.concatenate([C16, C15, C12, C12A, C11])
KE = ("mass", "ptpair", "ele_dr_1", "ele_dr_2"); parts = [first(d, KE) for d in ("cms12_gamgam_all2", "cms11_gamgam_all2", "cms12a_gamgam_all2")]; N2 = np.concatenate([p[0] for p in parts]); nf2 = sum(p[1] for p in parts)
both = (N2[:, 2] < .1) & (N2[:, 3] < .1); neither = (N2[:, 2] > .1) & (N2[:, 3] > .1)
S = [("1_all_atlas", "All ATLAS (2015 + 2016), 13 TeV", A), ("2_all_cms", "All CMS (2011 + 2012 A + 2012 B–D + 2015 + 2016); 2011, 2012 and 2015 start at 100 GeV", CMS), ("3_all_in_one", "ATLAS and CMS, every sample in one", np.concatenate([A, CMS])),
     ("4_cms2016_every_pair", "CMS 2016 — every pair", C16), ("5_cms2016_no_electron", "CMS 2016 — Z FILTER: only events with NO reconstructed electron", C16[NEL == 0]), ("6_cms2016_two_electrons", "CMS 2016 — only events with 2 or more reconstructed electrons", C16[NEL >= 2]),
     ("7_cms1112_new_every_pair", "CMS 2011 + 2012, new all-parameters reading (%d files so far) — every pair" % nf2, N2[:, :2]), ("8_cms1112_new_neither_electron", "CMS 2011 + 2012, new reading (%d files so far) — Z FILTER: neither photon is an electron" % nf2, N2[neither][:, :2]), ("9_cms1112_new_both_electrons", "CMS 2011 + 2012, new reading (%d files so far) — both photons are electrons" % nf2, N2[both][:, :2])]
NX, NY = 3760, 1000; LO, HI, PMAX = 60., 1000., 250.; INK = "#222222"; xp = lambda v: (np.asarray(v, float) - LO) / (HI - LO) * NX
plt.rcParams.update({"font.size": 22, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for tag, name, r in S:
    tot = len(r); r = r[(r[:, 0] >= LO) & (r[:, 0] < HI) & (r[:, 1] < PMAX)]; row = np.clip((r[:, 1] / PMAX * NY).astype(int), 0, NY - 1); col = np.clip(xp(r[:, 0]).astype(int), 0, NX - 1)
    N = np.zeros((NY, NX)); np.add.at(N, (row, col), 1); lo = N.min(1, keepdims=True); hi = N.max(1, keepdims=True); Z = (N - lo) / np.maximum(hi - lo, 1)
    fig, ax = plt.subplots(figsize=(80, 24)); fig.subplots_adjust(left=0.025, right=1.03, bottom=0.07, top=0.93)
    im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=0, vmax=1, extent=[0, NX, NY, 0], interpolation="nearest")
    tv = list(range(0, 251, 10)); ax.set_yticks([v / PMAX * NY for v in tv]); ax.set_yticklabels(["%d" % v for v in tv]); ax.set_ylabel("pair momentum (GeV), equal steps of 0.25 GeV")
    xt = list(range(60, 1001, 20)); ax.set_xticks(xp(xt)); ax.set_xticklabels(["%d" % v for v in xt]); ax.set_xticks(xp(np.arange(60, 1001, 5)), minor=True); ax.set_xlabel("two-photon mass (GeV), equal steps of 0.25 GeV, not smoothed")
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[0, 1]); cb.ax.set_yticklabels(["row's\nlowest", "row's\nhighest"]); cb.set_label("observed pairs per cell")
    z = (r[:, 0] > 86) & (r[:, 0] < 96); s1 = (r[:, 0] > 70) & (r[:, 0] < 80); s2 = (r[:, 0] > 102) & (r[:, 0] < 112)
    ax.set_title("%s\nRAW observed pairs: %d shown; at 86–96 GeV (Z boson) %d pairs, against %d at 70–80 GeV and %d at 102–112 GeV" % (name, len(r), z.sum(), s1.sum(), s2.sum()), fontsize=22, loc="left")
    fig.savefig(os.path.join(HERE, "figs", "fig_raw_together_%s.png" % tag), dpi=60); plt.close(fig)
    print("%s | pairs %d (shown %d) | 70-80 GeV %d | 86-96 GeV %d | 102-112 GeV %d" % (name, tot, len(r), s1.sum(), z.sum(), s2.sum()), flush=True)
