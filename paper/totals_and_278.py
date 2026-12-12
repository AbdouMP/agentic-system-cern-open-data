"""Everything in the section "Totals by experiment and a second region near 278 GeV" that depends on the CMS 2012 reading,
recomputed from ONE frozen list of 2012 files (written to cms12_files_for_paper_<date>.txt, so that the numbers can be reproduced).

  Tables 12-14   totals for pair momentum below 5 GeV, below 3 / 3-5 GeV, all momenta; groups: ATLAS (2015+2016), CMS at 13 TeV
                 (2015+2016), CMS 2012 alone, CMS all years, ATLAS+CMS at 13 TeV, all samples
  ranking        largest separate maxima of the sums, 130-400 GeV, below 5 GeV (the same code as highest_and_repeating)
  278 GeV        per-sample counting below 5 GeV; the tighter momentum requirement (pt1 > 0.40 m, pt2 > 0.30 m);
                 the 2012 reading with electron matching (no electron within 0.1); the momentum bands of the 2012 first selection
Selections are those of the paper (methods_table.py, cms15_final.py, make_excel.py). Writes totals_and_278.json.
usage: totals_and_278.py [existing file list to reuse]"""
import os, sys, glob, json, io, contextlib, runpy, time, warnings
FROZEN = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = sys.argv[:1]
import numpy as np
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); AS = os.path.join(HERE, "..", "autosearch"); AUTO = os.path.join(HERE, "..", "out", "auto"); sys.path.insert(0, AS); sys.path.insert(0, HERE)
from where148 import test
import methods_table as M

# ---------------- frozen list of 2012 files
if FROZEN: files12 = [l.strip() for l in open(FROZEN) if l.strip()]; listname = FROZEN
else:
    files12 = sorted(os.path.basename(f) for f in glob.glob(os.path.join(AUTO, "cms12_gamgam", "*.npz")))
    listname = os.path.join(HERE, "cms12_files_for_paper_%s.txt" % time.strftime("%Y%m%d_%H%M")); open(listname, "w").write("\n".join(files12) + "\n")
P, n12, ne12 = [], 0, 0
for f in files12:
    try: d = np.load(os.path.join(AUTO, "cms12_gamgam", f), allow_pickle=True); rr = d["rows"]; cc = {str(k): i for i, k in enumerate(d["cols"])}
    except Exception: continue
    n12 += 1; ne12 += int(d["n_events"]) if "n_events" in d else 0
    if len(rr): P.append(rr[:, [cc["mass"], cc["ptpair"], cc["pt1"], cc["pt2"]]])
T12 = np.concatenate(P)
print("CMS 2012 first selection: %d of 8011 files (%.0f%%), %.1f million events; list %s" % (n12, 100 * n12 / 8011, ne12 / 1e6, os.path.basename(listname)))

# ---------------- samples: columns mass, pair momentum, pt1, pt2
with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(AS, "cms15_final.py"))
g15 = C["g"]; c15 = C["c"]; sc15 = C["sc"]
r = M.tables("atlas_gamgam"); mm = r[:, 0]; r = r[(r[:, 1] > .35 * mm) & (r[:, 2] > .25 * mm) & (r[:, 1] > 25) & (r[:, 2] > 25)]
S = {"ATLAS 2015": (r[r[:, 4] < 290000][:, [0, 3, 1, 2]], .016), "ATLAS 2016": (r[r[:, 4] >= 290000][:, [0, 3, 1, 2]], .016),
     "CMS 2015": (np.c_[C["m"], C["pp"], g15[:, c15["pt1"]] / sc15, g15[:, c15["pt2"]] / sc15][C["sel"]], .012)}
r = M.tables("cms_gamgam3"); mm = r[:, 0]; r = r[(r[:, 6] != 0) & (r[:, 1] > mm / 3) & (r[:, 2] > mm / 4)]
G16 = json.load(open(os.path.join(AS, "cms_golden_2016.json")))
r = r[np.array([any(a <= int(l) <= b for a, b in G16.get(str(int(ru)), ())) for ru, l in zip(r[:, 4], r[:, 5])], bool)]; S["CMS 2016 certified"] = (r[:, [0, 3, 1, 2]], .012)
r = M.tables("cms_gamgam"); mm = r[:, 0]; r = r[(r[:, 6] != 0) & (r[:, 1] > mm / 3) & (r[:, 2] > mm / 4)]; S["CMS 2016 all runs"] = (r[:, [0, 3, 1, 2]], .012)
S["CMS 2012"] = (T12, .012)


def ob(nm, lo, hi, m0, tight=False):
    a, res = S[nm]; k = (a[:, 1] >= lo) & (a[:, 1] < hi)
    if tight: k &= (a[:, 2] > .40 * a[:, 0]) & (a[:, 3] > .30 * a[:, 0])
    o, b, z, _, _ = test(a[k, 0], res * m0, m0); return o, b


def tot(names, lo, hi, m0):
    o = b = 0
    for nm in names:
        if nm == "CMS 2016": nm = "CMS 2016 certified" if (m0 <= 227 and hi <= 12) else "CMS 2016 all runs"     # the rule stated in the paper
        x, y = ob(nm, lo, hi, m0); o += x; b += y
    return int(o), round(float(b), 1), round(float((o - b) / np.sqrt(b)), 2)


GROUPS = {"ATLAS, 2015 and 2016": ["ATLAS 2015", "ATLAS 2016"], "CMS at 13 TeV, 2015 and 2016": ["CMS 2015", "CMS 2016"], "CMS 2012 alone": ["CMS 2012"],
          "CMS, 2012, 2015 and 2016": ["CMS 2012", "CMS 2015", "CMS 2016"], "ATLAS and CMS at 13 TeV": ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016"],
          "All samples": ["ATLAS 2015", "ATLAS 2016", "CMS 2012", "CMS 2015", "CMS 2016"]}
out = dict(cms12_files=n12, cms12_events=ne12, cms12_file_list=os.path.basename(listname), tables={})
for tab, cols in (("below 5 GeV", [(0, 5, m) for m in (193., 195., 197., 278.)]), ("split at 3 GeV", [(0, 3, 197.), (3, 5, 197.), (0, 3, 278.), (3, 5, 278.)]),
                  ("all momenta", [(0, 1e9, m) for m in (193., 195., 197., 278.)])):
    print("\n== table:", tab); out["tables"][tab] = {}
    for gname, names in GROUPS.items():
        cells = [tot(names, lo, hi, m0) for lo, hi, m0 in cols]
        out["tables"][tab][gname] = {"%d GeV, %s-%s GeV" % (m0, lo, hi if hi < 1e8 else "all"): c for (lo, hi, m0), c in zip(cols, cells)}
        print("%-30s " % gname + " | ".join("%d / %.1f, %+.1f" % c for c in cells))

# ---------------- ranking of the sums (same as highest_and_repeating)
MS = np.arange(130., 400.01, 1.); O, E = {}, {}
for nm in ("ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016 all runs", "CMS 2012"):
    a, res = S[nm]; x = a[a[:, 1] < 5, 0]; t = [test(x, res * g, g)[:2] for g in MS]; O[nm] = np.array([v[0] for v in t], float); E[nm] = np.array([v[1] for v in t])
Z = {nm: (O[nm] - E[nm]) / np.sqrt(E[nm]) for nm in O}
def peaks(z, k=6): return sorted([i for i in range(len(z)) if z[i] == z[max(0, i - 8):i + 9].max()], key=lambda i: -z[i])[:k]
out["ranking"] = {}
print("\n== largest separate maxima, 130-400 GeV, below 5 GeV")
for lab, names in (("ATLAS and CMS at 13 TeV", ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016 all runs"]), ("CMS, 2012, 2015 and 2016", ["CMS 2012", "CMS 2015", "CMS 2016 all runs"]),
                   ("CMS 2012 alone", ["CMS 2012"]), ("All samples", list(O))):
    o = sum(O[n] for n in names); e = sum(E[n] for n in names); z = (o - e) / np.sqrt(e); idx = peaks(z)
    out["ranking"][lab] = [dict(mass_GeV=int(MS[i]), sigma=round(float(z[i]), 2), observed_pairs=int(o[i]), expected_pairs=round(float(e[i]), 1)) for i in idx]
    print("%-26s " % lab + ", ".join("%+.1f at %d GeV (%d / %.1f pairs)" % (z[i], MS[i], o[i], e[i]) for i in idx))
five = list(O); big = ["ATLAS 2016", "CMS 2016 all runs", "CMS 2012"]
n15 = np.sum([Z[n] > 1.5 for n in five], axis=0); n2 = np.sum([Z[n] > 2.0 for n in big], axis=0)
out["repetition"] = dict(three_large_above_2_sigma=[int(x) for x in MS[n2 == 3]], four_of_five_above_1p5=[int(x) for x in MS[n15 == 4]], five_of_five_above_1p5=[int(x) for x in MS[n15 == 5]])
print("three large samples all above +2.0 sigma:", out["repetition"]["three_large_above_2_sigma"], "| four of five above +1.5 sigma:", out["repetition"]["four_of_five_above_1p5"], "| all five:", out["repetition"]["five_of_five_above_1p5"])

# ---------------- 278 GeV per sample, normal and tighter momentum requirement
out["278"] = {}
print("\n== 278 GeV, below 5 GeV, per sample: normal | tighter (pt1 > 0.40 m, pt2 > 0.30 m)")
for nm in ("ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016 all runs", "CMS 2012"):
    o, b = ob(nm, 0, 5, 278.); ot, bt = ob(nm, 0, 5, 278., tight=True)
    out["278"][nm] = dict(observed_pairs=int(o), expected_pairs=round(float(b), 1), sigma=round(float((o - b) / np.sqrt(b)), 2), tight_observed_pairs=int(ot), tight_expected_pairs=round(float(bt), 1), tight_sigma=round(float((ot - bt) / np.sqrt(bt)), 2))
    print("%-20s %d / %.1f pairs, %+.0f pairs, %+.1f sigma | tighter %d / %.1f pairs, %+.1f sigma" % (nm, o, b, o - b, (o - b) / np.sqrt(b), ot, bt, (ot - bt) / np.sqrt(bt)))

# ---------------- 2012 reading with electron matching, 278 GeV below 5 GeV
R4, n4 = [], 0
for f in sorted(glob.glob(os.path.join(AUTO, "cms12_gamgam_v4", "*.npz"))):
    try: d = np.load(f, allow_pickle=True); rr = d["rows"]; c4 = {str(k): i for i, k in enumerate(d["cols"])}
    except Exception: continue
    n4 += 1
    if len(rr): R4.append(rr[:, [c4["mass"], c4["ptpair"], c4["dr1"], c4["dr2"]]])
R4 = np.concatenate(R4); nm4 = (R4[:, 2] < .1).astype(int) + (R4[:, 3] < .1).astype(int); low = R4[:, 1] < 5; out["2012 electron matching"] = dict(files=n4)
print("\n== 2012 reading with electron matching (%d files), 278 GeV, below 5 GeV" % n4)
for lab, k in (("no photon matches an electron", nm4 == 0), ("one matches", nm4 == 1), ("both match", nm4 == 2)):
    o, b, z, _, _ = test(R4[k & low, 0], .012 * 278, 278.); out["2012 electron matching"][lab] = dict(observed_pairs=o, expected_pairs=round(b, 1), sigma=round(z, 2))
    print("  %-30s %d / %.1f pairs, %+.1f sigma" % (lab, o, b, z))


# ---------------- momentum bands of the 2012 first selection at 278 GeV (signed fit as in bands_197_278.py)
def signed(mass, res, m0):
    F = M.Fit(m0 - 50, m0 + 50, 1.0, res); h, _ = np.histogram(mass, F.e); b, _ = F.bkg(h); eb = np.exp(F.X @ b); fb = (eb - h * np.log(eb)).sum(); g = F.template(m0)
    def f(p):
        mu = np.exp(F.X @ p[:4]) + p[4] * g
        return 1e12 if (mu <= 0).any() else (mu - h * np.log(mu)).sum()
    best = min((minimize(f, np.r_[b, s], method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-8, fatol=1e-10)) for s in (0., 5., -5.)), key=lambda x: x.fun)
    return float(best.x[4]), float(np.sign(best.x[4]) * np.sqrt(max(2 * (fb - best.fun), 0)))
out["2012 bands 278"] = {}
print("\n== CMS 2012 first selection, 278 GeV, by pair momentum")
for lab, lo, hi in (("below 5 GeV", 0, 5), ("5-10 GeV", 5, 10), ("10-20 GeV", 10, 20), ("total below 20 GeV", 0, 20)):
    x = T12[(T12[:, 1] >= lo) & (T12[:, 1] < hi), 0]; o, b, z, _, _ = test(x, .012 * 278, 278.); s, zf = signed(x, .012, 278.)
    out["2012 bands 278"][lab] = dict(observed_pairs=o, expected_pairs=round(b, 1), sigma=round(z, 2), fit_pairs=round(s, 1), fit_sigma=round(zf, 2))
    print("  %-19s counting %d / %.1f pairs, %+.1f sigma | fit %+.1f pairs, %+.1f sigma" % (lab, o, b, z, s, zf))
json.dump(out, open(os.path.join(HERE, "totals_and_278.json"), "w"), indent=1)
