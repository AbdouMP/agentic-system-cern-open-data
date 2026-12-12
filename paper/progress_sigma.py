"""Progress in sigma while the CMS 2012, 2012 period A and 2011 readings continue: counting test (where148.test) for pair momentum
below 5 GeV at 190-200 and 276-280 GeV, per CMS 7/8 TeV sample (first selection, photons and electrons mixed), the CMS 7+8 TeV
total, the 13 TeV total (ATLAS 2015, ATLAS 2016, CMS 2015, CMS 2016: certified runs up to 227 GeV, all triggered runs above) and
the total of all samples. Writes progress_sigma_<date_time>.json."""
import sys, os, glob, io, json, time, contextlib, runpy, numpy as np, warnings; warnings.filterwarnings("ignore"); sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); sys.path.insert(0, HERE)
from where148 import test
import methods_table as M
AUTO = os.path.join(HERE, "..", "out", "auto")
def cms_first(folder):
    P = []; n = 0; ne = 0
    for f in glob.glob(os.path.join(AUTO, folder, "*.npz")):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        n += 1; ne += int(d["n_events"])
        if len(r): P.append(r[:, [c["mass"], c["ptpair"]]])
    return (np.concatenate(P) if P else np.zeros((0, 2))), n, ne
S = {}; N = {}
for nm, folder in (("CMS 2012 B-D", "cms12_gamgam"), ("CMS 2012 A", "cms12a_gamgam"), ("CMS 2011", "cms11_gamgam")):
    a, n, ne = cms_first(folder); S[nm] = (a, .012); N[nm] = (n, ne)
with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(HERE, "..", "autosearch", "cms15_final.py"))
r = M.tables("atlas_gamgam"); mm = r[:, 0]; r = r[(r[:, 1] > .35 * mm) & (r[:, 2] > .25 * mm) & (r[:, 1] > 25) & (r[:, 2] > 25)]
S["ATLAS 2015"] = (r[r[:, 4] < 290000][:, [0, 3]], .016); S["ATLAS 2016"] = (r[r[:, 4] >= 290000][:, [0, 3]], .016); S["CMS 2015"] = (np.c_[C["m"], C["pp"]][C["sel"]], .012)
mc, pc, _ = M.sample("cms16", "candidate"); S["CMS 2016 cert"] = (np.c_[mc, pc], .012)
c = M.tables("cms_gamgam"); mm = c[:, 0]; c = c[(c[:, 6] != 0) & (c[:, 1] > mm / 3) & (c[:, 2] > mm / 4)]; S["CMS 2016 all"] = (c[:, [0, 3]], .012)
TOT = {"CMS 2012 B-D": 8011, "CMS 2012 A": 774, "CMS 2011": 4540}
print(time.strftime("%d %b %H:%M"), "| " + ", ".join("%s %d of %d files (%.1f million events)" % (k, N[k][0], TOT[k], N[k][1] / 1e6) for k in TOT))
def ob(nm, g, pt=5):
    a, res = S[nm]; x = a[a[:, 1] < pt, 0]
    if len(x) < 30: return 0, np.nan
    o, b, z, _, _ = test(x, res * g, g); return o, b
cell = lambda o, b: "n/a" if not np.isfinite(b) else "%d/%.1f %+.1fσ" % (o, b, (o - b) / np.sqrt(b))
cms78 = ["CMS 2012 B-D", "CMS 2012 A", "CMS 2011"]; out = {}
print("%-5s | %-20s | %-17s | %-17s | %-21s | %-19s | %-21s" % ("mass", "CMS 2012 B-D", "CMS 2012 A", "CMS 2011", "CMS 7+8 TeV total", "13 TeV total", "ALL samples total"))
for g in list(range(190, 201)) + list(range(276, 281)):
    c16 = "CMS 2016 cert" if g <= 227 else "CMS 2016 all"; v = {nm: ob(nm, float(g)) for nm in cms78 + ["ATLAS 2015", "ATLAS 2016", "CMS 2015", c16]}
    ok = [n for n in cms78 if np.isfinite(v[n][1])]
    t78 = [sum(v[n][i] for n in ok) for i in (0, 1)]; t13 = [sum(v[n][i] for n in ("ATLAS 2015", "ATLAS 2016", "CMS 2015", c16)) for i in (0, 1)]; ta = [t78[i] + t13[i] for i in (0, 1)]
    print("%-5d | %-20s | %-17s | %-17s | %-21s | %-19s | %-21s" % (g, cell(*v["CMS 2012 B-D"]), cell(*v["CMS 2012 A"]), cell(*v["CMS 2011"]), cell(*t78), cell(*t13), cell(*ta)))
    out[g] = dict(samples={k: [int(x[0]), None if not np.isfinite(x[1]) else round(float(x[1]), 1)] for k, x in v.items()}, cms78=[int(t78[0]), round(float(t78[1]), 1)], t13=[int(t13[0]), round(float(t13[1]), 1)], all=[int(ta[0]), round(float(ta[1]), 1)])
print("below 3 GeV, CMS 2012 B-D: " + " | ".join("%d GeV %s" % (g, cell(*ob("CMS 2012 B-D", float(g), 3))) for g in (191, 193, 194, 195, 197, 278)))
json.dump(dict(files={k: N[k][0] for k in N}, rows={str(k): v for k, v in out.items()}), open(os.path.join(HERE, "progress_sigma_%s.json" % time.strftime("%Y%m%d_%H%M")), "w"), indent=0)
