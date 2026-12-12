"""Tracker asked for on 2026-12-07: as period B files of the fixed 2012 reader are added, follow (1) the fitted peak position and
its interval, (2) the amplitude and significance, (3) the mass difference to the 2016 samples, separately for photons and
electron pairs. Full-range likelihood fit (170-230 GeV, 1 GeV bins, smooth background + Gaussian), mass scanned 186-204 GeV in
0.5 GeV steps, yield >= 0. Width 1.57 GeV for CMS 2016 and 2.5 GeV for the uncorrected 2012 energies; ATLAS 2.30 GeV.
Pair momentum < 5 GeV. Exploratory; nothing in the paper is touched."""
import os, sys, json, glob, numpy as np
sys.argv = sys.argv[:1]
import joint3 as J
import scan
J.MG = np.arange(186, 204.01, 0.5); OUT = J.OUT; HERE = J.HERE
def peak(m, width):
    h = np.histogram(m, J.E)[0].astype(float)
    if h.sum() < 60: return None
    b = J.fit0(h); F = [J.fit1(h, J.gs(x, width), b.x) for x in J.MG]; q = np.array([2 * (b.fun - r.fun) for r in F]); i = int(q.argmax()); ins = J.MG[q > q[i] - 1]
    return dict(n=int(h.sum()), mass=float(J.MG[i]), lo=float(ins.min()), hi=float(ins.max()), pairs=round(float(F[i].x[3]), 1), z=round(float(np.sqrt(max(q[i], 0))), 2))
def show(lab, d): return f"{lab:36s} " + ("too few pairs" if d is None else f"n={d['n']:5d} | peak {d['mass']:.1f} GeV ({d['lo']:.1f}-{d['hi']:.1f}) | {d['pairs']:5.1f} pairs | {d['z']:.2f} sigma")
# ---- references at 13 TeV
ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]; REF = {}
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]
REF["ATLAS 2015-16 photons"] = peak(A[A[:, ca["ptpair"]] < 5, ca["mass"]], 2.30); REF["CMS 2016 photons"] = peak(r3[r3[:, c3["ptpair"]] < 5, c3["mass"]], 1.57)
for ch, lab, w in (("cms_ee", "CMS 2016 electron pairs", 1.57), ("atlas_ee", "ATLAS 2015-16 electron pairs", 2.30)):
    try:
        r, c, _, _ = scan.load(ch); cut = scan.CHANNELS[ch]["cut"](r, c) if ch in scan.CHANNELS else np.ones(len(r), bool); r = r[cut]; REF[lab] = peak(r[r[:, c["ptpair"]] < 5, c["mass"]], w)
    except Exception as exc: REF[lab] = None; print(lab, "not available:", type(exc).__name__, str(exc)[:80])
print("REFERENCES at 13 TeV (pair momentum < 5 GeV)"); [print("  ", show(k, v)) for k, v in REF.items()]
# ---- fixed 2012 reader, period B, cumulative in reading order
U = json.load(open(os.path.join(HERE, "..", "autosearch", "units_cms12.json"))); PER = {u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_") + ".npz": u["url"].split("/")[6][-1] for u in U}
R = []; n = 0
for f in sorted(glob.glob(os.path.join(OUT, "cms12_gamgam_v4", "*.npz")), key=os.path.getmtime):
    if PER[os.path.basename(f)] != "B": continue
    try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}
    except Exception: continue
    n += 1
    if len(r): R.append(np.c_[r, np.full(len(r), n)])
r = np.concatenate(R); g = lambda k: r[:, c[k]]; m = g("mass"); pp = g("ptpair"); nm = (g("dr1") < 0.1).astype(int) + (g("dr2") < 0.1).astype(int); idx = r[:, -1]; eb1, eb2 = abs(g("eta1")) < 1.4442, abs(g("eta2")) < 1.4442
hoe = (g("hoe1") < 0.05) & (g("hoe2") < 0.05); ss = (g("sieie1") < np.where(eb1, 0.011, 0.031)) & (g("sieie2") < np.where(eb2, 0.011, 0.031)); iso = (g("phoiso1") < 6 + 0.006 * g("pt1")) & (g("phoiso2") < 6 + 0.006 * g("pt2")) & (g("hcaliso1") < 4 + 0.0025 * g("pt1")) & (g("hcaliso2") < 4 + 0.0025 * g("pt2"))
CAT = {"accepted photon pairs": (nm == 0) & hoe & ss & iso, "electron pairs (both matched)": nm == 2, "as read (all categories)": m > 0}; LOG = dict(files=n, ref=REF, steps=[])
steps = [x for x in (100, 200, 300, 400, 500, 700, 900, 1100, 1300, 1500) if x < n] + [n]
for lab, k in CAT.items():
    print(f"\nCMS 2012 period B, fixed reader: {lab}")
    for s in steps:
        d = peak(m[k & (pp < 5) & (idx <= s)], 2.5); LOG["steps"].append(dict(cat=lab, files=s, fit=d)); print("  ", show(f"first {s} files", d))
    ref = REF["CMS 2016 photons"] if "photon" in lab else REF.get("CMS 2016 electron pairs"); d = LOG["steps"][-1]["fit"]
    if d and ref: print(f"   mass difference to the CMS 2016 {'photons' if 'photon' in lab else 'electron pairs'} ({ref['mass']:.1f} GeV): {d['mass']-ref['mass']:+.1f} GeV as reconstructed; {d['mass']/0.993-ref['mass']:+.1f} GeV after the 0.7% energy-scale correction")
open(os.path.join(HERE, "track_mass_log.jsonl"), "a").write(json.dumps(LOG) + "\n")
