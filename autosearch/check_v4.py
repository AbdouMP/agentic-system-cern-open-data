"""Open check of the FIXED 2012 reader (cms12_gamgam_v4, period B first): 193, 194, 197 GeV and the Higgs, with the photon selection applied step by step."""
import numpy as np, glob, os, warnings
from where148 import test
warnings.filterwarnings("ignore")
import json
HERE = os.path.dirname(os.path.abspath(__file__)); U = json.load(open(os.path.join(HERE, "units_cms12.json"))); PER = {u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_") + ".npz": u["url"].split("/")[6][-1] for u in U}; TOT = {"B": 1612, "C": 2719, "D": 3680}
allf = glob.glob(os.path.join(HERE, "..", "out", "auto", "cms12_gamgam_v4", "*.npz"))
for P in ("B", "C", "D", "all"):
    fs = [f for f in allf if P == "all" or PER[os.path.basename(f)] == P]; R = []; ne = 0
    for f in fs:
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}; ne += int(d["n_events"])
        except Exception: continue
        if len(r): R.append(r)
    if not R: continue
    r = np.concatenate(R); g = lambda k: r[:, c[k]]; m = g("mass"); pp = g("ptpair"); nm = (g("dr1") < 0.1).astype(int) + (g("dr2") < 0.1).astype(int)
    hoe = (g("hoe1") < 0.05) & (g("hoe2") < 0.05); ecal = (g("phoiso1") < 6 + 0.006 * g("pt1")) & (g("phoiso2") < 6 + 0.006 * g("pt2")); hcal = (g("hcaliso1") < 4 + 0.0025 * g("pt1")) & (g("hcaliso2") < 4 + 0.0025 * g("pt2"))
    print(f"PERIOD {P}: {len(fs)}" + (f" of {TOT[P]}" if P in TOT else "") + f" files (fixed reader), {ne/1e6:.2f} M events")
    def cell(k, m0, lowpt=True):
        kk = k & (pp < 5) if lowpt else k
        if kk.sum() < 40: return f"{m0:.0f}: too few"
        o, b, z, _, _ = test(m[kk], 0.012 * m0, m0); return f"{m0:.0f}: {o} / {b:.1f}, {o-b:+.1f}" + (f" ({z:+.1f})" if b > 8 else "")
    full = (nm == 0) & hoe & ecal & hcal
    steps = (("track isolation only (as read)", m > 0), ("+ no electron match", nm == 0), ("+ low hadronic energy", (nm == 0) & hoe), ("+ ECAL and HCAL isolation (full selection)", full), ("full selection, below 3 GeV", full & (pp < 3)), ("rejected by the full selection", ~full), ("electron pairs (both matched)", nm == 2))
    for lab, k in steps:
        print(f"   {lab:44s} n(150-260)={int((k&(m>150)&(m<260)).sum()):6d} | Higgs {cell(k, 125., False)[5:]} | " + " | ".join(cell(k, x) for x in (193., 194., 197.)))
