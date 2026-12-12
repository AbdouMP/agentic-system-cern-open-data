"""Control categories for the fixed 2012 reading (same stage definitions as cutflow_v4.py, not changed): the 193/194/197 GeV windows
in the ACCEPTED photon pairs and in the pairs REJECTED by each requirement. A real two-photon resonance should sit in the accepted
category; contamination should be stronger in the rejected ones. Pair momentum < 5 GeV. usage: controls_v4.py [B|C|D|all]"""
import numpy as np, glob, os, sys, json, warnings
P = sys.argv[1] if len(sys.argv) > 1 else "B"; sys.argv = sys.argv[:1]
from where148 import test
warnings.filterwarnings("ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
U = json.load(open(os.path.join(HERE, "units_cms12.json"))); PER = {u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_") + ".npz": u["url"].split("/")[6][-1] for u in U}
fs = [f for f in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms12_gamgam_v4", "*.npz")) if P == "all" or PER[os.path.basename(f)] == P]; R = []
for f in fs:
    try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}
    except Exception: continue
    if len(r): R.append(r)
r = np.concatenate(R); g = lambda k: r[:, c[k]]; m = g("mass"); pp = g("ptpair"); nm = (g("dr1") < 0.1).astype(int) + (g("dr2") < 0.1).astype(int); eb1, eb2 = abs(g("eta1")) < 1.4442, abs(g("eta2")) < 1.4442
hoe = (g("hoe1") < 0.05) & (g("hoe2") < 0.05); ss = (g("sieie1") < np.where(eb1, 0.011, 0.031)) & (g("sieie2") < np.where(eb2, 0.011, 0.031))
iso = (g("phoiso1") < 6 + 0.006 * g("pt1")) & (g("phoiso2") < 6 + 0.006 * g("pt2")) & (g("hcaliso1") < 4 + 0.0025 * g("pt1")) & (g("hcaliso2") < 4 + 0.0025 * g("pt2"))
print(f"CONTROL CATEGORIES, period {P}, fixed reader: {len(fs)} files; isolation filled: ECAL nonzero {100*(g('phoiso1')!=0).mean():.0f}%, HCAL nonzero {100*(g('hcaliso1')!=0).mean():.0f}%")
def cell(k, m0):
    k = k & (pp < 5)
    if k.sum() < 40: return f"{m0}: too few"
    o, b, z, _, _ = test(m[k], 0.012 * m0, float(m0)); return f"{m0}: {o} / {b:.1f}, {o-b:+.1f}" + (f" ({z:+.1f})" if b > 8 else "")
for lab, k in (("ACCEPTED photon pairs (full selection)", (nm == 0) & hoe & ss & iso), ("fail isolation only", (nm == 0) & hoe & ss & ~iso), ("fail hadronic leakage", (nm == 0) & ~hoe), ("fail shower shape only", (nm == 0) & hoe & ~ss), ("one photon matched to an electron", nm == 1), ("both matched (electron pairs)", nm == 2), ("all rejected together", ~((nm == 0) & hoe & ss & iso))):
    print(f"   {lab:40s} n(<5 GeV, 150-260)={int((k&(pp<5)&(m>150)&(m<260)).sum()):5d} | " + " | ".join(cell(k, x) for x in (193, 194, 197)))
