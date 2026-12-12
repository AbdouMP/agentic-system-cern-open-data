"""Open progress check of 193, 195, 197 GeV in every CMS 7/8 TeV sample being read (counting test, pair momentum < 5 and < 3 GeV)."""
import numpy as np, glob, json, os, warnings
from where148 import test
warnings.filterwarnings("ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "..", "out", "auto")
def load(folder, keyf=None):
    A = {}; nf = {}; ne = {}; c = None
    for f in glob.glob(os.path.join(O, folder, "*.npz")):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}
        except Exception: continue
        for key in ["all"] + ([keyf(os.path.basename(f))] if keyf else []):
            nf[key] = nf.get(key, 0) + 1; ne[key] = ne.get(key, 0) + int(d["n_events"])
            if len(r): A.setdefault(key, []).append(r)
    return {k: np.concatenate(v) for k, v in A.items()}, nf, ne, c
def cell(m, m0):
    if len(m) < 30: return f"{m0:.0f}: too few"
    o, b, z, _, _ = test(m, 0.012 * m0, m0); return f"{m0:.0f}: {o} / {b:.1f} ({z:+.1f})" if b > 5 else f"{m0:.0f}: {o} / {b:.1f}"
def line(lab, m, pp):
    for l2, lo, hi in (("<5", 0, 5), ("<3", 0, 3)): print(f"   {lab:26s} {l2:3s} " + " | ".join(cell(m[(pp >= lo) & (pp < hi)], g) for g in (193., 195., 197.)))
def higgs(m): o, b, z, _, _ = test(m, 0.012 * 125, 125.); return f"Higgs {o} / {b:.1f} ({z:+.1f})"
U = json.load(open(os.path.join(HERE, "units_cms12.json"))); per = {u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_") + ".npz": u["url"].split("/")[6][-1] for u in U}
A, nf, ne, c = load("cms12_gamgam", lambda b: per[b]); tot = {"B": 1612, "C": 2719, "D": 3680}
print("FIRST 2012 RUN (electron pairs included):", nf["all"], "of 8011 files")
for k in sorted(A):
    r = A[k]; print(f"  period {k}: {nf[k]} files" + (f" of {tot[k]}" if k in tot else "") + f", {ne[k]/1e6:.1f} M events; " + higgs(r[:, c['mass']])); line("all pairs", r[:, c["mass"]], r[:, c["ptpair"]])
for folder, title, total in (("cms12_gamgam_v2", "CORRECTED 2012 D (two-photon stream)", 3680), ("cms12a_photon_v2", "2012 A (photon stream, 8 TeV)", 774), ("cms11_photon_v2", "2011 A+B (photon stream, 7 TeV)", 4540)):
    A, nf, ne, c = load(folder, (lambda b: b.split("_")[0]) if folder.startswith("cms11") else None)
    if not A: print(title, ": no files yet"); continue
    print(f"{title}: {nf['all']} of {total} files, {ne['all']/1e6:.1f} M events")
    for k in sorted(A):
        r = A[k]; m = r[:, c["mass"]]; pp = r[:, c["ptpair"]]; nm = (r[:, c["dr1"]] < 0.1).astype(int) + (r[:, c["dr2"]] < 0.1).astype(int)
        z = m[(nm == 2) & (m > 86) & (m < 95)]; hz, ez = np.histogram(z, np.arange(86, 95.01, 0.25)); zp = float(.5 * (ez[1:] + ez[:-1])[np.argmax(np.convolve(hz, np.ones(5) / 5, "same"))]) if len(z) > 200 else float("nan")
        print(f"  {k} ({nf[k]} files): clean-category {higgs(m[nm == 0])}; Z peak {zp:.1f} GeV; pairs 150-260: neither {int(((nm==0)&(m>150)&(m<260)).sum())}, one {int(((nm==1)&(m>150)&(m<260)).sum())}, both {int(((nm==2)&(m>150)&(m<260)).sum())}")
        for lab, kk in (("neither an electron", nm == 0), ("one matched", nm == 1), ("both matched", nm == 2), ("all categories", nm >= 0)): line(lab, m[kk], pp[kk])
