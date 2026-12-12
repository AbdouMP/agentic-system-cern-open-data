"""Selection cut-flow for the FIXED 2012 reading (cms12_gamgam_v4). Stage definitions fixed on 2026-12-07 at 31 files, before the
sample was large enough to show anything; they are not to be tuned afterwards. Every run appends its table to results/cutflow_v4_log.jsonl.
Stages (cumulative): 0 as read (track isolation < 2.6/2.3 GeV, loose shower shape) | 1 electron veto (no gsfElectron within 0.1)
| 2 hadronic leakage H/E < 0.05 | 3 shower shape sigma_ietaieta < 0.011 (central) / 0.031 (forward)
| 4 isolation: ECAL < 6 + 0.006 pT, HCAL < 4 + 0.0025 pT | 5 pair momentum < 5 GeV | 6 pair momentum < 3 GeV.
At each stage: pairs, Higgs (counting, all pair momenta up to stage 4), 193/194/197 GeV (counting; and the full-range fit at the last stages),
and the efficiency for real electromagnetic objects measured on Z electrons (both photons matched to electrons, 86-95 GeV), which
stands in for the signal efficiency of stages 2-4. usage: cutflow_v4.py [period B|C|D|all]"""
import numpy as np, glob, os, sys, json, time, warnings
from scipy.optimize import minimize
from scipy.special import erf
P = sys.argv[1] if len(sys.argv) > 1 else "B"; sys.argv = sys.argv[:1]
from where148 import test
warnings.filterwarnings("ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
U = json.load(open(os.path.join(HERE, "units_cms12.json"))); PER = {u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_") + ".npz": u["url"].split("/")[6][-1] for u in U}
fs = [f for f in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms12_gamgam_v4", "*.npz")) if P == "all" or PER[os.path.basename(f)] == P]; R = []; ne = 0
for f in fs:
    try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {k: i for i, k in enumerate(d["cols"])}; ne += int(d["n_events"])
    except Exception: continue
    if len(r): R.append(r)
r = np.concatenate(R); g = lambda k: r[:, c[k]]; m = g("mass"); pp = g("ptpair"); nm = (g("dr1") < 0.1).astype(int) + (g("dr2") < 0.1).astype(int)
eb1, eb2 = abs(g("eta1")) < 1.4442, abs(g("eta2")) < 1.4442
hoe = (g("hoe1") < 0.05) & (g("hoe2") < 0.05); ss = (g("sieie1") < np.where(eb1, 0.011, 0.031)) & (g("sieie2") < np.where(eb2, 0.011, 0.031))
iso = (g("phoiso1") < 6 + 0.006 * g("pt1")) & (g("phoiso2") < 6 + 0.006 * g("pt2")) & (g("hcaliso1") < 4 + 0.0025 * g("pt1")) & (g("hcaliso2") < 4 + 0.0025 * g("pt2"))
E_ = np.arange(150, 260 + 1e-9, 0.5); X = .5 * (E_[1:] + E_[:-1]); Uu = (X - 205.0) / 55.0
def fitz(mm, m0, s=1.57):
    h = np.histogram(mm, E_)[0].astype(float)
    if h.sum() < 150: return None
    f = lambda p: np.exp(p[0] + p[1] * Uu + p[2] * Uu * Uu); nll = lambda mu: float((np.maximum(mu, 1e-9) - h * np.log(np.maximum(mu, 1e-9))).sum()); sh = 0.5 * (erf((E_[1:] - m0) / (np.sqrt(2) * s)) - erf((E_[:-1] - m0) / (np.sqrt(2) * s)))
    rb = minimize(lambda p: nll(f(p)), [np.log(max(h.mean(), .5)), 0, 0], method="Nelder-Mead", options=dict(maxiter=6000)); rb = minimize(lambda p: nll(f(p)), rb.x, method="BFGS"); rs = minimize(lambda p: nll(f(p[:-1]) + p[-1] ** 2 * sh), np.r_[rb.x, 2.0], method="BFGS")
    return round(float(np.sqrt(max(2 * (rb.fun - rs.fun), 0))), 2), round(float(rs.x[-1] ** 2), 1)
def cnt(k, m0):
    if k.sum() < 40: return None
    o, b, z, _, _ = test(m[k], 0.012 * m0, m0); return dict(obs=int(o), bkg=round(b, 1), exc=round(o - b, 1), z=round(z, 2))
zwin = (m > 86) & (m < 95) & (nm == 2); nz0 = max(int(zwin.sum()), 1)
stages = [("0 as read", m > 0, None), ("1 electron veto", nm == 0, None), ("2 hadronic leakage", (nm == 0) & hoe, hoe), ("3 shower shape", (nm == 0) & hoe & ss, hoe & ss), ("4 isolation", (nm == 0) & hoe & ss & iso, hoe & ss & iso),
          ("5 pair momentum < 5", (nm == 0) & hoe & ss & iso & (pp < 5), hoe & ss & iso), ("6 pair momentum < 3", (nm == 0) & hoe & ss & iso & (pp < 3), hoe & ss & iso)]
out = dict(time=time.strftime("%Y-%m-%d %H:%M"), period=P, files=len(fs), events=ne, stages=[])
print(f"CUT-FLOW, period {P}, fixed reader: {len(fs)} files, {ne/1e6:.2f} M events; Z electrons in 86-95 GeV: {nz0}")
print(f"{'stage':24s} {'pairs 150-260':>13s} {'efficiency (Z electrons)':>25s}   Higgs obs/bkg (Z)        193 GeV            194 GeV            197 GeV          fit Z at 193/194/197")
for lab, k, kz in stages:
    low = k if lab[0] in "56" else k & (pp < 5); eff = None if kz is None else round(float((zwin & kz).sum() / nz0), 3)
    hg = cnt(k, 125.) if lab[0] in "01234" else None; cc = {x: cnt(low, float(x)) for x in (193, 194, 197)}; ff = {x: fitz(m[low], float(x)) for x in (193, 194, 197)} if lab[0] in "456" else {}
    zz = m[(nm == 2) & (m > 84) & (m < 97) & (kz if kz is not None else True)]; hz, ez = np.histogram(zz, np.arange(84, 97.01, 0.25)); zp = float(.5 * (ez[1:] + ez[:-1])[np.argmax(np.convolve(hz, np.ones(5) / 5, "same"))]) if len(zz) > 300 else None
    out["stages"].append(dict(stage=lab, pairs=int((k & (m > 150) & (m < 260)).sum()), eff_z=eff, z_peak=zp, higgs=hg, count=cc, fit=ff))
    s = lambda d: "too few".ljust(18) if d is None else f"{d['obs']}/{d['bkg']} ({d['z']:+.1f})".ljust(18)
    print(f"{lab:24s} {out['stages'][-1]['pairs']:13d} {('' if eff is None else f'{100*eff:.0f}%'):>25s}   {s(hg) if hg or lab[0] in '01234' else ''.ljust(18)}  {s(cc[193])} {s(cc[194])} {s(cc[197])} " + (" / ".join("-" if ff.get(x) is None else f"{ff[x][0]:.1f}" for x in (193, 194, 197)) if ff else ""))
print("Z peak position (both matched) at stages 0,2,3,4:", [o["z_peak"] for o in out["stages"] if o["stage"][0] in "0234"])
open(os.path.join(HERE, "..", "results", "cutflow_v4_log.jsonl"), "a").write(json.dumps(out) + "\n")
