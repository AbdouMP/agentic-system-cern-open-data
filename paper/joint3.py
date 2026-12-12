"""Joint likelihood of the three low pair-momentum two-photon spectra (ATLAS 2015-16, CMS 2016 certified, CMS 2012).
One particle mass and one intrinsic width shared by the three; background, resolution and efficiency per experiment.
CMS 2012 yield linked to CMS 2016 through the luminosity ratio and an 8-to-13 TeV production ratio (tested against a free yield).
Also the interference model with one shared mass and one shared interference-to-peak ratio.
Corrections asked for bend.py are applied here: one mass grid for every model, explicit bounds, optimizer success recorded,
warnings kept and counted, significances calibrated with background-only pseudo-experiments (not chi-square).
Exploratory. The frozen test (frozen12.py) is separate; CMS 2012 here = the 496 explored files unless the frozen
validation result file already exists (argument 'all' is refused before that)."""
import os, sys, json, glob, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, dawsn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch")); ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); E = np.arange(170, 230 + 1e-9, 1.0); X = .5 * (E[1:] + E[:-1]); U = (X - 200.0) / 30.0
MG = np.arange(188, 206.1, 1.0); NW = [0]; NFAIL = [0, 0]
USE12 = "all" if ("all" in ARG and os.path.exists(os.path.join(HERE, "frozen12_result_validation.json"))) else "explored"
def gs(m, s): return 0.5 * (erf((E[1:] - m) / (np.sqrt(2) * s)) - erf((E[:-1] - m) / (np.sqrt(2) * s)))
def dp(m, s): return dawsn((X - m) / (np.sqrt(2) * s)) / 0.541 / (s * np.sqrt(2 * np.pi))
def bk(p): return np.exp(p[0] + p[1] * U + p[2] * U * U)
def nll(mu, h): mu = np.maximum(mu, 1e-9); return float((mu - h * np.log(mu)).sum())
def mini(f, p0, bounds):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r = minimize(f, p0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7)); NW[0] += len(w)
    NFAIL[1] += 1; NFAIL[0] += int(not r.success); return r
BB = [(None, None), (-20, 20), (-20, 20)]
def fit0(h): return mini(lambda p: nll(bk(p), h), [np.log(max(h.mean(), 1)), -1, 0], BB)
def fit1(h, t, p0, t2=None, rho=0.0):          # background + N*(t + rho*t2), N >= 0
    s = t if t2 is None else t + rho * t2
    return mini(lambda p: nll(bk(p) + p[3] * s, h), np.r_[p0, 5.0], BB + [(0, None)])
def fit_link(ha, hb, ta, tb, pa, pb, k):       # two spectra, one yield N in a and k*N in b
    return mini(lambda p: nll(bk(p[:3]) + p[6] * ta, ha) + nll(bk(p[3:6]) + k * p[6] * tb, hb), np.r_[pa, pb, 5.0], BB + BB + [(0, None)])
# ---------------- data
def load():
    ra, ca, _, _ = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
    G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json"))); t = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(OUT, "cms_gamgam3", "*.npz")))]; c3 = {k: i for i, k in enumerate(t[0]["cols"])}; r3 = np.concatenate([x["rows"] for x in t]); r3 = r3[r3[:, c3["trig"]] != 0]
    ok = np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r3[:, c3["run"]], r3[:, c3["lumi"]])]); r3 = r3[ok]
    EXP = set(json.load(open(os.path.join(HERE, "frozen12_explored_list.json")))["files"]); rows = []; nf = 0
    for f in sorted(glob.glob(os.path.join(OUT, "cms12_gamgam", "*.npz"))):
        if USE12 == "explored" and os.path.basename(f) not in EXP: continue
        try: d = np.load(f, allow_pickle=True); rows.append(d["rows"]); c = {k: i for i, k in enumerate(d["cols"])}; nf += 1
        except Exception: pass
    r12 = np.concatenate(rows)
    return {"ATLAS 2015-16": (A[A[:, ca["ptpair"]] < 5, ca["mass"]], 2.30), "CMS 2016": (r3[r3[:, c3["ptpair"]] < 5, c3["mass"]], 1.57), "CMS 2012": (r12[r12[:, c["ptpair"]] < 5, c["mass"]], 1.57)}, nf
def analyse(Hs, RES, K, wid=0.0, full=True):
    """Hs: three histograms. Returns the statistics; K = CMS 2012 / CMS 2016 yield ratio under the link."""
    nm = list(Hs); B = {n: fit0(Hs[n]) for n in nm}; L0 = {n: B[n].fun for n in nm}; s = {n: np.hypot(RES[n], wid) for n in nm}
    F = {n: [fit1(Hs[n], gs(m, s[n]), B[n].x) for m in MG] for n in nm}; Q = {n: np.array([2 * (L0[n] - r.fun) for r in F[n]]) for n in nm}
    qj = sum(Q.values()); j = int(np.argmax(qj)); out = dict(q_joint=float(qj[j]), mass_joint=float(MG[j]), q_sep=float(sum(q.max() for q in Q.values())),
        each={n: dict(q=float(Q[n].max()), mass=float(MG[int(Q[n].argmax())]), pairs=float(F[n][int(Q[n].argmax())].x[3]), q_at_joint=float(Q[n][j]), pairs_at_joint=float(F[n][j].x[3])) for n in nm})
    out["mass_split"] = out["q_sep"] - out["q_joint"]
    if full:
        a, b = "CMS 2016", "CMS 2012"; ql = []
        for m in MG:
            r = fit_link(Hs[a], Hs[b], gs(m, s[a]), gs(m, s[b]), B[a].x, B[b].x, K); ql.append(2 * (L0[a] + L0[b] - r.fun))
        ql = np.array(ql) + Q["ATLAS 2015-16"]; jl = int(np.argmax(ql)); out["linked"] = dict(q=float(ql[jl]), mass=float(MG[jl]), cost_of_link_at_joint_mass=float(qj[j] - ql[j]))
    return out
if __name__ == "__main__":
    S, nf12 = load(); Hs = {n: np.histogram(m, E)[0].astype(float) for n, (m, _) in S.items()}; RES = {n: r for n, (_, r) in S.items()}
    LUM = {"CMS 2016": 16.4 * 0.881, "CMS 2012": 1.35 * nf12 / 496.0}; R = dict(cms2012_set=USE12, cms2012_files=nf12, lumi_assumed=LUM, pairs={n: int(h.sum()) for n, h in Hs.items()})
    print(f"CMS 2012 set: {USE12} ({nf12} files, about {LUM['CMS 2012']:.2f} fb-1 assumed; CMS 2016 certified about {LUM['CMS 2016']:.1f} fb-1). Pairs 170-230 GeV: {R['pairs']}")
    for ratio in (2.0, 2.6):
        K = LUM["CMS 2012"] / LUM["CMS 2016"] / ratio; x = analyse(Hs, RES, K); R[f"ratio_{ratio}"] = x
        if ratio == 2.0:
            print("\nEach experiment alone, narrow peak, mass free 188-206 GeV:")
            for n, e in x["each"].items(): print(f"   {n:14s} best mass {e['mass']:.0f} GeV, {e['pairs']:5.1f} pairs, improvement {e['q']:.2f} | at the common mass: {e['pairs_at_joint']:5.1f} pairs, improvement {e['q_at_joint']:.2f}")
            print(f"Common mass, free yields: {x['mass_joint']:.0f} GeV, improvement {x['q_joint']:.2f} | separate masses: {x['q_sep']:.2f} | cost of forcing one mass: {x['mass_split']:.2f}")
        print(f"CMS 2012 linked to CMS 2016 (13/8 TeV production ratio {ratio}, CMS 2012 yield = {K:.3f} x CMS 2016): improvement {x['linked']['q']:.2f} at {x['linked']['mass']:.0f} GeV | cost of the link at the common mass: {x['linked']['cost_of_link_at_joint_mass']:.2f}")
    K = LUM["CMS 2012"] / LUM["CMS 2016"] / 2.3
    print("\nIntrinsic width (shared), common mass, free yields:")
    for w in (0, 1, 2, 3, 4, 6): x = analyse(Hs, RES, K, wid=w, full=False); R[f"width_{w}"] = x; print(f"   width {w} GeV: improvement {x['q_joint']:.2f} at {x['mass_joint']:.0f} GeV")
    print("\nCMS resolution changed (ATLAS fixed):")
    for rc in (1.2, 1.57, 2.0, 2.4): x = analyse(Hs, {**RES, "CMS 2016": rc, "CMS 2012": rc}, K, full=False); R[f"cmsres_{rc}"] = x; print(f"   {rc} GeV: improvement {x['q_joint']:.2f} at {x['mass_joint']:.0f} GeV; CMS 2016 {x['each']['CMS 2016']['pairs_at_joint']:.1f} pairs, CMS 2012 {x['each']['CMS 2012']['pairs_at_joint']:.1f} pairs")
    # interference: shared mass and shared ratio rho (dispersive part / peak part); yields free and >= 0
    B = {n: fit0(Hs[n]) for n in Hs}; best = None; q1 = analyse(Hs, RES, K, full=False)
    for rho in np.arange(-3, 3.01, 0.25):
        for m in MG:
            q = sum(2 * (B[n].fun - fit1(Hs[n], gs(m, RES[n]), B[n].x, dp(m, RES[n]), rho).fun) for n in Hs)
            if best is None or q > best[0]: best = (q, m, rho)
    R["interference"] = dict(q=float(best[0]), mass=float(best[1]), rho=float(best[2]), gain_over_peak=float(best[0] - q1["q_joint"]))
    print(f"\nInterference, one mass and one ratio shared: improvement {best[0]:.2f} at {best[1]:.0f} GeV, ratio {best[2]:+.2f}; gain over the plain peak {best[0]-q1['q_joint']:.2f} for 1 extra parameter")
    # calibration with background-only pseudo-experiments
    NT = int(os.environ.get("NT", 1000)); rng = np.random.default_rng(12); mu = {n: bk(B[n].x) for n in Hs}; T = []
    for i in range(NT):
        x = analyse({n: rng.poisson(mu[n]).astype(float) for n in Hs}, RES, K, full=False); T.append((x["q_joint"], x["mass_split"], x["q_sep"], *(x["each"][n]["q"] for n in Hs)))
    T = np.array(T); obs = q1; p = lambda col, v: float((T[:, col] >= v).mean())
    R["calibration"] = dict(n=NT, p_joint=p(0, obs["q_joint"]), p_mass_split=p(1, obs["mass_split"]), p_each={n: p(3 + i, obs["each"][n]["q"]) for i, n in enumerate(Hs)}, optimizer_failures=NFAIL[0], fits=NFAIL[1], warnings=NW[0])
    c = R["calibration"]; print(f"\nCalibration with {NT} background-only pseudo-experiments (mass free in each):")
    print(f"   common-mass improvement >= observed ({obs['q_joint']:.2f}): {c['p_joint']:.4f}\n   each alone:", {n: round(v, 4) for n, v in c["p_each"].items()}, f"\n   cost of forcing one mass >= observed ({obs['mass_split']:.2f}): {c['p_mass_split']:.4f}  (small = the three masses disagree more than chance)")
    print(f"   optimizer: {NFAIL[0]} of {NFAIL[1]} fits reported non-convergence; {NW[0]} numerical warnings")
    json.dump(R, open(os.path.join(HERE, f"joint3_{USE12}.json"), "w"), indent=1)
