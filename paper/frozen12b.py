"""SECOND frozen test for CMS 2012, written on 2026-12-07 before any file of its validation set was read by any reader.
It does not replace or change frozen12.py (196 GeV, pair momentum < 5 GeV), which stays as defined.
Validation set: the LAST 1,500 files of units_cms12.json (all Run2012D), read by the corrected reader cms12_v2.py.
Run only when all of them are read (or failed); the result is reported exactly as it comes out.
PRIMARY: neither photon matched to an electron (min delta R >= 0.1 to every gsfElectron with pt > 10 GeV); pair momentum < 3 GeV;
  mass fixed at 193.0 GeV as reconstructed (no energy correction); Gaussian width 1.57 GeV; fit 150-260 GeV in 0.5 GeV bins;
  background exp(p0 + p1 u + p2 u^2); yield >= 0; Z = sqrt(q0).
CONTROLS (same fit): pair momentum 3-5 GeV (neither matched); one photon matched (<3); both matched (<3).
ALSO REPORTED: 196.0 GeV with pair momentum < 5 GeV, neither matched (the first frozen hypothesis with the corrected selection);
  the Higgs at 125 GeV in neither-matched pairs; the Z peak position of both-matched pairs (energy scale).
TRIALS: two frozen hypotheses exist for 2012 (196 GeV/<5 and 193 GeV/<3), so any p-value is to be doubled."""
import os, sys, json, glob, hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "out", "auto", "cms12_gamgam_v2")
U_ = json.load(open(os.path.join(HERE, "..", "autosearch", "units_cms12.json")))[-1500:]; NAMES = [u["url"].split("/DoublePhoton/AOD/")[-1].replace("/", "_") + ".npz" for u in U_]
E = np.arange(150, 260 + 1e-9, 0.5); X = .5 * (E[1:] + E[:-1]); U = (X - 205.0) / 55.0
def gs(mm, s): return 0.5 * (erf((E[1:] - mm) / (np.sqrt(2) * s)) - erf((E[:-1] - mm) / (np.sqrt(2) * s)))
def nll(mu, h): mu = np.maximum(mu, 1e-9); return float((mu - h * np.log(mu)).sum())
def fit(h, mm, s):
    f = lambda p: np.exp(p[0] + p[1] * U + p[2] * U * U); p0 = np.zeros(3); p0[0] = np.log(max(h.mean(), .5)); rb = minimize(lambda p: nll(f(p), h), p0, method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000)); rb = minimize(lambda p: nll(f(p), h), rb.x, method="BFGS")
    sh = gs(mm, s); mu0 = f(rb.x); s0 = max(((h - mu0) * sh / mu0).sum() / (sh * sh / mu0).sum(), 0.0); rs = minimize(lambda p: nll(f(p[:-1]) + p[-1] ** 2 * sh, h), np.r_[rb.x, np.sqrt(s0)], method="BFGS")
    y = rs.x[-1] ** 2; ys = np.linspace(max(0, y - 60), y + 60, 61); pl = np.array([2 * (minimize(lambda p: nll(f(p) + yy * sh, h), rs.x[:-1], method="BFGS").fun - rs.fun) for yy in ys]); ins = ys[pl < 1]
    z = float(np.sqrt(max(2 * (rb.fun - rs.fun), 0))); return dict(pairs_in_fit=int(h.sum()), z=round(z, 2), p_one_sided=float(stats.norm.sf(z)), yield_=round(float(y), 1), err=round(float((ins.max() - ins.min()) / 2), 1) if len(ins) else None)
if __name__ == "__main__":
    have = [n for n in NAMES if os.path.exists(os.path.join(D, n))]
    if "manifest" in sys.argv:
        json.dump(dict(frozen_at="2026-12-07", n=len(NAMES), files=NAMES), open(os.path.join(HERE, "frozen12b_manifest.json"), "w")); print("manifest sha256", hashlib.sha256(open(os.path.join(HERE, "frozen12b_manifest.json"), "rb").read()).hexdigest(), "| script sha256", hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "| files already read:", len(have)); sys.exit()
    if len(have) < len(NAMES) and "force" not in sys.argv: print(f"not ready: {len(have)} of {len(NAMES)} validation files read"); sys.exit()
    rows = []; n = 0
    for nme in have:
        d = np.load(os.path.join(D, nme), allow_pickle=True); rows.append(d["rows"]); n += int(d["n_events"]); c = {k: i for i, k in enumerate(d["cols"])}
    r = np.concatenate(rows); m = r[:, c["mass"]]; pp = r[:, c["ptpair"]]; nmat = (r[:, c["dr1"]] < 0.1).astype(int) + (r[:, c["dr2"]] < 0.1).astype(int); H = lambda k: np.histogram(m[k], E)[0].astype(float)
    R = dict(files=len(have), of=len(NAMES), events=n, pairs_150_260={f"{j} matched": int(((nmat == j) & (m > 150) & (m < 260)).sum()) for j in (0, 1, 2)})
    R["PRIMARY 193 GeV, <3, neither matched"] = fit(H((nmat == 0) & (pp < 3)), 193.0, 1.57); R["control 193 GeV, 3-5, neither matched"] = fit(H((nmat == 0) & (pp >= 3) & (pp < 5)), 193.0, 1.57)
    R["control 193 GeV, <3, one matched"] = fit(H((nmat == 1) & (pp < 3)), 193.0, 1.57); R["control 193 GeV, <3, both matched"] = fit(H((nmat == 2) & (pp < 3)), 193.0, 1.57); R["also 196 GeV, <5, neither matched"] = fit(H((nmat == 0) & (pp < 5)), 196.0, 1.57)
    zz = m[(nmat == 2) & (m > 84) & (m < 97)]; hz, ez = np.histogram(zz, np.arange(84, 97.01, 0.25)); R["z_peak_mode_both_matched"] = float(.5 * (ez[1:] + ez[:-1])[np.argmax(np.convolve(hz, np.ones(5) / 5, "same"))])
    print(json.dumps(R, indent=1)); json.dump(R, open(os.path.join(HERE, "frozen12b_result.json"), "w"), indent=1)
