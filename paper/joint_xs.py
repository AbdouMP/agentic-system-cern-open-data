"""Joint ATLAS-CMS likelihood with ONE mass and ONE production cross section, experiment-specific detector response.
Detector response (luminosity x acceptance x efficiency) of each experiment is taken from its own Higgs yield in the same
selection (likelihood fit, std_method.json): ATLAS 1333 pairs, CMS 2016 655 x 0.881 certified = 577. So one cross section
predicts N_ATLAS = s, N_CMS16 = s / 2.31 x exp(0.25 theta) (theta: unit Gaussian, the 25% uncertainty of the Higgs ratio),
N_CMS12 = K x N_CMS16 (luminosity ratio and 13/8 TeV production ratio 2.3). Backgrounds and resolutions per experiment.
Compared with free yields, calibrated with background-only pseudo-experiments. Exploratory; frozen test untouched."""
import os, sys, json, numpy as np
import joint3 as J
HERE = J.HERE; NH = {"ATLAS 2015-16": 1333.0, "CMS 2016": 655.0 * 0.881}; RATIO = NH["ATLAS 2015-16"] / NH["CMS 2016"]; RELERR = float(np.hypot(1 / 5.98, 1 / 5.24)); SIGH = 126.0  # fb, Higgs to two photons at 13 TeV
def common(Hs, RES, B, K, use12=True):
    nm = ["ATLAS 2015-16", "CMS 2016"] + (["CMS 2012"] if use12 else []); L0 = sum(B[n].fun for n in nm); out = []
    for m in J.MG:
        t = {n: J.gs(m, RES[n]) for n in nm}
        def f(p):
            s, th = p[-2], p[-1]; y = {"ATLAS 2015-16": s, "CMS 2016": s / RATIO * np.exp(RELERR * th)}; y["CMS 2012"] = K * y["CMS 2016"]
            return sum(J.nll(J.bk(p[3 * i:3 * i + 3]) + y[n] * t[n], Hs[n]) for i, n in enumerate(nm)) + 0.5 * th * th
        r = J.mini(f, np.r_[np.concatenate([B[n].x for n in nm]), 20.0, 0.0], J.BB * len(nm) + [(0, None), (-4, 4)]); out.append((2 * (L0 - r.fun), r.x[-2], r.x[-1]))
    o = np.array(out); j = int(o[:, 0].argmax()); return dict(q=float(o[j, 0]), mass=float(J.MG[j]), s=float(o[j, 1]), theta=float(o[j, 2]), prof=o[:, 0])
def free(Hs, RES, B, nm):
    Q = sum(np.array([2 * (B[n].fun - J.fit1(Hs[n], J.gs(m, RES[n]), B[n].x).fun) for m in J.MG]) for n in nm); return float(Q.max()), float(J.MG[int(Q.argmax())])
if __name__ == "__main__":
    S, nf12 = J.load(); Hs = {n: np.histogram(m, J.E)[0].astype(float) for n, (m, _) in S.items()}; RES = {n: r for n, (_, r) in S.items()}; B = {n: J.fit0(Hs[n]) for n in Hs}
    K = (1.35 * nf12 / 496.0) / (16.4 * 0.881) / 2.3; R = dict(ratio_atlas_over_cms=RATIO, relerr=RELERR, K=K, cms2012_set=J.USE12)
    print(f"Detector response from the Higgs: ATLAS/CMS 2016 = {RATIO:.2f} +- {100*RELERR:.0f}%; CMS 2012 ({J.USE12}) = {K:.3f} x CMS 2016")
    for lab, u in (("ATLAS + CMS 2016", False), ("ATLAS + CMS 2016 + CMS 2012", True)):
        c = common(Hs, RES, B, K, u); nm = ["ATLAS 2015-16", "CMS 2016"] + (["CMS 2012"] if u else []); qf, mf = free(Hs, RES, B, nm); nc = c["s"] / RATIO * np.exp(RELERR * c["theta"]); xs = c["s"] / NH["ATLAS 2015-16"] * SIGH
        # uncertainty of s from the profile: scan s at the best mass
        R[lab] = dict(q=c["q"], z=float(np.sqrt(max(c["q"], 0))), mass=c["mass"], atlas_pairs=c["s"], cms16_pairs=float(nc), cms12_pairs=float(K * nc) if u else None, theta=c["theta"], xs_fb=float(xs), q_free=qf, mass_free=mf, cost_of_common_xs=qf - c["q"], profile={float(m): round(float(q), 2) for m, q in zip(J.MG, c["prof"])})
        print(f"\n{lab}\n   one mass, one cross section: {c['mass']:.0f} GeV, improvement {c['q']:.2f} (sqrt {np.sqrt(max(c['q'],0)):.2f}); ATLAS {c['s']:.1f} pairs, CMS 2016 {nc:.1f}" + (f", CMS 2012 {K*nc:.1f}" if u else "") + f"; response pull {c['theta']:+.2f} sigma\n   cross section x two-photon fraction x share below 5 GeV: about {xs:.1f} fb (if the acceptance equals the Higgs one)\n   free yields: improvement {qf:.2f} at {mf:.0f} GeV; cost of requiring one cross section: {qf - c['q']:.2f}")
        print("   improvement by mass:", " ".join(f"{m:.0f}:{q:.1f}" for m, q in zip(J.MG, c["prof"])))
    NT = int(os.environ.get("NT", 2000)); rng = np.random.default_rng(7); mu = {n: J.bk(B[n].x) for n in Hs}; T = []
    for i in range(NT):
        h = {n: rng.poisson(mu[n]).astype(float) for n in Hs}; b = {n: J.fit0(h[n]) for n in h}; T.append((common(h, RES, b, K, False)["q"], common(h, RES, b, K, True)["q"]))
    T = np.array(T)
    for i, lab in enumerate(("ATLAS + CMS 2016", "ATLAS + CMS 2016 + CMS 2012")):
        p = float((T[:, i] >= R[lab]["q"]).mean()); R[lab]["p_global_188_206"] = p; R[lab]["n_toys"] = NT; from scipy import stats
        print(f"{lab}: background-only pseudo-experiments with at least this improvement anywhere in 188-206 GeV: {p:.4f} ({int(round(p*NT))} of {NT})" + (f" = {stats.norm.isf(p):.2f} sigma" if p > 0 else ""))
    print(f"optimizer: {J.NFAIL[0]} of {J.NFAIL[1]} fits reported non-convergence; {J.NW[0]} warnings")
    json.dump(R, open(os.path.join(HERE, f"joint_xs_{J.USE12}.json"), "w"), indent=1)
