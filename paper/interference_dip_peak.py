"""The idea: some photon pairs near 185 GeV turn into a particle that decays back into two photons.
In physics this is INTERFERENCE between a resonance and the ordinary production of the same final state: the two add as waves, so
the count is lowered on one side of the particle's mass and raised on the other, while the total hardly changes (a dip beside a
peak). Its shape is the "dispersive" curve (m - m0) / ((m - m0)^2 + (width/2)^2), smeared by the detector resolution.
Test on real data: ATLAS 2016 and CMS 2016, pair momentum below 5 GeV, separate 1 GeV bins, 150-240 GeV.
Three descriptions are compared, each fitted to both experiments together:
  smooth        a smooth falling curve per experiment (3 numbers each)
  peak          smooth + a peak of common mass and width, the same fraction of the background in both experiments
  interference  smooth + the dip-peak shape of common mass and width, the same fraction of the background in both experiments
For each: the best mass and width, the improvement of the fit, and how often 2000 simulated noise-only spectra (refitted the same
way, scanning the same masses and widths) improve as much.  Also the same fit at 5-20 GeV and for all pair momenta.
Writes interference_dip_peak.json and figs/fig_interference_<exp>.png (one plot per figure, observed minus smooth curve with the fitted shape)"""
import os, sys, json, numpy as np
from scipy.special import wofz
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import make_csv_all_unsmoothed as A
E = np.arange(149.5, 240.6, 1.); M = .5 * (E[1:] + E[:-1]); u = (M - 195.) / 45.; XB = np.vander(u, 3, increasing=True); MS = np.arange(176., 212.01, 1.); WS = np.array([0.5, 2., 4., 6., 9., 13.]); rng = np.random.default_rng(31); RES = {"ATLAS 2016": .016, "CMS 2016": .012}
def shapes(m0, w, res):
    s = res * m0; z = ((M - m0) + 1j * w / 2) / (s * np.sqrt(2)); v = wofz(z); pk = v.real; dp = v.imag; return pk / abs(pk).max(), dp / abs(dp).max()          # peak (Voigt) and dip-peak (dispersive), unit height
def smooth(h):
    p = np.zeros(3); p[0] = np.log(max(h.mean(), 1e-3))
    for _ in range(60):
        mu = np.exp(XB @ p); d = np.linalg.solve(XB.T @ (mu[:, None] * XB) + 1e-9 * np.eye(3), XB.T @ (h - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-10: break
    return np.exp(XB @ p)
T = {}
for nm in RES:
    for im, m0 in enumerate(MS):
        for iw, w in enumerate(WS): T[(nm, im, iw)] = shapes(m0, w, RES[nm])
def scan(hs):
    """hs: dict exp -> histogram. returns best (chi2 gain, mass, width, amplitude) for peak and for interference, common relative amplitude"""
    B = {nm: smooth(h) for nm, h in hs.items()}; best = {"peak": (0, 0, 0, 0), "interference": (0, 0, 0, 0)}
    # linear model per experiment: h = B (1 + q0 + q1 u + q2 u^2) + a B S ; weights 1/B ; a common. Solve by eliminating the smooth part per experiment.
    proj = {}
    for nm in hs:
        b = B[nm]; W = 1 / b; Xs = b[:, None] * XB; G = np.linalg.inv(Xs.T @ (W[:, None] * Xs)); proj[nm] = (b, W, Xs, G, hs[nm] - b)
    for im in range(len(MS)):
        for iw in range(len(WS)):
            for k, key in enumerate(("peak", "interference")):
                num = den = 0.
                for nm in hs:
                    b, W, Xs, G, r = proj[nm]; t = b * T[(nm, im, iw)][k]; tp = t - Xs @ (G @ (Xs.T @ (W * t))); num += (W * tp * r).sum(); den += (W * tp * tp).sum()
                a = num / den; gain = num * num / den
                if key == "peak" and a < 0: continue
                if gain > best[key][0]: best[key] = (gain, MS[im], WS[iw], a)
    return best, B
def data(lo, hi): return {nm: np.histogram(A.S[nm][0][(A.S[nm][0][:, 1] >= lo) & (A.S[nm][0][:, 1] < hi), 0], E)[0].astype(float) for nm in RES}
J = {}
for lab, lo, hi, ntoy in (("below 5 GeV", 0, 5, 2000), ("5 to 20 GeV", 5, 20, 0), ("all pair momenta", 0, 1e9, 0)):
    hs = data(lo, hi); best, B = scan(hs); J[lab] = {}; print("\n== pair momentum %s | pairs 150-240 GeV: %s" % (lab, ", ".join("%s %d" % (k, v.sum()) for k, v in hs.items())))
    tg = {"peak": [], "interference": []}
    for _ in range(ntoy):
        bt, _ = scan({nm: rng.poisson(B[nm]).astype(float) for nm in hs})
        for k in tg: tg[k].append(bt[k][0])
    for k in ("peak", "interference"):
        g, m0, w, a = best[k]; frac = float((np.array(tg[k]) >= g).mean()) if ntoy else None; J[lab][k] = dict(improvement_chi2=round(float(g), 1), sigma_local=round(float(np.sqrt(g)), 2), mass_GeV=float(m0), width_GeV=float(w), amplitude_fraction_of_background=round(float(a), 3), noise_fraction=frac)
        print("   %-12s best mass %.0f GeV, width %.1f GeV, size %+.0f%% of the background at its largest | fit improves by chi2 = %.1f (%.1fσ at that mass and width)%s" % (k, m0, w, 100 * a, g, np.sqrt(g), "" if frac is None else " | noise does as well somewhere in %.1f%% of simulated spectra" % (100 * frac)))
    if lab == "below 5 GeV":
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        INK = "#222222"; plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
        for nm, col in (("ATLAS 2016", "#257de0"), ("CMS 2016", "#f47230")):
            fig, ax = plt.subplots(figsize=(22, 6.6)); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.11, top=0.89); ax.axhline(0, color=INK, lw=0.9); b = B[nm]; ax.errorbar(M, hs[nm] - b, yerr=np.sqrt(b), ls="none", marker="o", ms=5.5, color=col, ecolor=col, elinewidth=1.0, capsize=2, label="%s, pair momentum below 5 GeV: observed minus smooth curve, pairs per 1 GeV bin" % nm)
            for k, ls, lb in (("interference", "-", "dip-and-peak (interference) shape"), ("peak", "--", "peak only")):
                g, m0, w, a = best[k]; im, iw = int(np.where(MS == m0)[0][0]), int(np.where(WS == w)[0][0]); ax.plot(M, a * b * T[(nm, im, iw)][0 if k == "peak" else 1], color=INK, lw=1.8, ls=ls, label="%s: mass %.0f GeV, width %.1f GeV (same for both experiments)" % (lb, m0, w))
            ax.set_ylim(-26, 26); ax.set_yticks([-20, 0, 20]); ax.set_ylabel("observed − smooth curve (pairs)"); ax.set_xlim(149, 241); ax.set_xticks(np.arange(150, 241, 5)); ax.set_xticks(np.arange(150, 241, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
            ax.set_title("%s — real data against a smooth curve, with the two fitted shapes (each fitted to ATLAS and CMS together)" % nm, fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_interference_%s.png" % ("atlas" if nm.startswith("ATLAS") else "cms")), dpi=110); plt.close(fig)
json.dump(J, open(os.path.join(H, "interference_dip_peak.json"), "w"), indent=1)
