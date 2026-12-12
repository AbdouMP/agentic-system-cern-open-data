"""The claimed common spacing of about 34 GeV in ATLAS 2016 and CMS 2016 for pair momentum below 3 GeV, shown on the one-point-per-GeV
plot and tested. Unsmoothed 1 GeV bins (two_photon_unsmoothed_all_data.csv), residual = (observed - expected) / sqrt(expected).
Panels: ATLAS 2016, CMS 2016, and one SIMULATED spectrum with no signal (noise only, processed with the same local fit; the one whose
strongest wave is the median of 240), each with its strongest repeating wave drawn over 150-360 GeV.
Tests against 240 simulated noise-only spectra per experiment, processed the same way:
  (1) strength of the strongest wave in each experiment;  (2) how often two independent noise spectra have their strongest waves
  within 1 GeV of period of each other;  (3) a common wave with the same period AND the same position of the crests in both.
Writes figs/fig_points_below3_period34.png/.pdf and fig_points_below3_period34.json"""
import os, csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
import waves_periodicity_fair as F
H = F.H; TEST, XC = F.TEST, F.XC; PER = np.linspace(15, 80, 261); W = 2 * np.pi / PER; E = np.exp(-1j * np.outer(W, TEST)); INK = "#222222"; CUT = "below 3 GeV"
def proj(t):
    h, res = t; b = np.array([F.expected(h, res, g) for g in TEST]); o = h[(XC >= 150) & (XC <= 360)]; r = (o - b) / np.sqrt(b); r0 = r - r.mean()
    return r, (E @ r0) / np.sqrt(len(r0) * r0.var() / 2.)          # complex strength per period: |c|^2 / N = share of the scatter, angle = position of the crests
if __name__ == "__main__":
    R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); rng = np.random.default_rng(3); D = {}
    for nm, res in (("ATLAS 2016", .016), ("CMS 2016", .012)):
        k = "%s, pair momentum %s: " % (nm, CUT); o = np.array([float(r[k + "observed (pairs)"]) for r in R]); b = np.array([float(r[k + "expected (pairs)"]) for r in R])
        with Pool(6) as pool: S = pool.map(proj, [(o, res)] + [(rng.poisson(b).astype(float), res) for _ in range(240)])
        D[nm] = dict(r=S[0][0], c=S[0][1], tr=np.array([s[0] for s in S[1:]]), tc=np.array([s[1] for s in S[1:]]), pairs=int(o[(XC >= 150) & (XC <= 360)].sum()))
    N = len(TEST); pw = lambda c: np.abs(c) ** 2 / N; best = lambda c: PER[np.argmax(pw(c), axis=-1)]
    A, C = D["ATLAS 2016"], D["CMS 2016"]; J = {"cut": CUT, "range_GeV": [150, 360]}
    for nm, d in D.items():
        p = pw(d["c"]).max(); tp = pw(d["tc"]).max(1); J[nm] = dict(pairs_150_360=d["pairs"], strongest_period_GeV=round(float(best(d["c"])), 1), share_of_scatter=round(float(p), 3), noise_as_strong_fraction=round(float((tp >= p).mean()), 3),
                                                               noise_median_period_GeV=round(float(np.median(best(d["tc"]))), 1), noise_period_16_84=[round(float(np.percentile(best(d["tc"]), q)), 1) for q in (16, 84)])
    dper = abs(best(A["c"]) - best(C["c"])); tdper = abs(best(A["tc"])[:, None] - best(C["tc"])[None, :]); J["period_difference_GeV"] = round(float(dper), 1); J["noise_pairs_within_that_difference_fraction"] = round(float((tdper <= max(dper, 1.0)).mean()), 3)
    co = lambda a, c: (np.real(a * np.conj(c)) / N).max(-1)       # common wave: same period and same crest positions in both
    cd = co(A["c"], C["c"]); ct = co(A["tc"], C["tc"][rng.permutation(240)]); ct = np.r_[ct, co(A["tc"], C["tc"][rng.permutation(240)]), co(A["tc"], C["tc"][rng.permutation(240)])]
    pc = PER[np.argmax(np.real(A["c"] * np.conj(C["c"])))]; J["common_wave"] = dict(period_GeV=round(float(pc), 1), strength=round(float(cd), 3), noise_as_strong_fraction=round(float((ct >= cd).mean()), 3))
    print(json.dumps(J, indent=1)); json.dump(J, open(os.path.join(H, "fig_points_below3_period34.json"), "w"), indent=1)
    med = int(np.argsort(pw(A["tc"]).max(1))[120]); rows = [("ATLAS 2016", A["r"], A["c"], "#257de0"), ("CMS 2016", C["r"], C["c"], "#f47230"), ("SIMULATED, no signal (noise only, ATLAS 2016 size)", A["tr"][med], A["tc"][med], "#7a7a7a")]
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
    fig, axs = plt.subplots(3, 1, figsize=(22, 14.5), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.05, top=0.93, hspace=0.30)
    for ax, (nm, r, c, col) in zip(axs, rows):
        i = int(np.argmax(pw(c))); P = PER[i]; r0 = r - r.mean(); X = np.c_[np.cos(W[i] * TEST), np.sin(W[i] * TEST)]; ab = np.linalg.lstsq(X, r0, rcond=None)[0]; xx = np.linspace(150, 360, 800)
        ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
        ax.plot(TEST, r, ls="none", marker="o", ms=4.5, color=col, label="%s, pair momentum below 3 GeV, one point = one 1 GeV bin" % nm)
        ax.plot(xx, r.mean() + ab[0] * np.cos(W[i] * xx) + ab[1] * np.sin(W[i] * xx), color=INK, lw=1.8, label="strongest repeating wave: period %.0f GeV, height %.2fσ" % (P, np.hypot(*ab)))
        ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("residual (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=2)
        ax.set_title("%s — strongest wave: period %.0f GeV, carrying %.0f%% of the scatter" % (nm, P, 100 * pw(c).max()) + ("" if nm.startswith("SIM") else "; pure noise gives a wave as strong in %.0f%% of simulated spectra" % (100 * J[nm]["noise_as_strong_fraction"])), fontsize=12, loc="left")
        ax.set_xlim(150, 360); ax.set_xticks(np.arange(150, 361, 10)); ax.set_xticks(np.arange(150, 361, 1), minor=True); ax.tick_params(length=4, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
    axs[-1].set_xlabel("two-photon mass (GeV)")
    fig.suptitle("Is there a common spacing near 34 GeV? Pair momentum below 3 GeV, unsmoothed 1 GeV bins. Pure noise, processed the same way, has its strongest wave at %.0f GeV (ATLAS size) and %.0f GeV (CMS size) on average."
                 % (J["ATLAS 2016"]["noise_median_period_GeV"], J["CMS 2016"]["noise_median_period_GeV"]), fontsize=13, x=0.05, ha="left")
    fig.savefig(os.path.join(H, "figs", "fig_points_below3_period34.png"), dpi=110); fig.savefig(os.path.join(H, "figs", "fig_points_below3_period34.pdf")); print("written")
