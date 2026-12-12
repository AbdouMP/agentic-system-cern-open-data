"""Figure of the fair periodicity test (waves_periodicity_fair): strength of every repeating period in the unsmoothed residuals of the
data, against the same quantity in 240 simulated noise-only spectra processed with the same local fit.
ATLAS 2016 and CMS 2016, pair momentum below 5 GeV, 150-360 GeV; spacing tested in mass, mass squared and log(mass).
Writes figs/fig_waves_periodicity_fair.png/.pdf"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.signal import lombscargle
import waves_periodicity_fair as F
H = F.H; TEST, XC, PER = F.TEST, F.XC, F.PER; INK = "#222222"
def spectra(t):
    h, res = t; b = np.array([F.expected(h, res, g) for g in TEST]); o = h[(XC >= 150) & (XC <= 360)]; r = (o - b) / np.sqrt(b); r = r - r.mean()
    return [lombscargle(x, r, 2 * np.pi / PER, normalize=True) for x in (TEST, TEST ** 2 / 400., np.log(TEST) * 200.)]
if __name__ == "__main__":
    R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))); rng = np.random.default_rng(5)
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 3, figsize=(19, 8.6), sharex=True, sharey=True); fig.subplots_adjust(left=0.06, right=0.99, bottom=0.09, top=0.90, hspace=0.28, wspace=0.08)
    for row, (nm, res, col) in enumerate((("ATLAS 2016", .016, "#257de0"), ("CMS 2016", .012, "#f47230"))):
        k = "%s, pair momentum below 5 GeV: " % nm; o = np.array([float(r[k + "observed (pairs)"]) for r in R]); b = np.array([float(r[k + "expected (pairs)"]) for r in R])
        with Pool(6) as pool: S = np.array(pool.map(spectra, [(o, res)] + [(rng.poisson(b).astype(float), res) for _ in range(240)]))
        for c, sp in enumerate(("mass", "mass squared", "log(mass)")):
            ax = axs[row, c]; d = S[0, c]; T = S[1:, c]; frac = float((T.max(1) >= d.max()).mean())
            ax.fill_between(PER, np.percentile(T, 2.5, axis=0), np.percentile(T, 97.5, axis=0), color="#8a8a8a", alpha=0.25, lw=0, label="simulated noise only: 95% of spectra"); ax.plot(PER, np.median(T, axis=0), color=INK, lw=1.2, ls="--", label="simulated noise only: median")
            ax.plot(PER, d, color=col, lw=2.2, label="%s data" % nm)
            ax.set_title("%s, spacing in %s\nstrongest period %.0f GeV; noise as strong: %.0f%% of spectra" % (nm, sp, PER[d.argmax()], 100 * frac), fontsize=12, loc="left")
            ax.set_xlim(8, 120); ax.set_xticks([20, 60, 100]); ax.set_ylim(0, 0.16); ax.set_yticks([0, 0.05, 0.10, 0.15]); ax.tick_params(length=4, width=1.0, labelbottom=True)
            if c == 0: ax.set_ylabel("strength of the period (share of the scatter)")
            if row == 1: ax.set_xlabel("period (GeV, at 200 GeV)")
            if c == 2: ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    fig.suptitle("Is there a regular spacing in the waves? Unsmoothed 1 GeV bins, pair momentum below 5 GeV, 150–360 GeV. Grey band: pure noise processed the same way.", fontsize=13, x=0.06, ha="left")
    fig.savefig(os.path.join(H, "figs", "fig_waves_periodicity_fair.png"), dpi=120); fig.savefig(os.path.join(H, "figs", "fig_waves_periodicity_fair.pdf")); print("written")
