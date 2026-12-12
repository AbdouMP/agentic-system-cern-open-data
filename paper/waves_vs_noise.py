"""Are the waves in the unsmoothed wide plot more than noise? Pair momentum below 5 GeV, separate 1 GeV bins (fig_wide_unsmoothed_below5.csv).
For each sample: sums over 10 neighbouring bins at every position, the highest ones listed; then 20000 simulated spectra drawn from the
expected pairs alone (Poisson, no signal) give how often pure noise produces a 10 GeV sum at least as high ANYWHERE in 110-400 GeV.
Limit: the simulated spectra keep the expected curve fixed (no refit), so the noise is slightly underestimated. Writes waves_vs_noise.json"""
import os, csv, json, numpy as np
from scipy.stats import poisson, norm
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "fig_wide_unsmoothed_below5.csv")))); MS = np.array([float(r["mass (GeV)"]) for r in R]); W = 10
def z(o, b):
    hi = o >= b; p = np.where(hi, poisson.sf(o - 1, b), poisson.cdf(o, b)); v = np.maximum(norm.isf(np.clip(p, 1e-300, 1)), 0); return np.where(hi, v, -v)
rng = np.random.default_rng(7); out = {}
for nm in ("ATLAS 2016", "CMS 2016", "CMS 2012", "13 TeV samples added", "all five samples added"):
    o = np.array([float(r[nm + " observed (pairs)"] or "nan") for r in R]); b = np.array([float(r[nm + " expected (pairs)"] or "nan") for r in R]); k = ~np.isnan(o); o, b, ms = o[k], b[k], MS[k]
    roll = lambda a: np.lib.stride_tricks.sliding_window_view(a, W, axis=-1).sum(-1)
    so, sb = roll(o), roll(b); zz = z(so, sb); lo = ms[:len(zz)]
    T = rng.poisson(b, size=(20000, len(b))); zt = z(roll(T), sb[None, :]); mx = zt.max(1); nhigh = (zt[:, ::W] > 2).sum(1)      # independent windows above +2 sigma per simulated spectrum
    peaks = sorted([i for i in range(len(zz)) if zz[i] == zz[max(0, i - W):i + W + 1].max()], key=lambda i: -zz[i])[:8]
    print("== %s | highest 10 GeV sums (separate regions):" % nm)
    rows = []
    for i in peaks:
        frac = float((mx >= zz[i]).mean()); rows.append(dict(from_GeV=int(lo[i]), to_GeV=int(lo[i] + W - 1), observed_pairs=int(so[i]), expected_pairs=round(float(sb[i]), 1), local_sigma=round(float(zz[i]), 2), noise_gives_this_or_more_somewhere=round(frac, 3)))
        print("   %d-%d GeV: %d / %.1f pairs, %+.1f sigma locally | pure noise gives this or more somewhere in the range in %.0f%% of simulated spectra" % (lo[i], lo[i] + W - 1, so[i], sb[i], zz[i], 100 * frac))
    print("   pure noise: median highest 10 GeV sum anywhere = %+.1f sigma; regions above +2 sigma per spectrum: %.1f on average (data: %d)" % (np.median(mx), nhigh.mean(), int((zz[::W] > 2).sum())))
    out[nm] = dict(highest=rows, noise_median_highest_sigma=round(float(np.median(mx)), 2))
json.dump(out, open(os.path.join(H, "waves_vs_noise.json"), "w"), indent=1)
