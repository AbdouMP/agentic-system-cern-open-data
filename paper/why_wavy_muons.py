"""Why is the difference plot of the CMS muon pairs wavy? A direct test.
(1) A SIMULATED spectrum with no structure at all (a perfectly smooth falling curve with random counting scatter, the same number
    of pairs as the CMS muon sample) is put through exactly the same level-from-neighbours procedure -> is it as wavy?
(2) The real data against ONE smooth curve over the whole range, which does not use the neighbours of each bin -> is the wave gone?
Waviness is measured by how much a bin resembles its neighbours 1 to 8 bins away (0 = no wave; pure counting noise gives 0).
200 simulated spectra give the typical value. One plot per figure:
  figs/fig_why_wavy_1_simulated.png   - simulated noise, same procedure as the wavy data plot
  figs/fig_why_wavy_2_data_one_curve.png - the real data against one smooth curve
Writes why_wavy_muons.json"""
import os, csv, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(os.path.join(H, "fig_wide_cms_muon_pairs.csv")))); G = np.array([float(r["mass (GeV)"]) for r in R]); O = np.array([float(r["observed opposite-charge pairs"]) for r in R]); B = np.array([float(r["level (pairs)"]) for r in R]); INK = "#222222"; COL = "#1b8a5a"
E = np.arange(104.5, 330.6, 1.); M = .5 * (E[1:] + E[:-1])
def level(h, g):
    sb = ((M / g - 1 < -.043) & (M / g - 1 > -.15)) | ((M / g - 1 > .043) & (M / g - 1 < .15)); u = (M - g) / (.15 * g); X = np.vander(u, 3, increasing=True); p = np.zeros(3); p[0] = np.log(max(h[sb].mean(), 1e-3))
    for _ in range(40):
        mu = np.exp(np.clip(X[sb] @ p, -30, 30)); A = X[sb].T @ (mu[:, None] * X[sb]) + 1e-9 * np.eye(3); d = np.linalg.solve(A, X[sb].T @ (h[sb] - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return float(np.exp(p[0]))
def smooth(x, y, order=5):
    u = (np.log(x) - np.log(x).mean()) / np.log(x).std(); X = np.vander(u, order + 1, increasing=True); p = np.zeros(order + 1); p[0] = np.log(y.mean())
    for _ in range(80):
        mu = np.exp(X @ p); d = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (y - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(X @ p), X, p
def wav(z): z = z - z.mean(); return float(np.mean([np.mean(z[l:] * z[:-l]) / np.mean(z * z) for l in range(1, 9)]))
# a perfectly smooth truth over the full range: one smooth curve through the observed pairs, extended to the side bins with the level values
truthG, X, p = smooth(G, O); uM = (np.log(M) - np.log(G).mean()) / np.log(G).std(); truthM = np.exp(np.vander(uM, 6, increasing=True) @ p)
rng = np.random.default_rng(12); wl, wg, keep = [], [], None
for i in range(200):
    h = rng.poisson(truthM).astype(float); o = np.array([h[int(np.where(M == g)[0][0])] for g in G]); b = np.array([level(h, g) for g in G]); zl = (o - b) / np.sqrt(b); bg = smooth(G, o)[0]; wl.append(wav(zl)); wg.append(wav((o - bg) / np.sqrt(bg)))
    if i == 0: keep = (o, b)
wl, wg = np.array(wl), np.array(wg); zd = (O - B) / np.sqrt(B); BG = smooth(G, O)[0]; zg = (O - BG) / np.sqrt(BG); J = dict(data_level_from_neighbours=round(wav(zd), 3), noise_level_from_neighbours=[round(float(np.median(wl)), 3), round(float(np.percentile(wl, 2.5)), 3), round(float(np.percentile(wl, 97.5)), 3)], data_one_smooth_curve=round(wav(zg), 3), noise_one_smooth_curve=[round(float(np.median(wg)), 3), round(float(np.percentile(wg, 2.5)), 3), round(float(np.percentile(wg, 97.5)), 3)], scatter_data_neighbours=round(float(zd.std()), 2), scatter_data_one_curve=round(float(zg.std()), 2))
print("waviness (how much a bin resembles its neighbours up to 8 bins away; 0 = none)")
print("   level from the neighbouring bins:  real data %+.3f | simulated noise: typically %+.3f (95%% of cases between %+.3f and %+.3f) | data more wavy than %.0f%% of the simulated" % (wav(zd), np.median(wl), np.percentile(wl, 2.5), np.percentile(wl, 97.5), 100 * (wl < wav(zd)).mean()))
print("   one smooth curve, whole range:     real data %+.3f | simulated noise: typically %+.3f (95%% of cases between %+.3f and %+.3f) | data more wavy than %.0f%% of the simulated" % (wav(zg), np.median(wg), np.percentile(wg, 2.5), np.percentile(wg, 97.5), 100 * (wg < wav(zg)).mean()))
print("   scatter of the bins: real data, neighbours %.2f; real data, one curve %.2f" % (zd.std(), zg.std())); k = (G >= 190) & (G <= 201); print("   190-201 GeV against ONE smooth curve: %d / %.1f pairs, %+.0f, %+.1fσ, %d of 12 bins above | 178-189 GeV: %d / %.1f, %+.1fσ" % (O[k].sum(), BG[k].sum(), O[k].sum() - BG[k].sum(), (O[k].sum() - BG[k].sum()) / np.sqrt(BG[k].sum()), (O[k] > BG[k]).sum(), O[(G >= 178) & (G <= 189)].sum(), BG[(G >= 178) & (G <= 189)].sum(), (O[(G >= 178) & (G <= 189)].sum() - BG[(G >= 178) & (G <= 189)].sum()) / np.sqrt(BG[(G >= 178) & (G <= 189)].sum())))
json.dump(J, open(os.path.join(H, "why_wavy_muons.json"), "w"), indent=1)
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for tag, o, b, col, lab, ttl in (("1_simulated", keep[0], keep[1], "#7a7a7a", "SIMULATED, no structure (smooth curve + counting scatter, CMS muon size): observed minus level from the neighbouring bins", "SIMULATED noise through the same procedure as the wavy data plot"), ("2_data_one_curve", O, BG, COL, "CMS 2016 muon pairs, real data: observed minus ONE smooth curve fitted to the whole range", "REAL data against one smooth curve (the neighbours of a bin are not used for its level)")):
    fig, ax = plt.subplots(figsize=(26, 6.6)); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.11, top=0.89); ax.axvspan(189.5, 201.5, color="#d62728", alpha=0.09, lw=0); ax.axhline(0, color=INK, lw=0.9)
    ax.errorbar(G, o - b, yerr=np.sqrt(b), ls="none", marker="o", ms=5.5, color=col, ecolor=col, elinewidth=1.0, capsize=2, label=lab); ax.set_ylim(-260, 260); ax.set_yticks([-200, 0, 200]); ax.set_ylabel("observed − level (pairs)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
    ax.set_xlim(124, 286); ax.set_xticks(np.arange(125, 286, 5)); ax.set_xticks(np.arange(125, 286, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("mass of the muon pair (GeV)"); ax.set_title(ttl, fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_why_wavy_%s.png" % tag), dpi=110); plt.close(fig)
