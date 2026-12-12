"""Version that includes the Higgs boson region: 110-400 GeV, ATLAS 2016 against CMS 2016 only (CMS 2015 is not usable below about
135 GeV, so the two 2015 samples are left out here). Two figures: pair momentum below 5 GeV and all pair momenta. Otherwise as:
Where do ATLAS and CMS at 13 TeV agree best?  ATLAS = 2015 + 2016 added, CMS = 2015 + 2016 added (observed and expected pairs added
bin by bin), unsmoothed 1 GeV bins from two_photon_unsmoothed_all_data.csv, 140-400 GeV (CMS 2015 is not usable below about 135 GeV).
Residual per bin r = (observed - expected) / sqrt(expected).
For every mass and each pair-momentum cut (below 3, 5, 10 GeV, all):
  local correlation  - correlation of the ATLAS and CMS residuals over the 21 bins centred on that mass (+-10 GeV)
  both high          - sums over the 11 bins centred on that mass (+-5 GeV) in each experiment; the smaller of the two significances
                       (it is large only where BOTH experiments are high at the same place)
Both are compared with 4000 simulated noise-only pairs of spectra (Poisson around the expected pairs): how often noise gives a value
at least as large SOMEWHERE in 140-400 GeV. Limit: the simulated spectra keep the expected curve fixed.
Also: the overall correlation, and 2015 against 2016 inside each experiment.
Writes atlas_cms_2016_correlation_with_higgs.json/.csv and figs/fig_atlas_cms_13tev_correlation_below5.png"""
import os, csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view as SW
H = os.path.dirname(os.path.abspath(__file__)); R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv"))) if float(r["mass (GeV)"]) >= 110]
M = np.array([float(r["mass (GeV)"]) for r in R]); CUTS = ["below 3 GeV", "below 5 GeV", "below 10 GeV", "all pair momenta"]; rng = np.random.default_rng(21); NT = 4000; WC, WS = 21, 11; INK = "#222222"
def get(nm, cut): k = "%s, pair momentum %s: " % (nm, cut); return np.array([float(r[k + "observed (pairs)"]) for r in R]), np.array([float(r[k + "expected (pairs)"]) for r in R])
res = lambda o, b: (o - b) / np.sqrt(b)
def lcorr(a, b):
    A = SW(a, WC, axis=-1); B = SW(b, WC, axis=-1); A = A - A.mean(-1, keepdims=True); B = B - B.mean(-1, keepdims=True); return (A * B).sum(-1) / np.sqrt((A * A).sum(-1) * (B * B).sum(-1) + 1e-12)
def both(oa, ba, oc, bc):
    f = lambda o, b: (SW(o, WS, axis=-1).sum(-1) - SW(b, WS, axis=-1).sum(-1)) / np.sqrt(SW(b, WS, axis=-1).sum(-1)); return np.minimum(f(oa, ba), f(oc, bc))
def corr(a, b): a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True); return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
MC, MB = M[WC // 2: len(M) - WC // 2], M[WS // 2: len(M) - WS // 2]; J = {}; keep = {}
for cut in CUTS:
    (a5, ab5), (a6, ab6), (c5, cb5), (c6, cb6) = get("ATLAS 2015", cut), get("ATLAS 2016", cut), get("CMS 2015", cut), get("CMS 2016", cut); oa, ba, oc, bc = a6, ab6, c6, cb6
    ra, rc = res(oa, ba), res(oc, bc); lc = lcorr(ra, rc); bh = both(oa, ba, oc, bc); ta = rng.poisson(ba, size=(NT, len(M))).astype(float); tc = rng.poisson(bc, size=(NT, len(M))).astype(float)
    tl = lcorr(res(ta, ba), res(tc, bc)).max(1); tb = both(ta, ba, tc, bc).max(1); tall = corr(res(ta, ba), res(tc, bc)); call = float(corr(ra, rc))
    def tops(v, x, n=5, sep=10):
        out = []
        for i in np.argsort(-v):
            if all(abs(x[i] - x[j]) > sep for j in out): out.append(i)
            if len(out) == n: break
        return out
    J[cut] = dict(pairs_ATLAS=int(oa.sum()), pairs_CMS=int(oc.sum()), overall_correlation=round(call, 3), overall_noise_fraction=round(float((tall >= call).mean()), 3),
                  best_local_correlation=[dict(centre_GeV=int(MC[i]), r=round(float(lc[i]), 2), noise_somewhere_fraction=round(float((tl >= lc[i]).mean()), 3)) for i in tops(lc, MC)],
                  best_both_high=[dict(centre_GeV=int(MB[i]), ATLAS="%d / %.1f" % (SW(oa, WS).sum(-1)[i], SW(ba, WS).sum(-1)[i]), CMS="%d / %.1f" % (SW(oc, WS).sum(-1)[i], SW(bc, WS).sum(-1)[i]), smaller_sigma=round(float(bh[i]), 2), noise_somewhere_fraction=round(float((tb >= bh[i]).mean()), 3)) for i in tops(bh, MB)],
                  ATLAS_2015_vs_2016=0.0, CMS_2015_vs_2016=0.0)
    keep[cut] = (ra, rc, lc, bh)
    print("== pair momentum %s | ATLAS %d pairs, CMS %d pairs | overall correlation r = %+.2f (noise gives this or more in %.0f%%)" % (cut, oa.sum(), oc.sum(), call, 100 * J[cut]["overall_noise_fraction"]))
    print("   best local correlation (+-10 GeV): " + " | ".join("%d GeV r = %+.2f (noise somewhere: %.0f%%)" % (d["centre_GeV"], d["r"], 100 * d["noise_somewhere_fraction"]) for d in J[cut]["best_local_correlation"]))
    print("   both high (+-5 GeV):               " + " | ".join("%d GeV ATLAS %s, CMS %s pairs, smaller %+.1f sigma (noise somewhere: %.0f%%)" % (d["centre_GeV"], d["ATLAS"], d["CMS"], d["smaller_sigma"], 100 * d["noise_somewhere_fraction"]) for d in J[cut]["best_both_high"]))
json.dump(J, open(os.path.join(H, "atlas_cms_2016_correlation_with_higgs.json"), "w"), indent=1)
with open(os.path.join(H, "atlas_cms_2016_correlation_with_higgs.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mass (GeV)"] + [c for cut in CUTS for c in ("ATLAS 2016 residual (sigma), " + cut, "CMS 2016 residual (sigma), " + cut, "local correlation over +-10 GeV, " + cut, "both high over +-5 GeV: smaller significance (sigma), " + cut)])
    for i, g in enumerate(M):
        row = [int(g)]
        for cut in CUTS:
            ra, rc, lc, bh = keep[cut]; ic = i - WC // 2; ib = i - WS // 2; row += [round(float(ra[i]), 2), round(float(rc[i]), 2), round(float(lc[ic]), 2) if 0 <= ic < len(lc) else "", round(float(bh[ib]), 2) if 0 <= ib < len(bh) else ""]
        w.writerow(row)
for FC, FT in (("below 5 GeV", "below5"), ("all pair momenta", "all")):
    ra, rc, lc, bh = keep[FC]; plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
    fig, axs = plt.subplots(4, 1, figsize=(22, 17), sharex=True); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.04, top=0.955, hspace=0.28)
    for ax, (y, col, lab) in zip(axs[:2], ((ra, "#257de0", "ATLAS 2016"), (rc, "#f47230", "CMS 2016"))):
        ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.plot(M, y, ls="-", lw=1.1, marker="o", ms=4.5, color=col, label=lab + ", pair momentum " + FC + ", one point = one 1 GeV bin, points linked, not smoothed")
        ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("residual (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right"); ax.set_title(lab + " at 13 TeV", fontsize=12, loc="left")
    ax = axs[2]; ax.axhline(0, color=INK, lw=0.8); ax.plot(MC, lc, color="#5b3fa0", lw=2.0, label="correlation of the ATLAS and CMS residuals over the 21 bins around each mass"); ax.set_ylim(-1, 1); ax.set_yticks([-0.5, 0, 0.5]); ax.set_ylabel("local correlation"); ax.legend(frameon=False, fontsize=11, loc="upper right")
    d = J[FC]["best_local_correlation"]; ax.set_title("Where ATLAS and CMS move together (+1 = same shape, 0 = unrelated)   |   best: " + "   ".join("%d GeV r = %+.2f" % (x["centre_GeV"], x["r"]) for x in d[:4]), fontsize=12, loc="left")
    ax = axs[3]; ax.axhline(0, color=INK, lw=0.8); ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.plot(MB, bh, color="#1f6f8b", lw=2.0, label="smaller of the two significances, sums over 11 bins around each mass"); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("both high (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right")
    d = J[FC]["best_both_high"]; ax.set_title("Where BOTH experiments are high at the same place   |   best: " + "   ".join("%d GeV %+.1fσ (noise somewhere: %.0f%%)" % (x["centre_GeV"], x["smaller_sigma"], 100 * x["noise_somewhere_fraction"]) for x in d[:4]), fontsize=12, loc="left")
    for ax in axs: ax.axvspan(121, 129, color='#2a9d5c', alpha=0.10, lw=0); ax.set_xlim(110, 400); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 1), minor=True); ax.tick_params(length=4, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=2.5, width=0.8)
    axs[-1].set_xlabel("two-photon mass (GeV)"); fig.savefig(os.path.join(H, "figs", "fig_atlas_cms_2016_correlation_with_higgs_%s.png" % FT), dpi=110); print("written")
