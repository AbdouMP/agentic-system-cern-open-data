"""Extra-wide version with a stretched mass axis (tick every 10 GeV, small tick every 2 GeV) and the two marked bands labelled. New file, new output.
Wide view, 110 to 400 GeV, all three samples at pair momentum below 5 GeV only: ATLAS 2016, CMS 2016 and the CMS 2012 total.
Counting test (top), likelihood fit (middle), ATLAS 2015 pair counts (bottom). Drawn from fig_wide_2016_2012.json. New file, new output."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(os.path.join(HERE, "fig_wide_2016_2012.json"))); MS = np.array(d["mass"]); INK = "#222222"
arr = lambda k: np.array([np.nan if v is None else v for v in d[k]], float)
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
def corr(a, b, lo, hi):
    k = (MS >= lo) & (MS <= hi) & ~np.isnan(a) & ~np.isnan(b); return float(np.corrcoef(a[k], b[k])[0, 1])
fig, axs = plt.subplots(3, 1, figsize=(44, 13), sharex=True); fig.subplots_adjust(left=0.025, right=0.995, bottom=0.06, top=0.95, hspace=0.20)
for ax, (ka, kc, k12, lab) in zip(axs[:2], (("atlas16_counting", "cms16_counting", "cms12_counting_below5", "counting test"), ("atlas16_fit", "cms16_fit", "cms12_fit_below5", "likelihood fit"))):
    a, c, t = arr(ka), arr(kc), arr(k12); ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
    ax.plot(MS, a, color="#257de0", lw=2.0, label="ATLAS 2016"); ax.plot(MS, c, color="#f47230", lw=2.0, label="CMS 2016 (all runs with the trigger)"); ax.plot(MS, t, color="#2a9d5c", lw=2.0, label="CMS 2012 total (%d of 8011 files)" % d["cms12_files"])
    ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=11, loc="lower right", ncol=3)
    ax.set_title("%s, all three at pair momentum below 5 GeV — correlation over 180–210 GeV: ATLAS 2016 vs CMS 2016 r = %+.2f, CMS 2012 vs CMS 2016 r = %+.2f, CMS 2012 vs ATLAS 2016 r = %+.2f" % (lab, corr(a, c, 180, 210), corr(t, c, 180, 210), corr(t, a, 180, 210)), fontsize=12, loc="left")
ax = axs[2]; o, b = arr("atlas15_observed"), arr("atlas15_expected"); ax.plot(MS, o, color="#7a7a7a", lw=2.0, label="ATLAS 2015: observed pairs in the window"); ax.plot(MS, b, color=INK, lw=1.4, ls="--", label="expected pairs")
ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0); ax.set_yscale("log"); ax.set_ylabel("pairs in the window"); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=2)
i = int(np.where(MS == 197)[0][0]); ax.set_title("ATLAS 2015, pair momentum below 5 GeV: number of pairs per mass window (at 197 GeV: %d observed, %.0f expected)" % (o[i], b[i]), fontsize=12, loc="left")
for ax in axs:
    ax.set_xlim(110, 400); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 2), minor=True); ax.tick_params(length=6, width=1.0, labelbottom=True); ax.tick_params(which="minor", length=3, width=0.8)
    for g in np.arange(110, 401, 10): ax.axvline(g, color="#b0b0b0", lw=0.5, zorder=0)
for ax in axs[:2]: ax.text(125, 6.4, "Higgs boson, 125 GeV", ha="center", va="top", fontsize=11); ax.text(196, 6.4, "candidate region, 190–202 GeV", ha="center", va="top", fontsize=11)
fig.savefig(os.path.join(HERE, "figs", "fig_wide_2016_2012_below5_xwide.png"), dpi=110); fig.savefig(os.path.join(HERE, "figs", "fig_wide_2016_2012_below5_xwide.pdf"))
for g in (191, 193, 194, 195, 197, 199): j = int(np.where(MS == g)[0][0]); print("%d GeV | counting: ATLAS 2016 %+.1f, CMS 2016 %+.1f, CMS 2012 total %+.1f | fit: %+.1f, %+.1f, %+.1f" % (g, arr("atlas16_counting")[j], arr("cms16_counting")[j], arr("cms12_counting_below5")[j], arr("atlas16_fit")[j], arr("cms16_fit")[j], arr("cms12_fit_below5")[j]))
