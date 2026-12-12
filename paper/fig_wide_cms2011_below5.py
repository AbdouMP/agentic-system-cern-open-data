"""Wide plots of CMS 2011 (7 TeV) alone, pair momentum below 5 GeV, 141 to 400 GeV (the table starts at 100 GeV). Reading in progress.
Two separate figures, one curve each:
  figs/fig_wide_cms2011_below5_counting.png  - the counting test of the progress table (window of +-2 resolutions, 1 GeV steps)
  figs/fig_wide_cms2011_below5_points.png    - not smoothed: one point per separate 1 GeV bin
Writes also fig_wide_cms2011_below5.csv"""
import os, sys, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_csv_all_unsmoothed as A
from where148 import test
H = A.HERE; INK = "#222222"; COL = "#8e44ad"; a, res, lo = A.S["CMS 2011"]; n = A.N["CMS 2011"]; x = a[a[:, 1] < 5., 0]; MS = np.arange(141., 400.01, 1.)
T = [test(x, res * g, g)[:2] for g in MS]; O = np.array([t[0] for t in T], float); B = np.array([t[1] for t in T]); Z = (O - B) / np.sqrt(B)
o1, b1 = A.job(("CMS 2011", 5.)); k = A.MS >= 141; o1, b1 = o1[k], b1[k]; z1 = A.zscore(o1, b1); j = lambda g: int(g - 141)
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
lab = "CMS 2011 (7 TeV), %d of 4540 files, pair momentum below 5 GeV" % n
for tag, y, oo, bb, kind in (("counting", Z, O, B, "counting test, window of ±2 resolutions"), ("points", z1, o1, b1, "not smoothed, one point = one separate 1 GeV bin")):
    fig, ax = plt.subplots(figsize=(22, 5.2)); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.12, top=0.90)
    ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(272, 284, color="#d62728", alpha=0.08, lw=0)
    if tag == "counting": ax.plot(MS, y, color=COL, lw=2.0, label=lab + ", " + kind)
    else: ax.plot(MS, y, ls="none", marker="o", ms=4.5, color=COL, label=lab + ", " + kind)
    ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right")
    ax.set_title("CMS 2011 alone — %s   |   %s" % (kind, "   ".join("%d GeV: %d / %.1f pairs, %+.1fσ" % (g, oo[j(g)], bb[j(g)], y[j(g)]) for g in (193, 197, 278))), fontsize=12, loc="left")
    ax.set_xlim(140, 400); ax.set_xticks(np.arange(140, 401, 10)); ax.set_xticks(np.arange(140, 401, 1), minor=True); ax.tick_params(length=4, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)")
    fig.savefig(os.path.join(H, "figs", "fig_wide_cms2011_below5_%s.png" % tag), dpi=130); plt.close(fig)
with open(os.path.join(H, "fig_wide_cms2011_below5.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mass (GeV)", "counting test observed (pairs)", "counting test expected (pairs)", "counting test significance (sigma)", "1 GeV bin observed (pairs)", "1 GeV bin expected (pairs)", "1 GeV bin significance (sigma)"])
    for i, g in enumerate(MS): w.writerow([int(g), int(O[i]), round(float(B[i]), 1), round(float(Z[i]), 2), int(o1[i]), round(float(b1[i]), 2), round(float(z1[i]), 2)])
top = sorted([i for i in range(len(MS)) if Z[i] == Z[max(0, i - 8):i + 9].max()], key=lambda i: -Z[i])[:5]; low = sorted([i for i in range(len(MS)) if Z[i] == Z[max(0, i - 8):i + 9].min()], key=lambda i: Z[i])[:3]
print("files", n, "| pairs below 5 GeV, 141-400 GeV:", int(((x >= 141) & (x <= 400)).sum())); print("highest (counting):", ", ".join("%+.1f sigma at %d GeV (%d / %.1f pairs)" % (Z[i], MS[i], O[i], B[i]) for i in top)); print("lowest (counting):", ", ".join("%+.1f sigma at %d GeV (%d / %.1f pairs)" % (Z[i], MS[i], O[i], B[i]) for i in low))
print("rms: counting %.2f, 1 GeV bins %.2f" % (Z.std(), np.nanstd(z1)))
