"""Two more versions of the one-by-one unsmoothed wide plot (same data, colours, size, axes; the step version is kept):
  boxes  - one separate box per 1 GeV bin, with a small gap between boxes   -> figs/fig_wide_unsmoothed_below5_boxes_<sample>.png
  points - one single point per 1 GeV bin, no line between points           -> figs/fig_wide_unsmoothed_below5_points_<sample>.png
Read from fig_wide_unsmoothed_below5.csv."""
import os, csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); INK = "#222222"
R = list(csv.DictReader(open(os.path.join(HERE, "fig_wide_unsmoothed_below5.csv")))); N12 = json.load(open(os.path.join(HERE, "fig_wide_unsmoothed_below5.json")))["cms12_files"]
MS = np.array([float(r["mass (GeV)"]) for r in R]); col = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in R])
PAN = [("ATLAS 2015", "#7a7a7a", "1_atlas2015"), ("ATLAS 2016", "#257de0", "2_atlas2016"), ("CMS 2015", "#b8860b", "3_cms2015"), ("CMS 2016", "#f47230", "4_cms2016"), ("CMS 2012", "#2a9d5c", "5_cms2012"), ("all five samples added", "#5b3fa0", "6_all_added")]
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
j = lambda g: int(np.where(MS == g)[0][0])
for style in ("boxes", "points"):
  for nm, c, tag in PAN:
      O, B, Z = col(nm + " observed (pairs)"), col(nm + " expected (pairs)"), col(nm + " significance (sigma)")
      lab = {"CMS 2012": "CMS 2012 periods B–D (%d of 8011 files)" % N12, "CMS 2016": "CMS 2016 (all runs with the trigger)"}.get(nm, nm)
      fig, ax = plt.subplots(figsize=(22, 5.2)); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.12, top=0.90)
      ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8); ax.axvspan(190, 202, color="#d62728", alpha=0.08, lw=0); ax.axvspan(121, 129, color="#2a9d5c", alpha=0.10, lw=0)
      (ax.bar(MS, np.nan_to_num(Z), width=0.72, color=c, edgecolor=c, lw=0.6, label=lab + ", pair momentum below 5 GeV, one box = one 1 GeV bin") if style == "boxes" else ax.plot(MS, Z, ls="none", marker="o", ms=4.5, color=c, label=lab + ", pair momentum below 5 GeV, one point = one 1 GeV bin")); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("significance (σ)"); ax.legend(frameon=False, fontsize=11, loc="upper right")
      ax.set_title("%s — not smoothed: separate 1 GeV bins, no pair shared between points   |   single bins: %s" % (lab, "   ".join("%d GeV: %d / %.1f pairs, %+.1fσ" % (g, O[j(g)], B[j(g)], Z[j(g)]) for g in (193, 197, 278))), fontsize=12, loc="left")
      ax.set_xlim(110, 400); ax.set_xticks(np.arange(110, 401, 10)); ax.set_xticks(np.arange(110, 401, 1), minor=True); ax.tick_params(length=4, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)")
      f = os.path.join(HERE, "figs", "fig_wide_unsmoothed_below5_%s_%s.png" % (style, tag)); fig.savefig(f, dpi=130); plt.close(fig); print(f)
