"""Shape agreement of the two 2016 samples: ATLAS 2016 (pair momentum below 3 GeV) and CMS 2016 (3-5 GeV) scan curves overlaid,
for the counting test and for the likelihood fit, and their correlation against a shift in mass. Uses scan_methods.json. New file."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(os.path.join(HERE, "scan_methods.json"))); M = np.array(d["mass"]); INK = "#222222"; A_COL, C_COL = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white", "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 3, figsize=(14.0, 4.5)); fig.subplots_adjust(left=0.06, right=0.985, bottom=0.15, top=0.86, wspace=0.26); out = {}
for i, (meth, lab) in enumerate((("counting", "counting test"), ("fit", "likelihood fit"))):
    a = np.array([np.nan if v is None else v for v in d["ATLAS 2016"][meth]]); c = np.array([np.nan if v is None else v for v in d["CMS 2016"][meth]]); ok = ~np.isnan(a) & ~np.isnan(c); r0 = np.corrcoef(a[ok], c[ok])[0, 1]
    ax = axs[i]; ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
    ax.plot(M[ok], a[ok], color=A_COL, lw=2.1, label="ATLAS 2016, below 3 GeV"); ax.plot(M[ok], c[ok], color=C_COL, lw=2.1, label="CMS 2016, 3–5 GeV")
    ax.set_xlim(176, 227); ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.xaxis.set_major_locator(MaxNLocator(4)); ax.set_xlabel("two-photon mass (GeV)"); ax.set_ylabel("significance (σ)")
    ax.set_title("%s: correlation r = %+.2f" % (lab, r0), fontsize=11, loc="left"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); idx = np.where(ok)[0]; res = []
    for s in range(-25, 26):
        j = idx + s; k = (j >= 0) & (j < len(M)); k &= ~np.isnan(a[np.clip(j, 0, len(M) - 1)])
        if k.sum() > 25: res.append((s, float(np.corrcoef(a[j[k]], c[idx[k]])[0, 1])))
    out[meth] = dict(r=round(float(r0), 3), by_shift=res); axs[2].plot([s for s, _ in res], [r for _, r in res], color=INK, lw=2.0, ls="-" if meth == "fit" else "--", label=lab)
axs[2].axhline(0, color=INK, lw=0.8); axs[2].axvline(0, color="#d62728", lw=1.0, ls=":"); axs[2].set_ylim(-1, 1); axs[2].set_yticks([-1, 0, 1]); axs[2].xaxis.set_major_locator(MaxNLocator(5))
axs[2].set_xlabel("shift of CMS against ATLAS (GeV)"); axs[2].set_ylabel("correlation r"); axs[2].set_title("agreement only when the masses are aligned", fontsize=11, loc="left"); axs[2].legend(frameon=False, fontsize=9.5, loc="upper left")
for ax in axs: ax.set_box_aspect(0.72); ax.tick_params(length=4, width=1.0)
fig.savefig(os.path.join(HERE, "figs", "fig_shape_2016.png"), dpi=200); fig.savefig(os.path.join(HERE, "figs", "fig_shape_2016.pdf")); json.dump(out, open(os.path.join(HERE, "fig_shape_2016.json"), "w"))
