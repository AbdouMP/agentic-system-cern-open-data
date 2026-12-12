"""The three ways of cutting, on the same scale, WITHOUT any smoothing: every point is one separate 1 GeV mass bin.
For each part (slice of pair momentum, quarter of 2016, part in angle) and each 1 GeV bin: expected pairs from a local fit to the
bins of that same part lying 4.3% to 15% away on each side (the bin itself and its near neighbours are not used);
z = (observed - expected)/sqrt(expected + fit uncertainty). Combined S of a bin = sum of z over the parts / sqrt(number of parts).
No mass windows, no sliding sums: neighbouring points share no pairs. Each curve is brought to median 0 and scatter 1.
Writes figs/fig_three_ways_unsmoothed.png and three_ways_unsmoothed.csv"""
import os, csv, numpy as np
import parts_registered as P
P.REG = [np.abs(P.M - g) < 0.5 for g in P.G]                      # the region is the single 1 GeV bin
P.XS = [(np.vander(((P.M - g) / (.15 * g))[sb], 3, increasing=True), np.vander(((P.M - g) / (.15 * g))[rg], 3, increasing=True)) for g, sb, rg in zip(P.G, P.SIDE, P.REG)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = P.H; G = P.G; INK = "#222222"; W = [("pair momentum", P.parts, "by slice of pair momentum (16 parts)", "#5b3fa0"), ("time", P.parts_all, "by quarter of 2016, all pair momenta (8 parts)", "#1f6f8b"), ("angle", P.parts_all, "by angle to the beam, all pair momenta (8 parts)", "#d4831f")]; S = {}; N = {}
for way, fn, lab, col in W:
    sets = fn(P.A, way, 105) + fn(P.C, way, 105); Hh = np.array([np.histogram(x, P.E)[0] for x in sets], float); Z, O, B = P.local(Hh); s = np.clip(Z, -8, 8).sum(0) / np.sqrt(Z.shape[0]); S[way] = s; mad = 1.4826 * np.median(abs(s - np.median(s))); N[way] = (s - np.median(s)) / mad
    print("%-14s raw: median %+.2f, scatter %.2f | bins above +3: %s | below -3: %s" % (way, np.median(s), mad, [int(g) for g in G[N[way] > 3]], [int(g) for g in G[N[way] < -3]]))
c = lambda a, b: float(np.corrcoef(N[a], N[b])[0, 1]); print("agreement | pair momentum vs time %+.2f | pair momentum vs angle %+.2f | time vs angle %+.2f" % (c("pair momentum", "time"), c("pair momentum", "angle"), c("time", "angle")))
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, ax = plt.subplots(figsize=(28, 7.4)); fig.subplots_adjust(left=0.035, right=0.99, bottom=0.10, top=0.88); ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
for (way, fn, lab, col), dx in zip(W, (-0.18, 0, 0.18)): ax.plot(G + dx, N[way], ls="-", lw=0.8, marker="o", ms=4.5, color=col, label=lab)
for lo, hi, col in ((121.5, 128.5, "#2a9d5c"), (191.5, 201.5, "#d62728"), (274.5, 283.5, "#d62728")): ax.axvspan(lo, hi, color=col, alpha=0.09, lw=0)
ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("combined significance of the bin, same scale for all three"); ax.set_xlim(123, 386); ax.set_xticks(np.arange(130, 386, 10)); ax.set_xticks(np.arange(124, 386, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
ax.set_title("The three ways of cutting, same scale, NOT smoothed: one point = one separate 1 GeV bin, points linked — agreement: pair momentum vs time %+.2f, vs angle %+.2f, time vs angle %+.2f" % (c("pair momentum", "time"), c("pair momentum", "angle"), c("time", "angle")), fontsize=13, loc="left")
fig.savefig(os.path.join(H, "figs", "fig_three_ways_unsmoothed.png"), dpi=110)
with open(os.path.join(H, "three_ways_unsmoothed.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mass (GeV)"] + ["%s: combined significance of the 1 GeV bin, same scale (sigma)" % lab for _, _, lab, _ in W]); [w.writerow([int(g)] + [round(float(N[way][i]), 2) for way, _, _, _ in W]) for i, g in enumerate(G)]
for lo, hi, lab in ((122, 128, "Higgs boson 122-128"), (192, 201, "192-201"), (275, 283, "275-283"), (183, 188, "183-188"), (315, 325, "315-325")):
    k = (G >= lo) & (G <= hi); print("%-20s bins above zero and mean per bin: " % lab + " | ".join("%s %d of %d, %+.2f" % (way, (N[way][k] > 0).sum(), k.sum(), N[way][k].mean()) for way in N))
