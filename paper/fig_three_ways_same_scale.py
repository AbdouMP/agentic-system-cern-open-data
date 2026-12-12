"""The three ways of cutting the data put on the SAME scale and drawn together, to see whether they show the same pattern:
by slice of pair momentum, by quarter of 2016 (all pair momenta), by angle to the beam (all pair momenta).
For each way, the combined significance S(m) of all its parts (every part against its own local background, parts_registered.csv).
Each curve is brought to the same level and the same spread (its median is subtracted and it is divided by its own scatter), so the
three can be compared value for value. One plot. Writes figs/fig_three_ways_same_scale.png"""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.reader(open(os.path.join(H, "parts_registered.csv"))))[1:]; INK = "#222222"
W = [("pair momentum", "by slice of pair momentum (16 parts)", "#5b3fa0"), ("time", "by quarter of 2016, all pair momenta (8 parts)", "#1f6f8b"), ("angle", "by angle to the beam, all pair momenta (8 parts)", "#d4831f")]; S = {}
for way, _, _ in W: rr = [r for r in R if r[0] == way]; G = np.array([float(r[1]) for r in rr]); S[way] = np.clip(np.array([float(r[2]) for r in rr]), -8, 8)
N = {}
for way in S: s = S[way]; mad = 1.4826 * np.median(abs(s - np.median(s))); N[way] = (s - np.median(s)) / mad; print("%-14s median %+.2f, scatter %.2f -> brought to median 0, scatter 1" % (way, np.median(s), mad))
c = lambda a, b: float(np.corrcoef(N[a], N[b])[0, 1]); print("agreement (correlation) | pair momentum vs time: %+.2f | pair momentum vs angle: %+.2f | time vs angle: %+.2f" % (c("pair momentum", "time"), c("pair momentum", "angle"), c("time", "angle")))
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, ax = plt.subplots(figsize=(26, 7)); fig.subplots_adjust(left=0.04, right=0.99, bottom=0.11, top=0.88); ax.axhspan(-1, 1, color="#8a8a8a", alpha=0.18, lw=0); ax.axhline(0, color=INK, lw=0.8)
for way, lab, col in W: ax.plot(G, N[way], color=col, lw=2.0, label=lab)
for g, lab in ((124, "Higgs boson"), (195, "195 GeV"), (279, "279 GeV"), (320, "320 GeV")):
    i = int(np.where(G == g)[0][0]); v = [N[w][i] for w in S]; top = max(v) if np.mean(v) > 0 else min(v); ax.annotate("%s\n%s" % (lab, " / ".join("%+.1f" % x for x in v)), xy=(g, top), xytext=(g, top + (1.4 if top > 0 else -1.6)), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
ax.set_ylim(-5, 7); ax.set_yticks([-3, 0, 3, 6]); ax.set_ylabel("combined significance, same scale for all three"); ax.set_xlim(123, 386); ax.set_xticks(np.arange(130, 386, 10)); ax.set_xticks(np.arange(124, 386, 1), minor=True); ax.tick_params(length=5, width=1.0); ax.tick_params(which="minor", length=2.5, width=0.8); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="upper right")
ax.set_title("The three ways of cutting the same data, on one scale — agreement between them: pair momentum vs time %+.2f, pair momentum vs angle %+.2f, time vs angle %+.2f   (numbers at the marks: pair momentum / time / angle)" % (c("pair momentum", "time"), c("pair momentum", "angle"), c("time", "angle")), fontsize=13, loc="left")
fig.savefig(os.path.join(H, "figs", "fig_three_ways_same_scale.png"), dpi=110)
for g in (124, 146, 195, 234, 279, 293, 320, 343): i = int(np.where(G == g)[0][0]); print("%d GeV: pair momentum %+.1f | time %+.1f | angle %+.1f" % (g, N["pair momentum"][i], N["time"][i], N["angle"][i]))
