"""Raw maps with the colour WINDOW and LEVEL adjusted, as on a medical image: the level follows each row's own falling count and
the window is narrow, so that a small plateau such as the Higgs boson becomes visible, and anything that behaves the same way.
Colour = observed pairs in the 1 GeV bin divided by the local level of that row, in percent above or below the level.
The local level of a bin is taken from the same row 4.3% to 15% away on each side (the bin and its near neighbours are not used).
This is a ratio of raw counts, not a significance, and nothing is smoothed: one cell = one separate 1 GeV bin.
Window: +-12% for the maps with all pair momenta (about 1000 pairs per bin at 125 GeV), +-40% for the slices of pair momentum.
Then a list of every place that behaves like the Higgs boson: 6 neighbouring bins in which nearly all rows are above their level.
Writes figs/fig_parts_map_window_<way>.png and parts_window_level.json"""
import os, json, numpy as np
import parts_registered as P
P.G = np.arange(116., 385.01, 1.); P.REG = [np.abs(P.M - g) < 0.5 for g in P.G]; P.SIDE = [((P.M / g - 1 < -.043) & (P.M / g - 1 > -.15)) | ((P.M / g - 1 > .043) & (P.M / g - 1 < .15)) for g in P.G]
P.XS = [(np.vander(((P.M - g) / (.15 * g))[sb], 3, increasing=True), np.vander(((P.M - g) / (.15 * g))[rg], 3, increasing=True)) for g, sb, rg in zip(P.G, P.SIDE, P.REG)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = P.H; G = P.G; INK = "#222222"; J = {}
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
for way, tag, fn, note, win in (("angle", "3_angle_all", P.parts_all, "angle to the beam, all pair momenta", 12), ("time", "2_time_all", P.parts_all, "quarters of 2016, all pair momenta", 12), ("pair momentum", "1_pair_momentum", P.parts, "slices of pair momentum (GeV)", 40)):
    sets = fn(P.A, way, 105) + fn(P.C, way, 105); Hh = np.array([np.histogram(x, P.E)[0] for x in sets], float); Z, O, B = P.local(Hh); Rt = 100 * (O / np.maximum(B, .05) - 1); n2 = O.shape[0]; n = n2 // 2; names = ["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]]
    fig, ax = plt.subplots(figsize=(30, 2.6 + 0.6 * n2)); fig.subplots_adjust(left=0.10, right=1.02, bottom=0.13, top=0.86)
    im = ax.imshow(Rt, aspect="auto", cmap="nipy_spectral", vmin=-win, vmax=win, extent=[G[0] - .5, G[-1] + .5, n2, 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3)
    ax.set_yticks(np.arange(n2) + .5); ax.set_yticklabels(names); ax.set_xticks(np.arange(120, 386, 10)); ax.set_xticks(np.arange(116, 386, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
    for g, lab in ((125, "Higgs boson"), (195, "195"), (279, "279"), (320, "320")): ax.annotate(lab, xy=(g, 0), xytext=(g, -0.4 * n / 4 - 0.2), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-win, -win // 2, 0, win // 2, win]); cb.set_label("observed pairs relative to the row's local level (%)")
    fig.suptitle("Window and level adjusted: observed pairs of each 1 GeV bin against the local level of its own row, window ±%d%% — %s (not a significance, not smoothed)" % (win, note), fontsize=13, x=0.10, ha="left", y=0.97); fig.savefig(os.path.join(H, "figs", "fig_parts_map_window_%s.png" % tag), dpi=110); plt.close(fig)
    # places that behave like the Higgs boson: 6 neighbouring bins, counted over all rows
    W = 6; so = np.lib.stride_tricks.sliding_window_view(O, W, axis=1).sum(2); sb = np.lib.stride_tricks.sliding_window_view(B, W, axis=1).sum(2); up = (so > sb).sum(0); pct = 100 * (so.sum(0) / sb.sum(0) - 1); cells = np.lib.stride_tricks.sliding_window_view(O > B, W, axis=1).sum((0, 2)); g0 = G[:len(up)]
    order = np.argsort(-(cells + 0.01 * pct)); tops = []
    for i in order:
        if all(abs(g0[i] - g0[j]) >= W for j in tops): tops.append(i)
        if len(tops) == 7: break
    lows = []
    for i in np.argsort(cells + 0.01 * pct):
        if all(abs(g0[i] - g0[j]) >= W for j in lows): lows.append(i)
        if len(lows) == 3: break
    print("\n== %s | cells = single 1 GeV bins of single rows; pure noise gives about half above their level" % note)
    f = lambda i: "%3d-%3d GeV: %2d of %d rows above their level over the 6 bins, %2d of %d cells above, all rows together %+5.1f%% (%d observed / %.0f level)" % (g0[i], g0[i] + W - 1, up[i], n2, cells[i], n2 * W, pct[i], so[:, i].sum(), sb[:, i].sum())
    for i in tops: print("   high  " + f(i))
    for i in lows: print("   low   " + f(i))
    for g in (122, 192, 195, 276): i = int(np.where(g0 == g)[0][0]); print("   at    " + f(i))
    J[way] = dict(high=[dict(from_GeV=int(g0[i]), to_GeV=int(g0[i] + W - 1), rows_above=int(up[i]), rows=n2, cells_above=int(cells[i]), cells=n2 * W, percent=round(float(pct[i]), 1)) for i in tops], low=[dict(from_GeV=int(g0[i]), to_GeV=int(g0[i] + W - 1), rows_above=int(up[i]), cells_above=int(cells[i]), percent=round(float(pct[i]), 1)) for i in lows])
json.dump(J, open(os.path.join(H, "parts_window_level.json"), "w"), indent=1)
