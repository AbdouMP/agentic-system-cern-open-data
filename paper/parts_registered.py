"""The slices put on a common footing ("registered"): every part (0-3, 3-5, 5-10 GeV ... and the parts by time and by angle) gets
its OWN LOCAL background at every mass, so that slow swings of a single smooth curve cannot colour whole bands of the map.
For each part and each mass m: region = bins within +-2.6% of m; background = Poisson fit of exp(a + b x + c x^2) to the bins of
that same part in the two side regions, from 4.3% to 15% away on each side, evaluated in the region. z = (observed - expected) /
sqrt(expected + uncertainty of the fitted expectation).
After this, a part can only be red where it has a NARROW excess over its own neighbours; the parts are then directly comparable.
Masses 124-385 GeV (the Higgs boson included). ATLAS 2016 and CMS 2016.
Look-elsewhere: 200 simulated noise-only data sets per way of cutting, processed identically.
Writes figs/fig_parts_registered_<way>.png, parts_registered.json and parts_registered.csv"""
import os, sys, json, csv, numpy as np
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(H, "search_steady_growth.py")).read(); exec(src[:src.index("J = {}; rows = []")].replace("__file__", "os.path.join(H, 'search_steady_growth.py')"))
def parts_all(t, way, lo):
    k = t["mass"] >= lo; x = t["run"] if way == "time" else t["cos"]; e = list(np.quantile(x[k], [0, .25, .5, .75])) + [1e12]; return [t["mass"][k & (x >= a) & (x < b)] for a, b in zip(e[:-1], e[1:])]
E = np.arange(104.5, 405.6, 1.); M = .5 * (E[1:] + E[:-1]); G = np.arange(124., 385.01, 1.)
REG = [np.abs(M - g) <= max(.026 * g, 3.) for g in G]; SIDE = [((M / g - 1 < -.043) & (M / g - 1 > -.15)) | ((M / g - 1 > .043) & (M / g - 1 < .15)) for g in G]
XS = []
for g, sb, rg in zip(G, SIDE, REG): u = (M - g) / (.15 * g); XS.append((np.vander(u[sb], 3, increasing=True), np.vander(u[rg], 3, increasing=True)))
def local(Hh):
    """Hh: parts x bins -> z (parts x masses), observed and expected in the regions"""
    Z = np.zeros((Hh.shape[0], len(G))); O = np.zeros_like(Z); B = np.zeros_like(Z)
    for j, (sb, rg, (Xs, Xr)) in enumerate(zip(SIDE, REG, XS)):
        y = Hh[:, sb]; o = Hh[:, rg].sum(1); res = []
        for npar in (2, 3):                                      # straight line in the logarithm, and a curved one
            xs, xr = Xs[:, :npar], Xr[:, :npar]; p = np.zeros((Hh.shape[0], npar)); p[:, 0] = np.log(np.maximum(y.mean(1), 1e-3))
            for _ in range(30):
                mu = np.exp(np.clip(p @ xs.T, -30, 30)); Am = np.einsum("ni,ij,ik->njk", mu, xs, xs) + 1e-6 * np.eye(npar); d = np.linalg.solve(Am, ((y - mu) @ xs)[..., None])[..., 0]; p += np.clip(d, -1, 1)
                if abs(d).max() < 1e-8: break
            mr = np.exp(np.clip(p @ xr.T, -30, 30)); gr = mr @ xr; res.append((mr.sum(1), np.einsum("ni,nij,nj->n", gr, np.linalg.inv(Am), gr)))
        few = y.sum(1) < 80                                      # too few pairs in the side regions for a curved fit: use the straight one
        b = np.where(few, res[0][0], res[1][0]); vb = np.where(few, res[0][1], res[1][1]); flat = y.sum(1) * rg.sum() / sb.sum()   # plain scaling of the side regions, as a guard
        bad = ~np.isfinite(b) | (b > 5 * flat + 1) | (b < flat / 5 - 1) | ~np.isfinite(vb); b = np.where(bad, np.maximum(flat, .05), b); vb = np.where(bad, np.maximum(flat, .05) ** 2 / np.maximum(y.sum(1), 1), vb)
        Z[:, j] = (o - b) / np.sqrt(np.maximum(b + vb, .05)); O[:, j] = o; B[:, j] = b
    return Z, O, B
U = (np.log(M) - np.log(M).mean()) / np.log(M).std(); XG = np.vander(U, 6, increasing=True)
def smooth(Hh):
    p = np.zeros((Hh.shape[0], 6)); p[:, 0] = np.log(np.maximum(Hh.mean(1), 1e-3))
    for _ in range(80):
        mu = np.exp(np.clip(p @ XG.T, -30, 30)); Am = np.einsum("ni,ij,ik->njk", mu, XG, XG) + 1e-9 * np.eye(6); d = np.linalg.solve(Am, ((Hh - mu) @ XG)[..., None])[..., 0]; p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return np.exp(p @ XG.T)
def toy(t):
    seed, T = t; r = np.random.default_rng(seed); Z = local(r.poisson(T).astype(float))[0]; S = Z.sum(0) / np.sqrt(Z.shape[0]); return float(S.max()), float(S.min())
if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK = "#222222"; LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"}); J = {}; rows = []
    for way, tag, fn, note in (("pair momentum", "1_pair_momentum", parts, "slices of pair momentum"), ("time", "2_time_all", parts_all, "quarters of 2016, all pair momenta"), ("angle", "3_angle_all", parts_all, "angle to the beam, all pair momenta")):
        sets = fn(A, way, 105) + fn(C, way, 105); Hh = np.array([np.histogram(x, E)[0] for x in sets], float); Z, O, B = local(Hh); n = Z.shape[0] // 2; S = Z.sum(0) / np.sqrt(2 * n); npos = (Z > 0).sum(0)
        with Pool(6) as pool: TT = np.array(pool.map(toy, [(1000 + i, smooth(Hh)) for i in range(200)]))
        tops = []
        for i in np.argsort(-S):
            if all(abs(G[i] - G[j]) > 12 for j in tops): tops.append(i)
            if len(tops) == 6: break
        print("\n== %s, each part with its own local background | pure noise: typical highest S %+.1f, typical lowest %+.1f | scatter of S over all masses %.2f" % (note, np.median(TT[:, 0]), np.median(TT[:, 1]), S.std()))
        J[way] = dict(noise_median_highest=round(float(np.median(TT[:, 0])), 2), top=[], at={})
        for i in tops:
            d = dict(mass_GeV=int(G[i]), S=round(float(S[i]), 2), parts_above_zero=int(npos[i]), parts=2 * n, ATLAS_z=[round(float(v), 1) for v in Z[:n, i]], CMS_z=[round(float(v), 1) for v in Z[n:, i]], noise_somewhere_fraction=round(float((TT[:, 0] >= S[i]).mean()), 3)); J[way]["top"].append(d)
            print("   %3d GeV: S = %+.1f | %2d of %d parts above zero | ATLAS %s | CMS %s | noise gives this somewhere in %.0f%%" % (d["mass_GeV"], d["S"], d["parts_above_zero"], 2 * n, " ".join("%+.1f" % v for v in d["ATLAS_z"]), " ".join("%+.1f" % v for v in d["CMS_z"]), 100 * d["noise_somewhere_fraction"]))
        for g in (125, 195, 279, 320):
            i = int(np.where(G == g)[0][0]); J[way]["at"][g] = dict(S=round(float(S[i]), 2), parts_above_zero=int(npos[i]), ATLAS_z=[round(float(v), 1) for v in Z[:n, i]], CMS_z=[round(float(v), 1) for v in Z[n:, i]])
            print("   at %d GeV: S = %+.1f, %2d of %d above zero | ATLAS %s | CMS %s" % (g, S[i], npos[i], 2 * n, " ".join("%+.1f" % v for v in Z[:n, i]), " ".join("%+.1f" % v for v in Z[n:, i])))
        print("   lowest: %+.1f at %d GeV" % (S.min(), G[S.argmin()]))
        for i, g in enumerate(G): rows.append([way, int(g), round(float(S[i]), 2), int(npos[i]), 2 * n] + [round(float(v), 2) for v in Z[:, i]])
        fig, ax = plt.subplots(figsize=(26, 2.6 + 0.55 * 2 * n)); fig.subplots_adjust(left=0.12, right=1.02, bottom=0.14, top=0.80)
        im = ax.imshow(Z, aspect="auto", cmap="jet", vmin=-3, vmax=3, extent=[G[0] - .5, G[-1] + .5, 2 * n, 0], interpolation="nearest"); ax.axhline(n, color="white", lw=3)
        ax.set_yticks(np.arange(2 * n) + .5); ax.set_yticklabels(["ATLAS  " + l for l in LAB[way]] + ["CMS  " + l for l in LAB[way]]); ax.set_xticks(np.arange(130, 386, 10)); ax.set_xticks(np.arange(124, 386, 1), minor=True); ax.set_xlabel("two-photon mass (GeV)")
        for g, lab in ((125, "Higgs boson"), (195, "195"), (279, "279"), (320, "320")):
            i = int(np.where(G == g)[0][0]); ax.annotate("%s\nS = %+.1fσ, %d of %d" % (lab, S[i], npos[i], 2 * n), xy=(g, 0), xytext=(g, -0.55 * n / 4 - 0.3), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
        cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, 0, 3]); cb.set_label("significance of the part (σ)")
        fig.suptitle("Registered: every part against its OWN local background — %s" % note, fontsize=13, x=0.12, ha="left", y=0.97); fig.savefig(os.path.join(H, "figs", "fig_parts_registered_%s.png" % tag), dpi=110); plt.close(fig)
    json.dump(J, open(os.path.join(H, "parts_registered.json"), "w"), indent=1)
    with open(os.path.join(H, "parts_registered.csv"), "w", newline="") as f: w = csv.writer(f); w.writerow(["way of cutting", "mass (GeV)", "combined significance S (sigma)", "parts above zero", "parts in total", "z of each part (ATLAS parts first, then CMS; sigma) ..."]); w.writerows(rows)
