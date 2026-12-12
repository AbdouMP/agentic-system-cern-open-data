"""Search over all masses for an excess that behaves like a real particle when the data are accumulated: it should be there in
EVERY independent part of the data, so that it only grows as parts are added (as the Higgs boson does), never shrinks.
ATLAS 2016 and CMS 2016, final selection, separate 1 GeV bins, one smooth background curve per part and per experiment.
Three physically meaningful ways of cutting the data into independent parts:
  (1) pair momentum: 8 slices (0-3, 3-5, 5-10, 10-20, 20-30, 30-50, 50-100, above 100 GeV)      - how hard the pair recoils
  (2) time: the 2016 data in 4 consecutive quarters of each experiment (by run number)             - a real signal grows with data
  (3) angle to the beam |cos theta*|: 4 equal parts                                                - where the photons go
For every mass (window of +-2.6%) and every part: z = (observed - expected)/sqrt(expected). Per way of cutting:
  'parts above zero' out of all parts of both experiments, and the combined significance S = sum(z)/sqrt(number of parts).
A particle gives nearly all parts above zero and a large S; a fluctuation gives a large z in one or two parts only.
Look-elsewhere: 600 simulated noise-only data sets per way of cutting, refitted the same way (highest S anywhere).
The Higgs boson (ATLAS only, 110-400 GeV fit) is given as the reference. Writes search_steady_growth.json/.csv"""
import os, glob, json, csv, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto"); rng = np.random.default_rng(41)
def load(d, need):
    R = {k: [] for k in need}
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if all(k in c for k in need):
            for k in need: R[k].append(r[:, c[k]].astype(float))
    return {k: np.concatenate(v) for k, v in R.items()}
A = load("atlas_gamgam", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run"]); m = A["mass"]; s = (A["pt1"] > .35 * m) & (A["pt2"] > .25 * m) & (A["pt1"] > 25) & (A["pt2"] > 25) & (A["run"] >= 290000) & (m > 105) & (m < 405); A = {k: v[s] for k, v in A.items()}
C = load("cms_gamgam2", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "trig"]); m = C["mass"]; s = (C["trig"] != 0) & (C["pt1"] > m / 3) & (C["pt2"] > m / 4) & (m > 105) & (m < 405); C = {k: v[s] for k, v in C.items()}
for t in (A, C): t["cos"] = np.abs(np.tanh(.5 * (t["eta1"] - t["eta2"])))
def fitter(M):
    U = (np.log(M) - np.log(M).mean()) / np.log(M).std(); X = np.vander(U, 5, increasing=True)
    def fit(h):
        h = np.atleast_2d(h); p = np.zeros((h.shape[0], 5)); p[:, 0] = np.log(np.maximum(h.mean(1), 1e-3))
        for _ in range(80):
            mu = np.exp(np.clip(p @ X.T, -30, 30)); Am = np.einsum("ni,ij,ik->njk", mu, X, X) + 1e-9 * np.eye(5); d = np.linalg.solve(Am, ((h - mu) @ X)[..., None])[..., 0]; p += np.clip(d, -1, 1)
            if abs(d).max() < 1e-9: break
        return np.exp(p @ X.T)
    return fit
def windows(M, G): return np.array([(np.abs(M - g) <= max(.026 * g, 3.)).astype(float) for g in G])
def parts(t, way, lo):
    k = t["mass"] >= lo
    if way == "pair momentum": e = [0, 3, 5, 10, 20, 30, 50, 100, 1e9]; x = t["ptpair"]
    elif way == "time": x = t["run"]; e = list(np.quantile(x[k & (t["ptpair"] < 10)], [0, .25, .5, .75])) + [1e12]; k = k & (t["ptpair"] < 10)
    else: x = t["cos"]; e = list(np.quantile(x[k & (t["ptpair"] < 10)], [0, .25, .5, .75])) + [2.]; k = k & (t["ptpair"] < 10)
    return [t["mass"][k & (x >= a) & (x < b)] for a, b in zip(e[:-1], e[1:])]
def scan(sets, lo, hi, ntoy):
    E = np.arange(lo - .5, hi + .6, 1.); M = .5 * (E[1:] + E[:-1]); G = np.arange(lo + 5, hi - 4.9, 1.); W = windows(M, G); fit = fitter(M)
    Hh = np.array([np.histogram(x, E)[0] for x in sets], float); B = fit(Hh); Z = ((Hh - B) @ W.T) / np.sqrt(B @ W.T); S = Z.sum(0) / np.sqrt(len(sets)); npos = (Z > 0).sum(0); Smax = []
    for _ in range(ntoy): T = rng.poisson(B).astype(float); Bt = fit(T); Zt = ((T - Bt) @ W.T) / np.sqrt(Bt @ W.T); Smax.append((Zt.sum(0) / np.sqrt(len(sets))).max())
    return G, Z, S, npos, np.array(Smax), Hh @ W.T, B @ W.T
J = {}; rows = []
for way, note in (("pair momentum", "all pair momenta, 8 slices per experiment"), ("time", "pair momentum below 10 GeV, 4 quarters of 2016 per experiment"), ("angle", "pair momentum below 10 GeV, 4 parts in |cos θ*| per experiment")):
    sets = parts(A, way, 135) + parts(C, way, 135); n = len(sets); G, Z, S, npos, Smax, O, Bw = scan(sets, 135, 400, 600); tops = []
    for i in np.argsort(-S):
        if all(abs(G[i] - G[j]) > 12 for j in tops): tops.append(i)
        if len(tops) == 6: break
    print("\n== parts by %s (%s): %d independent parts in total | pure noise: typical highest S anywhere %+.1f" % (way, note, n, np.median(Smax)))
    J[way] = dict(parts=n, noise_median_highest=round(float(np.median(Smax)), 2), top=[], at={})
    for i in tops:
        d = dict(mass_GeV=int(G[i]), S=round(float(S[i]), 2), parts_above_zero=int(npos[i]), ATLAS_z=[round(float(v), 1) for v in Z[:n // 2, i]], CMS_z=[round(float(v), 1) for v in Z[n // 2:, i]], noise_somewhere_fraction=round(float((Smax >= S[i]).mean()), 3)); J[way]["top"].append(d)
        print("   %3d GeV: S = %+.1f | %2d of %d parts above zero | ATLAS %s | CMS %s | noise gives this S somewhere in %.0f%%" % (d["mass_GeV"], d["S"], d["parts_above_zero"], n, " ".join("%+.1f" % v for v in d["ATLAS_z"]), " ".join("%+.1f" % v for v in d["CMS_z"]), 100 * d["noise_somewhere_fraction"]))
    for g in (195, 279, 186):
        i = int(np.where(G == g)[0][0]); rank = int((S >= S[i]).sum()); J[way]["at"][g] = dict(S=round(float(S[i]), 2), parts_above_zero=int(npos[i]), ATLAS_z=[round(float(v), 1) for v in Z[:n // 2, i]], CMS_z=[round(float(v), 1) for v in Z[n // 2:, i]])
        print("   at %d GeV: S = %+.1f, %2d of %d parts above zero | ATLAS %s | CMS %s" % (g, S[i], npos[i], n, " ".join("%+.1f" % v for v in Z[:n // 2, i]), " ".join("%+.1f" % v for v in Z[n // 2:, i])))
    for i, g in enumerate(G): rows.append([way, int(g), round(float(S[i]), 2), int(npos[i]), n] + [round(float(v), 2) for v in Z[:, i]])
    # the Higgs boson as reference, ATLAS only, fit from 110 GeV
    setsA = parts(A, way, 110); Gh, Zh, Sh, nh, _, _, _ = scan(setsA, 110, 400, 0); i = int(np.where(Gh == 125)[0][0]); J[way]["higgs_ATLAS"] = dict(S=round(float(Sh[i]), 2), parts_above_zero=int(nh[i]), parts=len(setsA), z=[round(float(v), 1) for v in Zh[:, i]])
    print("   reference, Higgs boson at 125 GeV, ATLAS only: S = %+.1f, %d of %d parts above zero | %s" % (Sh[i], nh[i], len(setsA), " ".join("%+.1f" % v for v in Zh[:, i])))
json.dump(J, open(os.path.join(H, "search_steady_growth.json"), "w"), indent=1)
with open(os.path.join(H, "search_steady_growth.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["way of cutting", "mass (GeV)", "combined significance S (sigma)", "parts above zero", "parts in total", "z of each part (ATLAS parts first, then CMS; sigma) ..."]); w.writerows(rows)
