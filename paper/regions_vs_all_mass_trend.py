"""Version comparing each region with the smooth trend of the property over ALL masses, not with its neighbours. Based on:
Is the 195 GeV region (or the 278 GeV region) different from other mass regions in the properties of its pairs?
The comparison of excess_events_vs_neighbours, repeated for 27 regions from 125 to 385 GeV (the Higgs boson region included),
ATLAS 2016 and CMS 2016, final selection, pair momentum below 5 GeV. Region: centre +-2.6%; neighbours: from 4.3% to 15% away on
each side, the two sides weighted equally. Tables that cover the whole mass range: atlas_gamgam, cms_gamgam2, cms16_wide.
For each property and region: (value in region - value in neighbours) in sigma. Writes regions_scan_properties.json/.csv"""
import os, glob, json, csv, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto")
def load(d, need):
    R = {k: [] for k in need}
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if not all(k in c for k in need): continue
        for k in need: R[k].append(r[:, c[k]].astype(float))
    return {k: np.concatenate(v) for k, v in R.items()}
def cut(t, s): return {k: v[s] for k, v in t.items()}
A = load("atlas_gamgam", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run"]); m = A["mass"]; A = cut(A, (A["ptpair"] < 5) & (A["pt1"] > .35 * m) & (A["pt2"] > .25 * m) & (A["pt1"] > 25) & (A["pt2"] > 25) & (A["run"] >= 290000))
C = load("cms_gamgam2", ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "trig", "r9min", "met", "dphi", "njet30", "npv", "isomax"]); m = C["mass"]; C = cut(C, (C["ptpair"] < 5) & (C["trig"] != 0) & (C["pt1"] > m / 3) & (C["pt2"] > m / 4))
T = load("cms16_wide", ["mass", "pt1", "pt2", "ptpair", "trig", "pix1", "pix2", "veto1", "veto2"]); m = T["mass"]; T = cut(T, (T["ptpair"] < 5) & (T["trig"] != 0) & (T["pt1"] > m / 3) & (T["pt2"] > m / 4))
print("pairs: ATLAS %d, CMS %d, CMS photon-type table %d (mass %.0f-%.0f GeV)" % (len(A["mass"]), len(C["mass"]), len(T["mass"]), T["mass"].min(), T["mass"].max()))
def P(t, kind):
    d = {}
    if kind != "T":
        d["cos θ*"] = np.abs(np.tanh(.5 * (t["eta1"] - t["eta2"]))); d["both central"] = ((np.abs(t["eta1"]) < 1.4) & (np.abs(t["eta2"]) < 1.4)).astype(float); d["pair rapidity"] = np.abs(.5 * (t["eta1"] + t["eta2"])); d["pair momentum"] = t["ptpair"]
    if kind == "C": d["acoplanarity"] = 1 - np.abs(t["dphi"]) / np.pi; d["R9 (clean photon)"] = t["r9min"]; d["isolation (larger)"] = t["isomax"]; d["pile-up"] = t["npv"]; d["jets"] = t["njet30"]; d["missing momentum"] = t["met"]
    if kind == "T": d["electron-like share (track seed)"] = ((t["pix1"] > 0) | (t["pix2"] > 0)).astype(float)
    return d
def val(x, m, c):
    R = x[abs(m - c) < min(.026 * c, 5.)]; R = R[np.isfinite(R)]
    return (float(R.mean()), float(R.std() / np.sqrt(len(R))), len(R)) if len(R) >= 15 else (np.nan, np.nan, len(R))
CEN = [125, 135, 145, 155, 165, 175, 185, 195, 205, 215, 225, 235, 245, 255, 265, 278, 295, 305, 315, 325, 335, 345, 355, 365, 375, 385]; LC = np.log(np.array(CEN, float)); LC = (LC - LC.mean()) / LC.std()
SETS = [("ATLAS 2016", A, P(A, "A")), ("CMS 2016", C, P(C, "C")), ("CMS 2016", T, P(T, "T"))]; cols = [(nm, lab, t, x) for nm, t, pp in SETS for lab, x in pp.items()]
OUT = {}; print("\nEach region compared with the smooth trend of that property over ALL masses 125-385 GeV (not with its neighbours)")
print("%-11s %-34s | %-28s | %-28s | %-28s | most extreme region" % ("", "property", "125 GeV (Higgs boson)", "195 GeV", "278 GeV"))
ZZ = []
for nm, lab, t, x in cols:
    V = np.array([val(x, t["mass"], c)[:2] for c in CEN]); ok = np.isfinite(V[:, 0]) & (V[:, 1] > 0); Xd = np.vander(LC, 3, increasing=True); w = 1 / V[ok, 1] ** 2
    p = np.linalg.solve(Xd[ok].T @ (w[:, None] * Xd[ok]), Xd[ok].T @ (w * V[ok, 0])); tr = Xd @ p; pull = (V[:, 0] - tr) / V[:, 1]; ZZ.append(pull); OUT["%s: %s" % (nm, lab)] = dict(value=V[:, 0].tolist(), error=V[:, 1].tolist(), trend=tr.tolist(), sigma=pull.tolist())
    rk = lambda c: int((abs(pull[ok]) >= abs(pull[CEN.index(c)])).sum()); f = lambda c: "%.3f vs %.3f, %+.1fσ (rank %d)" % (V[CEN.index(c), 0], tr[CEN.index(c)], pull[CEN.index(c)], rk(c)) if ok[CEN.index(c)] else "too few pairs"
    ie = int(np.nanargmax(abs(np.where(ok, pull, np.nan)))); print("%-11s %-34s | %-28s | %-28s | %-28s | %d GeV %+.1fσ" % (nm, lab, f(125), f(195), f(278), CEN[ie], pull[ie]))
ZZ = np.array(ZZ).T; q = np.nansum(ZZ ** 2, 1) / np.isfinite(ZZ).sum(1); print("\noverall oddness against the all-mass trend (1 = ordinary): " + "  ".join("%d: %.2f" % (c, v) for c, v in zip(CEN, q)))
print("regions ordered from most to least odd: " + ", ".join("%d GeV (%.2f)" % (CEN[i], q[i]) for i in np.argsort(-q)))
json.dump(dict(centres=CEN, properties=OUT, oddness=q.tolist()), open(os.path.join(H, "regions_vs_all_mass_trend.json"), "w"), indent=0)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK = "#222222"; d = OUT["CMS 2016: electron-like share (track seed)"]; v = 1 - np.array(d["value"]); e = np.array(d["error"]); tr = 1 - np.array(d["trend"])
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, ax = plt.subplots(figsize=(22, 7)); fig.subplots_adjust(left=0.06, right=0.99, bottom=0.11, top=0.90)
ax.plot(CEN, 100 * tr, color=INK, lw=1.6, ls="--", label="smooth trend over all masses"); ax.errorbar(CEN, 100 * v, yerr=100 * e, ls="none", marker="o", ms=7, color="#f47230", ecolor="#f47230", elinewidth=1.3, capsize=3, label="CMS 2016, pair momentum below 5 GeV: share of pairs that are photon-like (no track seed), one point per mass region (line = ±1σ)")
for c, lab in ((125, "Higgs boson"), (195, "195 GeV"), (278, "278 GeV")):
    i = CEN.index(c); ax.annotate("%s\n%.1f%% vs trend %.1f%%, %+.1fσ" % (lab, 100 * v[i], 100 * tr[i], (v[i] - tr[i]) / e[i]), xy=(c, 100 * v[i]), xytext=(c, 100 * v[i] + 9), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0, shrinkB=4))
ax.set_xlim(115, 395); ax.set_xticks(np.arange(120, 391, 10)); ax.set_ylim(15, 60); ax.set_yticks([20, 35, 50]); ax.set_ylabel("photon-like share (%)"); ax.set_xlabel("two-photon mass (GeV)"); ax.legend(frameon=False, fontsize=12, loc="lower right")
ax.set_title("Photon-like share of the pairs against mass, over the whole range — where does it rise above its own trend?", fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_photon_like_share_vs_mass.png"), dpi=110); print("figure written")
