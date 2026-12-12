"""Second, more careful look at the other decay channels around 195 GeV, on real data only.
For each channel: (a) the separate 1 GeV bins from 186 to 205 GeV, observed against the level from the same channel's own
neighbouring masses (4.3% to 15% away on each side); (b) the same 12-bin test at EVERY mass from 160 to 250 GeV, to see whether
what happens at 190-201 GeV is unusual for that channel; (c) the charge and trigger requirements where they are stored.
Channels: electron pairs and muon pairs (ATLAS 2015-16, CMS 2016; all pair momenta and below 5 GeV; CMS with opposite charges),
electrons and muons added per experiment, Z boson + photon (CMS), four leptons (ATLAS), and two photons for comparison.
Writes other_channels_recheck.json and other_channels_recheck.csv"""
import os, glob, json, csv, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto"); E = np.arange(129.5, 300.6, 1.); M = .5 * (E[1:] + E[:-1]); J = {}; OUT = []
def hist(d, mcol, cut):
    h = np.zeros(len(M))
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if mcol not in c: continue
        try: s = cut(r, c)
        except KeyError: continue
        h += np.histogram(r[s, c[mcol]], E)[0]
    return h
def level(h, g):
    """expected in the single bin at g from the side regions of the same channel"""
    sb = ((M / g - 1 < -.043) & (M / g - 1 > -.15)) | ((M / g - 1 > .043) & (M / g - 1 < .15)); u = (M - g) / (.15 * g); X = np.vander(u, 3, increasing=True); p = np.zeros(3); p[0] = np.log(max(h[sb].mean(), 1e-3))
    for _ in range(40):
        mu = np.exp(np.clip(X[sb] @ p, -30, 30)); A = X[sb].T @ (mu[:, None] * X[sb]) + 1e-9 * np.eye(3); d = np.linalg.solve(A, X[sb].T @ (h[sb] - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return float(np.exp(p[0]))
def study(name, h, note=""):
    G = np.arange(160., 251.); B = np.array([level(h, g) for g in G]); O = np.array([h[int(np.where(M == g)[0][0])] for g in G]); W = 12
    so = np.lib.stride_tricks.sliding_window_view(O, W).sum(1); sb = np.lib.stride_tricks.sliding_window_view(B, W).sum(1); z = (so - sb) / np.sqrt(sb); g0 = G[:len(z)]; i = int(np.where(g0 == 190)[0][0]); rank = int((z >= z[i]).sum())
    k = (G >= 186) & (G <= 205); up = int((O[(G >= 190) & (G <= 201)] > B[(G >= 190) & (G <= 201)]).sum())
    J[name] = dict(observed_190_201=int(so[i]), level_190_201=round(float(sb[i]), 1), sigma=round(float(z[i]), 2), bins_above=up, highest_anywhere=dict(from_GeV=int(g0[z.argmax()]), sigma=round(float(z.max()), 2)), lowest_anywhere=dict(from_GeV=int(g0[z.argmin()]), sigma=round(float(z.min()), 2)), rank_among_79_positions=rank)
    print("%-52s 190-201: %7d / %9.1f  %+5.1fσ, %2d of 12 bins above | elsewhere in this channel: highest %+.1fσ at %d-%d, lowest %+.1fσ at %d-%d | rank of 190-201: %d of %d %s" % (name, so[i], sb[i], z[i], up, z.max(), g0[z.argmax()], g0[z.argmax()] + 11, z.min(), g0[z.argmin()], g0[z.argmin()] + 11, rank, len(z), note))
    for g, o, b in zip(G[k], O[k], B[k]): OUT.append([name, int(g), int(o), round(float(b), 1), round(float(100 * (o / b - 1)), 1)])
    return O[k], B[k]
allm = lambda r, c: np.ones(len(r), bool)
print("ELECTRON AND MUON PAIRS")
hh = {}
for nm, folder, extra in (("ATLAS electron pairs", "atlas_ee", None), ("ATLAS muon pairs", "atlas_mumu", None), ("CMS electron pairs", "cms_ee", "qprod"), ("CMS muon pairs", "cms_mumu", "qprod")):
    for lab, cut in ((", all pair momenta", lambda r, c: np.ones(len(r), bool)), (", pair momentum below 5 GeV", lambda r, c: r[:, c["ptpair"]] < 5), (", pair momentum below 10 GeV", lambda r, c: r[:, c["ptpair"]] < 10)):
        hh[nm + lab] = hist(folder, "mass", cut); study(nm + lab, hh[nm + lab])
    if extra:
        h = hist(folder, "mass", lambda r, c: r[:, c["qprod"]] < 0); study(nm + ", opposite charges only", h, "(%d of %d pairs kept)" % (h.sum(), hh[nm + ", all pair momenta"].sum()))
        h = hist(folder, "mass", lambda r, c: r[:, c["qprod"]] > 0); study(nm + ", SAME charges (control)", h)
for ex in ("ATLAS", "CMS"):
    for lab in (", all pair momenta", ", pair momentum below 5 GeV", ", pair momentum below 10 GeV"): study(ex + " electrons + muons added" + lab, hh[ex + " electron pairs" + lab] + hh[ex + " muon pairs" + lab])
study("ATLAS + CMS, electrons + muons, all pair momenta", sum(hh[k] for k in hh if k.endswith("all pair momenta")))
print("\nZ BOSON + PHOTON (CMS, mu mu gamma)")
for lab, cut in (("m(mu mu) 80-100 GeV", lambda r, c: (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > .4)), ("same, photon above 40 GeV", lambda r, c: (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > .4) & (r[:, c["pt_g"]] > 40)), ("same, pair momentum of the three below 10 GeV", lambda r, c: (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > .4) & (r[:, c["pt_llg"]] < 10)), ("m(mu mu) outside the Z boson (control)", lambda r, c: ((r[:, c["m_ll"]] < 75) | (r[:, c["m_ll"]] > 105)) & (r[:, c["dr_min"]] > .4))):
    study("Z + photon, " + lab, hist("cms_mumugamma", "m_llg", cut))
print("\nFOUR LEPTONS (ATLAS)")
study("four leptons, all", hist("atlas_4l", "mass", allm), "(level on the low side is affected by the start of two real Z bosons at 182 GeV)")
study("four leptons, both lepton pairs at the Z boson", hist("atlas_4l", "mass", lambda r, c: (abs(r[:, c["mpair_hi"]] - 91.2) < 12) & (abs(r[:, c["mpair_lo"]] - 91.2) < 12)))
print("\nTWO PHOTONS, for comparison (same method)")
R = [r for r in csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv")))]
for nm in ("ATLAS 2016", "CMS 2016"):
    for cut in ("below 5 GeV", "all pair momenta"):
        h = np.zeros(len(M))
        for r in R:
            g = float(r["mass (GeV)"])
            if g in M: h[int(np.where(M == g)[0][0])] = float(r["%s, pair momentum %s: observed (pairs)" % (nm, cut)])
        study("two photons, %s, %s" % (nm, cut), h)
json.dump(J, open(os.path.join(H, "other_channels_recheck.json"), "w"), indent=1)
with open(os.path.join(H, "other_channels_recheck.csv"), "w", newline="") as f: w = csv.writer(f); w.writerow(["channel", "mass (GeV)", "observed (events)", "level from neighbouring masses (events)", "above the level (%)"]); w.writerows(OUT)
