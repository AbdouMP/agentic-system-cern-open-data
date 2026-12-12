"""One particle decaying to photon pairs, electron pairs and muon pairs?  Joint look at all channels on real data, 160-250 GeV.
Channels (13 TeV): two photons ATLAS 2016 and CMS 2016 (all pair momenta, and below 5 GeV), electron pairs and muon pairs ATLAS
2015-16 and CMS 2016 (CMS with opposite charges), Z boson + photon (CMS), four leptons (ATLAS).
(1) Map: one row per channel, one cell per separate 1 GeV bin; colour = the bin against the channel's own local level, in units
    of its natural scatter (the channels have very different numbers of events, so percent cannot be compared between rows).
(2) For each channel the excess over 190-201 GeV in events and in percent of its own level.
(3) Tests of what one particle would require:
    - the same particle must give electrons and muons equally (as every known neutral particle does): compare the excess, as a
      share of the ordinary electron-pair and muon-pair production, in the four lepton samples;
    - the same in both experiments.
(4) A common peak position: for every mass, a peak of the channel's resolution is tested in each channel and the channels combined.
Writes figs/fig_joint_channels_map.png, joint_channels_model.json"""
import os, glob, json, csv, numpy as np
from scipy.stats import chi2 as CHI2
H = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(H, "..", "out", "auto"); E = np.arange(129.5, 300.6, 1.); M = .5 * (E[1:] + E[:-1]); G = np.arange(160., 251.)
def hist(d, mcol, cut):
    h = np.zeros(len(M))
    for f in sorted(glob.glob(os.path.join(AUTO, d, "*.npz"))):
        z = np.load(f, allow_pickle=True); r = z["rows"]
        if not len(r): continue
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if mcol in c: h += np.histogram(r[cut(r, c), c[mcol]], E)[0]
    return h
def level(h, g):
    sb = ((M / g - 1 < -.043) & (M / g - 1 > -.15)) | ((M / g - 1 > .043) & (M / g - 1 < .15)); u = (M - g) / (.15 * g); X = np.vander(u, 3, increasing=True); p = np.zeros(3); p[0] = np.log(max(h[sb].mean(), 1e-3))
    for _ in range(40):
        mu = np.exp(np.clip(X[sb] @ p, -30, 30)); A = X[sb].T @ (mu[:, None] * X[sb]) + 1e-9 * np.eye(3); d = np.linalg.solve(A, X[sb].T @ (h[sb] - mu)); p += np.clip(d, -1, 1)
        if abs(d).max() < 1e-9: break
    return float(np.exp(p[0]))
R = list(csv.DictReader(open(os.path.join(H, "two_photon_unsmoothed_all_data.csv"))))
def gg(nm, cut):
    h = np.zeros(len(M))
    for r in R:
        g = float(r["mass (GeV)"])
        if g in M: h[int(np.where(M == g)[0][0])] = float(r["%s, pair momentum %s: observed (pairs)" % (nm, cut)])
    return h
one = lambda r, c: np.ones(len(r), bool); opp = lambda r, c: r[:, c["qprod"]] < 0
CH = [("two photons, ATLAS, all pair momenta", gg("ATLAS 2016", "all pair momenta"), .016), ("two photons, CMS, all pair momenta", gg("CMS 2016", "all pair momenta"), .012), ("two photons, ATLAS, below 5 GeV", gg("ATLAS 2016", "below 5 GeV"), .016), ("two photons, CMS, below 5 GeV", gg("CMS 2016", "below 5 GeV"), .012),
      ("electron pairs, ATLAS", hist("atlas_ee", "mass", one), .013), ("muon pairs, ATLAS", hist("atlas_mumu", "mass", one), .025), ("electron pairs, CMS", hist("cms_ee", "mass", opp), .012), ("muon pairs, CMS", hist("cms_mumu", "mass", opp), .017),
      ("Z boson + photon, CMS", hist("cms_mumugamma", "m_llg", lambda r, c: (r[:, c["m_ll"]] > 80) & (r[:, c["m_ll"]] < 100) & (r[:, c["dr_min"]] > .4)), .015), ("four leptons, ATLAS", hist("atlas_4l", "mass", one), .015)]
O = np.array([[h[int(np.where(M == g)[0][0])] for g in G] for _, h, _ in CH]); B = np.array([[level(h, g) for g in G] for _, h, _ in CH]); Z = (O - B) / np.sqrt(B); names = [c[0] for c in CH]; J = {}
k = (G >= 190) & (G <= 201); print("190-201 GeV, channel by channel (real data, level from the neighbouring masses of the same channel)")
for nm, o, b in zip(names, O, B):
    so, sb = o[k].sum(), b[k].sum(); J[nm] = dict(observed=int(so), level=round(float(sb), 1), extra=round(float(so - sb), 1), percent=round(float(100 * (so / sb - 1)), 2), sigma=round(float((so - sb) / np.sqrt(sb)), 2), bins_above=int((o[k] > b[k]).sum()))
    print("   %-40s %7d / %9.1f | extra %+7.0f ± %4.0f | %+5.1f%% ± %.1f%% | %+5.1fσ | %2d of 12 bins above" % (nm, so, sb, so - sb, np.sqrt(sb), 100 * (so / sb - 1), 100 / np.sqrt(sb), (so - sb) / np.sqrt(sb), (o[k] > b[k]).sum()))
# (3) electrons against muons: excess as a share of ordinary lepton-pair production must be the same
L = ["electron pairs, ATLAS", "muon pairs, ATLAS", "electron pairs, CMS", "muon pairs, CMS"]; f = np.array([J[n]["percent"] for n in L]); e = np.array([100 / np.sqrt(J[n]["level"]) for n in L]); w = 1 / e ** 2; fm = (w * f).sum() / w.sum(); c2 = float((((f - fm) / e) ** 2).sum())
print("\nelectrons against muons (a single particle must give the same share in all four): shares %s %% | common value %+.2f%% ± %.2f%% | agreement chi2 = %.1f for 3 degrees of freedom, probability %.0f%%" % (" ".join("%+.1f" % v for v in f), fm, 1 / np.sqrt(w.sum()), c2, 100 * CHI2.sf(c2, 3)))
for a, b_ in (("electron pairs, ATLAS", "muon pairs, ATLAS"), ("electron pairs, CMS", "muon pairs, CMS"), ("electron pairs, ATLAS", "electron pairs, CMS"), ("muon pairs, ATLAS", "muon pairs, CMS")):
    d = J[a]["percent"] - J[b_]["percent"]; s = np.hypot(100 / np.sqrt(J[a]["level"]), 100 / np.sqrt(J[b_]["level"])); print("   %s minus %s: %+.1f%% ± %.1f%% (%.1fσ apart)" % (a, b_, d, s, abs(d) / s))
J["lepton_universality"] = dict(shares_percent=f.tolist(), common_percent=round(float(fm), 2), chi2=round(c2, 1), probability=round(float(CHI2.sf(c2, 3)), 3))
# (4) common peak position (a peak test adds neighbouring bins with the resolution of the channel)
def peak(o, b, res):
    T = np.exp(-.5 * ((G[None, :] - G[:, None]) / (res * G[:, None])) ** 2); T /= T.sum(1, keepdims=True); return ((o - b) @ T.T) / np.sqrt(b @ (T ** 2).T)
Pk = np.array([peak(o, b, c[2]) for o, b, c in zip(O, B, CH)]); core = (G >= 168) & (G <= 242)
sets = {"photons all + electrons + muons (6 channels)": [0, 1, 4, 5, 6, 7], "photons below 5 GeV + electrons + muons (6 channels)": [2, 3, 4, 5, 6, 7], "electrons + muons only (4 channels)": [4, 5, 6, 7], "two photons all pair momenta only (2 channels)": [0, 1]}
print("\ncommon peak position: all channels of the set combined at each mass (168-242 GeV)")
for nm, idx in sets.items():
    S = Pk[idx].sum(0) / np.sqrt(len(idx)); i = int(np.argmax(np.where(core, S, -9))); j = int(np.argmin(np.where(core, S, 9))); J["peak " + nm] = dict(best_mass_GeV=int(G[i]), S=round(float(S[i]), 2), channel_sigma=[round(float(v), 1) for v in Pk[idx, i]], lowest_mass_GeV=int(G[j]), lowest_S=round(float(S[j]), 2))
    print("   %-52s highest: %d GeV, combined %+.1fσ (each channel: %s) | lowest: %d GeV, %+.1fσ" % (nm, G[i], S[i], " ".join("%+.1f" % v for v in Pk[idx, i]), G[j], S[j]))
json.dump(J, open(os.path.join(H, "joint_channels_model.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK = "#222222"; plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"})
fig, ax = plt.subplots(figsize=(28, 8.4)); fig.subplots_adjust(left=0.155, right=1.02, bottom=0.10, top=0.88)
im = ax.imshow(Z, aspect="auto", cmap="seismic", vmin=-3, vmax=3, extent=[G[0] - .5, G[-1] + .5, len(names), 0], interpolation="nearest")
for y in (4, 8): ax.axhline(y, color=INK, lw=3)
ax.set_yticks(np.arange(len(names)) + .5); ax.set_yticklabels(names); ax.set_xticks(np.arange(160, 251, 5)); ax.set_xticks(np.arange(160, 251, 1), minor=True); ax.set_xlabel("mass of the pair or of the system (GeV)")
ax.annotate("190–201", xy=(195.5, 0), xytext=(195.5, -0.75), ha="center", fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), annotation_clip=False)
cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, 0, 3]); cb.set_label("bin against the channel's own level (in units of its natural scatter)")
fig.suptitle("All channels, real data: one row per channel, one cell = one separate 1 GeV bin. Red = above the channel's own level, blue = below.", fontsize=13, x=0.155, ha="left", y=0.96); fig.savefig(os.path.join(H, "figs", "fig_joint_channels_map.png"), dpi=110)
