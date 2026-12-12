"""Summary of the injection pseudo-experiments in paper/inject (see inject.py). Columns: 13 counting Z (185..209 step 2), fit mass, pairs, q, pairs at 197, q at 197."""
import os, glob, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); G = np.arange(185, 209.1, 2.0); OBS = {"ATLAS_2015-16": dict(zc=4.17, q=3.70), "CMS_2016": dict(zc=4.70, q=5.33), "CMS_2012": dict(zc=2.67, q=3.43)}
D = {}
for f in sorted(glob.glob(os.path.join(HERE, "inject", "*.npz"))):
    d = np.load(f, allow_pickle=True); D[os.path.basename(f)[:-4]] = d["T"]
R = {}; core = (G >= 191) & (G <= 203)
print(f"{'sample / scenario / pairs':34s} | counting: mean Z at 197, sd | max>=3  max>=4  peak&dip | fit: mass mean+-sd  <=193  pairs at 197  sqrt(q)>=2 >=3")
for k, T in D.items():
    Z = T[:, :13]; zmax = Z[:, core].max(1); zmin = Z.min(1); m, y, q, y7, q7 = T[:, 13], T[:, 14], T[:, 15], T[:, 16], T[:, 17]
    R[k] = dict(n=len(T), z197=float(Z[:, 6].mean()), sd197=float(Z[:, 6].std()), p_max3=float((zmax >= 3).mean()), p_max4=float((zmax >= 4).mean()), p_peakdip=float(((zmax >= 2.5) & (zmin <= -2.5)).mean()), mass=float(m.mean()), mass_sd=float(m.std()), p_le193=float((m <= 193).mean()), pairs197=float(y7.mean()), p_q4=float((q >= 4).mean()), p_q9=float((q >= 9).mean()))
    r = R[k]; print(f"{k:34s} | {r['z197']:+.2f} {r['sd197']:.2f} | {100*r['p_max3']:5.1f}% {100*r['p_max4']:5.2f}% {100*r['p_peakdip']:5.1f}% | {r['mass']:.1f}+-{r['mass_sd']:.1f} {100*r['p_le193']:5.1f}% {r['pairs197']:6.1f} {100*r['p_q4']:5.1f}% {100*r['p_q9']:5.2f}%")
# background alone reproducing the two 13 TeV observations together (independent experiments paired at random)
a, c = D.get("ATLAS_2015-16_S0_0"), D.get("CMS_2016_S0_0")
if a is not None and c is not None:
    rng = np.random.default_rng(1); n = 4_000_000; i = rng.integers(0, len(a), n); j = rng.integers(0, len(c), n); za, zc = a[:, :13][:, core], c[:, :13][:, core]; ga = G[core][za.argmax(1)]; gc = G[core][zc.argmax(1)]
    pa = float((za.max(1) >= OBS["ATLAS_2015-16"]["zc"]).mean()); pc = float((zc.max(1) >= OBS["CMS_2016"]["zc"]).mean()); both = float(((za.max(1)[i] >= 4.17) & (zc.max(1)[j] >= 4.70) & (abs(ga[i] - gc[j]) <= 2)).mean())
    ql = float(((a[i, 15] >= 3.70) & (c[j, 15] >= 5.33) & (abs(a[i, 13] - c[j, 13]) <= 1)).mean()); qs = float((a[i, 15] + c[j, 15] >= 9.03).mean())
    R["background_only_pairing"] = dict(count_atlas=pa, count_cms=pc, count_both_within_2GeV=both, product=pa * pc, fit_both_within_1GeV=ql)
    print(f"\nBackground only, counting maximum in 191-203 GeV at least as high as observed: ATLAS {pa:.5f}, CMS 2016 {pc:.5f}; both, within 2 GeV of each other: {both:.2e} (product of the two {pa*pc:.2e})")
    print(f"Background only, likelihood fit: both improvements at least as observed (3.70, 5.33) with masses within 1 GeV: {ql:.4f}")
json.dump(R, open(os.path.join(HERE, "inject_report.json"), "w"), indent=1)
