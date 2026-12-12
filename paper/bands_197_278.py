"""Does the low-momentum surplus at 197 GeV (193 GeV for 2012) and at 278 GeV come with a shortfall at higher pair momentum?
A new particle only ADDS pairs; a fluctuation in how pairs spread over pair momentum moves them from one band to another.
For every sample: counting test (where148.test, +-2 resolutions) and a SIGNED likelihood fit (exp(cubic) background plus a
Gaussian of the sample's resolution whose height may be negative), fit range +-50 GeV, 1 GeV bins.
Pair-momentum bands: below 5, 5-10, 10-20 GeV, the total below 20 GeV, and all momenta where the table allows.
Selections are the ones already used for the paper and the Excel file (no new cuts). Writes bands_197_278.json."""
import os, sys, glob, json, io, contextlib, runpy, warnings
sys.argv = sys.argv[:1]
import numpy as np
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); AS = os.path.join(HERE, "..", "autosearch"); AUTO = os.path.join(HERE, "..", "out", "auto"); sys.path.insert(0, AS); sys.path.insert(0, HERE)
from where148 import test
from methods_table import Fit


def load(folder, cols):
    out, nf, ne = [], 0, 0
    for f in sorted(glob.glob(os.path.join(AUTO, folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        nf += 1; ne += int(d["n_events"]) if "n_events" in d else 0
        if len(r): out.append(np.stack([r[:, c[k]] if k in c else np.zeros(len(r)) for k in cols], axis=1))
    return np.concatenate(out), nf, ne


S = {}
# ATLAS 2015 and 2016: tight photons, pt1 > 0.35 m, pt2 > 0.25 m, both above 25 GeV
t, nf, ne = load("atlas_gamgam", ["mass", "ptpair", "pt1", "pt2", "run"]); m = t[:, 0]; t = t[(t[:, 2] > .35 * m) & (t[:, 3] > .25 * m) & (t[:, 2] > 25) & (t[:, 3] > 25)]
S["ATLAS 2015"] = (t[t[:, 4] < 290000][:, :2], 0.016, True); S["ATLAS 2016"] = (t[t[:, 4] >= 290000][:, :2], 0.016, True)
# CMS 2015: official loose identification, veto, no pixel seed, certified runs, energy scale from the Z peak
with contextlib.redirect_stdout(io.StringIO()): C = runpy.run_path(os.path.join(AS, "cms15_final.py"))
S["CMS 2015"] = (np.stack([C["m"], C["pp"]], axis=1)[C["sel"]], 0.012, True)
# CMS 2016: certified runs, trigger, pt1 > m/3, pt2 > m/4, photon + photon (veto passed, no pixel seed); table stops at 20 GeV of pair momentum
G = json.load(open(os.path.join(AS, "cms_golden_2016.json")))
t, nf, ne = load("cms16_wide", ["mass", "ptpair", "run", "lumi", "trig", "veto1", "veto2", "pix1", "pix2"])
t = t[t[:, 4] != 0]; t = t[np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(t[:, 2], t[:, 3])], bool)]
S["CMS 2016 photon pairs"] = (t[(t[:, 5] > 0) & (t[:, 6] > 0) & (t[:, 7] == 0) & (t[:, 8] == 0)][:, :2], 0.012, False)
S["CMS 2016 all types"] = (t[:, :2], 0.012, False)
# CMS 2012, first selection (photons and electrons mixed), as in the paper
t, nf12, ne12 = load("cms12_gamgam", ["mass", "ptpair"]); S["CMS 2012 first selection"] = (t, 0.012, True)
# CMS 2012, second selection: no electron within 0.1, H/E, shower shape, isolation (controls_v4.py "accepted photon pairs")
t, nf4, ne4 = load("cms12_gamgam_v4", ["mass", "ptpair", "pt1", "pt2", "eta1", "eta2", "dr1", "dr2", "hoe1", "hoe2", "sieie1", "sieie2", "phoiso1", "phoiso2", "hcaliso1", "hcaliso2"])
eb1, eb2 = abs(t[:, 4]) < 1.4442, abs(t[:, 5]) < 1.4442
acc = (t[:, 6] >= 0.1) & (t[:, 7] >= 0.1) & (t[:, 8] < .05) & (t[:, 9] < .05) & (t[:, 10] < np.where(eb1, .011, .031)) & (t[:, 11] < np.where(eb2, .011, .031)) \
      & (t[:, 12] < 6 + .006 * t[:, 2]) & (t[:, 13] < 6 + .006 * t[:, 3]) & (t[:, 14] < 4 + .0025 * t[:, 2]) & (t[:, 15] < 4 + .0025 * t[:, 3])
S["CMS 2012 second selection, photon pairs"] = (t[acc][:, :2], 0.012, True)


def signed(mass, res, m0):
    F = Fit(m0 - 50, m0 + 50, 1.0, res); h, _ = np.histogram(mass, F.e); b, _ = F.bkg(h); eb = np.exp(F.X @ b); fb = (eb - h * np.log(eb)).sum(); g = F.template(m0)
    def f(p):
        mu = np.exp(F.X @ p[:4]) + p[4] * g
        return 1e12 if (mu <= 0).any() else (mu - h * np.log(mu)).sum()
    best = min((minimize(f, np.r_[b, s], method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-8, fatol=1e-10)) for s in (0., 5., -5.)), key=lambda x: x.fun)
    return float(best.x[4]), float(np.sign(best.x[4]) * np.sqrt(max(2 * (fb - best.fun), 0)))


BANDS = [("below 5 GeV", 0, 5), ("5-10 GeV", 5, 10), ("10-20 GeV", 10, 20), ("total below 20 GeV", 0, 20), ("all momenta", 0, 1e9)]
out = dict(files=dict(cms12_first=nf12, cms12_second=nf4), rows={})
for name, (t, res, allp) in S.items():
    for m0 in ((193., 197., 278.) if "2012" in name else (197., 278.)):
        for lab, lo, hi in BANDS:
            if hi > 20 and not allp: continue
            x = t[(t[:, 1] >= lo) & (t[:, 1] < hi), 0]
            o, b, z, _, _ = test(x, res * m0, m0); s, zf = signed(x, res, m0)
            out["rows"]["%s | %d GeV | %s" % (name, m0, lab)] = dict(counting_observed_pairs=o, counting_expected_pairs=round(b, 1), counting_sigma=round(z, 2), fit_pairs=round(s, 1), fit_sigma=round(zf, 2))
            print("%-40s %3d GeV  %-19s counting %6d / %8.1f pairs %+5.1f sigma | fit %+7.1f pairs %+5.1f sigma" % (name, m0, lab, o, b, z, s, zf), flush=True)
json.dump(out, open(os.path.join(HERE, "bands_197_278.json"), "w"), indent=1)
print("2012 files: first selection %d of 8011, second selection %d" % (nf12, nf4))
