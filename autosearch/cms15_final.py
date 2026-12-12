"""CMS 2015 with the verified settings: official loose photon identification (Spring15 25ns V1, values checked against the CMS software),
certified runs (CERN record 14210), and the energy scale measured on the Z peak by detector region (cms15_zscale.json).
Counting test by pair-momentum band, and the Higgs boson check. Writes ../results/cms15_final.json."""
import sys; sys.argv = sys.argv[:1]
import numpy as np, glob, json, os, warnings; warnings.filterwarnings("ignore")
from where148 import test
HERE = os.path.dirname(os.path.abspath(__file__)); G = []; nf = 0; ne = 0
for f in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms15_gamgam", "*.npz")):
    try: d = np.load(f, allow_pickle=True)
    except Exception: continue
    c = {str(k): i for i, k in enumerate(d["cols"])}; nf += 1; ne += int(d["n_events"])
    if len(d["rows_gg"]): G.append(d["rows_gg"])
g = np.concatenate(G); Z = json.load(open(os.path.join(HERE, "cms15_zscale.json"))); kB, kE = Z["both central"], Z["both outer"]
k1 = np.where(np.abs(g[:, c["eta1"]]) < 1.4442, kB, kE); k2 = np.where(np.abs(g[:, c["eta2"]]) < 1.4442, kB, kE); sc = np.sqrt(k1 * k2); m = g[:, c["mass"]] / sc; pp = g[:, c["ptpair"]] / sc
GOLD = json.load(open(os.path.join(HERE, "cms_golden_2015.json"))); cert = np.array([any(a <= int(l) <= b for a, b in GOLD.get(str(int(ru)), ())) for ru, l in zip(g[:, c["run"]], g[:, c["lumi"]])], bool)
EA_N = [(1.0, .0599), (1.479, .0819), (2.0, .0696), (2.2, .0360), (2.3, .0360), (2.4, .0462), (9, .0656)]; EA_P = [(1.0, .1271), (1.479, .1101), (2.0, .0756), (2.2, .1175), (2.3, .1498), (2.4, .1857), (9, .2183)]
def ea(eta, T):
    ae = np.abs(eta); out = np.zeros(len(ae)); prev = 0
    for lim, v in T: out[(ae >= prev) & (ae < lim)] = v; prev = lim
    return out
def loose(i):
    pt = g[:, c["pt%d" % i]]; eta = g[:, c["eta%d" % i]]; rho = g[:, c["rho"]]; eb = np.abs(eta) < 1.479
    nh = np.maximum(g[:, c["nh%d" % i]] - rho * ea(eta, EA_N), 0); ph = np.maximum(g[:, c["ph%d" % i]] - rho * ea(eta, EA_P), 0); ch = g[:, c["ch%d" % i]]; s = g[:, c["sieie%d" % i]]; h = g[:, c["hoe%d" % i]]
    return (h < 0.05) & np.where(eb, (s < 0.0102) & (ch < 3.32) & (nh < 1.92 + 0.014 * pt + 0.000019 * pt * pt) & (ph < 0.81 + 0.0053 * pt), (s < 0.0274) & (ch < 1.97) & (nh < 11.86 + 0.0139 * pt + 0.000025 * pt * pt) & (ph < 0.83 + 0.0034 * pt))
idg = loose(1) & loose(2); sel = idg & cert
print("CMS 2015: %d of 3568 files, %.1f million events | photon pairs kept %d | certified %d (%.1f%%) | identified and certified %d" % (nf, ne / 1e6, len(g), cert.sum(), 100 * cert.mean(), sel.sum()))
print("energy scale used: central %.4f, outer %.4f" % (kB, kE)); MS = (125., 191., 193., 194., 195., 196., 197., 199., 278.); out = dict(files=nf, events=ne, scale_central=kB, scale_outer=kE, certified_fraction=float(cert.mean()), rows={})
for lab, k in (("below 3 GeV", pp < 3), ("3-5 GeV", (pp >= 3) & (pp < 5)), ("below 5 GeV", pp < 5), ("5-10 GeV", (pp >= 5) & (pp < 10)), ("below 10 GeV", pp < 10), ("all momenta", pp >= 0)):
    x = m[sel & k]; row = {}
    for g0 in MS:
        o, b, z, _, _ = test(x, 0.012 * g0, g0); row["%d GeV" % g0] = dict(observed_pairs=o, expected_pairs=round(b, 1), sigma=round(z, 2))
    out["rows"][lab] = row; print("  %-13s n(150-260)=%5d | " % (lab, int(((x > 150) & (x < 260)).sum())) + " | ".join("%s: %d / %.1f, %+.1f" % (kk.split()[0], v["observed_pairs"], v["expected_pairs"], v["sigma"]) for kk, v in row.items()))
x = m[sel & (pp < 5)]; sc_ = [(test(x, 0.012 * g0, g0)[:3], g0) for g0 in np.arange(160., 240.01, 1.)]; (o, b, z), g0 = max(sc_, key=lambda t: t[0][2]); print("  maximum below 5 GeV, 160-240 GeV: %+.1f sigma at %d GeV (%d / %.1f pairs)" % (z, g0, o, b)); out["max_below5"] = dict(mass_GeV=g0, observed_pairs=o, expected_pairs=round(b, 1), sigma=round(z, 2))
x = m[sel & (pp < 3)]; sc_ = [(test(x, 0.012 * g0, g0)[:3], g0) for g0 in np.arange(160., 240.01, 1.)]; (o, b, z), g0 = max(sc_, key=lambda t: t[0][2]); print("  maximum below 3 GeV, 160-240 GeV: %+.1f sigma at %d GeV (%d / %.1f pairs)" % (z, g0, o, b)); out["max_below3"] = dict(mass_GeV=g0, observed_pairs=o, expected_pairs=round(b, 1), sigma=round(z, 2))
json.dump(out, open(os.path.join(HERE, "..", "results", "cms15_final.json"), "w"), indent=1)
