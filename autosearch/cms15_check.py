"""Open progress check of CMS 2015 (13 TeV): counting test at 191, 193, 195, 197 GeV by pair momentum and pair type, and the Higgs boson check."""
import sys; sys.argv = sys.argv[:1]
import numpy as np, glob, os, warnings; warnings.filterwarnings("ignore")
from where148 import test
HERE = os.path.dirname(os.path.abspath(__file__)); G = []; A = []; nf = 0; ne = 0
for f in glob.glob(os.path.join(HERE, "..", "out", "auto", "cms15_gamgam", "*.npz")):
    try: d = np.load(f, allow_pickle=True)
    except Exception: continue
    c = {str(k): i for i, k in enumerate(d["cols"])}; nf += 1; ne += int(d["n_events"])
    if len(d["rows_gg"]): G.append(d["rows_gg"])
    if len(d["rows"]): A.append(d["rows"])
g = np.concatenate(G); a = np.concatenate(A); print("CMS 2015: %d of 3568 files, %.1f million events" % (nf, ne / 1e6))
m = g[:, c["mass"]]; pp = g[:, c["ptpair"]]; ma = a[:, c["mass"]]; ppa = a[:, c["ptpair"]]
el = (a[:, c["veto1"]] == 0) & (a[:, c["pix1"]] == 1) & (a[:, c["veto2"]] == 0) & (a[:, c["pix2"]] == 1)
def rep(lab, mm, masses=(191., 193., 195., 197.)):
    n = int(((mm > 150) & (mm < 260)).sum())
    if n < 80: print("  %-40s too few pairs (%d between 150 and 260 GeV)" % (lab, n)); return
    print("  %-40s n=%5d | " % (lab, n) + " | ".join("%d GeV: %d / %.1f pairs, %+.1f sigma" % ((g0,) + test(mm, 0.012 * g0, g0)[:3]) for g0 in masses))
rep("photon pairs, pair momentum < 5 GeV", m[pp < 5]); rep("photon pairs, pair momentum < 3 GeV", m[pp < 3]); rep("photon pairs, 3-5 GeV", m[(pp >= 3) & (pp < 5)])
rep("photon pairs, 5-10 GeV", m[(pp >= 5) & (pp < 10)]); rep("electron pairs, pair momentum < 5 GeV", ma[el & (ppa < 5)]); rep("Higgs check: photon pairs, all momenta", m, (125.,))
# ---- with the loose cut-based photon identification of 2015 (values written from memory, to be confirmed against the CMS reference)
EA_N = [(1.0, .0599), (1.479, .0819), (2.0, .0696), (2.2, .0360), (2.3, .0360), (2.4, .0462), (9, .0656)]; EA_P = [(1.0, .1271), (1.479, .1101), (2.0, .0756), (2.2, .1175), (2.3, .1498), (2.4, .1857), (9, .2183)]
def ea(eta, T):
    ae = np.abs(eta); out = np.zeros(len(ae)); prev = 0
    for lim, v in T: out[(ae >= prev) & (ae < lim)] = v; prev = lim
    return out
def loose(r, i):
    pt = r[:, c["pt%d" % i]]; eta = r[:, c["eta%d" % i]]; rho = r[:, c["rho"]]; eb = np.abs(eta) < 1.479
    nh = np.maximum(r[:, c["nh%d" % i]] - rho * ea(eta, EA_N), 0); ph = np.maximum(r[:, c["ph%d" % i]] - rho * ea(eta, EA_P), 0); ch = r[:, c["ch%d" % i]]; s = r[:, c["sieie%d" % i]]; h = r[:, c["hoe%d" % i]]
    return (h < 0.05) & np.where(eb, (s < 0.0102) & (ch < 3.32) & (nh < 1.92 + 0.014 * pt + 0.000019 * pt * pt) & (ph < 0.81 + 0.0053 * pt), (s < 0.0274) & (ch < 1.97) & (nh < 11.86 + 0.0139 * pt + 0.000025 * pt * pt) & (ph < 0.83 + 0.0034 * pt))
idg = loose(g, 1) & loose(g, 2); print("with loose photon identification on both photons (%d of %d photon pairs pass):" % (idg.sum(), len(g)))
rep("identified photon pairs, momentum < 5 GeV", m[idg & (pp < 5)]); rep("identified photon pairs, 5-10 GeV", m[idg & (pp >= 5) & (pp < 10)]); rep("Higgs check: identified pairs, all momenta", m[idg], (125.,))
