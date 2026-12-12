"""CMS 2016 G+H detector quantities (out/auto/cms16_detector, partial while reading): is the 183-188 GeV dip / 190-201 GeV excess
at pair momentum below 5 GeV carried by back-to-back photons and quiet events (as photon fusion would give)?
Photon-like pairs (no pixel seed on either photon), trigger fired, certified runs. Each quantity is cut into classes with equal
numbers of pairs at neighbouring masses (165-183 and 201-225 GeV). Expected pairs in a class = whole-sample smooth-curve
expectation x class share at neighbouring masses (real data, separate 1 GeV bins, no smoothing)."""
import os, glob, json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import minimize; from scipy.stats import chi2
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto"); R = []; nf = 0
for f in sorted(glob.glob(os.path.join(AUTO, "cms16_detector", "*.npz"))):
    try: d = np.load(f, allow_pickle=True); r = d["rows"]; c = {str(k): j for j, k in enumerate(d["cols"])}
    except Exception: continue
    nf += 1
    if len(r): R.append(r)
R = np.concatenate(R); g = lambda k: R[:, c[k]]
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
ok = (g("pixelSeed_1") == 0) & (g("pixelSeed_2") == 0) & (g("HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90") != 0) & (g("ptpair") < 5) & (g("mass") > 152) & (g("mass") < 260)
ok &= np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(g("run"), g("luminosityBlock"))], bool)
R = R[ok]; mass = g("mass"); print("files read %d of 133 | photon-like certified pairs at 152-260 GeV below 5 GeV pair momentum: %d" % (nf, len(R)))
E = np.arange(152, 261, 1.0); cc = .5 * (E[1:] + E[:-1]); x = np.log(cc / 200.); n = np.histogram(mass, E)[0].astype(float)
nll = lambda p: np.sum(np.exp(np.polyval(p, x)) - n * np.polyval(p, x)); mu = np.exp(np.polyval(minimize(nll, np.polyfit(x, np.log(np.maximum(n, .5)), 4), method="BFGS").x, x))
ref = ((mass > 165) & (mass < 183)) | ((mass > 201) & (mass < 225))
dphi = np.abs(g("phi_1") - g("phi_2")); dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi); aco = 1 - dphi / np.pi
def study(title, v, unit, nq=4, edges=None):
    ed = np.unique(np.quantile(v[ref], np.linspace(0, 1, nq + 1))[1:-1]) if edges is None else np.array(edges); cls = np.digitize(v, ed, right=True); lab = ["up to %.4g" % ed[0]] + ["%.4g to %.4g" % (ed[i], ed[i + 1]) for i in range(len(ed) - 1)] + ["above %.4g" % ed[-1]]
    print("\n" + title); print("class (%s) | share at neighbouring masses %% | 183-188 GeV observed/expected pairs, sigma | 190-201 GeV observed/expected pairs, sigma" % unit); S = {(183, 188): [], (190, 201): []}
    for k in range(len(ed) + 1):
        w = cls == k; f = (w & ref).sum() / ref.sum(); row = []
        for (l, h) in S:
            o = (w & (mass > l) & (mass < h)).sum(); e = f * mu[(cc > l) & (cc < h)].sum(); S[(l, h)].append((o, e)); row.append("%d / %.1f, %+.1f" % (o, e, (o - e) / np.sqrt(e)))
        print("%s | %.1f | %s | %s" % (lab[k], 100 * f, row[0], row[1]))
    for (l, h), q in S.items():
        o = np.array([a[0] for a in q], float); e = np.array([a[1] for a in q]); k = o.sum() / e.sum(); x2 = np.sum((o - k * e) ** 2 / (k * e))
        print("TOTAL %d-%d GeV: %d / %.1f pairs, %+.1f sigma | same in all classes? chance of this much difference or more from noise %.0f%%" % (l, h, o.sum(), e.sum(), (o.sum() - e.sum()) / np.sqrt(e.sum()), 100 * chi2.sf(x2, len(o) - 1)))
study("Back-to-back: acoplanarity = 1 - |delta phi|/pi (0 = exactly back-to-back)", aco, "no unit")
study("Soft track-jets above 2 GeV away from the photons (SoftActivityJetNjets2)", g("SoftActivityJetNjets2"), "count", edges=[0, 2, 4])
study("Summed soft track activity (SoftActivityJetHT2)", g("SoftActivityJetHT2"), "GeV")
study("Tracks fitted to the collision point (PV_ndof)", g("PV_ndof"), "degrees of freedom")
study("Jets in the event (nJet)", g("nJet"), "count", edges=[0, 1])
study("Number of collisions in the crossing (PV_npvs)", g("PV_npvs"), "count", nq=3)
print("\n=== Companions test: is anything else produced together with the pair? ===")
study("Missing momentum (MET_pt): invisible particles produced with the pair", g("MET_pt"), "GeV")
study("Isolated tracks besides the photons (nIsoTrack)", g("nIsoTrack"), "count", edges=[0, 1])
study("Electrons plus muons in the event (nElectron + nMuon)", g("nElectron") + g("nMuon"), "count", edges=[0, 1])
study("Photon candidates in the event (nPhoton): more than two would mean a third photon", g("nPhoton"), "count", edges=[2, 3])
