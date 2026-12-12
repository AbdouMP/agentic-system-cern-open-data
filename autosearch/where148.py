"""Where does the 148 GeV two-photon excess of ATLAS live? Split the ATLAS pairs by every available quantity,
rank the slices, then test the SAME slices in CMS (independent data: no freedom left in the choice).
usage: where148.py [mass]"""
import sys, numpy as np, scan
from scipy.optimize import minimize
M0 = float(sys.argv[1]) if len(sys.argv) > 1 else 148.0


def test(m, res, m0=M0, nw=2):
    edges = np.arange(m0 - 12 * res, m0 + 12 * res + 1e-9, res / 2); h, _ = np.histogram(m, edges); x = .5 * (edges[1:] + edges[:-1]); sig = abs(x - m0) < nw * res
    out = []
    for o in (2, 3, 4):
        u = (x - x.mean()) / (x.max() - x.min()); A = np.vander(u, o + 1, increasing=True)
        f = lambda p: (np.exp(A[~sig] @ p) - h[~sig] * (A[~sig] @ p)).sum()
        p0 = np.zeros(o + 1); p0[0] = np.log(max(h.mean(), 1)); p = minimize(f, p0, method="BFGS").x; mu = np.exp(A @ p)
        out.append((h[sig].sum(), mu[sig].sum()))
    o = np.array(out); z = (o[:, 0] - o[:, 1]) / np.sqrt(o[:, 1])
    return int(o[0, 0]), float(np.median(o[:, 1])), float(np.median(z)), float(z.min()), float(z.max())


def slices(R, c, barrel):
    m = R[:, c["mass"]]; pp = R[:, c["ptpair"]]; e1, e2 = abs(R[:, c["eta1"]]), abs(R[:, c["eta2"]])
    dy = abs(R[:, c["eta1"]] - R[:, c["eta2"]]); cst = np.tanh(dy / 2)      # |cos(theta*)| of the pair
    bal = R[:, c["pt2"]] / R[:, c["pt1"]]
    s = {"all": np.ones(len(R), bool),
         "pair momentum < 5": pp < 5, "pair momentum 5-20": (pp >= 5) & (pp < 20), "pair momentum 20-60": (pp >= 20) & (pp < 60), "pair momentum > 60": pp >= 60,
         "both central": (e1 < barrel) & (e2 < barrel), "one forward": (e1 < barrel) ^ (e2 < barrel), "both forward": (e1 >= barrel) & (e2 >= barrel),
         "|cos theta*| < 0.3": cst < 0.3, "|cos theta*| 0.3-0.6": (cst >= 0.3) & (cst < 0.6), "|cos theta*| > 0.6": cst >= 0.6,
         "balanced pt2/pt1 > 0.8": bal > 0.8, "unbalanced pt2/pt1 < 0.8": bal <= 0.8}
    for k, lab in (("njet", "jets"), ("nbjet", "b-jets"), ("nlep", "leptons")):
        if k in c:
            s[f"0 {lab}"] = R[:, c[k]] == 0; s[f">=1 {lab}"] = R[:, c[k]] >= 1
            if k == "njet": s[">=2 jets"] = R[:, c[k]] >= 2
    if "met" in c: s["missing energy > 50"] = R[:, c["met"]] > 50; s["missing energy < 20"] = R[:, c["met"]] < 20
    return m, s


if __name__ == "__main__":
    ra, ca, na, fa = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
    rc, cc, nc, fc = scan.load("cms_gamgam"); C = rc[scan.CHANNELS["cms_gamgam"]["cut"](rc, cc)]
    print(f"ATLAS {fa} files {len(A)} pairs (columns {list(ca)}); CMS {fc} files {len(C)} pairs; mass {M0}")
    ma, sa = slices(A, ca, 1.37); mc, sc = slices(C, cc, 1.4442)
    ra_, rc_ = scan.CHANNELS["atlas_gamgam"]["res"](M0), scan.CHANNELS["cms_gamgam"]["res"](M0)
    print(f"{'slice':28s} | ATLAS obs   bkg   excess  Z (range)        | CMS obs   bkg   excess  Z (range)")
    for k in sa:
        a = test(ma[sa[k]], ra_); line = f"{k:28s} | {a[0]:6d} {a[1]:7.0f} {a[0]-a[1]:+6.0f}  {a[2]:+.2f} ({a[3]:+.1f}..{a[4]:+.1f})"
        if k in sc and sc[k].sum() > 500:
            b = test(mc[sc[k]], rc_); line += f" | {b[0]:6d} {b[1]:7.0f} {b[0]-b[1]:+6.0f}  {b[2]:+.2f} ({b[3]:+.1f}..{b[4]:+.1f})"
        print(line)
