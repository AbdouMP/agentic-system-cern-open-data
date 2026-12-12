"""Common spectral structure between ATLAS 2015-16, CMS 2016 and CMS 2012 (pair momentum < 5 GeV)? Exploratory; paper not touched.
Non-overlapping 2 GeV bins, 155-255 GeV. Residuals R = (N - B)/sqrt(B) against one smooth global fit per sample
(exponential of a 2nd-order polynomial). Pairwise cross-correlation for mass shifts -14..+14 GeV. Coincidence scan: sliding
10 GeV windows; joint = sum of the window pulls / sqrt(n). Everything calibrated with independent background-only pseudo-experiments
that repeat the same fits and the same scan (global probabilities over the whole range)."""
import os, sys, json, numpy as np
sys.argv = sys.argv[:1]
import bkgcheck as BK
E = np.arange(155, 255 + 1e-9, 2.0); X = .5 * (E[1:] + E[:-1]); U = (X - 205) / 50.0; NB = len(X); W = 5; SH = np.arange(-7, 8)
def fit(h):
    w = np.sqrt(np.maximum(h, 1)); p = np.polyfit(U, np.log(np.maximum(h, 0.5)), 2, w=w)
    for _ in range(4):                                   # a few Poisson-likelihood (iteratively reweighted) steps
        mu = np.exp(np.polyval(p, U)); z = np.polyval(p, U) + (h - mu) / mu; p = np.polyfit(U, z, 2, w=np.sqrt(mu))
    return np.exp(np.polyval(p, U))
def resid(h): mu = fit(h); return (h - mu) / np.sqrt(mu), mu
def xcorr(a, b):
    out = []
    for s in SH:
        x, y = (a[:NB - s], b[s:]) if s >= 0 else (a[-s:], b[:NB + s]); out.append(float(np.corrcoef(x, y)[0, 1]))
    return np.array(out)
def windows(h, mu): c = np.cumsum(np.r_[0, h]); m = np.cumsum(np.r_[0, mu]); o = c[W:] - c[:-W]; b = m[W:] - m[:-W]; return (o - b) / np.sqrt(b)
def stats(H):
    R = {}; Z = {}
    for n, h in H.items(): r, mu = resid(h); R[n] = r; Z[n] = windows(h, mu)
    n = list(H); pairs = [(n[0], n[1]), (n[0], n[2]), (n[1], n[2])]; C = {f"{a} vs {b}": xcorr(R[a], R[b]) for a, b in pairs}
    z3 = sum(Z.values()) / np.sqrt(3); z13 = (Z[n[0]] + Z[n[1]]) / np.sqrt(2); mn3 = np.min(list(Z.values()), axis=0); mn13 = np.minimum(Z[n[0]], Z[n[1]])
    return R, Z, C, dict(z3=z3, z13=z13, mn3=mn3, mn13=mn13)
if __name__ == "__main__":
    S = BK.load(); H = {n: np.histogram(m, E)[0].astype(float) for n, (m, _, _) in S.items()}; names = list(H)
    R, Z, C, J = stats(H); wc = E[:NB - W + 1] + W          # window centres (GeV)
    print("Residuals in 10 GeV regions (pairs minus smooth fit, in sigma):")
    print("   region        " + "  ".join(f"{n:>20s}" for n in names) + "   joint (three)  joint (13 TeV)")
    for i in range(0, NB - W + 1, W):
        print(f"   {E[i]:.0f}-{E[i+W]:.0f} GeV  " + "  ".join(f"{Z[n][i]:+20.1f}" for n in names) + f"   {J['z3'][i]:+10.1f}   {J['z13'][i]:+12.1f}")
    print("\nCross-correlation of the residual spectra (2 GeV bins) against a mass shift:")
    print("   shift (GeV):                       " + " ".join(f"{2*s:+5d}" for s in SH))
    for k, c in C.items(): print(f"   {k:36s}" + " ".join(f"{v:+5.2f}" for v in c))
    i3 = int(J["z3"].argmax()); i13 = int(J["z13"].argmax()); im3 = int(J["mn3"].argmax()); im13 = int(J["mn13"].argmax())
    print(f"\nStrongest joint excess, three samples: window centred {wc[i3]:.0f} GeV, {J['z3'][i3]:+.2f}; two 13 TeV samples: {wc[i13]:.0f} GeV, {J['z13'][i13]:+.2f}")
    print(f"Window where the WEAKEST of the three is highest: {wc[im3]:.0f} GeV (weakest {J['mn3'][im3]:+.2f}); for the two 13 TeV samples: {wc[im13]:.0f} GeV (weakest {J['mn13'][im13]:+.2f})")
    print("Sliding windows where both 13 TeV samples are above +1.5 (centre, ATLAS, CMS 2016, CMS 2012):", [(float(wc[i]), round(float(Z[names[0]][i]), 1), round(float(Z[names[1]][i]), 1), round(float(Z[names[2]][i]), 1)) for i in range(len(wc)) if J["mn13"][i] > 1.5])
    print("Sliding windows where all three are above +1.0:", [(float(wc[i]), round(float(Z[names[0]][i]), 1), round(float(Z[names[1]][i]), 1), round(float(Z[names[2]][i]), 1)) for i in range(len(wc)) if J["mn3"][i] > 1.0])
    NT = int(os.environ.get("NT", 5000)); rng = np.random.default_rng(195); MU = {n: fit(H[n]) for n in H}; T = []
    for _ in range(NT):
        r, z, c, j = stats({n: rng.poisson(MU[n]).astype(float) for n in H}); T.append([j["z3"].max(), j["z13"].max(), j["mn3"].max(), j["mn13"].max()] + [c[k][7] for k in c] + [np.abs(c[k]).max() for k in c])
    T = np.array(T); p = lambda col, v: float((T[:, col] >= v).mean()); ks = list(C)
    print(f"\nCalibration with {NT} independent background-only pseudo-experiments (same fits, same scan over 155-255 GeV):")
    print(f"   joint excess of three as large anywhere: p = {p(0, J['z3'].max()):.4f} | of the two 13 TeV samples: p = {p(1, J['z13'].max()):.4f}")
    print(f"   weakest-of-three as high anywhere: p = {p(2, J['mn3'].max()):.4f} | weakest of the two 13 TeV samples: p = {p(3, J['mn13'].max()):.4f}")
    for i, k in enumerate(ks): print(f"   {k}: correlation at zero shift {C[k][7]:+.2f} (p = {p(4+i, C[k][7]):.3f}); largest at any shift {np.abs(C[k]).max():.2f} at {2*SH[int(np.abs(C[k]).argmax())]:+d} GeV (p = {p(7+i, np.abs(C[k]).max()):.3f})")
    json.dump(dict(regions={n: Z[n][::W].round(2).tolist() for n in names}, xcorr={k: v.round(3).tolist() for k, v in C.items()}, shifts=(2 * SH).tolist()), open(os.path.join(BK.HERE, "coincide.json"), "w"), indent=1)
