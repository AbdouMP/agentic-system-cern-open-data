"""Numbers and figures of the paper on the two-photon excess near 197 GeV in ATLAS and CMS open data.
Reads the reduced tables in ../out/auto, writes figs/*.pdf|png and results.json. Re-run when more files are read.
Figure policy: white, equal boxed panels, about three ticks per axis, no point markers, lines to the box edges."""
import os, sys, json, glob
import numpy as np
from scipy import stats
from scipy.optimize import minimize
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle, Circle, Wedge, Arc
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "autosearch"))
import scan
OUT = os.path.join(HERE, "..", "out", "auto"); FIG = os.path.join(HERE, "figs")
A_COL, C_COL, INK, GREY = "#257de0", "#f47230", "#222222", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.linewidth": 1.0, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42})
RA = scan.CHANNELS["atlas_gamgam"]["res"]; RC = scan.CHANNELS["cms_gamgam"]["res"]; M0 = 197.0
R = {}


def fit(m, res, g, nw=2, span=12, lo=None, orders=(2, 3, 4)):
    a = g - span * res if lo is None else max(lo, g - span * res)
    edges = np.arange(a, g + span * res + 1e-9, res / 2); h, _ = np.histogram(m, edges); x = .5 * (edges[1:] + edges[:-1]); sig = abs(x - g) < nw * res; out = []; mus = []
    for o in orders:
        u = (x - x.mean()) / (x.max() - x.min()); A = np.vander(u, o + 1, increasing=True)
        f = lambda p: (np.exp(A[~sig] @ p) - h[~sig] * (A[~sig] @ p)).sum()
        p0 = np.zeros(o + 1); p0[0] = np.log(max(h.mean(), .5)); mu = np.exp(A @ minimize(f, p0, method="BFGS").x); mus.append(mu); out.append((h[sig].sum(), mu[sig].sum()))
    o = np.array(out); z = (o[:, 0] - o[:, 1]) / np.sqrt(np.maximum(o[:, 1], 1)); i = int(np.argsort(z)[len(z) // 2])
    return dict(obs=int(o[0, 0]), bkg=float(o[i, 1]), exc=float(o[0, 0] - o[i, 1]), z=float(z[i]), zlo=float(z.min()), zhi=float(z.max()), x=x, h=h, mu=mus[i], sig=sig)


def num(d): return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k not in ("x", "h", "mu", "sig")}


def box(ax, n=3):
    for s in ax.spines.values(): s.set_visible(True)
    if LINE and hasattr(ax, "_line_xlim"): ax.set_xlim(*ax._line_xlim)
    ax.xaxis.set_major_locator(MaxNLocator(n)); ax.yaxis.set_major_locator(MaxNLocator(n)); ax.tick_params(length=3, width=0.8); ax.set_box_aspect(0.72)


def panels(n, w=2.9):
    fig, axs = plt.subplots(1, n, figsize=(w * n + 0.5, w * 0.72 + 0.75)); fig.subplots_adjust(left=0.5 / (w * n + 0.5) + 0.05, right=0.985, bottom=0.22, top=0.86, wspace=0.40)
    return fig, np.atleast_1d(axs)


LINE = bool(os.environ.get("LINE"))   # LINE=1: histograms drawn as continuous lines through the bin centres (no box-like steps); files get the suffix _line
def save(fig, name):
    name = name + ("_line" if LINE else ""); fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"), dpi=450); plt.close(fig)


def step(ax, x, y, col, lw=1.7, **k):
    if LINE: ax.plot(x, y, color=col, lw=lw, **k); ax._line_xlim = (x[0], x[-1]); return   # the line ends on the frame (see box)
    dx = x[1] - x[0]; ax.step(np.r_[x - dx / 2, x[-1] + dx / 2], np.r_[y, y[-1]], where="post", color=col, lw=lw, **k)


# ------------------------------------------------------------------ data
ra, ca, na, fa = scan.load("atlas_gamgam"); A = ra[scan.CHANNELS["atlas_gamgam"]["cut"](ra, ca)]
rc, cc, nc, fc = scan.load("cms_gamgam"); C = rc[scan.CHANNELS["cms_gamgam"]["cut"](rc, cc)]
R["atlas"] = dict(files=fa, events=int(na), pairs=int(len(ra)), selected=int(len(A))); R["cms"] = dict(files=fc, events=int(nc), pairs=int(len(rc)), selected=int(len(C)))
G = json.load(open(os.path.join(HERE, "..", "autosearch", "cms_golden_2016.json")))
def good(run, lumi):
    out = np.zeros(len(run), bool)
    for i, (r_, l) in enumerate(zip(run.astype(int), lumi.astype(int))):
        for a_, b_ in G.get(str(r_), ()):
            if a_ <= l <= b_: out[i] = True; break
    return out
def table(folder):
    fs = sorted(glob.glob(os.path.join(OUT, folder, "*.npz"))); t = [np.load(f, allow_pickle=True) for f in fs]; c = {k: i for i, k in enumerate(t[0]["cols"])}
    return np.concatenate([x["rows"] for x in t]), c, len(fs), sum(int(x["n_events"]) for x in t)
c3, k3, f3, n3 = table("cms_gamgam3"); c3 = c3[c3[:, k3["trig"]] != 0]; ok3 = good(c3[:, k3["run"]], c3[:, k3["lumi"]]); R["cms"]["certified_fraction"] = round(float(ok3.mean()), 3); C3 = c3[ok3]
a3, j3, fa3, _ = table("atlas_gamgam3"); R["atlas"]["third_pass_files"] = fa3
c2, k2, _, _ = table("cms_gamgam2"); m2 = c2[:, k2["mass"]]; c2 = c2[(c2[:, k2["trig"]] != 0) & (c2[:, k2["pt1"]] > m2 / 3) & (c2[:, k2["pt2"]] > m2 / 4)]

# ------------------------------------------------------------------ Higgs validation
fig, axs = panels(2)
for ax, (nm, T, c, res, col) in zip(axs, (("ATLAS", A, ca, RA, A_COL), ("CMS", C, cc, RC, C_COL))):
    f = fit(T[:, c["mass"]], res(125.1), 125.1); R.setdefault("higgs", {})[nm] = num(f)
    step(ax, f["x"], f["h"] - f["mu"], col); ax.axhline(0, color=GREY, lw=0.7); ax.set_xlim(f["x"][0] - (f["x"][1] - f["x"][0]) / 2, f["x"][-1] + (f["x"][1] - f["x"][0]) / 2)
    ax.set_title(f"{nm}: {f['obs']} obs., {f['bkg']:.0f} exp.", fontsize=9.5, loc="left"); ax.set_xlabel("two-photon mass (GeV)"); box(ax)
axs[0].set_ylabel("events − fit"); save(fig, "fig_higgs")

# ------------------------------------------------------------------ scan in the low pair-momentum slice
grid = np.concatenate([np.arange(135, 200, 1.0), np.arange(200, 271, 2.0)])   # above the Higgs peak, up to where both samples keep 300 pairs per fit
def zscan(m, res):
    z = np.array([fit(m, res(g), g)["z"] if (abs(m - g) < 12 * res(g)).sum() > 300 else np.nan for g in grid]); s = max(1.0, 1.4826 * np.nanmedian(abs(z - np.nanmedian(z)))); return z, s
za, sa = zscan(A[A[:, ca["ptpair"]] < 5, ca["mass"]], RA); zc, sc = zscan(C[C[:, cc["ptpair"]] < 5, cc["mass"]], RC); comb = (za / sa + zc / sc) / np.sqrt(2)
i = int(np.nanargmax(comb)); R["scan"] = dict(spread_atlas=round(sa, 2), spread_cms=round(sc, 2), best_mass=float(grid[i]), best_comb=round(float(comb[i]), 2), z_atlas_cal=round(float(za[i] / sa), 2), z_cms_cal=round(float(zc[i] / sc), 2),
                 n_masses=int(len(grid)), second=[(float(grid[j]), round(float(comb[j]), 2)) for j in np.argsort(-np.nan_to_num(comb, nan=-9))[:8]])
fig, axs = panels(3)
for ax, (nm, z, col) in zip(axs, (("ATLAS", za / sa, A_COL), ("CMS", zc / sc, C_COL), ("ATLAS and CMS combined", comb, INK))):
    ax.plot(grid, z, color=col, lw=1.6); ax.axhline(0, color=GREY, lw=0.7); ax.set_xlim(grid[0], grid[-1]); ax.set_ylim(-4.5, 5.5); ax.set_title(nm, fontsize=9.5, loc="left"); ax.set_xlabel("two-photon mass (GeV)"); box(ax)
axs[0].set_ylabel("local significance (σ)"); save(fig, "fig_scan")

# ------------------------------------------------------------------ the spectra at 197 GeV
SL = {}
def slices(T, c, res, extra=None):
    m = T[:, c["mass"]]; pp = T[:, c["ptpair"]]; o = {}
    for lab, k in (("lt5", pp < 5), ("lt3", pp < 3), ("3to5", (pp >= 3) & (pp < 5)), ("5to10", (pp >= 5) & (pp < 10)), ("5to20", (pp >= 5) & (pp < 20)), ("gt20", pp >= 20), ("all", pp >= 0)):
        if k.sum() > 200: o[lab] = num(fit(m[k], res, M0))
    return o
R["m197"] = dict(atlas=slices(A, ca, RA(M0)), cms_all=slices(C, cc, RC(M0)), cms_certified=slices(C3, k3, RC(M0)))
fig, axs = panels(2)
for ax, (nm, m, res, col) in zip(axs, (("ATLAS", A[A[:, ca["ptpair"]] < 5, ca["mass"]], RA(M0), A_COL), ("CMS (certified)", C3[C3[:, k3["ptpair"]] < 5, k3["mass"]], RC(M0), C_COL))):
    f = fit(m, res, M0, orders=(3,)); x, h = f["x"], f["h"]; x2 = x.reshape(-1, 2).mean(1) if len(x) % 2 == 0 else x[:-1].reshape(-1, 2).mean(1); h2 = h[:len(h) // 2 * 2].reshape(-1, 2).sum(1); mu2 = f["mu"][:len(h) // 2 * 2].reshape(-1, 2).sum(1)
    step(ax, x2, h2, col); ax.plot(x2, mu2, color=INK, lw=1.3); ax.axvspan(M0 - 2 * res, M0 + 2 * res, color=col, alpha=0.10, lw=0)
    ff = fit(m, res, M0); ax.set_xlim(x2[0] - (x2[1] - x2[0]) / 2, x2[-1] + (x2[1] - x2[0]) / 2); ax.set_ylim(0, None); ax.set_title(f"{nm.replace(' (certified)', '')}: {ff['obs']} obs., {ff['bkg']:.0f} exp.", fontsize=9.5, loc="left"); ax.set_xlabel("two-photon mass (GeV)"); box(ax)
axs[0].set_ylabel("pairs per bin"); save(fig, "fig_spectrum197")

# ------------------------------------------------------------------ excess against pair momentum
e = np.arange(0, 11, 1.0); fig, axs = panels(2); prof = {}
for ax, (nm, T, c, res, col) in zip(axs, (("ATLAS", A, ca, RA(M0), A_COL), ("CMS (certified)", C3, k3, RC(M0), C_COL))):
    m = T[:, c["mass"]]; pp = T[:, c["ptpair"]]; k = pp < 10; m, pp = m[k], pp[k]; win = abs(m - M0) < 2 * res; sb = (abs(m - M0) > 2 * res) & (abs(m - M0) < 12 * res); sc_ = fit(m, res, M0)["bkg"] / sb.sum()
    hw = np.histogram(pp[win], e)[0]; hs = np.histogram(pp[sb], e)[0] * sc_; prof[nm] = (hw, hs); R.setdefault("ptprofile", {})[nm] = dict(excess=np.round(hw - hs, 1).tolist(), pull=np.round((hw - hs) / np.sqrt(np.maximum(hs, 1)), 1).tolist())
    step(ax, .5 * (e[1:] + e[:-1]), hw - hs, col); ax.fill_between(*((.5 * (e[1:] + e[:-1]), -np.sqrt(hs), np.sqrt(hs)) if LINE else (np.repeat(e, 2)[1:-1], np.repeat(-np.sqrt(hs), 2), np.repeat(np.sqrt(hs), 2))), color=GREY, alpha=0.22, lw=0)
    ax.axhline(0, color=GREY, lw=0.7); ax.set_xlim(0, 10); ax.set_title(nm, fontsize=9.5, loc="left"); ax.set_xlabel("pair transverse momentum (GeV)"); box(ax)
axs[0].set_ylabel("events − expectation"); save(fig, "fig_ptpair")
(aw, as_), (cw, cs) = prof["ATLAS"], prof["CMS (certified)"]; ea, ec = (aw - as_)[:5], (cw - cs)[:5]; fsc = ea.sum() / ec.sum(); d = ea - fsc * ec; err = np.sqrt(as_[:5] + fsc ** 2 * cs[:5]); chi = float(((d / err) ** 2).sum())
R["shape"] = dict(chi2=round(chi, 1), ndf=4, p=float(stats.chi2.sf(chi, 4)))

# ------------------------------------------------------------------ stability in time
fig, axs = panels(2)
for ax, (nm, T, c, res, col) in zip(axs, (("ATLAS", A, ca, RA(M0), A_COL), ("CMS (certified)", C3, k3, RC(M0), C_COL))):
    k = T[:, c["ptpair"]] < 5; m = T[k, c["mass"]]; run = T[k, c["run"]]; f = fit(m, res, M0); sbk = (abs(m - M0) > 2 * res) & (abs(m - M0) < 12 * res); fr = f["bkg"] / sbk.sum(); nb = 12; ed = np.quantile(run, np.linspace(0, 1, nb + 1)); ed[-1] += 1; ex = []; pl = []
    for i in range(nb):
        b = (run >= ed[i]) & (run < ed[i + 1]); mm = m[b]; s_ = ((abs(mm - M0) > 2 * res) & (abs(mm - M0) < 12 * res)).sum(); o_ = (abs(mm - M0) < 2 * res).sum(); ex.append(o_ - fr * s_); pl.append((o_ - fr * s_) / np.sqrt(fr * s_ + fr * fr * s_))
    p = np.array(pl); chi = float(((p - p.mean()) ** 2).sum()); R.setdefault("time", {})[nm] = dict(excess=np.round(ex, 1).tolist(), positive=int((np.array(ex) > 0).sum()), chi2=round(chi, 1), ndf=nb - 1, p=round(float(stats.chi2.sf(chi, nb - 1)), 3))
    step(ax, np.arange(1, nb + 1), np.array(ex), col); ax.axhline(0, color=GREY, lw=0.7); ax.set_xlim(0.5, nb + 0.5); ax.set_title(nm, fontsize=9.5, loc="left"); ax.set_xlabel("time block"); box(ax)
axs[0].set_ylabel("events − expectation"); save(fig, "fig_time")

# ------------------------------------------------------------------ where the photons hit
fig, axs = panels(2); fig.subplots_adjust(right=0.90, wspace=0.55)
for ax, (nm, T, c, res, emax) in zip(axs, (("ATLAS", a3, j3, RA(M0), 2.4), ("CMS (certified)", C3, k3, RC(M0), 2.5))):
    T = T[T[:, c["ptpair"]] < 5]; m = T[:, c["mass"]]; win = abs(m - M0) < 2 * res; sb = (abs(m - M0) > 2 * res) & (abs(m - M0) < 12 * res)
    E = np.r_[T[win, c["eta1"]], T[win, c["eta2"]]]; P = np.r_[T[win, c["phi1"]], T[win, c["phi2"]]]; Es = np.r_[T[sb, c["eta1"]], T[sb, c["eta2"]]]; Ps = np.r_[T[sb, c["phi1"]], T[sb, c["phi2"]]]
    eb, pb = np.linspace(-emax, emax, 11), np.linspace(-np.pi, np.pi, 13); H = np.histogram2d(E, P, [eb, pb])[0]; S = np.histogram2d(Es, Ps, [eb, pb])[0] * win.sum() / sb.sum()
    pv = np.array([stats.poisson.sf(h - 1, max(s, 0.05)) for h, s in zip(H.flat, S.flat)]); i = int(pv.argmin())
    R.setdefault("maps", {})[nm] = dict(window=int(win.sum()), sideband=int(sb.sum()), worst_obs=int(H.flat[i]), worst_exp=round(float(S.flat[i]), 1), anywhere=round(float(min(1, pv[i] * H.size)), 2))
    im = ax.pcolormesh(eb, pb, H.T, cmap="jet", vmin=0, vmax=max(4, H.max()), rasterized=True); ax.set_title(nm, fontsize=9.5, loc="left"); ax.set_xlabel("photon pseudorapidity"); box(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.locator = MaxNLocator(3, integer=True); cb.update_ticks(); cb.outline.set_linewidth(0.8)
axs[0].set_ylabel("photon azimuth (rad)"); save(fig, "fig_maps")

# ------------------------------------------------------------------ quality of the photons, jets, angles
def ks(T, c, res, cols):
    T = T[T[:, c["ptpair"]] < 5]; m = T[:, c["mass"]]; win = abs(m - M0) < 2 * res; sb = (abs(m - M0) > 2 * res) & (abs(m - M0) < 12 * res)
    return {k: dict(window=round(float(np.median(T[win, c[k]])), 4), sideband=round(float(np.median(T[sb, c[k]])), 4), p=round(float(stats.ks_2samp(T[win, c[k]], T[sb, c[k]]).pvalue), 2)) for k in cols}
R["quality"] = dict(cms=ks(C3, k3, RC(M0), ("r9_1", "r9_2", "sieie1", "sieie2", "hoe1", "hoe2", "iso1", "iso2", "npv")), atlas=ks(a3, j3, RA(M0), ("ptcone1", "ptcone2", "etcone1", "etcone2", "met", "njet")))
def sub(T, c, res, sel): return {k: num(fit(T[v, c["mass"]], res, M0)) for k, v in sel.items() if v.sum() > 150}
pp = c2[:, k2["ptpair"]]; aco = 1 - c2[:, k2["dphi"]] / np.pi
R["cms_split"] = sub(c2, k2, RC(M0), {"nojet": (pp < 5) & (c2[:, k2["njet30"]] == 0), "jet": (pp < 5) & (c2[:, k2["njet30"]] >= 1), "aco_lt005": (pp < 10) & (aco < 0.005), "aco_005_01": (pp < 10) & (aco >= 0.005) & (aco < 0.01), "runG": (pp < 5) & (c2[:, k2["run"]] < 280919), "runH": (pp < 5) & (c2[:, k2["run"]] >= 280919)})
pa = a3[:, j3["ptpair"]]; acoa = 1 - np.abs(np.mod(a3[:, j3["phi1"]] - a3[:, j3["phi2"]] + np.pi, 2 * np.pi) - np.pi) / np.pi
R["atlas_split"] = sub(a3, j3, RA(M0), {"lt5": pa < 5, "nojet": (pa < 5) & (a3[:, j3["njet"]] == 0), "jet": (pa < 5) & (a3[:, j3["njet"]] >= 1), "aco_lt005": (pa < 5) & (acoa < 0.005), "aco_005_01": (pa < 5) & (acoa >= 0.005) & (acoa < 0.01), "aco_gt01": (pa < 5) & (acoa >= 0.01), "lt3": pa < 3, "3to5": (pa >= 3) & (pa < 5)})
# collision-point sensitivity in CMS
tf = lambda x: np.tanh(x) / np.cosh(x); D = np.abs(tf(C3[:, k3["eta1"]]) - tf(C3[:, k3["eta2"]])); p3 = C3[:, k3["ptpair"]]
R["vertex"] = sub(C3, k3, RC(M0), {"insens_3to5": (D < 0.3) & (p3 >= 3) & (p3 < 5), "sens_3to5": (D > 0.5) & (p3 >= 3) & (p3 < 5), "insens_lt3": (D < 0.3) & (p3 < 3), "sens_lt3": (D > 0.5) & (p3 < 3)})

# ------------------------------------------------------------------ electron pairs with the photon selection
fig, axs = panels(2); g2 = np.arange(150, 261, 2.0)
for ax, (nm, folder, res, col) in zip(axs, (("ATLAS", "atlas_ee", lambda g: 0.016 * g + 0.3, A_COL), ("CMS", "cms_ee", lambda g: 0.012 * g + 0.3, C_COL))):
    T, c, nf, ne = table(folder); m = T[:, c["mass"]]; k = m > 120
    if "qprod" in c: k &= T[:, c["qprod"]] < 0
    pc = k & (T[:, c["pt1"]] > 0.35 * m) & (T[:, c["pt2"]] > 0.25 * m); lo = pc & (T[:, c["ptpair"]] < 5)
    R.setdefault("ee", {})[nm] = dict(files=nf, events=int(ne), all=num(fit(m[k], res(M0), M0, lo=125)), cuts=num(fit(m[pc], res(M0), M0, lo=125)), lowpt=num(fit(m[lo], res(M0), M0, lo=125)))
    z = np.array([fit(m[lo], res(g), g, lo=125)["z"] for g in g2]); ax.plot(g2, z, color=col, lw=1.6); ax.axhline(0, color=GREY, lw=0.7); ax.axvline(M0, color=GREY, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(g2[0], g2[-1]); ax.set_ylim(-4.5, 4.5); ax.set_title(f"{nm}: electron pairs", fontsize=9.5, loc="left"); ax.set_xlabel("pair mass (GeV)"); box(ax)
axs[0].set_ylabel("local significance (σ)"); save(fig, "fig_electrons")

# ------------------------------------------------------------------ Z + photon
try:
    T, c, nf, ne = table("cms_mumugamma"); zsel = abs(T[:, c["m_ll"]] - 91.2) < 10; r_ = lambda g: 0.015 * g + 0.5
    R["zgamma"] = dict(files=nf, events=int(ne), all=num(fit(T[zsel, c["m_llg"]], r_(M0), M0, span=10, lo=125, orders=(1, 2, 3))), lowpt=num(fit(T[zsel & (T[:, c["pt_llg"]] < 10), c["m_llg"]], r_(M0), M0, span=10, lo=125, orders=(1, 2, 3))))
except Exception as exc: R["zgamma"] = dict(error=str(exc)[:80])

# ------------------------------------------------------------------ the published ATLAS spectrum of the whole Run 2
pth = os.path.join(HERE, "..", "..", "inspire", "s152", "atlas_2102.13405_spectrum_1GeV.csv"); rows = [l.split(",") for l in open(pth) if l[0].isdigit()]
x = np.array([float(r[0]) for r in rows]); h = np.array([float(r[3]) for r in rows]); k = (x > 150) & (x < 260); x, h = x[k], h[k]
def pub(g, res=RA(M0)):
    s = (x > max(150, g - 12 * res)) & (x < g + 12 * res); xs, hs = x[s], h[s]; sig = abs(xs - g) < 2 * res; out = []
    for o in (2, 3, 4, 5):
        u = (xs - xs.mean()) / (xs.max() - xs.min()); Am = np.vander(u, o + 1, increasing=True); f = lambda p: (np.exp(Am[~sig] @ p) - hs[~sig] * (Am[~sig] @ p)).sum()
        p0 = np.zeros(o + 1); p0[0] = np.log(hs.mean()); mu = np.exp(Am @ minimize(f, p0, method="BFGS").x); out.append((hs[sig].sum(), mu[sig].sum(), mu, xs, hs))
    z = [(a - b) / np.sqrt(b) for a, b, *_ in out]; i = int(np.argsort(z)[1]); return out[i], z
(ob, bk, mu, xs, hs), z = pub(M0); R["published"] = dict(obs=int(ob), bkg=round(float(bk)), exc=round(float(ob - bk)), z=round(float(np.sort(z)[1]), 2), zlo=round(float(min(z)), 2), zhi=round(float(max(z)), 2),
                                                        zrange=[round(float(np.sort(pub(g)[1])[1]), 2) for g in (193, 195, 197, 199, 201)], limit_200_obs=4.41, limit_200_exp=4.13)
fig, axs = panels(2); step(axs[0], xs, hs, INK, lw=1.0); axs[0].plot(xs, mu, color=A_COL, lw=0.9); axs[0].set_xlim(xs[0] - .5, xs[-1] + .5); axs[0].set_title("ATLAS, 139 fb$^{-1}$ (published)", fontsize=9.5, loc="left"); axs[0].set_ylabel("pairs per GeV")
step(axs[1], xs, (hs - mu) / np.sqrt(mu), INK, lw=1.0); axs[1].axhline(0, color=GREY, lw=0.7); axs[1].axvspan(M0 - 2 * RA(M0), M0 + 2 * RA(M0), color=A_COL, alpha=0.10, lw=0); axs[1].set_xlim(xs[0] - .5, xs[-1] + .5); axs[1].set_ylim(-4.5, 4.5)
axs[1].set_title("data − fit, in units of σ", fontsize=9.5, loc="left")
for ax in axs: ax.set_xlabel("two-photon mass (GeV)"); box(ax)
save(fig, "fig_published")

# ------------------------------------------------------------------ diagrams
def flow():
    fig = plt.figure(figsize=(6.3, 5.2)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    def bx(x, y, w, h, title, sub, col=INK):
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=col, lw=1.1)); ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.5, color=INK, weight="bold"); ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7, color="#444444")
    def arrow(x, y0, y1): ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9))
    h = 10.5; ys = [86, 69, 52, 35, 18, 1]
    bx(6, ys[0], 40, h, "ATLAS open data", "2015–16, 36 fb⁻¹, 16 two-photon files", A_COL); bx(54, ys[0], 40, h, "CMS open data", "2016 G–H, 16 fb⁻¹, 133 files", C_COL)
    bx(6, ys[1], 40, h, "Column-only remote reading", "photon columns, quality list applied", A_COL); bx(54, ys[1], 40, h, "Column-only remote reading", "photon columns, certified luminosity blocks", C_COL)
    for x in (26, 74): arrow(x, ys[0], ys[1] + h); arrow(x, ys[1], ys[2] + h)
    bx(6, ys[2], 88, h, "Photon-pair selection", "two tight isolated photons, momenta above fixed fractions of the pair mass")
    bx(6, ys[3], 88, h, "Kinematic slices", "pair transverse momentum, photon angles, detector region")
    bx(6, ys[4], 88, h, "Mass scan with sideband fits", "local significance at each mass, calibrated on the scatter of the scan")
    bx(6, ys[5], 88, h, "Two-experiment coincidence and cross-checks", "same mass in both experiments; time, position, quality, control channels")
    for i in (2, 3, 4): arrow(50, ys[i], ys[i + 1] + h)
    save(fig, "fig_workflow")


def detector():
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.75)); fig.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.92, wspace=0.08)
    ax = axs[0]; ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.75, 1.25); ax.set_xticks([]); ax.set_yticks([])
    for r0, r1, fc in ((0.86, 1.08, "#e9e9e9"), (0.62, 0.84, "#cfd8e6"), (0.42, 0.60, "#ffe2cf"), (0.0, 0.40, "#f6f6f6")):
        ax.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, fc=fc, ec=INK, lw=0.7))
    ang = np.deg2rad(38); ang2 = ang + np.pi - np.deg2rad(9)
    for a_ in (ang, ang2): ax.plot([0, 0.42 * np.cos(a_)], [0, 0.42 * np.sin(a_)], color=INK, lw=1.1, ls=(0, (4, 2)))
    for a_ in (ang, ang2): ax.add_patch(Wedge((0, 0), 0.60, np.rad2deg(a_) - 4, np.rad2deg(a_) + 4, width=0.18, fc=C_COL, ec="none"))
    ax.add_patch(Arc((0, 0), 0.5, 0.5, theta1=np.rad2deg(ang), theta2=np.rad2deg(ang2), color=INK, lw=0.8)); ax.text(-0.09, 0.33, "Δφ", fontsize=8, ha="center")
    ax.set_title("View along the beam", fontsize=9.5, loc="left")
    for y, lab, fc in ((-1.02, "tracker", "#f6f6f6"), (-1.16, "electromagnetic calorimeter", "#ffe2cf")): pass
    hnd = [Rectangle((0, 0), 1, 1, fc=f, ec=INK, lw=0.6) for f in ("#f6f6f6", "#ffe2cf", "#cfd8e6", "#e9e9e9")]
    ax.legend(hnd, ["tracker", "electromagnetic calorimeter", "hadron calorimeter", "muon system"], loc="lower center", ncol=2, fontsize=6.5, frameon=False, handlelength=1.2, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    ax = axs[1]; ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.75, 1.25); ax.set_xticks([]); ax.set_yticks([])
    ax.plot([-1.25, 1.25], [0, 0], color=GREY, lw=0.8)
    for s in (1, -1): ax.add_patch(Rectangle((-1.0, s * 0.62 - (0.18 if s < 0 else 0)), 2.0, 0.18, fc="#ffe2cf", ec=INK, lw=0.7))
    hit1, hit2 = (0.55, 0.62), (-0.35, -0.62)
    for zv, col, ls in ((-0.12, INK, "-"), (0.30, A_COL, (0, (4, 2)))):
        for hx, hy in (hit1, hit2): ax.plot([zv, hx], [0, hy], color=col, lw=1.1, ls=ls)
        ax.add_patch(Circle((zv, 0), 0.03, fc=col, ec="none", zorder=5))
    ax.text(-1.18, 0.06, "beam", fontsize=7, color="#555555")
    ax.set_title("View from the side", fontsize=9.5, loc="left")
    ax.legend([plt.Line2D([], [], color=INK, lw=1.1), plt.Line2D([], [], color=A_COL, lw=1.1, ls=(0, (4, 2)))], ["direction from the true collision point", "direction from an assumed collision point"], loc="lower center", fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    for ax in axs:
        ax.set_aspect("equal")
        for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.8)
    save(fig, "fig_detector")
flow(); detector()
if not LINE: json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps(R))
