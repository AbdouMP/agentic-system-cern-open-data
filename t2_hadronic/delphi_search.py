"""Topic 2 on real data: search for Z -> gamma a, a -> jets in the DELPHI 1994 open data.

Steps
  1. Selection (same code for data and simulation): hadronic event, one isolated photon candidate
     (E > 5 GeV, less than 5% extra energy in a 20 degree cone), at least 5 charged particles, and a valid
     three-body kinematic solution. The mass recoiling against the photon is computed from that solution
     (photon and jet directions, jet velocities), not from the calorimeter energy.
  2. Data against the Pythia8 + DELPHI-like particle-level simulation: rate and spectrum.
  3. Bump hunt: for each mass hypothesis a Gaussian signal on a smooth background exp(polynomial of
     order 3), binned Poisson likelihood in a window around the hypothesis; the background parameters are
     fitted. 95% CL upper limit on the signal yield from the profile likelihood (one-sided, 2 Delta lnL = 2.71);
     expected limit from the same procedure applied to the background-only fit. Fit windows stop at 84 GeV,
     below the turn-over caused by the photon energy threshold; hypotheses are tested up to 76 GeV.
  4. Limit on BR(Z -> gamma a) x BR(a -> jets) = N95 / (efficiency x N_Z).
     Efficiency = particle-level simulation x (data / simulation photon rate); the second factor absorbs
     the photon reconstruction efficiency that the particle-level stand-in does not model. This is a
     provisional efficiency: the proper one needs the signal passed through the DELPHI detector simulation.

Writes out/delphi/search.json, out/delphi/spectrum.png, out/delphi/limits.png
"""
import os, sys, glob, json, math
import numpy as np
from scipy.optimize import minimize

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "delphi")
C = {n: i for i, n in enumerate(["egam", "cosg", "iso", "nch", "eang", "mrest", "ecm", "det", "y23", "spread"])}
BR_Z_HAD = 0.6991
HAD_TAG_EFF = 0.95        # efficiency of the hadronic tag for hadronic Z decays (round number)
BINW = 0.5
ORDER = 3            # order of the polynomial in the exponent of the background
M_EDGE = 84.0        # the spectrum turns over above this (photon energy threshold); fit windows stop here
M_MAX = 76.0         # highest mass hypothesis tested


def select(r):
    s = (r[:, C["iso"]] < 0.05) & (r[:, C["nch"]] >= 5) & (r[:, C["egam"]] > 5) & (r[:, C["eang"]] > 0) & (np.abs(r[:, C["cosg"]]) < 0.98)
    ratio = r[:, C["egam"]] / np.maximum(r[:, C["eang"]], 1e-6)
    return s & (ratio > 0.5) & (ratio < 1.6)


def mfit(r):
    s = r[:, C["ecm"]] ** 2
    return np.sqrt(np.maximum(s - 2 * r[:, C["ecm"]] * r[:, C["eang"]], 0.0))


def _ngen(d):
    return int(d["ngen"]) if "ngen" in d.files else int(d["n_all"])


def load_sim(pattern):
    rows, ngen, nhad = [], 0, 0
    for f in sorted(glob.glob(os.path.join(OUT, pattern))):
        d = np.load(f, allow_pickle=True)
        rows.append(d["rows"]); ngen += _ngen(d); nhad += int(d["n_hadronic"])
    return (np.concatenate(rows), ngen, nhad) if rows else (None, 0, 0)


def nll(par, x, n, sig_shape, nsig):
    u = (x - x.mean()) / (x.max() - x.min())
    mu = np.exp(np.polyval(par[::-1], u)) + nsig * sig_shape
    mu = np.maximum(mu, 1e-9)
    return float((mu - n * np.log(mu)).sum())


def profile(x, n, sig_shape, nsig, start):
    best = None
    for st in (start, [math.log(max(n.mean(), 0.5))] + [0.0] * ORDER):
        r = minimize(nll, st, args=(x, n, sig_shape, nsig), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=8000))
        if best is None or r.fun < best.fun:
            best = r
    return best.fun, best.x


def _scan(x, n, sig_shape):
    f0, p0 = profile(x, n, sig_shape, 0.0, [math.log(max(n.mean(), 0.5))] + [0.0] * ORDER)
    grid = np.linspace(-4.5 * n.sum() ** 0.5, 9 * n.sum() ** 0.5 + 10, 110)
    vals, p = [], p0
    for s in grid:
        f, p = profile(x, n, sig_shape, s, p)
        vals.append(f)
    vals = np.array(vals); i = int(np.argmin(vals)); shat = grid[i]; fmin = vals[i]
    z = math.sqrt(max(2 * (f0 - fmin), 0.0)) * (1 if shat > 0 else -1)
    ref = fmin if shat > 0 else f0
    up = grid[(grid > max(shat, 0.0)) & (2 * (vals - ref) > 2.71)]
    lim = float(up[0]) if len(up) else float(grid[-1])
    return lim, float(shat), z, p0


def upper_limit(x, n, sig_shape):
    """Observed 95% CL upper limit on the signal yield, best-fit yield, local significance, and the
    expected limit (same procedure on the background-only fit used as data)."""
    lim, shat, z, p0 = _scan(x, n, sig_shape)
    u = (x - x.mean()) / (x.max() - x.min())
    asim = np.exp(np.polyval(p0[::-1], u))
    exp_lim = _scan(x, asim, sig_shape)[0]
    return lim, shat, z, exp_lim, float(asim.sum())


def main():
    final = len(sys.argv) > 1 and sys.argv[1] == "final"
    if final:
        # all years, DELPHI's own detector simulation for signal and background
        dfiles = sorted(glob.glob(os.path.join(OUT, "delphi9[2-5].npz")))
        tag, bkg_pat, sig_pat, use_ratio = "_final", "delphimc9*.npz", "fullsim_{mode}_*.npz", False
    else:
        dfiles = [sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "delphi94.npz")]
        tag = sys.argv[2] if len(sys.argv) > 2 else ""
        bkg_pat, sig_pat, use_ratio = "sim_bkg_*.npz", "sim_{mode}_*.npz", True
    rows, nhad, nall, per_year = [], 0, 0, {}
    for dfile in dfiles:
        d = np.load(dfile, allow_pickle=True)
        rows.append(d["rows"]); nhad += int(d["n_hadronic"]); nall += int(d["n_all"])
        per_year[os.path.basename(dfile)[:-4]] = dict(events=int(d["n_all"]), hadronic=int(d["n_hadronic"]),
                                                      selected=int(select(d["rows"]).sum()))
    data = np.concatenate(rows)
    ds = data[select(data)]; md = mfit(ds)
    n_z = nhad / (BR_Z_HAD * HAD_TAG_EFF)
    for k, v in per_year.items():
        print(f"  {k}: {v['events']} events, {v['hadronic']} tagged hadronic, {v['selected']} selected "
              f"({v['selected'] / v['hadronic'] * 1000:.2f} per thousand)")
    print(f"DELPHI total: {nall} events, {nhad} tagged hadronic; {len(data)} photon candidates, {len(ds)} after the selection")

    bkg, ngen, nhad_sim = load_sim(bkg_pat)
    bs = bkg[select(bkg)]; mb = mfit(bs)
    scale = nhad / nhad_sim
    ratio = len(ds) / (len(bs) * scale)
    print(f"simulation: {ngen} events; selected photon events per hadronic event: data {len(ds) / nhad:.5f}, simulation {len(bs) / nhad_sim:.5f}, data / simulation = {ratio:.2f}")
    edges = np.arange(0, 91, 5.0)
    hd, _ = np.histogram(md, bins=edges); hb, _ = np.histogram(mb, bins=edges)
    print("\nrecoil-mass spectrum (5 GeV bins): data, simulation scaled to the data rate, ratio")
    spec = []
    for i in range(len(hd)):
        pred = hb[i] * scale * ratio
        spec.append(dict(lo=float(edges[i]), data=int(hd[i]), sim=float(pred)))
        if hd[i] or pred > 1:
            print(f"  {edges[i]:4.0f}-{edges[i + 1]:<4.0f} {hd[i]:6d} {pred:8.1f} {hd[i] / pred if pred > 0 else float('nan'):6.2f}")

    # signal model: efficiency, bias and width against mass, per decay mode
    model = {}
    for mode in ("gg", "bb"):
        pts = []
        for f in sorted(glob.glob(os.path.join(OUT, sig_pat.format(mode=mode)))):
            s = np.load(f, allow_pickle=True); r = s["rows"]; r = r[select(r)]
            if len(r) < 200:
                continue
            m = mfit(r); ma = float(os.path.basename(f)[:-4].split("_")[-1])
            med = np.median(m); sg = 0.5 * (np.quantile(m, 0.84) - np.quantile(m, 0.16))
            core = np.abs(m - med) < 2.5 * sg
            pts.append((ma, core.sum() / _ngen(s), med - ma, sg))
        if pts:
            model[mode] = np.array(sorted(pts))
    results = {}
    for mode, tab in model.items():
        out = []
        for ma in np.arange(max(6.0, tab[0, 0]), min(M_MAX, tab[-1, 0]) + 0.1, 1.0):
            eff = float(np.interp(ma, tab[:, 0], tab[:, 1])) * (ratio if use_ratio else 1.0)
            mu = ma + float(np.interp(ma, tab[:, 0], tab[:, 2])); sg = float(np.interp(ma, tab[:, 0], tab[:, 3]))
            half = max(8 * sg, 8.0)
            lo, hi = max(mu - half, 2.0), min(mu + half, M_EDGE)
            e = np.arange(lo, hi + BINW, BINW)
            n, _ = np.histogram(md, bins=e); x = 0.5 * (e[1:] + e[:-1])
            shape = np.exp(-0.5 * ((x - mu) / sg) ** 2); shape /= shape.sum()
            lim, shat, z, exp_lim, btot = upper_limit(x, n.astype(float), shape)
            out.append(dict(ma=float(ma), eff=eff, width=sg, n_in_window=int(n.sum()), n_sig_fit=shat, local_z=z,
                            n95_obs=lim, n95_exp=exp_lim, br95_obs=lim / (eff * n_z), br95_exp=exp_lim / (eff * n_z)))
        results[mode] = out
        zs = [o["local_z"] for o in out]; k = int(np.argmax(zs))
        print(f"\n{mode}: {len(out)} mass hypotheses; largest local excess {zs[k]:.1f} sigma at {out[k]['ma']:.0f} GeV (not corrected for the number of hypotheses tested)")
        print(f"{'ma':>4s} {'eff':>6s} {'events':>7s} {'fit N':>7s} {'Z':>5s} {'N95 obs':>8s} {'N95 exp':>8s} {'BR95 obs':>9s} {'BR95 exp':>9s}")
        for o in out:
            if int(o["ma"]) % 5 == 0:
                print(f"{o['ma']:4.0f} {o['eff']:6.3f} {o['n_in_window']:7d} {o['n_sig_fit']:7.1f} {o['local_z']:5.1f} {o['n95_obs']:8.1f} {o['n95_exp']:8.1f} {o['br95_obs']:9.2e} {o['br95_exp']:9.2e}")
    json.dump(dict(per_year=per_year, signal_model={k: v.tolist() for k, v in model.items()}, n_hadronic=nhad, n_z=n_z, n_selected=int(len(ds)), data_over_sim=ratio, spectrum=spec, limits=results),
              open(os.path.join(OUT, f"search{tag}.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    e2 = np.arange(0, 90.5, 2.0); c2 = 0.5 * (e2[1:] + e2[:-1])
    h, _ = np.histogram(md, bins=e2); hs, _ = np.histogram(mb, bins=e2)
    ax.errorbar(c2, h, yerr=np.sqrt(h), fmt="none", ecolor="k", elinewidth=1, label=("DELPHI 1992-1995 data" if final else "DELPHI 1994 data"))
    ax.step(e2, np.r_[hs * scale * ratio, 0], where="post", color="gray", label=("DELPHI simulation (JETSET + full detector), scaled to data" if final else "Pythia8, particle-level detector, scaled to data"))
    ax.set_xlabel("mass recoiling against the photon (GeV)"); ax.set_ylabel("events / 2 GeV"); ax.legend(frameon=False, fontsize=8)
    ax.set_xticks([0, 40, 80]); fig.tight_layout(); fig.savefig(os.path.join(OUT, f"spectrum{tag}.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for mode, st, lab in (("gg", "-", r"$a\to gg$"), ("bb", "--", r"$a\to b\bar b$ (no b tag)")):
        if mode in results:
            m = [o["ma"] for o in results[mode]]
            ax.plot(m, [o["br95_obs"] for o in results[mode]], st, color="k", label=f"DELPHI observed, {lab}")
            ax.plot(m, [o["br95_exp"] for o in results[mode]], st, color="gray", label=f"expected, {lab}")
    l3 = os.path.join(OUT, "..", "..", "..", "inspire", "lep", "l3_1996_limit.json")
    if os.path.exists(l3):
        pts = json.load(open(l3))["points"]
        ax.plot([p["ma"] for p in pts], [p["br95"] for p in pts], "-.", color="k", label="L3 1996 published")
    ax.set_yscale("log"); ax.set_xlabel(r"$m_a$ (GeV)"); ax.set_ylabel(r"95% CL limit on BR($Z\to\gamma a$) $\times$ BR($a\to$ jets)")
    ax.legend(frameon=False, fontsize=7); ax.set_xticks([0, 40, 80]); fig.tight_layout(); fig.savefig(os.path.join(OUT, f"limits{tag}.png"), dpi=150)


if __name__ == "__main__":
    main()
