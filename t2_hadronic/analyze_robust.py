"""Topic 2, robust version: bump hunt with the background shape fitted from the sidebands.

Differences from analyze.py (the first pass):
  * no window is cut in a second variable, so the background under the peak is not sculpted;
    one observable is fitted: the photon energy E (best at high mass) or the mass of the rest of the
    event M (best at low mass). The better of the two is quoted, the other is kept as a cross-check.
  * the background is a smooth function exp(polynomial of order K) whose K+1 parameters are left free
    in the fit together with the signal yield (binned Asimov data, Fisher-matrix uncertainty).
    K = 3 is the baseline, K = 5 the conservative choice. "fixed" is the old statistics-only number.
    The loss of sensitivity from K is the price of not knowing the background shape a priori.
  * the uncertainty from the limited size of the simulated background is given for every point.
  * tau pairs are added to the background when the sample exists.
  * the same procedure is repeated for LEP-size samples, for a like-for-like comparison with the
    published LEP searches (idealised: our FCC-ee detector model, not the LEP detectors).

Limit: S95 = 1.64 * sigma_S (Gaussian regime; all windows hold >> 10 background events).
Writes out/t2/limits_robust.json and out/t2/limits_robust.png
"""
import os, sys, glob, json, math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.alp import MZ, GZ, N_Z, BR_Z_HAD

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "t2")
C = {n: i for i, n in enumerate(["egam", "cosg", "iso", "nph", "prompt", "mrest", "erest", "nch", "flav", "nbh"])}
ISO_MAX, COS_MAX, NCH_MIN = 0.05, 0.90, 5
EFF_B, EFF_C, EFF_L = 0.80, 0.03, 0.001
BR_Z_TAU = 0.0337
HALF_WIDTH = 10.0      # fit range: +- this many signal widths
NBINS = 60
# Pythia8 under-predicts isolated photons in hadronic Z decays: L3 data / this simulation = 1.10 in total and
# about 1.2 across the recoil-mass spectrum (l3_check.py). The quark background is scaled up accordingly.
DATA_SCALE = 1.2
L3_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "inspire", "lep", "l3_1996_limit.json")
LEP = {"L3 1992 (0.32 M hadronic Z)": 0.32e6, "L3 1996 (2.8 M hadronic Z)": 2.8e6, "OPAL 1996 (5 M Z)": 5e6 * BR_Z_HAD,
       "all LEP1 (4 x 4.5 M hadronic Z)": 18e6}


def load(pattern):
    rows, ngen = [], 0
    for f in sorted(glob.glob(os.path.join(OUT, pattern))):
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        rows.append(d["rows"]); ngen += int(d["ngen"])
    return (np.concatenate(rows), ngen) if rows else (np.zeros((0, 10), np.float32), 0)


def presel(r):
    return (r[:, C["iso"]] < ISO_MAX) & (np.abs(r[:, C["cosg"]]) < COS_MAX) & (r[:, C["nch"]] >= NCH_MIN)


def btag_w(r):
    f = r[:, C["flav"]]
    w = np.full(len(r), EFF_L ** 2)
    w[f == 4] = EFF_C ** 2
    w[f == 5] = EFF_B ** 2
    w[f == 15] = EFF_L ** 2
    return w


def core(x):
    med = np.median(x)
    s = 0.5 * (np.quantile(x, 0.84) - np.quantile(x, 0.16))
    return med, max(s, 1e-3)


def fisher_sigma(s_i, b_i, x, order):
    """Uncertainty on the signal yield when the background is b_i * exp(sum_k theta_k P_k(x))."""
    ok = b_i > 0
    s_i, b_i, x = s_i[ok], b_i[ok], x[ok]
    if order < 0:
        return 1 / math.sqrt((s_i ** 2 / b_i).sum())
    u = (x - x.mean()) / (x.max() - x.min()) * 2
    cols = [s_i] + [b_i * np.polynomial.legendre.legval(u, [0] * k + [1]) for k in range(order + 1)]
    J = np.stack(cols, axis=1)
    F = J.T @ (J / b_i[:, None])
    try:
        cov = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(F)
    return math.sqrt(max(cov[0, 0], 0.0))


def smooth_background(xb, wb, edges):
    """Weighted MC histogram -> smooth expectation per bin (log-quadratic fit) and its relative MC error."""
    h, _ = np.histogram(xb, bins=edges, weights=wb)
    n, _ = np.histogram(xb, bins=edges)
    cen = 0.5 * (edges[1:] + edges[:-1])
    good = n >= 3
    if good.sum() < 5:
        return None, None, int(n.sum())
    u = (cen - cen.mean()) / (cen.max() - cen.min()) * 2
    coef = np.polyfit(u[good], np.log(h[good]), 2, w=np.sqrt(n[good]))
    return np.exp(np.polyval(coef, u)), 1 / math.sqrt(n.sum()), int(n.sum())


def one_point(sig, ng, bkg_rows, bkg_w, mode, n_scale=1.0):
    """Expected limit for one mass point; returns the result of both observables."""
    s = sig[presel(sig)]
    out = {}
    for name, col in (("E", "egam"), ("M", "mrest")):
        mu, sg = core(s[:, C[col]])
        lo, hi = mu - HALF_WIDTH * sg, mu + HALF_WIDTH * sg
        if name == "E":
            lo = max(lo, 4.5); hi = min(hi, 46.5)
        edges = np.linspace(lo, hi, NBINS + 1)
        sh, _ = np.histogram(s[:, C[col]], bins=edges)
        eff = sh.sum() / ng * (EFF_B ** 2 if mode == "bb" else 1.0)
        if sh.sum() < 100:
            continue
        s_i = sh / sh.sum()
        b_i, mc_rel, nmc = smooth_background(bkg_rows[:, C[col]], bkg_w, edges)
        if b_i is None:
            continue
        b_i = b_i * n_scale
        res = {"mean": float(mu), "width": float(sg), "eff": float(eff), "bkg_in_fit_range": float(b_i.sum()),
               "bkg_mc_events": nmc, "bkg_mc_rel_err": float(mc_rel)}
        cen = 0.5 * (edges[1:] + edges[:-1])
        for label, order in (("fixed", -1), ("K3", 3), ("K5", 5)):
            sig_s = fisher_sigma(s_i, b_i, cen, order)
            res["br95_" + label] = float(1.64 * sig_s / (N_Z * n_scale * eff))
        out[name] = res
    return out


def main():
    bkg, ngen = load("bkg_*.npz")
    tau, ngen_tau = load("tau_*.npz")
    wq = N_Z * BR_Z_HAD / ngen * DATA_SCALE
    rows = bkg[presel(bkg)]; w = np.full(len(rows), wq)
    if ngen_tau:
        t = tau[presel(tau)]
        rows = np.concatenate([rows, t]); w = np.concatenate([w, np.full(len(t), N_Z * BR_Z_TAU / ngen_tau)])
        print(f"tau pairs: {ngen_tau:.3g} generated, {len(t)} pass the hadronic preselection "
              f"({len(t) * N_Z * BR_Z_TAU / ngen_tau / (len(bkg[presel(bkg)]) * wq):.2e} of the quark background)")
    print(f"quark background: {ngen:.3g} events generated; one simulated event stands for {wq:.3g} data events "
          f"(includes the data/simulation factor {DATA_SCALE})")
    w_bb = w * btag_w(rows)

    sigs = {}
    for f in sorted(glob.glob(os.path.join(OUT, "sig*_*.npz"))):
        d = np.load(f, allow_pickle=True)
        key = (str(d["mode"]), float(d["ma"]))
        if key in sigs:
            sigs[key] = (np.concatenate([sigs[key][0], d["rows"]]), sigs[key][1] + int(d["ngen"]))
        else:
            sigs[key] = (d["rows"], int(d["ngen"]))

    results = []
    for (mode, ma), (srows, ng) in sorted(sigs.items()):
        bw = w_bb if mode == "bb" else w
        pt = one_point(srows, ng, rows, bw, mode)
        if not pt:
            continue
        best = min(pt, key=lambda k: pt[k]["br95_K3"])
        r = dict(ma=ma, mode=mode, observable=best, **{k: v for k, v in pt[best].items()}, other={k: v for k, v in pt.items() if k != best})
        r["g_agZ_95_GeV_inv"] = math.sqrt(r["br95_K3"] * GZ * 96 * math.pi / (MZ ** 3 * (1 - ma ** 2 / MZ ** 2) ** 3))
        r["lep"] = {}
        for name, nhad in LEP.items():
            p2 = one_point(srows, ng, rows, bw, mode, n_scale=nhad / (N_Z * BR_Z_HAD))
            if p2:
                r["lep"][name] = min(v["br95_K3"] for v in p2.values())
        results.append(r)

    print(f"\n{'mode':4s} {'ma':>4s} {'obs':>3s} {'eff':>6s} {'B in range':>10s} {'fixed':>9s} {'K=3':>9s} {'K=5':>9s} {'MC err':>6s} | "
          f"{'LEP-size, K=3:':s} " + "  ".join(n.split(' (')[0] for n in LEP))
    for r in results:
        print(f"{r['mode']:4s} {r['ma']:4.0f} {r['observable']:>3s} {r['eff']:6.3f} {r['bkg_in_fit_range']:10.3g} {r['br95_fixed']:9.2e} "
              f"{r['br95_K3']:9.2e} {r['br95_K5']:9.2e} {r['bkg_mc_rel_err'] / 2 * 100:5.1f}% | " +
              "  ".join(f"{r['lep'].get(n, float('nan')):9.2e}" for n in LEP))
    json.dump(dict(n_z=N_Z, bkg_generated=ngen, tau_generated=ngen_tau, results=results), open(os.path.join(OUT, "limits_robust.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for a, mode, title in ((ax[0], "gg", r"$a\to gg$"), (ax[1], "bb", r"$a\to b\bar b$, two b tags")):
        rr = [r for r in results if r["mode"] == mode]
        if not rr:
            continue
        m = [r["ma"] for r in rr]
        a.plot(m, [r["br95_fixed"] for r in rr], ":", color="k", label="FCC-ee, background shape known")
        a.plot(m, [r["br95_K3"] for r in rr], "-", color="k", label="FCC-ee, shape fitted (order 3)")
        a.plot(m, [r["br95_K5"] for r in rr], "--", color="k", label="FCC-ee, shape fitted (order 5)")
        for name, st in (("L3 1996 (2.8 M hadronic Z)", "-"), ("all LEP1 (4 x 4.5 M hadronic Z)", "--")):
            a.plot(m, [r["lep"].get(name, np.nan) for r in rr], st, color="gray", label="same analysis, " + name.split(" (")[0] + " sample size")
        if mode == "gg" and os.path.exists(L3_FILE):
            pts = json.load(open(L3_FILE))["points"]
            a.plot([p["ma"] for p in pts], [p["br95"] for p in pts], "-.", color="k", label="L3 1996 published limit ($X\\to q\\bar q$)")
        a.set_yscale("log"); a.set_xlabel(r"$m_a$ (GeV)"); a.set_title(title, fontsize=10); a.set_xticks([0, 40, 80])
    ax[0].set_ylabel(r"expected 95% CL limit on BR($Z\to\gamma a$) $\times$ BR($a\to$ jets)")
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "limits_robust.png"), dpi=150)


if __name__ == "__main__":
    main()
