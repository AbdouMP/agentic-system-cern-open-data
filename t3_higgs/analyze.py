"""Topic 3 analysis, second pass: expected 95% CL limits on BR(h -> aa -> 4 photons) and
BR(h -> aa -> 4 gluons) at the FCC-ee ZH run (240 GeV, 10.8 ab^-1, 2.2 million ZH events).

4 photons (any Z decay). Selection common to all categories:
   mass of the photon system near 125 GeV, recoil mass of the photon system near the Z mass,
   leading photon cluster below E1_MAX (removes radiative return to the Z, whose photon has ~103 GeV).
 Categories by number of isolated photon clusters:
   4 clusters  both ALPs resolved; in addition the two pair masses are equal and at the ALP mass
   2 clusters  both ALPs merged: identical to h -> gamma gamma unless the photon-pair identification of
               topic 1 is applied (efficiency per cluster from the Geant4 study, fake rate PAIR_FAKE)
 Background in the 4-cluster category: almost no simulated event survives, so it is estimated by
 factorisation from the simulated 4-cluster events of each process:
      B = weight x N(4 clusters) x f(mass window) x f(recoil window and E1 cut) x f(pair masses)
 (fractions measured separately on the 4-cluster sample; a fraction with no event left is replaced by
 1/N, an upper estimate; processes with fewer than 20 simulated 4-cluster events use the fractions of
 all processes pooled). The direct count is given next to it.
 "qq" (photons from the shower) and "Zgam" (hard photon from the matrix element) describe overlapping
 physics, so only the larger of the two is used.

4 gluons (Z -> ee, mumu): recoil mass within 2 GeV of 125.25 after smearing it by RECOIL_SMEAR
 (beam-energy spread and track resolution, not in the event generation), b veto, then two jets with
 equal masses (light ALP: one jet per ALP) or four jets with equal pair masses.

Writes out/t3/limits.json and out/t3/limits.png
"""
import os, sys, glob, json, math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.alp import N_ZH, BR_Z_LL

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "t3")
LUMI_FB = 10.8e3
P = {n: i for i, n in enumerate(["ncl", "msys", "mrec", "e1", "e2", "e3", "e4", "nph1", "nph2", "nph3", "nph4", "mpa", "mpb", "nch"])}
H = {n: i for i, n in enumerate(["mll", "mrec", "mhad", "nch", "nbh", "y23", "y34", "mj1", "mj2", "mpa", "mpb", "ntrk1", "ntrk2"])}
B_VETO_PASS = 0.2
E1_MAX = 90.0
RECOIL_SMEAR = 0.5
PAIR_FAKE = 1e-3
E_ALP_T1, E_ALP_H = 45.6, 62.6
BR_H_GAMGAM = 2.28e-3
rng = np.random.default_rng(3)


def s95(b):
    return 3.0 if b < 3.3 else 1.64 * math.sqrt(b)


def load(prefix, key):
    rows, ngen, xs = [], 0, []
    for f in sorted(glob.glob(os.path.join(OUT, prefix + "*.npz"))):
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        rows.append(d[key]); ngen += int(d["ngen"]); xs.append(float(d["xsec_mb"]) * 1e12)
    if not rows:
        return None
    return np.concatenate(rows), ngen, float(np.mean(xs))


def backgrounds(key):
    out = {}
    for name, prefix, nexp in (("ZH", "zh_[0-9]", N_ZH), ("ZH(h->gamgam)", "zhgamgam_", N_ZH * BR_H_GAMGAM), ("ZZ", "zz_", None),
                               ("WW", "ww_", None), ("qq", "qq_", None), ("Zgam", "zgam_", None), ("gamgam", "gamgam_", None)):
        r = load(prefix, key)
        if r is None:
            continue
        rows, ngen, xs = r
        out[name] = (rows, (nexp if nexp else xs * LUMI_FB) / ngen)
    if "ZH(h->gamgam)" in out and "ZH" in out:
        # the dedicated h -> gamma gamma sample replaces those events of the inclusive one (only for 2 clusters,
        # where h -> gamma gamma dominates; handled in photons())
        pass
    return out


def q(x, frac=0.8):
    return np.quantile(x, [(1 - frac) / 2, 1 - (1 - frac) / 2])


def pair_id(ma):
    f = os.path.join(OUT, "..", "t1", "results.json")
    if not os.path.exists(f):
        return None
    pts = json.load(open(f))["masses"]
    x = np.log([p["ma"] for p in pts]); y = [p["cnn_eff_01pct"] for p in pts]
    m = ma * E_ALP_T1 / E_ALP_H
    if m < pts[0]["ma"] * 0.9:
        return 0.0
    return float(np.interp(math.log(m), x, y))


def combine(detail):
    """Sum over processes; qq and Zgam overlap, keep the larger."""
    d = dict(detail)
    if "qq" in d and "Zgam" in d:
        d["qq / Zgam (larger)"] = max(d.pop("qq"), d.pop("Zgam"))
    return float(sum(d.values())), d


def photons():
    bk = backgrounds("ph")
    res = []
    for f in sorted(glob.glob(os.path.join(OUT, "sig_gamgam_*.npz"))):
        d = np.load(f, allow_pickle=True); s = d["ph"]; ng = int(d["ngen"]); ma = float(d["ma"])
        row = dict(ma=ma)
        for ncl in (4, 2):
            ss = s[s[:, P["ncl"]] == ncl]
            if len(ss) < 0.03 * ng:
                row[f"cat{ncl}"] = None
                continue
            mlo, mhi = q(ss[:, P["msys"]], 0.9); rlo, rhi = q(ss[:, P["mrec"]], 0.9)

            def c_mass(r): return (r[:, P["msys"]] > mlo) & (r[:, P["msys"]] < mhi)
            def c_rec(r): return (r[:, P["mrec"]] > rlo) & (r[:, P["mrec"]] < rhi) & (r[:, P["e1"]] < E1_MAX)
            base = c_mass(ss) & c_rec(ss)
            if ncl == 4:
                plo, phi = q(ss[base][:, P["mpb"]], 0.9)
                dmax = np.quantile(np.abs(ss[base][:, P["mpa"]] - ss[base][:, P["mpb"]]), 0.9)
                def c_pair(r): return (r[:, P["mpb"]] > plo) & (r[:, P["mpb"]] < phi) & (np.abs(r[:, P["mpa"]] - r[:, P["mpb"]]) < dmax)
            else:
                def c_pair(r): return np.ones(len(r), bool)
            sel = base & c_pair(ss)
            eff = sel.sum() / ng
            direct, fact, nmc = {}, {}, {}
            allr = np.concatenate([rows[rows[:, P["ncl"]] == ncl] for rows, _ in bk.values()])
            pooled = tuple(max(c(allr).sum(), 1) / max(len(allr), 1) for c in (c_mass, c_rec, c_pair))
            for name, (rows, w) in bk.items():
                if ncl == 2 and name == "ZH" and "ZH(h->gamgam)" in bk:
                    continue      # h -> gamma gamma taken from the dedicated sample
                if ncl == 4 and name == "ZH(h->gamgam)":
                    continue      # already inside the inclusive ZH sample
                rr = rows[rows[:, P["ncl"]] == ncl]
                n = len(rr)
                m_all = c_mass(rr) & c_rec(rr) & c_pair(rr)
                direct[name] = float(m_all.sum() * w); nmc[name] = int(m_all.sum())
                if n < 20:
                    # too few simulated events to measure the fractions: use those of all processes pooled
                    f1, f2, f3 = pooled
                    fact[name] = float(w * max(n, 1) * f1 * f2 * f3)
                    continue
                f1 = max(c_mass(rr).sum(), 1) / n; f2 = max(c_rec(rr).sum(), 1) / n; f3 = max(c_pair(rr).sum(), 1) / n
                fact[name] = float(w * n * f1 * f2 * f3)
            b_direct, d_direct = combine(direct)
            b_fact, d_fact = combine(fact)
            entry = dict(eff=float(eff), bkg_direct=b_direct, bkg_direct_by_process=d_direct, bkg_mc_events=nmc,
                         windows=dict(msys=[float(mlo), float(mhi)], mrec=[float(rlo), float(rhi)], e1_max=E1_MAX))
            if ncl == 4:
                entry.update(bkg_factorised=b_fact, bkg_factorised_by_process=d_fact,
                             br95_no_bkg=float(3.0 / (N_ZH * eff)), br95=float(s95(max(b_fact, b_direct)) / (N_ZH * eff)))
            else:
                entry["br95_no_pair_id"] = float(s95(b_direct) / (N_ZH * eff))
                e = pair_id(ma)
                if e:
                    entry["pair_id_eff_per_cluster"] = e
                    entry["bkg_after_pair_id"] = b_direct * PAIR_FAKE ** 2
                    entry["br95"] = float(s95(b_direct * PAIR_FAKE ** 2) / (N_ZH * eff * e * e))
            row[f"cat{ncl}"] = entry
        res.append(row)
    return sorted(res, key=lambda r: r["ma"])


def hadrons():
    zh = load("zh_ll", "had"); zz = load("zz_", "had")
    n_zh_ll = N_ZH * BR_Z_LL
    bk = []
    if zh:
        bk.append(("ZH (Z->ll)", zh[0], n_zh_ll / zh[1]))
    if zz:
        bk.append(("ZZ", zz[0], zz[2] * LUMI_FB / zz[1]))
    bk = [(n, r, w, r[:, H["mrec"]] + rng.normal(0, RECOIL_SMEAR, len(r))) for n, r, w in bk]
    res = []
    for f in sorted(glob.glob(os.path.join(OUT, "sig_gg_*.npz"))):
        d = np.load(f, allow_pickle=True); s = d["had"]; ng = int(d["ngen"]); ma = float(d["ma"])
        smrec = s[:, H["mrec"]] + rng.normal(0, RECOIL_SMEAR, len(s))
        best = None
        for topo in ("2jet", "4jet"):
            a, b_ = ("mj1", "mj2") if topo == "2jet" else ("mpa", "mpb")
            base_s = (np.abs(smrec - 125.25) < 2.0) & (s[:, H["mhad"]] > 100) & (s[:, H["nbh"]] == 0)
            ss = s[base_s]
            if len(ss) < 100:
                continue
            hi = np.maximum(ss[:, H[a]], ss[:, H[b_]]); lo = np.minimum(ss[:, H[a]], ss[:, H[b_]])
            hlo, hhi = q(hi, 0.8); llo, lhi = q(lo, 0.8)
            sel = (hi > hlo) & (hi < hhi) & (lo > llo) & (lo < lhi)
            eff = sel.sum() / ng
            btot, detail, nmc = 0.0, {}, {}
            for name, rows, w, mrec in bk:
                base = (np.abs(mrec - 125.25) < 2.0) & (rows[:, H["mhad"]] > 100)
                rr = rows[base]
                veto = B_VETO_PASS ** np.minimum(rr[:, H["nbh"]], 2)
                h2 = np.maximum(rr[:, H[a]], rr[:, H[b_]]); l2 = np.minimum(rr[:, H[a]], rr[:, H[b_]])
                m = (h2 > hlo) & (h2 < hhi) & (l2 > llo) & (l2 < lhi)
                detail[name] = float((veto[m]).sum() * w); btot += detail[name]; nmc[name] = int(m.sum())
            br = s95(btot) / (n_zh_ll * eff) if eff > 0 else float("inf")
            cand = dict(topology=topo, eff=float(eff), bkg=float(btot), bkg_by_process=detail, bkg_mc_events=nmc,
                        mass_windows=[[float(llo), float(lhi)], [float(hlo), float(hhi)]], br95=float(br))
            if best is None or cand["br95"] < best["br95"]:
                best = cand
        if best:
            res.append(dict(ma=ma, **best))
    return sorted(res, key=lambda r: r["ma"])


def main():
    ph, had = photons(), hadrons()
    print("h -> aa -> 4 photons, four resolved clusters")
    print(f"{'ma':>6s} {'eff':>6s} {'B direct':>9s} {'B factorised':>12s} {'BR95 no bkg':>12s} {'BR95':>9s}   factorised background by process")
    for r in ph:
        c = r["cat4"]
        if c:
            print(f"{r['ma']:6.2f} {c['eff']:6.3f} {c['bkg_direct']:9.1f} {c['bkg_factorised']:12.2f} {c['br95_no_bkg']:12.2e} {c['br95']:9.2e}   " +
                  ", ".join(f"{k} {v:.2f}" for k, v in c["bkg_factorised_by_process"].items()))
    print("\nh -> aa -> 4 photons, two merged clusters (looks like h -> gamma gamma)")
    print(f"{'ma':>6s} {'eff':>6s} {'B':>9s} {'BR95 no pair ID':>15s} {'pair-ID eff':>11s} {'BR95 with pair ID':>17s}   background by process")
    for r in ph:
        c = r["cat2"]
        if c:
            print(f"{r['ma']:6.2f} {c['eff']:6.3f} {c['bkg_direct']:9.0f} {c['br95_no_pair_id']:15.2e} {c.get('pair_id_eff_per_cluster', float('nan')):11.2f} "
                  f"{c.get('br95', float('nan')):17.2e}   " + ", ".join(f"{k} {v:.0f}" for k, v in c["bkg_direct_by_process"].items()))
    print(f"\nh -> aa -> 4 gluons, Z -> ll (recoil mass smeared by {RECOIL_SMEAR} GeV)")
    print(f"{'ma':>6s} {'topology':>8s} {'eff':>6s} {'B':>8s} {'BR95':>9s}   background by process (simulated events)")
    for r in had:
        print(f"{r['ma']:6.1f} {r['topology']:>8s} {r['eff']:6.3f} {r['bkg']:8.1f} {r['br95']:9.2e}   " +
              ", ".join(f"{k} {v:.1f} ({r['bkg_mc_events'][k]})" for k, v in r["bkg_by_process"].items()))
    json.dump(dict(n_zh=N_ZH, photons=ph, gluons=had), open(os.path.join(OUT, "limits.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    p4 = [(r["ma"], r["cat4"]["br95"], r["cat4"]["br95_no_bkg"]) for r in ph if r["cat4"]]
    if p4:
        ax[0].plot([p[0] for p in p4], [p[1] for p in p4], "-", color="k", label="4 resolved photons, factorised background")
        ax[0].plot([p[0] for p in p4], [p[2] for p in p4], ":", color="k", label="4 resolved photons, no background")
    p2 = [(r["ma"], r["cat2"]["br95_no_pair_id"]) for r in ph if r["cat2"]]
    if p2:
        ax[0].plot(*zip(*p2), "--", color="gray", label=r"2 merged clusters, no pair ID")
    p2b = [(r["ma"], r["cat2"]["br95"]) for r in ph if r["cat2"] and "br95" in r["cat2"]]
    if p2b:
        ax[0].plot(*zip(*p2b), "-", color="gray", label="2 merged clusters, photon-pair ID (topic 1)")
    lhc = os.path.join(OUT, "..", "..", "..", "inspire", "lhc_h_aa_limits.json")
    if os.path.exists(lhc):
        L = json.load(open(lhc))
        for k, sr in enumerate(L["searches"]):
            br = sr.get("br") or [v / L["sigma_h_pb"] for v in sr["sigma_br_pb"]]
            if sr["type"] == "band":
                ax[0].fill_between(sr["ma"], min(br), max(br), color="0.85", lw=0)
                ax[0].text(sr["ma"][0] * 1.05, max(br) * 1.15, sr["label"].split(" (")[0], fontsize=6)
            else:
                ax[0].plot(sr["ma"], br, "-", color="0.6", lw=3)
                ax[0].text(sr["ma"][0] * 1.05, max(br) * 1.6, sr["label"].split(" (")[0], fontsize=6)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"$m_a$ (GeV)"); ax[0].set_ylabel(r"95% CL limit on BR($h\to aa\to 4\gamma$)")
    ax[0].legend(frameon=False, fontsize=7)
    if had:
        ax[1].plot([r["ma"] for r in had], [r["br95"] for r in had], "-", color="k")
    ax[1].set_yscale("log"); ax[1].set_xlabel(r"$m_a$ (GeV)"); ax[1].set_ylabel(r"expected 95% CL limit on BR($h\to aa\to 4g$), $Z\to\ell\ell$")
    ax[1].set_xticks([0, 30, 60])
    ax[0].set_title("FCC-ee 240 GeV, 10.8 ab$^{-1}$, statistical only", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "limits.png"), dpi=150)


if __name__ == "__main__":
    main()
