"""Topic 2 analysis: expected 95% CL limit on BR(Z -> gamma a) x BR(a -> gg or b bbar) at the FCC-ee Z pole.

Method (statistical uncertainty only, first pass):
  * hadronic event with one isolated photon
  * the ALP shows up as a line in the photon energy, E = (s - ma^2) / (2 sqrt(s)), and as a peak in the
    mass of the rest of the event; a window is cut in both, sized from the signal itself
  * background = q qbar (gamma) from Pythia8, scaled to N_Z x BR(Z -> hadrons)
  * b bbar channel: both b jets tagged, parametrised efficiencies (b 80 %, c 3 %, light 0.1 % per jet)
  * limit: S95 = 1.64 sqrt(B) (or 3 events when B < 3.3), BR95 = S95 / (N_Z x signal efficiency)

Writes out/t2/limits.json and out/t2/limits.png
"""
import os, sys, glob, json, math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.alp import MZ, GZ, N_Z, BR_Z_HAD, egamma_line

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "t2")
C = {n: i for i, n in enumerate(["egam", "cosg", "iso", "nph", "prompt", "mrest", "erest", "nch", "flav", "nbh"])}
ISO_MAX, COS_MAX, NCH_MIN = 0.05, 0.90, 5
EFF_B, EFF_C, EFF_L = 0.80, 0.03, 0.001
SYST = 1e-3


def load_bkg():
    rows, ngen = [], 0
    for f in sorted(glob.glob(os.path.join(OUT, "bkg_*.npz"))):
        d = np.load(f, allow_pickle=True)
        rows.append(d["rows"]); ngen += int(d["ngen"])
    return np.concatenate(rows), ngen


def presel(r):
    return (r[:, C["iso"]] < ISO_MAX) & (np.abs(r[:, C["cosg"]]) < COS_MAX) & (r[:, C["nch"]] >= NCH_MIN)


def btag_weight(r, signal_bb=False):
    if signal_bb:
        return np.full(len(r), EFF_B ** 2)
    f = r[:, C["flav"]]
    w = np.full(len(r), EFF_L ** 2)
    w[f == 4] = EFF_C ** 2
    w[f == 5] = EFF_B ** 2
    return w


def window(x, frac=0.80):
    lo, hi = np.quantile(x, [(1 - frac) / 2, 1 - (1 - frac) / 2])
    return lo, hi


def s95(b):
    return 3.0 if b < 3.3 else 1.64 * math.sqrt(b)


def main():
    bkg, ngen = load_bkg()
    wb = N_Z * BR_Z_HAD / ngen
    bsel = bkg[presel(bkg)]
    print(f"background: {ngen:.3g} generated, {len(bkg)} stored, {len(bsel)} after preselection; one MC event = {wb:.3g} data events")
    print(f"  prompt-photon fraction after preselection: {bsel[:, C['prompt']].mean():.2f}")
    results = []
    for f in sorted(glob.glob(os.path.join(OUT, "sig_*.npz"))):
        d = np.load(f, allow_pickle=True)
        ma, mode, ng = float(d["ma"]), str(d["mode"]), int(d["ngen"])
        s = d["rows"]; s = s[presel(s)]
        if len(s) < 50:
            continue
        elo, ehi = window(s[:, C["egam"]]); mlo, mhi = window(s[:, C["mrest"]])
        insig = (s[:, C["egam"]] > elo) & (s[:, C["egam"]] < ehi) & (s[:, C["mrest"]] > mlo) & (s[:, C["mrest"]] < mhi)
        inb_e = (bsel[:, C["egam"]] > elo) & (bsel[:, C["egam"]] < ehi)
        inb = inb_e & (bsel[:, C["mrest"]] > mlo) & (bsel[:, C["mrest"]] < mhi)
        if mode == "bb":
            eff = insig.sum() / ng * EFF_B ** 2
            wtag = btag_weight(bsel)
            nmc = int(inb.sum()); b = float((wtag[inb]).sum() * wb)
            # background of the tagged sample is dominated by Z -> b bbar gamma
        else:
            eff = insig.sum() / ng
            nmc = int(inb.sum()); b = nmc * wb
        b_for_limit = max(b, wb * (EFF_B ** 2 if mode == "bb" else 1.0)) if nmc == 0 else b
        br = s95(b_for_limit) / (N_Z * eff)
        # same limit when the background under the line is known only to SYST (relative)
        br_syst = 1.64 * math.sqrt(b_for_limit + (SYST * b_for_limit) ** 2) / (N_Z * eff) if b_for_limit >= 3.3 else br
        g_agz = math.sqrt(br * GZ * 96 * math.pi / (MZ ** 3 * (1 - ma ** 2 / MZ ** 2) ** 3))
        results.append(dict(ma=ma, mode=mode, egam_line=egamma_line(ma), egam_window=[float(elo), float(ehi)],
                            mrest_window=[float(mlo), float(mhi)], sig_eff=float(eff), bkg_mc_events=nmc,
                            bkg_expected=float(b_for_limit), br95=float(br), br95_syst=float(br_syst), g_agZ_95_GeV_inv=float(g_agz),
                            bkg_mc_rel_err=float(1 / math.sqrt(nmc)) if nmc else None))
    results.sort(key=lambda r: (r["mode"], r["ma"]))
    print(f"\n{'mode':4s} {'ma':>5s} {'Eline':>6s} {'E window':>15s} {'m window':>15s} {'eff':>6s} {'B(MC)':>6s} {'B':>9s} {'BR95':>9s} {'g_aZgam':>9s}")
    for r in results:
        print(f"{r['mode']:4s} {r['ma']:5.0f} {r['egam_line']:6.2f} {r['egam_window'][0]:7.2f}-{r['egam_window'][1]:<7.2f} "
              f"{r['mrest_window'][0]:7.2f}-{r['mrest_window'][1]:<7.2f} {r['sig_eff']:6.3f} {r['bkg_mc_events']:6d} {r['bkg_expected']:9.3g} "
              f"{r['br95']:9.2e} {r['g_agZ_95_GeV_inv']:9.2e}  syst: {r['br95_syst']:.2e}")
    json.dump(dict(n_z=N_Z, bkg_generated=ngen, mc_weight=wb, results=results), open(os.path.join(OUT, "limits.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for mode, lab, st in (("gg", r"$a\to gg$", "-"), ("bb", r"$a\to b\bar{b}$ (two b tags)", "--")):
        rr = [r for r in results if r["mode"] == mode]
        if not rr:
            continue
        ax[0].plot([r["ma"] for r in rr], [r["br95"] for r in rr], st, color="k", label=lab + ", statistical only")
        ax[0].plot([r["ma"] for r in rr], [r["br95_syst"] for r in rr], st, color="gray", label=lab + ", 0.1% background uncertainty")
        ax[1].plot([r["ma"] for r in rr], [r["g_agZ_95_GeV_inv"] * 1e3 for r in rr], st, color="k", label=lab)
    ax[0].set_yscale("log"); ax[0].set_xlabel(r"$m_a$ (GeV)"); ax[0].set_ylabel(r"95% CL limit on BR($Z\to\gamma a$) $\times$ BR($a\to$ jets)")
    ax[1].set_yscale("log"); ax[1].set_xlabel(r"$m_a$ (GeV)"); ax[1].set_ylabel(r"$|g_{a\gamma Z}|$ limit (TeV$^{-1}$), BR($a\to$ jets) = 1")
    for a in ax:
        a.legend(frameon=False, fontsize=7); a.set_xticks([0, 40, 80])
    ax[0].set_title(f"FCC-ee Z pole, {N_Z:.0e} Z, statistical only", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "limits.png"), dpi=150)

    # photon spectrum figure
    fig, ax = plt.subplots(figsize=(5, 4))
    bins = np.linspace(4, 46, 85)
    ax.hist(bsel[:, C["egam"]], bins=bins, weights=np.full(len(bsel), wb), histtype="step", color="k", label=r"$q\bar q(\gamma)$")
    for m, ls in ((20, "-"), (50, "--"), (80, ":")):
        f = os.path.join(OUT, f"sig_gg_{m}.npz")
        if os.path.exists(f):
            d = np.load(f, allow_pickle=True); s = d["rows"]; s = s[presel(s)]
            ax.hist(s[:, C["egam"]], bins=bins, weights=np.full(len(s), N_Z * 1e-6 / int(d["ngen"])), histtype="step", color="gray", ls=ls,
                    label=rf"$m_a$ = {m} GeV, BR = $10^{{-6}}$")
    ax.set_yscale("log"); ax.set_xlabel("isolated photon energy (GeV)"); ax.set_ylabel("events / 0.5 GeV"); ax.legend(frameon=False, fontsize=8)
    ax.set_xticks([10, 25, 40])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "photon_spectrum.png"), dpi=150)


if __name__ == "__main__":
    main()
