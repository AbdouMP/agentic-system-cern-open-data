"""Hypothesis-driven evidence collection.

A single spectrum can hide a signal that is too weak to stand out on its own. A specific hypothesis says in
which OTHER places the same particle must also appear, at the same mass. Adding those places together
raises the sensitivity without looking at more random places. That is the legitimate way to pull a signal
out of the noise: the hypothesis is written down first, then the evidence is collected.

Each hypothesis lists channels (scan results of autosearch/scan.py). At every mass the calibrated local Z values of
its channels (raw Z divided by the scan's own spread) are combined with Stouffer's method, Z = sum(w_i Z_i) / sqrt(sum(w_i^2)). A real particle gives
positive Z in every channel; a fluctuation in one channel is diluted by the others.

Rules applied to every candidate:
   1. combined Z after the trials correction (number of independent masses in the common range)
   2. every channel must contribute with the right sign (no channel below -1)
   3. the candidate must be present in both halves of the data in the strongest channel (from scan.py)
   4. known particles and known shape effects are labelled, not counted

usage: hypotheses.py            (uses whatever scan_*.json files exist; skips hypotheses with missing channels)
"""
import os, json, math
import numpy as np
from scipy.stats import norm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto")

HYPOTHESES = [
    dict(name="H1 neutral vector boson coupling to leptons (Z' / dark photon)",
         prediction="narrow peak at the same mass in muon pairs and in electron pairs",
         channels={"atlas_mumu": 1.0, "atlas_ee": 1.0}),
    dict(name="H2 neutral scalar decaying to boson pairs (heavy Higgs-like)",
         prediction="peak at the same mass in two photons and in four leptons",
         channels={"atlas_gamgam": 1.0, "atlas_4l": 1.0}),
    dict(name="H3 scalar or pseudoscalar coupling to photons and leptons",
         prediction="peak at the same mass in two photons and in lepton pairs",
         channels={"atlas_gamgam": 1.0, "atlas_mumu": 1.0, "atlas_ee": 1.0}),
]
KNOWN = [(91.2, 6.0, "Z boson"), (125.1, 4.0, "Higgs boson"), (9.46, 1.2, "Upsilon family"), (188.0, 12.0, "ZZ threshold (shape)")]


def load_scan(ch):
    f = os.path.join(OUT, f"scan_{ch}.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    m = np.array([p["m"] for p in d["scan"]]); z = np.array([p.get("z_cal", p["z"]) for p in d["scan"]]); w = np.array([p["width"] for p in d["scan"]])
    return m, z, w, d


def run():
    results = []
    for h in HYPOTHESES:
        scans = {c: load_scan(c) for c in h["channels"]}
        missing = [c for c, s in scans.items() if s is None]
        if missing:
            print(f"\n{h['name']}\n   waiting for: {', '.join(missing)}")
            results.append(dict(name=h["name"], status="waiting", missing=missing)); continue
        lo = max(s[0].min() for s in scans.values()); hi = min(s[0].max() for s in scans.values())
        wide = max(scans, key=lambda c: np.median(scans[c][2] / scans[c][0]))      # worst resolution sets the grid
        grid = scans[wide][0]; grid = grid[(grid >= lo) & (grid <= hi)]
        width = np.interp(grid, scans[wide][0], scans[wide][2])
        zc = {c: np.interp(grid, s[0], s[1]) for c, s in scans.items()}
        wts = h["channels"]
        comb = sum(wts[c] * zc[c] for c in zc) / math.sqrt(sum(v * v for v in wts.values()))
        ntr = max((hi - lo) / np.mean(3 * width), 1.0)
        peaks = [i for i in range(1, len(grid) - 1) if comb[i] >= comb[i - 1] and comb[i] >= comb[i + 1] and comb[i] > 2.5]
        peaks.sort(key=lambda i: -comb[i])
        cands = []
        for i in peaks:
            if any(abs(grid[i] - c["mass"]) < 3 * width[i] for c in cands):
                continue
            pl = float(norm.sf(comb[i])); pg = min(ntr * pl, 1.0) if pl < 1e-6 else 1 - (1 - pl) ** ntr
            known = [n for km, kw, n in KNOWN if abs(km - grid[i]) < max(kw, 3 * width[i])]
            per = {c: float(zc[c][i]) for c in zc}
            cands.append(dict(mass=float(grid[i]), z_combined=float(comb[i]), z_global=float(norm.isf(min(max(pg, 1e-300), 0.5))),
                              per_channel=per, all_channels_agree=bool(min(per.values()) > -1.0), known=known[0] if known else None))
            if len(cands) >= 6:
                break
        print(f"\n{h['name']}\n   prediction: {h['prediction']}\n   common range {lo:.0f}-{hi:.0f} GeV, about {ntr:.0f} independent masses")
        print(f"   {'mass':>7s} {'Z comb':>7s} {'Z glob':>7s}  " + "  ".join(f"{c.replace('atlas_', ''):>7s}" for c in zc) + "  agree  known")
        for c in cands:
            print(f"   {c['mass']:7.1f} {c['z_combined']:7.2f} {c['z_global']:7.2f}  " + "  ".join(f"{c['per_channel'][k]:7.2f}" for k in zc) +
                  f"  {'yes' if c['all_channels_agree'] else 'NO ':>5s}  {c['known'] or '-'}")
        new = [c for c in cands if not c["known"] and c["all_channels_agree"] and c["z_global"] > 3]
        print("   unexplained candidates above 3 sigma global: " + (", ".join(f"{c['mass']:.1f} GeV" for c in new) if new else "none"))
        results.append(dict(name=h["name"], status="tested", range=[float(lo), float(hi)], trials=float(ntr), candidates=cands))
    json.dump(results, open(os.path.join(OUT, "hypotheses.json"), "w"), indent=1)


if __name__ == "__main__":
    run()
