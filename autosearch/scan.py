"""Generic automated bump scan over any reduced one-dimensional spectrum.

For every mass hypothesis m (step = half the resolution):
   window        m +- WIN resolutions, bins of half a resolution
   signal region m +- 1.5 resolutions
   background    exp(polynomial of order ORDER) fitted to the bins OUTSIDE the signal region (Poisson
                 likelihood), then integrated under the signal region
   local Z       from observed against predicted counts, with the uncertainty of the prediction
                 (from refitting bootstrap replicas of the sidebands) added in quadrature
Then
   * known resonances are masked or flagged (list per channel),
   * the largest excesses are checked in two independent halves of the data (odd / even run numbers):
     a real particle must show up in both,
   * a global significance is given with the trials factor N = scanned range / (3 resolutions).
The procedure is validated on known particles before anything else is believed.

usage: scan.py <channel>        (reads out/auto/<channel>/*.npz, writes out/auto/scan_<channel>.json and .png)
"""
import os, sys, glob, json, math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto")
ORDER, WIN, NBOOT = 3, 12.0, 12

# channel: mass range, relative resolution, extra selection, known resonances (mass, name)
CHANNELS = {
    # photon momenta are cut relative to the pair mass (0.35 and 0.25, as ATLAS does) so that the cuts do not
    # carve a turn-on peak into the mass spectrum; a fixed cut produced a false 11 sigma "excess" at 77 GeV
    "atlas_gamgam": dict(lo=70.0, hi=600.0, res=lambda m: 0.016 * m,
                         cut=lambda r, c: (r[:, c["pt1"]] > 0.35 * r[:, c["mass"]]) & (r[:, c["pt2"]] > 0.25 * r[:, c["mass"]]) & (r[:, c["pt1"]] > 25) & (r[:, c["pt2"]] > 25),
                         known=[(125.1, "Higgs boson"), (91.2, "Z (electrons taken as photons)")]),
    "atlas_mumu": dict(lo=12.0, hi=600.0, res=lambda m: 0.022 * m + 0.05, cut=lambda r, c: (r[:, c["pt1"]] > 27) & (r[:, c["pt2"]] > 10),
                       known=[(91.2, "Z"), (9.46, "Upsilon(1S)"), (10.02, "Upsilon(2S)"), (10.36, "Upsilon(3S)"), (3.097, "J/psi"), (54.0, "twice the muon momentum cut (shape, not a particle)")]),
    # an electron and a muon of opposite charge: no known particle decays this way, so any narrow peak is new physics
    "atlas_emu": dict(folders=["atlas_2l2j", "atlas_3lep"], mass_col="m_emu", lo=30.0, hi=600.0, res=lambda m: 0.025 * m + 0.3,
                      cut=lambda r, c: (r[:, c["m_emu"]] > 0) & (r[:, c["pt1"]] > 27) & (r[:, c["pt2"]] > 15), known=[]),
    "atlas_emu_2l": dict(folders=["atlas_2l2j"], mass_col="m_emu", lo=30.0, hi=600.0, res=lambda m: 0.025 * m + 0.3,
                         cut=lambda r, c: (r[:, c["m_emu"]] > 0) & (r[:, c["nel"]] + r[:, c["nmu"]] == 2) & (r[:, c["pt1"]] > 27) & (r[:, c["pt2"]] > 15), known=[]),
    # CMS, an independent experiment (2016 G-H, about 16 fb-1)
    "cms_gamgam": dict(lo=100.0, hi=600.0, res=lambda m: 0.012 * m,
                       cut=lambda r, c: (r[:, c["trig"]] != 0) & (r[:, c["pt1"]] > r[:, c["mass"]] / 3) & (r[:, c["pt2"]] > r[:, c["mass"]] / 4),
                       known=[(125.1, "Higgs boson")]),
    "cms_mumu": dict(lo=12.0, hi=600.0, res=lambda m: 0.013 * m + 0.02, cut=lambda r, c: (r[:, c["qprod"]] < 0) & (r[:, c["pt1"]] > 25),
                     known=[(91.2, "Z"), (50.0, "twice the muon momentum cut (shape, not a particle)")]),
    "cms_mumu_b": dict(folders=["cms_mumu"], lo=12.0, hi=70.0, res=lambda m: 0.013 * m + 0.02,
                       cut=lambda r, c: (r[:, c["qprod"]] < 0) & (r[:, c["pt1"]] > 25) & (r[:, c["nbjet"]] >= 1), known=[]),
    "atlas_4l": dict(lo=80.0, hi=600.0, res=lambda m: 0.02 * m, cut=lambda r, c: np.ones(len(r), bool),
                     known=[(91.2, "Z -> 4 leptons"), (125.1, "Higgs boson"), (190.0, "ZZ threshold (shape, not a particle)")]),
}


def load(channel):
    """Reduced tables of one channel. Files written by different versions of a reducer may have different
    columns: only the columns common to all files are kept."""
    tabs, n = [], 0
    folders = CHANNELS.get(channel, {}).get("folders", [channel])
    for f in sorted(sum((glob.glob(os.path.join(OUT, fo, "*.npz")) for fo in folders), [])):
        d = np.load(f, allow_pickle=True)
        tabs.append((d["rows"], list(d["cols"]))); n += int(d["n_events"])
    common = [k for k in tabs[0][1] if all(k in cols for _, cols in tabs)]
    r = np.concatenate([rows[:, [cols.index(k) for k in common]] for rows, cols in tabs])
    return r, {k: i for i, k in enumerate(common)}, n, len(tabs)


def fit_sideband(x, n, mask):
    """Poisson fit of exp(poly) to the bins where mask is True; returns the prediction for all bins."""
    u = (x - x.mean()) / (x.max() - x.min())
    xs, ns = u[mask], n[mask]
    start = np.zeros(ORDER + 1); start[0] = math.log(max(ns.mean(), 0.3))

    def nll(p):
        mu = np.exp(np.clip(np.polyval(p[::-1], xs), -30, 30))
        return float((mu - ns * np.log(mu)).sum())
    r = minimize(nll, start, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=3000))
    return np.exp(np.clip(np.polyval(r.x[::-1], u), -30, 30))


def local_z(m, masses, res, rng, boot=True):
    s = res(m)
    lo, hi = m - WIN * s, m + WIN * s
    e = np.arange(lo, hi + s / 2, s / 2)
    n, _ = np.histogram(masses, bins=e); n = n.astype(float)
    x = 0.5 * (e[1:] + e[:-1])
    sig = np.abs(x - m) < 1.5 * s
    side = ~sig
    if n[side].sum() < 30:
        return None
    pred = fit_sideband(x, n, side)
    b = pred[sig].sum(); obs = n[sig].sum()
    # guard against bends: if the smooth curve does not even describe the sidebands, a peak found in the
    # middle is an artefact of the fit (this produced three false alarms). Quality = Poisson deviance per bin.
    ps, ns = np.maximum(pred[side], 1e-9), n[side]
    dev = 2 * np.sum(ps - ns + np.where(ns > 0, ns * np.log(np.maximum(ns, 1e-9) / ps), 0.0))
    ndf = max(int(side.sum()) - (ORDER + 1), 1)
    smooth = bool(dev / ndf < 2.0)
    db = 0.0
    if boot:
        reps = []
        for _ in range(NBOOT):
            nb = n.copy(); nb[side] = rng.poisson(np.maximum(pred[side], 1e-9))
            reps.append(fit_sideband(x, nb, side)[sig].sum())
        db = float(np.std(reps))
    z = (obs - b) / math.sqrt(max(b + db * db, 1e-9))
    return dict(m=float(m), obs=float(obs), bkg=float(b), dbkg=db, z=float(z), width=float(s), fit_quality=float(dev / ndf), smooth=smooth)


def scan(channel):
    cfg = CHANNELS[channel]
    r, c, nev, nfiles = load(channel)
    r = r[cfg["cut"](r, c)]
    masses = r[:, c[cfg.get("mass_col", "mass")]]; runs = r[:, c["run"]]
    rng = np.random.default_rng(11)
    print(f"{channel}: {nfiles} files, {nev} events read, {len(r)} entries after selection; scanning {cfg['lo']:.0f}-{cfg['hi']:.0f} GeV")
    pts, m = [], cfg["lo"]
    while m < cfg["hi"]:
        p = local_z(m, masses, cfg["res"], rng, boot=False)
        if p:
            pts.append(p)
        m += 0.5 * cfg["res"](m)
    ntrials = sum(0.5 * cfg["res"](p["m"]) for p in pts) and (cfg["hi"] - cfg["lo"]) / np.mean([3 * p["width"] for p in pts]) if pts else 1
    # local maxima of Z, strongest first
    zs = np.array([p["z"] for p in pts])
    peaks = [i for i in range(1, len(pts) - 1) if zs[i] >= zs[i - 1] and zs[i] >= zs[i + 1] and zs[i] > 2.5 and pts[i]["smooth"]]
    nbad = sum(1 for p in pts if not p["smooth"])
    # scale of chance fluctuations, measured on the scan itself: robust spread (median absolute deviation) of the
    # significances at masses with a smooth background and away from known particles
    good = np.array([p["z"] for p in pts if p["smooth"] and not any(abs(km - p["m"]) < 4 * p["width"] for km, _ in cfg["known"])])
    spread = max(float(1.4826 * np.median(np.abs(good - np.median(good)))), 1.0) if len(good) > 8 else 1.0
    for p in pts:
        p["z_cal"] = p["z"] / spread
    print(f"{nbad} of {len(pts)} masses rejected because the background is not smooth there; robust spread of the rest {spread:.2f} (1.0 expected)")
    found = []
    for i in peaks:
        p = pts[i]
        if any(abs(p["m"] - q["m"]) < 3 * p["width"] for q in found):
            continue
        full = local_z(p["m"], masses, cfg["res"], rng, boot=True)
        halves = [local_z(p["m"], masses[(runs % 2) == k], cfg["res"], rng, boot=False) for k in (0, 1)]
        known = [name for km, name in cfg["known"] if abs(km - p["m"]) < 3 * p["width"]]
        pl = float(norm.sf(full["z"] / spread)); nt = max(ntrials, 1)
        pg = min(nt * pl, 1.0) if pl < 1e-6 else 1 - (1 - pl) ** nt
        full["z_calibrated"] = full["z"] / spread
        found.append(dict(**full, p_local=pl, p_global=float(pg), z_global=float(norm.isf(min(max(pg, 1e-300), 0.5))),
                          z_half_even=halves[0]["z"] if halves[0] else None, z_half_odd=halves[1]["z"] if halves[1] else None,
                          known=known[0] if known else None))
        if len(found) >= 8:
            break
    print(f"trials factor about {ntrials:.0f}; excesses above 2.5 sigma local (strongest first):")
    print(f"{'mass':>8s} {'obs':>8s} {'bkg':>10s} {'Z raw':>8s} {'Z global':>9s} {'Z even':>7s} {'Z odd':>7s}  known particle")
    for f in found:
        print(f"{f['m']:8.2f} {f['obs']:8.0f} {f['bkg']:10.1f} {f['z']:8.2f} {f['z_global']:9.2f} "
              f"{(f['z_half_even'] if f['z_half_even'] is not None else float('nan')):7.2f} {(f['z_half_odd'] if f['z_half_odd'] is not None else float('nan')):7.2f}  {f['known'] or '-'}")
    json.dump(dict(channel=channel, files=nfiles, events=nev, entries=int(len(r)), trials=float(ntrials), scan=pts, excesses=found),
              open(os.path.join(OUT, f"scan_{channel}.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    edges = np.geomspace(cfg["lo"], cfg["hi"], 160)
    h, _ = np.histogram(masses, bins=edges)
    ax[0].step(edges[:-1], h / np.diff(edges), where="post", color="k"); ax[0].set_yscale("log"); ax[0].set_xscale("log")
    ax[0].set_ylabel("entries / GeV"); ax[0].set_title(channel, fontsize=9)
    ax[1].plot([p["m"] for p in pts], zs, color="k", lw=0.8); ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set_ylabel("local Z"); ax[1].set_xlabel("mass (GeV)")
    for f in found:
        if f["known"]:
            ax[1].annotate(f["known"].split(" ")[0], (f["m"], f["z"]), fontsize=7, ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"scan_{channel}.png"), dpi=150)


if __name__ == "__main__":
    scan(sys.argv[1])
