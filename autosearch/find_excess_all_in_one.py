"""All in one: extraction from CERN Open Data and the search for the two-photon excess at low pair transverse momentum,
for the three samples of the paper:

    atlas   ATLAS 2015-16, 13 TeV   (open-data ntuples "GamGam", 16 files)
    cms16   CMS 2016 G-H, 13 TeV    (NanoAOD, DoubleEG, 133 files)
    cms12   CMS 2012 B-C-D, 8 TeV   (AOD, DoublePhoton, 8011 files of 1-4 GB; mixed photons and electrons, see note)

usage
    python find_excess_all_in_one.py extract atlas|cms16|cms12 [K N] [MAXFILES]   read the CERN files (worker K of N)
    python find_excess_all_in_one.py find [own|existing]                          counting test and peak fit
    python find_excess_all_in_one.py all                                          extract the three samples, then find

Extraction reads only the needed columns over HTTPS (nothing is downloaded to disk) and writes one small table of
selected pairs per CERN file to ../out/one/<sample>/. Finished files are skipped, so the command can be repeated.
"find existing" uses the tables already made by the separate readers of this project (../out/auto/...), which is
the quick way to get the numbers; "find own" uses the tables written by this script.

Files expected beside this script: units_cms_gg3.json (CMS 2016 file list), cms_golden_2016.json (certified
luminosity blocks of 2016), units_cms12.json (CMS 2012 file list; rebuilt from the CERN records if missing).

Note on cms12: in the 2012 AOD format the electron-veto flag reads as false for every candidate when read this
way, so this sample contains electron pairs as well as photon pairs, and its photon energies are uncorrected.
Needs: numpy, scipy, awkward, uproot (with aiohttp/fsspec for HTTP)."""
import os, sys, json, time, glob, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OWN = os.path.join(HERE, "..", "out", "one"); EXISTING = os.path.join(HERE, "..", "out", "auto")
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "lumi", "trig"]
ATLAS_PERIODS = ["data15_period" + p for p in "DEFGHJ"] + ["data16_period" + p for p in "ABCDEFGIKL"]
ATLAS_URL = "https://opendata.cern.ch/eos/opendata/atlas/rucio/opendata/ODEO_FEB2025_v0_GamGam_%s.GamGam.root"
CMS_TRIG = "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90"
P12 = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"
# mass resolution of each sample (GeV) used for windows and for the Gaussian of the fit
RES = {"atlas": lambda m: 0.016 * m, "cms16": lambda m: 0.012 * m, "cms12": lambda m: 0.012 * m}
TITLE = {"atlas": "ATLAS 2015-16, 13 TeV", "cms16": "CMS 2016 (certified), 13 TeV", "cms12": "CMS 2012, 8 TeV (photons and electrons mixed)"}


# ------------------------------------------------------------------ extraction
def pair(pt, eta, phi):
    """mass and transverse momentum of the pair from the two leading candidates (massless)"""
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    pp = np.hypot(pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]), pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]))
    return m, pp


def pieces(url, tree, branches, step):
    """yield the wanted columns of a remote ROOT file in pieces of `step` events; a failed piece is asked for again"""
    import uproot
    n, pos, tries = None, 0, 0
    while n is None or pos < n:
        try:
            t = uproot.open(url, timeout=150, handler=uproot.source.http.HTTPSource, num_workers=4)[tree]
            n = t.num_entries; keys = set(t.keys()); br = [b for b in branches if b in keys]
            while pos < n:
                a = t.arrays(br, entry_start=pos, entry_stop=min(pos + step, n)); yield a, keys, n
                pos = min(pos + step, n); tries = 0
        except Exception:
            tries += 1
            if tries > 40: raise
            time.sleep(min(5 * tries, 60))


def table(pt, eta, phi, run, lumi, trig, keep):
    m, pp = pair(pt, eta, phi)
    return np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], pp, run, lumi, trig], axis=1)[keep(m, pt)]


def read_atlas(url):
    """ATLAS: tight identification and isolation, |eta| < 2.37 without the crack; momenta in GeV"""
    import awkward as ak
    rows, n = [], 0
    for a, keys, n in pieces(url, "analysis", ["photon_pt", "photon_eta", "photon_phi", "photon_isTightID", "photon_isTightIso", "trigP", "runNumber"], 60_000):
        ae = abs(a.photon_eta); g = a.photon_isTightID & a.photon_isTightIso & (ae < 2.37) & ~((ae > 1.37) & (ae < 1.52))
        ev = ak.sum(g, axis=1) >= 2
        if not int(ak.sum(ev)): continue
        o = ak.argsort(a.photon_pt[g][ev], ascending=False)
        pt, eta, phi = (ak.to_numpy(a[k][g][ev][o][:, :2]).astype(float) for k in ("photon_pt", "photon_eta", "photon_phi"))
        z = np.zeros(len(pt))
        rows.append(table(pt, eta, phi, ak.to_numpy(a.runNumber[ev]).astype(float), z, ak.to_numpy(a.trigP[ev]).astype(float),
                          lambda m, pt: (pt[:, 0] > 0.35 * m) & (pt[:, 1] > 0.25 * m) & (pt[:, 0] > 25) & (pt[:, 1] > 25) & (m > 100)))
    return rows, n


def read_cms16(url):
    """CMS 2016 NanoAOD: photon identification (MVA, 90 per cent), electron veto, no pixel seed"""
    import awkward as ak
    rows, n = [], 0
    for a, keys, n in pieces(url, "Events", ["run", "luminosityBlock", "Photon_pt", "Photon_eta", "Photon_phi", "Photon_mvaID_WP90", "Photon_electronVeto", "Photon_pixelSeed", CMS_TRIG], 100_000):
        ae = abs(a.Photon_eta)
        g = a.Photon_mvaID_WP90 & a.Photon_electronVeto & (~a.Photon_pixelSeed) & (a.Photon_pt > 20) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5)))
        ev = ak.sum(g, axis=1) >= 2
        if not int(ak.sum(ev)): continue
        a = a[ev]; g = g[ev]
        pt, eta, phi = (ak.to_numpy(a[k][g][:, :2]).astype(float) for k in ("Photon_pt", "Photon_eta", "Photon_phi"))
        trig = ak.to_numpy(a[CMS_TRIG]).astype(float) if CMS_TRIG in keys else np.full(len(pt), -1.0)
        rows.append(table(pt, eta, phi, ak.to_numpy(a.run).astype(float), ak.to_numpy(a.luminosityBlock).astype(float), trig,
                          lambda m, pt: (pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (m > 100)))
    return rows, n


def read_cms12(url):
    """CMS 2012 AOD: shower shape and charged isolation as stored; no working electron veto (see note at the top)"""
    import awkward as ak, uproot
    br = {"pt": ".pt_", "eta": ".eta_", "phi": ".phi_", "sieie": ".showerShapeBlock_.sigmaIetaIeta", "chiso": ".pfIsolation_.chargedHadronIso", "pix": ".pixelSeed_"}
    for attempt in range(4):
        try:
            t = uproot.open(url, timeout=150, handler=uproot.source.http.HTTPSource, num_workers=6)["Events"]
            keys = set(t.keys(recursive=True)); want = {k: P12 + s for k, s in br.items() if P12 + s in keys}; a = t.arrays(list(want.values()), library="ak"); n = t.num_entries; break
        except Exception:
            if attempt == 3: raise
            time.sleep(10 * (attempt + 1))
    g = lambda k: a[want[k]]
    ae = abs(g("eta")); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
    good = (g("pt") > 20) & (eb | ee) & ((eb & (g("sieie") < 0.012)) | (ee & (g("sieie") < 0.034))) & ((eb & (g("chiso") < 2.6)) | (ee & (g("chiso") < 2.3)))
    if "pix" in want: good = good & (g("pix") == 0)
    ev = ak.sum(good, axis=1) >= 2
    if not int(ak.sum(ev)): return [], n
    o = ak.argsort(g("pt")[good][ev], ascending=False)
    pt, eta, phi = (ak.to_numpy(g(k)[good][ev][o][:, :2]).astype(float) for k in ("pt", "eta", "phi")); z = np.zeros(len(pt))
    return [table(pt, eta, phi, z, z, z + 1, lambda m, pt: (pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (pt[:, 1] > 25) & (m > 100))], n


def file_list(sample):
    if sample == "atlas": return [ATLAS_URL % p for p in ATLAS_PERIODS]
    if sample == "cms16": return [u["url"] for u in json.load(open(os.path.join(HERE, "units_cms_gg3.json")))]
    f = os.path.join(HERE, "units_cms12.json")
    if not os.path.exists(f):                      # CERN Open Data records of the 2012 two-photon stream, periods B, C, D
        u = []
        for rid in (6005, 6031, 24446):
            m = json.load(urllib.request.urlopen("https://opendata.cern.ch/api/records/%d" % rid, timeout=90))["metadata"]
            u += [dict(url=x["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/"), size=x["size"]) for ix in m["_file_indices"] for x in ix["files"]]
        json.dump(u, open(f, "w"))
    return [u["url"] for u in json.load(open(f))]


def extract(sample, k=0, n=1, maxfiles=None):
    dest = os.path.join(OWN, sample); os.makedirs(dest, exist_ok=True); reader = {"atlas": read_atlas, "cms16": read_cms16, "cms12": read_cms12}[sample]; done = 0
    for i, url in enumerate(file_list(sample)):
        if i % n != k: continue
        name = "_".join(url.split("/")[-3:]) if sample == "cms12" else os.path.basename(url); out = os.path.join(dest, name + ".npz")
        if os.path.exists(out): continue
        t0 = time.time()
        try:
            rows, nev = reader(url); r = np.concatenate(rows) if rows else np.zeros((0, len(COLS)))
            np.savez_compressed(out, rows=r.astype(np.float32), cols=COLS, n_events=nev, source=url)
            print("%s %s: %d events, %d pairs kept, %d s" % (time.strftime("%H:%M"), name, nev, len(r), time.time() - t0), flush=True)
        except Exception as exc:
            print("%s %s: FAILED %s %s" % (time.strftime("%H:%M"), name, type(exc).__name__, str(exc)[:120]), flush=True)
        done += 1
        if maxfiles and done >= maxfiles: break


# ------------------------------------------------------------------ finding
def load(sample, source):
    """pairs of one sample after its final selection: (rows, columns, number of files)"""
    folder = os.path.join(OWN, sample) if source == "own" else os.path.join(EXISTING, {"atlas": "atlas_gamgam", "cms16": "cms_gamgam3", "cms12": "cms12_gamgam"}[sample])
    tabs, has_lumi = [], False
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); r = d["rows"]; cf = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        z = np.zeros(len(r))                       # tables of different readers: keep the common columns by name
        tabs.append(np.stack([r[:, cf[k]] if k in cf else z for k in COLS], axis=1) if len(r) else np.zeros((0, len(COLS))))
        has_lumi = "lumi" in cf
    if not tabs: return None, None, 0
    c = {k: i for i, k in enumerate(COLS)}
    if not has_lumi: c = {k: i for k, i in c.items() if k != "lumi"}
    r = np.concatenate(tabs); m = r[:, c["mass"]]
    if sample == "atlas": r = r[(r[:, c["pt1"]] > 0.35 * m) & (r[:, c["pt2"]] > 0.25 * m) & (r[:, c["pt1"]] > 25) & (r[:, c["pt2"]] > 25)]
    if sample == "cms16":
        r = r[(r[:, c["trig"]] != 0) & (r[:, c["pt1"]] > m / 3) & (r[:, c["pt2"]] > m / 4)]
        g = os.path.join(HERE, "cms_golden_2016.json")
        if os.path.exists(g) and "lumi" in c:
            G = json.load(open(g)); r = r[np.array([any(a <= int(l) <= b for a, b in G.get(str(int(ru)), ())) for ru, l in zip(r[:, c["run"]], r[:, c["lumi"]])], bool)]
        else: print("  warning: certified-run list not applied to cms16")
    return r, c, len(tabs)


def counting(m, res, m0, nw=2):
    """sideband counting test: window of +-nw resolutions, background from an exponential of a polynomial (orders 2, 3, 4)
    fitted outside the window over +-12 resolutions. Returns observed pairs, expected pairs, significance in sigma.
    Pseudo-experiments show that this test overstates by about 26 to 50 per cent."""
    from scipy.optimize import minimize
    edges = np.arange(m0 - 12 * res, m0 + 12 * res + 1e-9, res / 2); h, _ = np.histogram(m, edges); x = .5 * (edges[1:] + edges[:-1]); sig = abs(x - m0) < nw * res; out = []
    for o in (2, 3, 4):
        u = (x - x.mean()) / (x.max() - x.min()); A = np.vander(u, o + 1, increasing=True)
        f = lambda p: (np.exp(A[~sig] @ p) - h[~sig] * (A[~sig] @ p)).sum()
        p0 = np.zeros(o + 1); p0[0] = np.log(max(h.mean(), 1)); mu = np.exp(A @ minimize(f, p0, method="BFGS").x); out.append((h[sig].sum(), mu[sig].sum()))
    o = np.array(out); z = (o[:, 0] - o[:, 1]) / np.sqrt(o[:, 1])
    return int(o[0, 0]), float(np.median(o[:, 1])), float(np.median(z))


def peak_fit(m, res, lo=160., hi=240., grid=np.arange(186., 200.01, 1.)):
    """full-range likelihood fit, 1 GeV bins: exp(quadratic) background plus a Gaussian of the sample's resolution.
    Returns the best mass (GeV), the fitted pairs and the local significance in sigma."""
    from scipy.optimize import minimize
    e = np.arange(lo, hi + .01, 1.); x = .5 * (e[1:] + e[:-1]); u = (x - .5 * (lo + hi)) / (.5 * (hi - lo)); h, _ = np.histogram(m, e)
    def nll(p, m0=None):
        mu = np.exp(p[0] + p[1] * u + p[2] * u * u)
        if m0 is not None: w = res(m0); mu = mu + max(p[3], 0) * np.exp(-.5 * ((x - m0) / w) ** 2) / (w * np.sqrt(2 * np.pi))
        return (mu - h * np.log(mu)).sum()
    opt = dict(xatol=1e-5, fatol=1e-8, maxiter=6000); b = minimize(nll, [np.log(max(h.mean(), 1)), -1, 0], method="Nelder-Mead", options=opt); best = (0., None, 0.)
    for m0 in grid:
        s = minimize(lambda p: nll(p, m0), np.r_[b.x, 10], method="Nelder-Mead", options=opt); q = 2 * (b.fun - s.fun)
        if q > best[0]: best = (q, float(m0), max(float(s.x[3]), 0))
    return best[1], best[2], float(np.sqrt(max(best[0], 0)))


def find(source):
    result = {}
    for s in ("atlas", "cms16", "cms12"):
        r, c, nf = load(s, source)
        if r is None: print("\n%s: no tables found (%s)" % (TITLE[s], source)); continue
        m, pp = r[:, c["mass"]], r[:, c["ptpair"]]; res = RES[s]; out = {"files": nf}
        print("\n%s: %d files, %d pairs between 150 and 260 GeV" % (TITLE[s], nf, int(((m > 150) & (m < 260)).sum())))
        if (m < 112).any():
            o, b, z = counting(m, res(125.), 125.); print("  check, Higgs boson at 125 GeV, all pairs: %d pairs observed, %.1f pairs expected, %+.1f sigma" % (o, b, z))
        for lab, k in (("pair momentum below 5 GeV", pp < 5), ("pair momentum below 3 GeV", pp < 3), ("pair momentum 3 to 5 GeV", (pp >= 3) & (pp < 5)), ("pair momentum 5 to 10 GeV", (pp >= 5) & (pp < 10))):
            mm = m[k]; print("  " + lab); out[lab] = {}
            for m0 in (191., 193., 195., 197.):
                o, b, z = counting(mm, res(m0), m0); out[lab]["%d GeV" % m0] = dict(observed_pairs=o, expected_pairs=round(b, 1), counting_sigma=round(z, 2))
                print("    %d GeV: %d pairs observed, %.1f pairs expected, %+.1f sigma (counting test)" % (m0, o, b, z))
            if lab.endswith(("5 GeV", "3 GeV")) and "to" not in lab:
                m0, n, z = peak_fit(mm, res); out[lab]["peak_fit"] = dict(mass_GeV=m0, pairs=round(n, 1), local_sigma=round(z, 2))
                print("    peak fit, mass free from 186 to 200 GeV: %.0f GeV, %.0f pairs, %.1f sigma (local)" % (m0, n, z))
        result[s] = out
    f = os.path.join(HERE, "..", "out", "find_excess_result_%s.json" % source); json.dump(result, open(f, "w"), indent=1); print("\nsaved", os.path.abspath(f))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit()
    if a[0] == "extract": extract(a[1], int(a[2]) if len(a) > 3 else 0, int(a[3]) if len(a) > 3 else 1, int(a[4]) if len(a) > 4 else (int(a[2]) if len(a) == 3 else None))
    elif a[0] == "find": find(a[1] if len(a) > 1 else ("own" if glob.glob(os.path.join(OWN, "*", "*.npz")) else "existing"))
    elif a[0] == "all":
        for s in ("atlas", "cms16", "cms12"): extract(s)
        find("own")
