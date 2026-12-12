"""Getting the data: read photon pairs straight from the CERN Open Data portal.

Only the few columns needed are transferred from each 1-4 GB file; one small reduced table (*.npz) is written per file.
Needs the optional packages:  pip install "cernscope[fetch]"   (uproot, awkward, aiohttp, fsspec, requests)

    from cernscope.fetch import list_files, fetch
    files = list_files(6005)                       # CMS Run2012B DoublePhoton, AOD (record number on opendata.cern.ch)
    fetch(files[:5], "out/auto/cms12_test")        # five files as a test

CMS 2012 DoublePhoton records: 6005 (period B), 6031 (period C), 24446 (period D).
The reader below is the one used in this study for the CMS 2011/2012 AOD format ("second selection"):
  photons with pt > 20 GeV, in the barrel (|eta| < 1.4442) or endcap (1.566 < |eta| < 2.5),
  shower width sigma_ieta_ieta < 0.012 (barrel) or 0.034 (endcap), track isolation (hollow cone 0.4) < 2.6 or 2.3 GeV;
  the two highest-pt photons form the pair; pt1 > mass/3, pt2 > mass/4, pt2 > 25 GeV, mass > 70 GeV.
  dr1, dr2 = distance of each photon to the nearest electron with pt > 10 GeV (9 = none), to separate electrons later.
Please be gentle with the server: it refuses more than roughly 18-24 connections at a time. Use few parallel readers.
"""
import json, os, time, urllib.request
import numpy as np

P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"
Q = "recoGsfElectrons_gsfElectrons__RECO./recoGsfElectrons_gsfElectrons__RECO.obj/recoGsfElectrons_gsfElectrons__RECO.obj"
BR = {"pt": ".pt_", "eta": ".eta_", "phi": ".phi_", "sieie": ".showerShapeBlock_.sigmaIetaIeta", "chiso": ".isolationR04_.trkSumPtHollowCone",
      "phoiso": ".isolationR04_.ecalRecHitSumEt", "hcal": ".isolationR04_.hcalTowerSumEt", "hoe": ".showerShapeBlock_.hcalDepth1OverEcal"}
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "ptpair", "sieie1", "sieie2", "chiso1", "chiso2", "phoiso1", "phoiso2",
        "hoe1", "hoe2", "dr1", "dr2", "hcaliso1", "hcaliso2"]


def list_files(record_id):
    """Web addresses of every data file of one record of the CERN Open Data portal."""
    m = json.load(urllib.request.urlopen("https://opendata.cern.ch/api/records/%d" % int(record_id), timeout=90))["metadata"]
    out = []
    for ix in m.get("_file_indices", []):
        for f in ix["files"]: out.append(f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/"))
    return out or [f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/") for f in m.get("files", []) if f["uri"].endswith(".root")]


def open_remote(url, connections=4, xrootd=False):
    """Open a remote ROOT file on ONE session with a few kept-alive connections (a new connection per byte range gets you
    rate-limited). xrootd=True uses root://eospublic.cern.ch, the portal's route for bulk reading (needs the xrootd package)."""
    import uproot
    if xrootd:
        return uproot.open(url.replace("https://opendata.cern.ch/eos/", "root://eospublic.cern.ch//eos/"), timeout=120, handler=uproot.source.xrootd.XRootDSource)
    import aiohttp
    async def client(**kw):
        return aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=connections, limit_per_host=connections), timeout=aiohttp.ClientTimeout(total=240, sock_read=90), **kw)
    return uproot.open(url, handler=uproot.source.fsspec.FSSpecSource, get_client=client, cache_type="none")


def read_cms_aod_photon_pairs(url, xrootd=False):
    """One CMS 2011/2012 AOD file -> (rows, column names, number of events). One row per selected photon pair."""
    import awkward as ak
    f = open_remote(url, xrootd=xrootd)
    try:
        t = f["Events"]; keys = set(t.keys(recursive=True)); want = {k: P + s for k, s in BR.items() if P + s in keys}
        a = t.arrays(list(want.values()) + [Q + ".pt_", Q + ".eta_", Q + ".phi_"], library="ak"); n = t.num_entries
    finally:
        f.close()
    g = lambda k: a[want[k]]
    ae = abs(g("eta")); eb = ae < 1.4442; ee = (ae > 1.566) & (ae < 2.5)
    good = (g("pt") > 20) & (eb | ee) & ((eb & (g("sieie") < 0.012)) | (ee & (g("sieie") < 0.034))) & ((eb & (g("chiso") < 2.6)) | (ee & (g("chiso") < 2.3)))
    ek = a[Q + ".pt_"] > 10; pe = ak.cartesian([g("eta"), a[Q + ".eta_"][ek]], nested=True); pf = ak.cartesian([g("phi"), a[Q + ".phi_"][ek]], nested=True)
    mdr = ak.fill_none(ak.min(np.hypot(pe["0"] - pe["1"], (pf["0"] - pf["1"] + np.pi) % (2 * np.pi) - np.pi), axis=2), 9.0)
    ev = ak.sum(good, axis=1) >= 2
    if not int(ak.sum(ev)): return np.zeros((0, len(COLS)), np.float32), COLS, n
    o = ak.argsort(g("pt")[good][ev], ascending=False)
    two = lambda k: ak.to_numpy(g(k)[good][ev][o][:, :2]).astype(float)
    pt, eta, phi = two("pt"), two("eta"), two("phi")
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1])
    s, c, p, h, hc = two("sieie"), two("chiso"), two("phoiso"), two("hoe"), two("hcal"); dr = ak.to_numpy(mdr[good][ev][o][:, :2]).astype(float)
    rows = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], phi[:, 0], phi[:, 1], np.hypot(px, py), s[:, 0], s[:, 1], c[:, 0], c[:, 1],
                     p[:, 0], p[:, 1], h[:, 0], h[:, 1], dr[:, 0], dr[:, 1], hc[:, 0], hc[:, 1]], axis=1)
    rows = rows[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (pt[:, 1] > 25) & (m > 70)]
    return rows.astype(np.float32), COLS, n


def fetch(urls, dest, max_files=None, xrootd=False, log=print):
    """Read each file once and write dest/<name>.npz. Files already there are skipped, so the call can be repeated after a break.
    Stops after 3 failures in a row (broken connection). Returns the number of files written."""
    os.makedirs(dest, exist_ok=True); done = fails = 0
    for u in urls:
        name = u.split("/eos/opendata/")[-1].replace("/", "_"); out = os.path.join(dest, name + ".npz")
        if os.path.exists(out): continue
        t0 = time.time()
        try:
            rows, cols, n = read_cms_aod_photon_pairs(u, xrootd=xrootd)
            np.savez_compressed(out, rows=rows, cols=cols, n_events=n, source=u); fails = 0; done += 1
            entry = dict(file=name, status="done", events=int(n), pairs=int(len(rows)), seconds=round(time.time() - t0))
        except Exception as exc:
            fails += 1; entry = dict(file=name, status="failed", error="%s: %s" % (type(exc).__name__, str(exc)[:160]))
        with open(os.path.join(dest, "ledger.jsonl"), "a") as fl: fl.write(json.dumps(entry) + "\n")
        log(json.dumps(entry))
        if fails >= 3: log("3 failures in a row: stopping; call again to continue"); break
        if max_files and done >= max_files: break
    return done
