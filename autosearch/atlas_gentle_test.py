"""One ATLAS research file read through a single fsspec HTTP handle (one session, sequential reads), recording the largest number
of open connections; used to check whether the CERN server accepts this gentler access before any ATLAS reader is restarted."""
import os, time, threading, subprocess, warnings, fsspec, uproot
warnings.filterwarnings("ignore")
url = "https://opendata.cern.ch/eos/opendata/atlas/rucio/data16_13TeV/DAOD_PHYSLITE.37020101._000010.pool.root.1"
mx = [0]; stop = [False]
def watch():
    while not stop[0]:
        out = subprocess.run(["lsof", "-nP", "-a", "-p", str(os.getpid()), "-i", "TCP"], capture_output=True, text=True).stdout
        mx[0] = max(mx[0], out.count("ESTABLISHED")); time.sleep(0.5)
threading.Thread(target=watch, daemon=True).start()
P = "AnalysisPhotonsAuxDyn."; E = "EventInfoAuxDyn."
BR = [P + x for x in ("pt", "eta", "phi", "DFCommonPhotonsIsEMLoose", "DFCommonPhotonsIsEMTight", "DFCommonPhotonsCleaning", "ptcone20", "topoetcone20", "topoetcone40")] + [E + "runNumber", E + "eventNumber", E + "lumiBlock"]
t0 = time.time()
try:
    with fsspec.filesystem("https").open(url, mode="rb", block_size=8 * 1024 * 1024, cache_type="readahead") as fh:
        t = uproot.open(fh)["CollectionTree"]; a = t.arrays(BR, library="ak"); n = t.num_entries
    stop[0] = True; time.sleep(0.6); print(time.strftime("%H:%M"), "ACCEPTED: events %d, read in %.1f s, at most %d open connections" % (n, time.time() - t0, mx[0]))
except Exception as e:
    stop[0] = True; print(time.strftime("%H:%M"), "REFUSED after %.1f s: %s" % (time.time() - t0, str(e)[:120]))
