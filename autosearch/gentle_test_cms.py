import os, sys, time, threading, subprocess, warnings; warnings.filterwarnings("ignore")
from gentle_open import gopen
import json
u = json.load(open("units_cms11.json"))[200]["url"]; mx=[0]; stop=[False]
def watch():
    while not stop[0]:
        out = subprocess.run(["lsof","-nP","-a","-p",str(os.getpid()),"-i","TCP"],capture_output=True,text=True).stdout; mx[0]=max(mx[0],out.count("ESTABLISHED")); time.sleep(0.5)
threading.Thread(target=watch,daemon=True).start()
P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"
t0=time.time(); f=gopen(u); t=f["Events"]; keys=set(t.keys(recursive=True))
br=[P+s for s in (".pt_",".eta_",".phi_",".showerShapeBlock_.sigmaIetaIeta",".isolationR04_.trkSumPtHollowCone",".isolationR04_.ecalRecHitSumEt",".pixelSeed_",".showerShapeBlock_.hcalDepth1OverEcal") if P+s in keys]
a=t.arrays(br,library="ak"); n=t.num_entries; f.close(); stop[0]=True; time.sleep(.6)
print("events %d, %d columns, %.0f s, at most %d connections"%(n,len(br),time.time()-t0,mx[0]))
