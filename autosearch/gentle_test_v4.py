import os, sys, time, threading, subprocess, warnings, json, faulthandler; warnings.filterwarnings("ignore")
from gentle_open import gopen
faulthandler.dump_traceback_later(150, exit=True)
u = json.load(open("units_cms11.json"))[201]["url"]; mx=[0]; stop=[False]
def watch():
    while not stop[0]:
        out = subprocess.run(["lsof","-nP","-a","-p",str(os.getpid()),"-i","TCP"],capture_output=True,text=True).stdout; mx[0]=max(mx[0],out.count("ESTABLISHED")); time.sleep(0.5)
threading.Thread(target=watch,daemon=True).start()
P = "recoPhotons_photons__RECO./recoPhotons_photons__RECO.obj/recoPhotons_photons__RECO.obj"; Q = "recoGsfElectrons_gsfElectrons__RECO./recoGsfElectrons_gsfElectrons__RECO.obj/recoGsfElectrons_gsfElectrons__RECO.obj"
t0=time.time(); f=gopen(u); t=f["Events"]; print("opened %.0f s"%(time.time()-t0), flush=True); keys=set(t.keys(recursive=True)); print("keys %.0f s"%(time.time()-t0), flush=True)
br=[P+s for s in (".pt_",".eta_",".phi_",".showerShapeBlock_.sigmaIetaIeta",".isolationR04_.trkSumPtHollowCone",".isolationR04_.ecalRecHitSumEt",".isolationR04_.hcalTowerSumEt",".pixelSeed_",".showerShapeBlock_.hcalDepth1OverEcal") if P+s in keys]+[Q+".pt_",Q+".eta_",Q+".phi_"]
print("electron branches present:", [Q+s in keys for s in (".pt_",".eta_",".phi_")], flush=True)
a=t.arrays(br,library="ak"); n=t.num_entries; stop[0]=True; time.sleep(.6)
print("events %d, %d columns, %.0f s, at most %d connections"%(n,len(br),time.time()-t0,mx[0]), flush=True)
