"""Checks that the XRootD route returns exactly the same photon columns as the web route, for one CMS 2011 file.
Writes check_xrootd_equals_web.json"""
import json, os, re, sys, time, numpy as np, awkward as ak
H = os.path.dirname(os.path.abspath(__file__)); A = os.path.join(H, "..", "autosearch"); sys.path.insert(0, A)
import gentle_open as g
ns = {}; exec("\n".join(l for l in open(os.path.join(A, "cms11_first.py")).read().splitlines() if re.match(r"^(P|BR)\s*=", l)), ns); P, BR = ns["P"], ns["BR"]
u = json.load(open(os.path.join(A, "units_cms11.json")))[5]["url"]; res = {}; sec = {}; n = None; want = []
for mode in ("1", "0"):
    os.environ["ALP_XROOTD"] = mode
    for attempt in range(12):
        try:
            t0 = time.time(); f = g.gopen(u); t = f["Events"]; keys = set(t.keys(recursive=True)); want = [P + s for s in BR.values() if P + s in keys]
            a = t.arrays(want, library="ak"); res[mode] = [ak.to_numpy(ak.flatten(a[x])) for x in want]; sec[mode] = round(time.time() - t0); n = int(t.num_entries); f.close(); break
        except Exception as exc:
            print("retry", attempt, type(exc).__name__, flush=True); time.sleep(150)
out = dict(file=u, events=n, columns=len(want), photons=int(len(res["1"][0])) if "1" in res else None, seconds_xrootd=sec.get("1"), seconds_web=sec.get("0"),
           identical=bool(all(np.array_equal(x, y, equal_nan=True) for x, y in zip(res["0"], res["1"]))) if len(res) == 2 else None)
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(H, "check_xrootd_equals_web.json"), "w"), indent=1)
