"""History of the ACCEPTED photon pairs (full selection, pair momentum < 5 GeV) in period B, from results/cutflow_v4_log.jsonl."""
import json, os
seen = set(); print("files | 193 GeV | 194 GeV | 197 GeV   (observed / expected, excess)")
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "cutflow_v4_log.jsonl")):
    d = json.loads(l)
    if d["period"] != "B" or d["files"] in seen: continue
    seen.add(d["files"]); s = [x for x in d["stages"] if x["stage"].startswith("5")][0]["count"]
    print(f"  {d['files']:5d} | " + " | ".join(f"{s[k]['obs']} / {s[k]['bkg']} ({s[k]['exc']:+.1f})" if s[k] else "too few" for k in ("193", "194", "197")))
