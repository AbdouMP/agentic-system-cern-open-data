#!/bin/bash
# Waits until the 178 research files of the three validation runs are read (or no progress for 60 minutes), then runs the comparison.
cd "$(dirname "$0")/../results"
last=-1; still=0
while true; do
  n=$(../.venv/bin/python -c "
import json,os
u=[x for x in json.load(open('../autosearch/units_atlas_physlite.json')) if x['run'] in (306448,305727,307354)]
print(sum(os.path.exists('../out/auto/atlas_physlite_gg/'+x['url'].split('/')[-1]+'.npz') for x in u))")
  [ "$n" -ge 178 ] && break
  if [ "$n" -eq "$last" ]; then still=$((still+1)); else still=0; fi; last=$n
  [ "$still" -ge 12 ] && { echo "$(date '+%d %b %H:%M') no progress for 60 minutes at $n of 178 files"; break; }
  sleep 300
done
echo "$(date '+%d %b %H:%M') validation files: $n of 178"
../.venv/bin/python atlas_physlite_validate.py 2>&1 | grep -v Warn
echo "$(date '+%d %b %H:%M') validation finished"
