#!/bin/bash
# usage: run_all_rev.sh K N -> worker K of N, taking files.txt from the END, so it does not collide with run_all.sh workers
K=$1; N=$2
cd /code/CMSSW_5_3_32/src && source /cvmfs/cms.cern.ch/cmsset_default.sh && eval `scramv1 runtime -sh`
i=0
tac /work/files.txt | while read name url; do
  i=$((i+1)); [ $((i % N)) -eq $K ] || continue
  [ -f /work/out/$name.root ] && continue
  ls /work/out/$name.part*.root >/dev/null 2>&1 && continue     # another worker is on it
  for try in 1 2 3; do
    INFILE=$url OUTFILE=/work/out/$name.partR$K.root cmsRun /work/val_cfg.py > /work/logs/$name.rev.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then mv /work/out/$name.partR$K.root /work/out/$name.root; echo "$(date +%H:%M) done $name"; break; fi
    echo "$(date +%H:%M) failed $name rc=$rc try $try"; sleep 60
  done
done
echo "reverse worker $K finished $(date)"
