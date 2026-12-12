#!/bin/bash
# usage: run_all.sh K N  -> worker K of N; runs the official CMS software on every file of files_all_periods.txt (2012 A, C, D and 2011 A, B) not yet done
K=$1; N=$2
cd /code/CMSSW_5_3_32/src && source /cvmfs/cms.cern.ch/cmsset_default.sh && eval `scramv1 runtime -sh`
i=0
while read name url; do
  i=$((i+1)); [ $((i % N)) -eq $K ] || continue
  [ -f /work/out/$name.root ] && continue
  for try in 1 2 3; do
    INFILE=$url OUTFILE=/work/out/$name.part$K.root cmsRun /work/val_cfg.py > /work/logs/$name.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then mv /work/out/$name.part$K.root /work/out/$name.root; echo "$(date +%H:%M) done $name"; break; fi
    echo "$(date +%H:%M) failed $name rc=$rc try $try"; sleep 60
  done
done < /work/files_all_periods.txt
echo "worker $K finished $(date)"
