#!/bin/bash
# Starts the CMS 2011 readers (first and second selection, two workers each) once the CMS 2012 period A readers have finished.
cd "$(dirname "$0")"
while pgrep -f "cms12a_first.py|cms12a_v4.py" > /dev/null; do sleep 300; done
echo "$(date '+%Y-%m-%d %H:%M') period A finished: $(ls ../out/auto/cms12a_gamgam | grep -c npz) and $(ls ../out/auto/cms12a_gamgam_v4 | grep -c npz) of 774 files; starting 2011"
for i in 1; do nohup ../.venv/bin/python cms11_first.py >> ../logs/cms11_first_$i.log 2>&1 & done
nohup ../.venv/bin/python cms11_v4.py >> ../logs/cms11_v4_1.log 2>&1 &
# (one worker per selection, to stay at 10 workers in total) REV=1 nohup ../.venv/bin/python cms11_v4.py >> ../logs/cms11_v4_rev_1.log 2>&1 &
echo "$(date '+%Y-%m-%d %H:%M') 2011 readers started"
