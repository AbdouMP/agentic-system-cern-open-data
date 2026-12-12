#!/bin/bash
# Keeps one reader going: runs it again whenever it stops (a reader stops itself after 3 failures in a row, for example when the
# Mac slept and its connection broke), until a complete pass adds no new file. usage: keep_reader.sh <reader.py> <log>
cd "$(dirname "$0")"; export ALP_XROOTD=1
while true; do
  [ -d ../out/auto ] || { sleep 60; continue; }            # work volume not mounted: wait
  before=$(grep -c '"done"' "$2" 2>/dev/null); before=${before:-0}
  ../.venv/bin/python "$1" >> "$2" 2>&1; code=$?
  after=$(grep -c '"done"' "$2" 2>/dev/null); after=${after:-0}
  [ "$code" -eq 0 ] && [ "$after" -eq "$before" ] && { echo "$(date '+%d %b %H:%M') $1: complete pass with nothing new, finished" >> "$2"; break; }
  sleep 30
done
