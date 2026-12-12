#!/bin/bash
# Keeps one cms16_detector worker going: restarts it when it stops after failures, until its share of the 133 files is done.
cd "$(dirname "$0")"
for try in $(seq 1 60); do
  [ -d ../out/auto ] || { sleep 60; continue; }
  ../.venv/bin/python cms16_detector.py "$1" "$2" >> "../logs/cms16_detector_$1.log" 2>&1 && break
  sleep 60
done
