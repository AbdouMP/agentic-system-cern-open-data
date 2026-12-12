#!/bin/bash
# Moves finished tables from the Mac's local reading folder to the SSD, one file at a time with a short pause (gentle on the SSD).
# Only files older than 5 minutes are moved (so no file is taken while being written). Nothing is deleted except the local copy
# after its copy on the SSD has the same size. usage: move_local_to_ssd.sh
L=/path/to/local_scratch/reading_local; S="$(cd "$(dirname "$0")/.." && pwd)/out/auto"; n=0
for d in "$L"/*_gamgam_*; do
  [ -d "$d" ] || continue; t="$S/$(basename "$d")"; [ -d "$t" ] || continue
  find "$d" -name '*.npz' -mmin +5 | while read f; do
    b=$(basename "$f"); cp "$f" "$t/$b.part" && [ "$(stat -f %z "$f")" = "$(stat -f %z "$t/$b.part")" ] && mv "$t/$b.part" "$t/$b" && rm -f "$f"; sleep 0.2
  done
done
echo "$(date '+%d %b %H:%M') moved; local now $(du -sh "$L" | cut -f1)"
