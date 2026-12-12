#!/bin/bash
# Reduce every DELPHI output folder (data years, DELPHI's simulated background, simulated signal) to event tables.
cd "$(dirname "$0")/.."
D=/Volumes/alpwork/delphi
for y in 92 93 95; do [ -d $D/out$y ] && .venv/bin/python t2_hadronic/delphi_data.py reduce $D/out$y out/delphi/delphi$y.npz; done
for y in 94 95; do [ -d $D/outmc$y ] && .venv/bin/python t2_hadronic/delphi_data.py reduce $D/outmc$y out/delphi/delphimc$y.npz; done
for c in $D/sigout/*.counts; do
  tag=$(basename $c .counts); t=$D/sigtmp/$tag; mkdir -p $t; ln -sf $D/sigout/$tag.bin $t/; ln -sf $c $t/
  .venv/bin/python t2_hadronic/delphi_data.py reduce $t out/delphi/fullsim_$tag.npz
done
echo REDUCE_ALL_DONE
