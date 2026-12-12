"""190-201 GeV and 183-188 GeV in slices of pair momentum, ATLAS and CMS 13 TeV photon pairs, with ONE method for all slices:
separate 1 GeV bins, one smooth curve per slice (exp of degree-4 polynomial in log mass) over 140-260 GeV (CMS 152-260 GeV)."""
import os, sys, io, contextlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()): import muon_and_spin_test as T
SL = [(0, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 100), (100, 1e9)]
for k in ("ATLAS photon pairs", "CMS photon pairs"):
    r, LO = T.S[k]; print("\n" + k); print("pair momentum GeV | pairs in fit range | 183-188 GeV observed/expected, sigma | 190-201 GeV observed/expected, sigma")
    for a, b in SL + [(0, 5), (5, 1e9), (0, 1e9)]:
        w = (r[:, 3] >= a) & (r[:, 3] < b); o, sc = T.reg(r[w, 0], LO); print("%s | %d | %s | %s" % ("%g-%g" % (a, b) if b < 1e8 else "%g and above" % a, (w & (r[:, 0] > LO) & (r[:, 0] < 260)).sum(), o[0], o[1]))
