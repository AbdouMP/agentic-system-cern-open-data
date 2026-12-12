"""Open (not blind) check of 193 and 197 GeV in the corrected CMS 2012 D files (cms12_gamgam_v2), by electron-match category.
Blindness of frozen12b was lifted at the user's decision on 2026-12-07 12:03 with 36 files read."""
import numpy as np, glob, os
from where148 import test
fs = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'auto', 'cms12_gamgam_v2', '*.npz')); n = 0; R = []
for f in fs:
    try: d = np.load(f, allow_pickle=True); R.append(d['rows']); n += int(d['n_events']); c = {k: i for i, k in enumerate(d['cols'])}
    except Exception: pass
r = np.concatenate(R); m = r[:, c['mass']]; pp = r[:, c['ptpair']]; nm = (r[:, c['dr1']] < 0.1).astype(int) + (r[:, c['dr2']] < 0.1).astype(int)
print(len(fs), 'files of 1500 (2012 D, corrected reader);', n, 'events')
def row(lab, k, m0):
    o, b, z, zl, zh = test(m[k], 0.012 * m0, m0); print(f'{lab:44s} obs {o:6d} bkg {b:9.1f} exc {o-b:+7.1f} Z {z:+.2f} ({zl:+.1f}..{zh:+.1f})')
row('Higgs 125, neither matched, all momenta', nm == 0, 125.); row('Higgs 125, any category', nm >= 0, 125.)
for m0 in (193., 197.):
    for lab, k in (('neither matched', nm == 0), ('one matched', nm == 1), ('both matched', nm == 2), ('all categories', nm >= 0)):
        row(f'{m0:.0f} <5 {lab}', k & (pp < 5), m0); row(f'{m0:.0f} <3 {lab}', k & (pp < 3), m0)
    row(f'{m0:.0f} 3-5 neither matched', (nm == 0) & (pp >= 3) & (pp < 5), m0)
k = (nm == 0) & (pp < 5); print('neither matched <5, neighbours:', ' | '.join(f"{g}: {test(m[k], 0.012*g, float(g))[2]:+.2f}" for g in (185, 187, 190, 193, 195, 197, 199, 201, 205)))
