"""All results in one Excel workbook: sample summary, the scan at every mass for each year and pair-momentum band
(observed and expected pairs as data; excess and significance as formulas), the 2012 split by pair type, the validation with the
official CMS software, and the low-momentum pairs themselves. Writes two_photon_scan_all_data.xlsx."""
import os, sys, json, glob, runpy, io, contextlib, datetime, numpy as np, warnings
warnings.filterwarnings("ignore"); sys.argv = sys.argv[:1]
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as L
import methods_table as M
HERE = os.path.dirname(os.path.abspath(__file__)); AUTO = os.path.join(HERE, "..", "out", "auto"); AS = os.path.join(HERE, "..", "autosearch"); sys.path.insert(0, AS)
from where148 import test
F = Font(name="Arial", size=10); FB = Font(name="Arial", size=10, bold=True); FT = Font(name="Arial", size=13, bold=True); HEAD = PatternFill("solid", fgColor="DDE6F0"); WRAP = Alignment(wrap_text=True, vertical="top")
# ---------------- samples: arrays of (mass, pair momentum, pt1, pt2, eta1, eta2, run)
r = M.tables("atlas_gamgam"); m = r[:, 0]; r = r[(r[:, 1] > 0.35 * m) & (r[:, 2] > 0.25 * m) & (r[:, 1] > 25) & (r[:, 2] > 25)]
def cols(t, names):
    return t
A = {}; info = {}
def tab(folder, keep=None):
    out = []; nf = 0; ne = 0
    for f in sorted(glob.glob(os.path.join(AUTO, folder, "*.npz"))):
        try: d = np.load(f, allow_pickle=True); rr = d["rows"]; c = {str(k): i for i, k in enumerate(d["cols"])}
        except Exception: continue
        nf += 1; ne += int(d["n_events"])
        if not len(rr): continue
        g = lambda k: rr[:, c[k]] if k in c else np.zeros(len(rr))
        out.append(np.stack([g("mass"), g("ptpair"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("run"), g("lumi"), g("trig")], axis=1))
    return np.concatenate(out), nf, ne
t, nf, ne = tab("atlas_gamgam"); mm = t[:, 0]; t = t[(t[:, 2] > 0.35 * mm) & (t[:, 3] > 0.25 * mm) & (t[:, 2] > 25) & (t[:, 3] > 25)]
ne15 = sum(int(np.load(f, allow_pickle=True)["n_events"]) for f in glob.glob(os.path.join(AUTO, "atlas_gamgam", "*data15*.npz"))); ne16 = ne - ne15
A["ATLAS 2015"] = t[t[:, 6] < 290000]; A["ATLAS 2016"] = t[t[:, 6] >= 290000]
info["ATLAS 2015"] = ("13 TeV", "6 of 6", ne15, "tight photon identification and isolation; all runs of the open release", 0.016, 100, 1e9); info["ATLAS 2016"] = ("13 TeV", "10 of 10", ne16, "tight photon identification and isolation; all runs of the open release", 0.016, 100, 1e9)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): C15 = runpy.run_path(os.path.join(AS, "cms15_final.py"))
g = C15["g"]; c = C15["c"]; sel = C15["sel"]; A["CMS 2015"] = np.stack([C15["m"], C15["pp"], g[:, c["pt1"]], g[:, c["pt2"]], g[:, c["eta1"]], g[:, c["eta2"]], g[:, c["run"]], g[:, c["lumi"]], np.ones(len(g))], axis=1)[sel]
info["CMS 2015"] = ("13 TeV", "%d of 3568" % C15["nf"], C15["ne"], "official loose photon identification (Spring15 25ns V1), electron veto, no pixel seed, certified runs, energy scale corrected (central %.4f, outer %.4f)" % (C15["kB"], C15["kE"]), 0.012, 100, 1e9)
t, nf, ne = tab("cms_gamgam3"); mm = t[:, 0]; t = t[(t[:, 8] != 0) & (t[:, 2] > mm / 3) & (t[:, 3] > mm / 4)]; G16 = json.load(open(os.path.join(AS, "cms_golden_2016.json")))
t = t[np.array([any(a <= int(l) <= b for a, b in G16.get(str(int(ru)), ())) for ru, l in zip(t[:, 6], t[:, 7])], bool)]; A["CMS 2016 certified"] = t
info["CMS 2016 certified"] = ("13 TeV", "%d of 133" % nf, ne, "photon identification (MVA, 90 per cent), electron veto, no pixel seed, trigger, certified runs; table covers 150-260 GeV and pair momentum below 12 GeV", 0.012, 150, 260)
t, nf, ne = tab("cms_gamgam"); mm = t[:, 0]; t = t[(t[:, 8] != 0) & (t[:, 2] > mm / 3) & (t[:, 3] > mm / 4)]; A["CMS 2016 all runs"] = t
info["CMS 2016 all runs"] = ("13 TeV", "%d of 133" % nf, ne, "as CMS 2016 certified but all runs that pass the trigger (no certification); covers the whole mass range", 0.012, 60, 1e9)
t, nf, ne = tab("cms12_gamgam"); A["CMS 2012 total"] = t
info["CMS 2012 total"] = ("8 TeV", "%d of 8011" % nf, ne, "first selection: shower shape and charged isolation; NO working electron veto, so photons and electrons are mixed; energies uncorrected", 0.012, 100, 1e9)
ORDER = ["ATLAS 2015", "ATLAS 2016", "CMS 2015", "CMS 2016 certified", "CMS 2016 all runs", "CMS 2012 total"]
BANDS = [("below 3 GeV", 0, 3), ("3-5 GeV", 3, 5), ("below 5 GeV", 0, 5), ("5-10 GeV", 5, 10), ("all momenta", 0, 1e9)]; MS = np.arange(110., 400.01, 1.)
wb = Workbook(); ws = wb.active; ws.title = "README"
lines = [("Two-photon scan in ATLAS and CMS open data: all results", FT), ("Generated on %s from the reduced tables of the project. Draft material; no new particle is claimed." % datetime.date(2026, 12, 8).isoformat(), F), ("", F),
         ("Sheets", FB), ("Samples: files, events and selection of each sample.", F), ("Scan sheets (one per pair-momentum band): for every mass from 110 to 400 GeV and every sample, the observed pairs in the mass window and the expected pairs. Excess and significance are formulas.", F),
         ("2012 by type: the CMS 2012 reading with electron identification, split into photon pairs, mixed pairs and electron pairs.", F), ("CMSSW validation: comparison of our 2012 reading with the official CMS software (CMSSW 5.3.32) on 101 files.", F), ("Pairs sheets: the individual photon pairs with pair momentum below 5 GeV and mass between 150 and 300 GeV.", F), ("", F),
         ("Definitions", FB), ("Mass window: tested mass plus or minus 2 mass resolutions (resolution = 1.6 per cent of the mass for ATLAS, 1.2 per cent for CMS).", F), ("Expected pairs: from an exponential-of-polynomial curve fitted to the neighbouring masses (out to 12 resolutions on each side), with the window left out; median of polynomial orders 2, 3 and 4.", F),
         ("Excess (pairs) = observed - expected.   Significance (sigma) = (observed - expected) / square root of expected.", F), ("This counting significance overstates: pseudo-experiments and real-data checks show values 26 to 50 per cent too large, and it pairs a rise with a dip where the spectrum bends. Calibrated fits give about half.", F),
         ("Pair momentum: transverse momentum of the photon pair, in GeV.  An empty cell means the sample's table does not reach far enough to test that mass.", F), ("", F),
         ("Sources", FB), ("ATLAS: 13 TeV open data for education and outreach, 2025 release, two-photon ntuples (CERN Open Data Portal).", F), ("CMS 2016: DoubleEG Run2016G and Run2016H NanoAOD (records 30521, 30554). CMS 2015: DoubleEG Run2015D MiniAOD (record 24132). CMS 2012: DoublePhoton Run2012B, C, D AOD (records 6005, 6031, 24446).", F),
         ("Certified-run lists: CMS 2016 Legacy list; CMS 2015 record 14210. Photon identification 2015: CMSSW RecoEgamma/PhotonIdentification, cutBasedPhotonID_Spring15_25ns_V1.", F), ("", F),
         ("Status of the readings", FB), ("CMS 2012 and CMS 2015 were still being read when this file was made; the Samples sheet gives the file counts.", F)]
for i, (txt, fnt) in enumerate(lines, 1): ws.cell(i, 1, txt).font = fnt; ws.cell(i, 1).alignment = WRAP
ws.column_dimensions["A"].width = 150
ws = wb.create_sheet("Samples"); H = ["Sample", "Collision energy", "Files read", "Events read", "Pairs, 150-260 GeV, all momenta", "Pairs, 150-260 GeV, pair momentum below 5 GeV", "Mass resolution used (fraction of mass)", "Selection"]
for j, h in enumerate(H, 1): cc = ws.cell(1, j, h); cc.font = FB; cc.fill = HEAD; cc.alignment = WRAP
for i, s in enumerate(ORDER, 2):
    a = A[s]; e, nfs, nev, selx, res, lo, hi = info[s]; k = (a[:, 0] > 150) & (a[:, 0] < 260)
    for j, v in enumerate([s, e, nfs, int(nev), int(k.sum()), int((k & (a[:, 1] < 5)).sum()), res, selx], 1): cc = ws.cell(i, j, v); cc.font = F; cc.alignment = WRAP
    ws.cell(i, 4).number_format = "#,##0"; ws.cell(i, 5).number_format = "#,##0"; ws.cell(i, 6).number_format = "#,##0"
for j, w in enumerate([22, 12, 14, 16, 18, 20, 16, 110], 1): ws.column_dimensions[L(j)].width = w
ws.freeze_panes = "A2"
for bl, lo, hi in BANDS:
    ws = wb.create_sheet("Scan " + bl); ws.cell(1, 1, "Pair momentum %s. Observed and expected pairs in the mass window; excess = observed - expected; significance = excess / sqrt(expected), in sigma (counting test)." % bl).font = FB
    ws.cell(3, 1, "Mass (GeV)").font = FB; ws.cell(3, 1).fill = HEAD
    for si, s in enumerate(ORDER):
        c0 = 2 + 4 * si; ws.cell(2, c0, s).font = FB
        for j, h in enumerate(["Observed (pairs)", "Expected (pairs)", "Excess (pairs)", "Significance (sigma)"]): cc = ws.cell(3, c0 + j, h); cc.font = FB; cc.fill = HEAD; cc.alignment = WRAP
        a = A[s]; res, mlo, mhi = info[s][4], info[s][5], info[s][6]; mass = a[(a[:, 1] >= lo) & (a[:, 1] < hi), 0]
        for i, g0 in enumerate(MS):
            row = 4 + i
            if si == 0: ws.cell(row, 1, int(g0)).font = F
            if g0 - 12 * res * g0 < mlo or g0 + 12 * res * g0 > mhi: continue
            o, b, z, _, _ = test(mass, res * g0, g0); oc, ec = L(c0) + str(row), L(c0 + 1) + str(row)
            ws.cell(row, c0, int(o)).font = F; x = ws.cell(row, c0 + 1, round(float(b), 2)); x.font = F; x.number_format = "0.0"
            x = ws.cell(row, c0 + 2, "=%s-%s" % (oc, ec)); x.font = F; x.number_format = "+0.0;-0.0;0.0"
            x = ws.cell(row, c0 + 3, '=IF(%s>0,(%s-%s)/SQRT(%s),"")' % (ec, oc, ec, ec)); x.font = F; x.number_format = "+0.0;-0.0;0.0"
        print("scan", bl, s, flush=True)
    ws.freeze_panes = "B4"; ws.column_dimensions["A"].width = 11
    for j in range(2, 2 + 4 * len(ORDER)): ws.column_dimensions[L(j)].width = 12
    ws.row_dimensions[3].height = 30
# ---------------- 2012 by type
ws = wb.create_sheet("2012 by type"); R = []; n4 = 0
for f in glob.glob(os.path.join(AUTO, "cms12_gamgam_v4", "*.npz")):
    try: d = np.load(f, allow_pickle=True); rr = d["rows"]; cc4 = {k: i for i, k in enumerate(d["cols"])}
    except Exception: continue
    n4 += 1
    if len(rr): R.append(rr)
rr = np.concatenate(R); m4 = rr[:, cc4["mass"]]; p4 = rr[:, cc4["ptpair"]]; nm = (rr[:, cc4["dr1"]] < .1).astype(int) + (rr[:, cc4["dr2"]] < .1).astype(int)
ws.cell(1, 1, "CMS 2012, reading with detector isolation and electron matching: %d files. Pair momentum below 5 GeV. A photon candidate is called an electron when a reconstructed electron lies within 0.1 of it in angle." % n4).font = FB
H = ["Mass (GeV)", "Type of pair", "Observed (pairs)", "Expected (pairs)", "Excess (pairs)", "Significance (sigma)"]
for j, h in enumerate(H, 1): x = ws.cell(3, j, h); x.font = FB; x.fill = HEAD
row = 4
for g0 in list(np.arange(186., 202.01, 1.)) + [274., 276., 278., 280., 282.]:
    for lab, k in (("total, all types", nm >= 0), ("photon + photon", nm == 0), ("photon + electron", nm == 1), ("electron + electron", nm == 2)):
        o, b, z, _, _ = test(m4[k & (p4 < 5)], 0.012 * g0, g0)
        for j, v in enumerate([int(g0), lab, int(o), round(float(b), 2)], 1): ws.cell(row, j, v).font = F
        x = ws.cell(row, 5, "=C%d-D%d" % (row, row)); x.font = F; x.number_format = "+0.0;-0.0;0.0"; x = ws.cell(row, 6, '=IF(D%d>0,(C%d-D%d)/SQRT(D%d),"")' % (row, row, row, row)); x.font = F; x.number_format = "+0.0;-0.0;0.0"; ws.cell(row, 4).number_format = "0.0"; row += 1
for j, w in enumerate([11, 22, 16, 16, 14, 18], 1): ws.column_dimensions[L(j)].width = w
ws.freeze_panes = "A4"
# ---------------- CMSSW validation
ws = wb.create_sheet("CMSSW validation"); V = json.load(open(os.path.join(HERE, "..", "cmssw", "validation_summary.json")))
rows = [("Official CMS software (CMSSW 5.3.32) on CMS 2012, period B", ""), ("Files processed", V["files"]), ("Pairs of our reader in these files", V["pairs"]), ("Pairs found by the official software", V["matched"]), ("Pairs not found", V["unmatched"]), ("  of which below the 85 GeV floor of the official job", V["unmatched_below_85"]),
        ("Largest mass difference, official minus ours (GeV)", V["largest_mass_difference_GeV"]), ("Electron-matched low-momentum pairs at 180-210 GeV", V["electron_matched_180_210"]["pairs"]), ("  both fail the official electron veto", V["electron_matched_180_210"]["both_fail_veto"]),
        ("  both tracks start at the first tracker layer", V["electron_matched_180_210"]["first_layer"]), ("  opposite charges", V["electron_matched_180_210"]["opposite_charge"]), ("", ""), ("Low-momentum pairs by official type (window +-2.3 GeV; expected from neighbouring masses). The 101 files were chosen for containing electron-matched pairs, so the mix is biased towards electrons.", "")]
for i, (a_, b_) in enumerate(rows, 1): ws.cell(i, 1, a_).font = FB if i in (1, 13) else F; ws.cell(i, 2, b_).font = F
row = 15
for j, h in enumerate(["Official type", "Mass (GeV)", "Observed (pairs)", "Expected (pairs)", "Excess (pairs)"], 1): x = ws.cell(row, j, h); x.font = FB; x.fill = HEAD
row += 1
for lab, dd in V["low_momentum"].items():
    for kk, vv in dd.items():
        for j, v in enumerate([lab, int(kk.split()[0]), vv["observed_pairs"], vv["expected_pairs"]], 1): ws.cell(row, j, v).font = F
        x = ws.cell(row, 5, "=C%d-D%d" % (row, row)); x.font = F; x.number_format = "+0.0;-0.0;0.0"; row += 1
ws.column_dimensions["A"].width = 60
for j in range(2, 6): ws.column_dimensions[L(j)].width = 16
# ---------------- pairs
for s in ORDER:
    if s == "CMS 2016 all runs": continue
    a = A[s]; k = (a[:, 1] < 5) & (a[:, 0] >= 150) & (a[:, 0] <= 300); a = a[k]; a = a[np.argsort(a[:, 0])]; ws = wb.create_sheet(("Pairs " + s)[:31])
    H = ["Mass (GeV)", "Pair momentum (GeV)", "Photon 1 momentum (GeV)", "Photon 2 momentum (GeV)", "Photon 1 pseudorapidity", "Photon 2 pseudorapidity", "Run number"]
    for j, h in enumerate(H, 1): x = ws.cell(1, j, h); x.font = FB; x.fill = HEAD; x.alignment = WRAP
    for i, rw in enumerate(a, 2):
        for j in range(6): x = ws.cell(i, j + 1, round(float(rw[j]), 3)); x.font = F; x.number_format = "0.00"
        ws.cell(i, 7, int(rw[6])).font = F
    for j in range(1, 8): ws.column_dimensions[L(j)].width = 15
    ws.freeze_panes = "A2"; ws.row_dimensions[1].height = 30; print("pairs", s, len(a), flush=True)
out = os.path.join(HERE, "two_photon_scan_all_data.xlsx"); wb.save(out); print("saved", out, round(os.path.getsize(out) / 1e6, 1), "MB")
