"""Column-only remote processing of CMS open data (NanoAOD, 2016 two-muon stream). Reads only the muon, jet and
missing-momentum columns piece by piece, keeps opposite-charge isolated muon pairs, and writes a reduced table.
An independent experiment for every two-muon question (e.g. the 28-30 GeV pair with a b jet).
usage: cms_run.py <units.json>"""
import os, sys, json, time
import numpy as np, awkward as ak
import remote
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "auto")
os.makedirs(os.path.join(OUT, "_ckpt"), exist_ok=True)
BR = ["run", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_tightId", "Muon_pfRelIso04_all",
      "Jet_pt", "Jet_eta", "Jet_btagDeepFlavB", "Jet_jetId", "MET_pt"]
COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "nbjet", "njet_c", "njet_f", "met", "qprod"]
BTAG = 0.6377   # tight working point of the b-jet tagger for late 2016 data


def chunk(a, keys):
    g = a.Muon_tightId & (a.Muon_pfRelIso04_all < 0.15) & (a.Muon_pt > 8) & (abs(a.Muon_eta) < 2.4)
    ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; g = g[ev]
    pt, eta, phi, q = (ak.to_numpy(a[k][g][:, :2]).astype(float) for k in ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge"))
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1])
    j = (a.Jet_pt > 30) & (a.Jet_jetId >= 2)
    cen = j & (abs(a.Jet_eta) < 2.4); fwd = j & (abs(a.Jet_eta) >= 2.4) & (abs(a.Jet_eta) < 4.7)
    nb = ak.to_numpy(ak.sum(cen & (a.Jet_btagDeepFlavB > BTAG), axis=1)).astype(float)
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(px, py), ak.to_numpy(a.run).astype(float), nb,
                  ak.to_numpy(ak.sum(cen, axis=1)).astype(float), ak.to_numpy(ak.sum(fwd, axis=1)).astype(float),
                  ak.to_numpy(a.MET_pt).astype(float), q[:, 0] * q[:, 1]], axis=1)
    return r[(pt[:, 0] > 20) & (pt[:, 1] > 10) & (m > 8)]


GBR = ["run", "Photon_pt", "Photon_eta", "Photon_phi", "Photon_mvaID_WP90", "Photon_electronVeto", "Photon_pixelSeed", "Photon_r9",
       "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90", "MET_pt", "nMuon", "nElectron"]
GCOLS = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "trig", "r9min", "met", "nmu", "nel"]


def chunk_gg(a, keys):
    ae = abs(a.Photon_eta)
    g = a.Photon_mvaID_WP90 & a.Photon_electronVeto & (~a.Photon_pixelSeed) & (a.Photon_pt > 20) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5)))
    ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; g = g[ev]
    pt, eta, phi, r9 = (ak.to_numpy(a[k][g][:, :2]).astype(float) for k in ("Photon_pt", "Photon_eta", "Photon_phi", "Photon_r9"))
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1])
    tk = "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90"
    trig = ak.to_numpy(a[tk]).astype(float) if tk in keys else np.full(len(m), -1.0)
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(px, py), ak.to_numpy(a.run).astype(float), trig, r9.min(axis=1),
                  ak.to_numpy(a.MET_pt).astype(float), ak.to_numpy(a.nMuon).astype(float), ak.to_numpy(a.nElectron).astype(float)], axis=1)
    return r[(pt[:, 0] > 30) & (pt[:, 1] > 20) & (m > 60)]


EBR = ["run", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_tightId", "Muon_pfRelIso04_all",
       "Electron_pt", "Electron_eta", "Electron_phi", "Electron_charge", "Electron_cutBased", "Jet_pt", "Jet_eta", "Jet_btagDeepFlavB", "Jet_jetId", "MET_pt"]
ECOLS = ["mass", "pt1", "pt2", "eta_mu", "eta_el", "ptpair", "run", "nbjet", "njet_c", "met", "qprod", "nlep"]


def chunk_emu(a, keys):
    gm = a.Muon_tightId & (a.Muon_pfRelIso04_all < 0.15) & (a.Muon_pt > 10) & (abs(a.Muon_eta) < 2.4)
    ge = (a.Electron_cutBased >= 3) & (a.Electron_pt > 15) & (abs(a.Electron_eta) < 2.5)
    ev = (ak.sum(gm, axis=1) >= 1) & (ak.sum(ge, axis=1) >= 1)
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; gm = gm[ev]; ge = ge[ev]
    mp, me_, mf, mq = (ak.to_numpy(a[k][gm][:, 0]).astype(float) for k in ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge"))
    ep, ee, ef, eq = (ak.to_numpy(a[k][ge][:, 0]).astype(float) for k in ("Electron_pt", "Electron_eta", "Electron_phi", "Electron_charge"))
    m = np.sqrt(np.maximum(2 * mp * ep * (np.cosh(me_ - ee) - np.cos(mf - ef)), 0))
    px = mp * np.cos(mf) + ep * np.cos(ef); py = mp * np.sin(mf) + ep * np.sin(ef)
    j = (a.Jet_pt > 30) & (a.Jet_jetId >= 2) & (abs(a.Jet_eta) < 2.4)
    r = np.stack([m, np.maximum(mp, ep), np.minimum(mp, ep), me_, ee, np.hypot(px, py), ak.to_numpy(a.run).astype(float),
                  ak.to_numpy(ak.sum(j & (a.Jet_btagDeepFlavB > BTAG), axis=1)).astype(float), ak.to_numpy(ak.sum(j, axis=1)).astype(float),
                  ak.to_numpy(a.MET_pt).astype(float), mq * eq, ak.to_numpy(ak.sum(gm, axis=1) + ak.sum(ge, axis=1)).astype(float)], axis=1)
    return r[(np.maximum(mp, ep) > 25) & (m > 20)]


G2BR = GBR + ["Jet_pt", "Jet_eta", "Jet_jetId", "PV_npvs", "Photon_pfRelIso03_all", "Photon_sieie", "Photon_hoe"]
G2COLS = GCOLS + ["dphi", "njet30", "njet20", "npv", "isomax", "nphot"]


def chunk_gg2(a, keys):
    """second pass of the two-photon stream: same selection, plus what tells an exclusive-like pair (back-to-back, no jets)"""
    ae = abs(a.Photon_eta)
    g = a.Photon_mvaID_WP90 & a.Photon_electronVeto & (~a.Photon_pixelSeed) & (a.Photon_pt > 20) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5)))
    ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; g = g[ev]
    pt, eta, phi, r9, iso = (ak.to_numpy(a[k][g][:, :2]).astype(float) for k in ("Photon_pt", "Photon_eta", "Photon_phi", "Photon_r9", "Photon_pfRelIso03_all"))
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1])
    dphi = np.abs(np.mod(phi[:, 0] - phi[:, 1] + np.pi, 2 * np.pi) - np.pi)
    tk = "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90"
    trig = ak.to_numpy(a[tk]).astype(float) if tk in keys else np.full(len(m), -1.0)
    jid = (a.Jet_jetId >= 2) & (abs(a.Jet_eta) < 4.7)
    # jets that are not the photons themselves
    far = jid
    for i in (0, 1):
        de = a.Jet_eta - eta[:, i]; far = far & (de * de > 0.16)   # crude: |d eta| > 0.4 from each photon
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(px, py), ak.to_numpy(a.run).astype(float), trig, r9.min(axis=1),
                  ak.to_numpy(a.MET_pt).astype(float), ak.to_numpy(a.nMuon).astype(float), ak.to_numpy(a.nElectron).astype(float), dphi,
                  ak.to_numpy(ak.sum(far & (a.Jet_pt > 30), axis=1)).astype(float), ak.to_numpy(ak.sum(far & (a.Jet_pt > 20), axis=1)).astype(float),
                  ak.to_numpy(a.PV_npvs).astype(float), iso.max(axis=1), ak.to_numpy(ak.sum(g, axis=1)).astype(float)], axis=1)
    return r[(pt[:, 0] > 30) & (pt[:, 1] > 20) & (m > 100)]


EEBR = ["run", "Electron_pt", "Electron_eta", "Electron_phi", "Electron_charge", "Electron_cutBased", "MET_pt",
        "HLT_Ele23_Ele12_CaloIdL_TrackIdL_IsoVL_DZ", "HLT_DoubleEle33_CaloIdL_MW", "HLT_DoubleEle33_CaloIdL_GsfTrkIdVL"]
EECOLS = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "qprod", "trig", "met"]


def chunk_ee(a, keys):
    ae = abs(a.Electron_eta)
    g = (a.Electron_cutBased >= 3) & (a.Electron_pt > 15) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5)))
    ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; g = g[ev]
    pt, eta, phi, q = (ak.to_numpy(a[k][g][:, :2]).astype(float) for k in ("Electron_pt", "Electron_eta", "Electron_phi", "Electron_charge"))
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1])
    trig = np.zeros(len(m))
    for tk in EEBR[7:]:
        if tk in keys: trig = np.maximum(trig, ak.to_numpy(a[tk]).astype(float))
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(px, py), ak.to_numpy(a.run).astype(float), q[:, 0] * q[:, 1], trig, ak.to_numpy(a.MET_pt).astype(float)], axis=1)
    return r[(pt[:, 0] > 25) & (m > 110)]      # only above the Z peak: keeps the table small


G3BR = ["run", "luminosityBlock", "event", "Photon_pt", "Photon_eta", "Photon_phi", "Photon_mvaID_WP90", "Photon_electronVeto", "Photon_pixelSeed", "Photon_r9",
        "Photon_sieie", "Photon_hoe", "Photon_pfRelIso03_all", "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90", "PV_npvs"]
G3COLS = ["mass", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "ptpair", "run", "lumi", "event_lo", "event_hi", "trig", "r9_1", "r9_2", "sieie1", "sieie2", "hoe1", "hoe2", "iso1", "iso2", "npv"]


def chunk_gg3(a, keys):
    """third pass: where each photon hit the detector, for pairs of low pair momentum between 150 and 260 GeV"""
    ae = abs(a.Photon_eta)
    g = a.Photon_mvaID_WP90 & a.Photon_electronVeto & (~a.Photon_pixelSeed) & (a.Photon_pt > 20) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5)))
    ev = ak.sum(g, axis=1) >= 2
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; g = g[ev]
    P = {k: ak.to_numpy(a["Photon_" + k][g][:, :2]).astype(float) for k in ("pt", "eta", "phi", "r9", "sieie", "hoe", "pfRelIso03_all")}
    pt, eta, phi = P["pt"], P["eta"], P["phi"]
    m = np.sqrt(np.maximum(2 * pt[:, 0] * pt[:, 1] * (np.cosh(eta[:, 0] - eta[:, 1]) - np.cos(phi[:, 0] - phi[:, 1])), 0))
    px = pt[:, 0] * np.cos(phi[:, 0]) + pt[:, 1] * np.cos(phi[:, 1]); py = pt[:, 0] * np.sin(phi[:, 0]) + pt[:, 1] * np.sin(phi[:, 1]); pp = np.hypot(px, py)
    tk = "HLT_Diphoton30_18_R9Id_OR_IsoCaloId_AND_HE_R9Id_Mass90"
    trig = ak.to_numpy(a[tk]).astype(float) if tk in keys else np.full(len(m), -1.0)
    evn = ak.to_numpy(a.event).astype(np.int64)
    r = np.stack([m, pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], phi[:, 0], phi[:, 1], pp, ak.to_numpy(a.run).astype(float), ak.to_numpy(a.luminosityBlock).astype(float),
                  (evn % 1000000).astype(float), (evn // 1000000).astype(float), trig, P["r9"][:, 0], P["r9"][:, 1], P["sieie"][:, 0], P["sieie"][:, 1], P["hoe"][:, 0], P["hoe"][:, 1],
                  P["pfRelIso03_all"][:, 0], P["pfRelIso03_all"][:, 1], ak.to_numpy(a.PV_npvs).astype(float)], axis=1)
    return r[(pt[:, 0] > m / 3) & (pt[:, 1] > m / 4) & (m > 150) & (m < 260) & (pp < 12)]


LLGBR = ["run", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_tightId", "Muon_pfRelIso04_all",
         "Photon_pt", "Photon_eta", "Photon_phi", "Photon_mvaID_WP90", "Photon_electronVeto", "Photon_pixelSeed", "Jet_pt", "Jet_eta", "Jet_jetId"]
LLGCOLS = ["m_llg", "m_ll", "pt_g", "eta_g", "pt_llg", "dr_min", "pt1", "pt2", "run", "njet30"]


def chunk_llg(a, keys):
    """a muon pair at the Z mass plus a photon: the Z-photon decay of a new particle"""
    gm = a.Muon_tightId & (a.Muon_pfRelIso04_all < 0.15) & (a.Muon_pt > 10) & (abs(a.Muon_eta) < 2.4)
    ae = abs(a.Photon_eta)
    gp = a.Photon_mvaID_WP90 & a.Photon_electronVeto & (~a.Photon_pixelSeed) & (a.Photon_pt > 15) & ((ae < 1.4442) | ((ae > 1.566) & (ae < 2.5)))
    ev = (ak.sum(gm, axis=1) >= 2) & (ak.sum(gp, axis=1) >= 1)
    if int(ak.sum(ev)) == 0: return None
    a = a[ev]; gm = gm[ev]; gp = gp[ev]
    mp, me, mf, mq = (ak.to_numpy(a[k][gm][:, :2]).astype(float) for k in ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge"))
    gpT, ge, gf = (ak.to_numpy(a[k][gp][:, 0]).astype(float) for k in ("Photon_pt", "Photon_eta", "Photon_phi"))
    def p4(pt, eta, phi): return np.stack([pt * np.cosh(eta), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], axis=-1)
    l1, l2, g4 = p4(mp[:, 0], me[:, 0], mf[:, 0]), p4(mp[:, 1], me[:, 1], mf[:, 1]), p4(gpT, ge, gf)
    mass = lambda v: np.sqrt(np.maximum(v[:, 0] ** 2 - v[:, 1] ** 2 - v[:, 2] ** 2 - v[:, 3] ** 2, 0))
    ll = l1 + l2; tot = ll + g4
    dphi = lambda x, y: np.abs(np.mod(x - y + np.pi, 2 * np.pi) - np.pi)
    dr = np.minimum(np.hypot(me[:, 0] - ge, dphi(mf[:, 0], gf)), np.hypot(me[:, 1] - ge, dphi(mf[:, 1], gf)))
    j = (a.Jet_pt > 30) & (a.Jet_jetId >= 2) & (abs(a.Jet_eta) < 4.7)
    for e_, f_ in ((ge, gf), (me[:, 0], mf[:, 0]), (me[:, 1], mf[:, 1])):
        de = a.Jet_eta - e_; j = j & (de * de > 0.16)
    r = np.stack([mass(tot), mass(ll), gpT, ge, np.hypot(tot[:, 1], tot[:, 2]), dr, mp[:, 0], mp[:, 1], ak.to_numpy(a.run).astype(float), ak.to_numpy(ak.sum(j, axis=1)).astype(float)], axis=1)
    return r[(mq[:, 0] * mq[:, 1] < 0) & (mp[:, 0] > 20) & (mass(ll) > 50) & (dr > 0.4)]


CH = {"cms_mumu": (BR, COLS, chunk), "cms_gamgam": (GBR, GCOLS, chunk_gg), "cms_emu": (EBR, ECOLS, chunk_emu), "cms_gamgam2": (G2BR, G2COLS, chunk_gg2), "cms_ee": (EEBR, EECOLS, chunk_ee), "cms_gamgam3": (G3BR, G3COLS, chunk_gg3), "cms_mumugamma": (LLGBR, LLGCOLS, chunk_llg)}

if __name__ == "__main__":
    units = json.load(open(sys.argv[1])); limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for u in units:
        ch = u["channel"]; name = os.path.basename(u["url"]); dest = os.path.join(OUT, ch, name + ".npz")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest): continue
        lock = dest + ".lock"; ck = os.path.join(OUT, "_ckpt", ch + "_" + os.path.basename(dest) + ".partial.npz")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        BR, COLS, chunk = CH[ch]; rows, start, tot, t0 = [], 0, 0, time.time()
        if os.path.exists(ck):
            d = np.load(ck); rows = [d["rows"]]; start = int(d["pos"])
        try:
            for a, keys, pos, tot in remote.iterate(u["url"], "Events", BR, step=100_000, start=start, timeout=150):
                r = chunk(a, keys)
                if r is not None and len(r): rows.append(r.astype(np.float32))
                np.savez(ck, rows=np.concatenate(rows) if rows else np.zeros((0, len(COLS)), np.float32), pos=pos + len(a))
                if limit and pos + len(a) >= limit:
                    print("TEST", pos + len(a), "events", sum(len(x) for x in rows), "kept", round(time.time() - t0), "s", flush=True); os.remove(lock); sys.exit()
            r = np.concatenate(rows) if rows else np.zeros((0, len(COLS)), np.float32)
            np.savez_compressed(dest, rows=r, cols=COLS, n_events=tot, source=u["url"])
            if os.path.exists(ck): os.remove(ck)
            e = dict(channel=ch, file=name, status="done", events=int(tot), kept=int(len(r)), gb=0.0, method="remote columns", seconds=round(time.time() - t0), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        except Exception as exc:
            e = dict(channel=ch, file=name, status="remote_failed", error=f"{type(exc).__name__}: {str(exc)[:160]}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
        finally:
            if os.path.exists(lock): os.remove(lock)
        with open(os.path.join(OUT, "ledger.jsonl"), "a") as f: f.write(json.dumps(e) + "\n")
        print(json.dumps(e), flush=True)
    print("CMS_RUN_DONE", flush=True)
