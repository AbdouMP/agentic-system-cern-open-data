"""Reducers: one local data file -> a small table (numpy array) for one search channel.
Every reducer returns (rows, columns, n_events_read)."""
import numpy as np
import uproot, awkward as ak


def _p4(pt, eta, phi, e):
    return np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), e], axis=-1)


def _mass(p):
    return np.sqrt(np.maximum(p[..., 3] ** 2 - p[..., 0] ** 2 - p[..., 1] ** 2 - p[..., 2] ** 2, 0))


def _lead(arrs, n):
    return [np.stack([ak.to_numpy(x[:, k]).astype(float) for k in range(n)], axis=1) for x in arrs]


def atlas_gamgam(path):
    """Two leading photons with tight identification and tight isolation, outside the calorimeter crack.
    Also kept: what else is in the event (leptons, missing momentum, jets, b-tagged jets), to test claims of a
    two-photon resonance produced together with other particles."""
    t = uproot.open(path)["analysis"]
    keys = set(t.keys())
    extra = [b for b in ["lep_n", "met", "jet_n", "jet_btag_quantile", "jet_pt"] if b in keys]
    out, n = [], 0
    for a in t.iterate(["photon_pt", "photon_eta", "photon_phi", "photon_e", "photon_isTightID", "photon_isTightIso", "trigP", "runNumber"] + extra, step_size="300 MB"):
        n += len(a)
        ae = abs(a.photon_eta)
        g = a.photon_isTightID & a.photon_isTightIso & (ae < 2.37) & ~((ae > 1.37) & (ae < 1.52))
        ev = ak.sum(g, axis=1) >= 2
        pt, eta, phi, e = (a[k][g][ev] for k in ("photon_pt", "photon_eta", "photon_phi", "photon_e"))
        o = ak.argsort(pt, ascending=False)
        pt, eta, phi, e = _lead([pt[o], eta[o], phi[o], e[o]], 2)
        p = _p4(pt, eta, phi, e); tot = p.sum(axis=1)
        z = np.zeros(len(pt))
        nlep = ak.to_numpy(a.lep_n[ev]).astype(float) if "lep_n" in keys else z
        met = ak.to_numpy(a.met[ev]).astype(float) if "met" in keys else z
        njet = ak.to_numpy(a.jet_n[ev]).astype(float) if "jet_n" in keys else z
        nb = ak.to_numpy(ak.sum(a.jet_btag_quantile[ev] >= 4, axis=1)).astype(float) if "jet_btag_quantile" in keys else z
        out.append(np.stack([_mass(tot), pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(tot[:, 0], tot[:, 1]),
                             ak.to_numpy(a.runNumber[ev]).astype(float), ak.to_numpy(a.trigP[ev]).astype(float), nlep, met, njet, nb], axis=1))
    cols = ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run", "trig", "nlep", "met", "njet", "nbjet"]
    return np.concatenate(out) if out else np.zeros((0, len(cols))), cols, n


def _leptons(a, keys, flavour=None):
    g = (abs(a.lep_type) == flavour) if flavour else (abs(a.lep_type) > 0)
    for k in ("lep_isMediumID", "lep_isLooseIso"):
        if k in keys:
            g = g & a[k]
    return g


def atlas_dilepton(path, flavour):
    t = uproot.open(path)["analysis"]
    keys = set(t.keys())
    br = [b for b in ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_type", "lep_charge", "lep_isMediumID", "lep_isLooseIso", "runNumber"] if b in keys]
    out, n = [], 0
    for a in t.iterate(br, step_size="300 MB"):
        n += len(a)
        g = _leptons(a, keys, flavour)
        ev = ak.sum(g, axis=1) >= 2
        pt, eta, phi, e, q = (a[k][g][ev] for k in ("lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge"))
        o = ak.argsort(pt, ascending=False)
        pt, eta, phi, e, q = _lead([pt[o], eta[o], phi[o], e[o], q[o]], 2)
        p = _p4(pt, eta, phi, e); tot = p.sum(axis=1)
        keep = q[:, 0] * q[:, 1] < 0
        out.append(np.stack([_mass(tot), pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1], np.hypot(tot[:, 0], tot[:, 1]),
                             ak.to_numpy(a.runNumber[ev]).astype(float)], axis=1)[keep])
    return np.concatenate(out) if out else np.zeros((0, 7)), ["mass", "pt1", "pt2", "eta1", "eta2", "ptpair", "run"], n


def atlas_mumu(path):
    return atlas_dilepton(path, 13)


def atlas_ee(path):
    return atlas_dilepton(path, 11)


def atlas_4l(path):
    """Four leptons with zero total charge: four-lepton mass and the two pair masses closest to equal."""
    t = uproot.open(path)["analysis"]
    keys = set(t.keys())
    br = [b for b in ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_type", "lep_charge", "lep_isMediumID", "lep_isLooseIso", "runNumber"] if b in keys]
    out, n = [], 0
    for a in t.iterate(br, step_size="300 MB"):
        n += len(a)
        g = _leptons(a, keys)
        ev = ak.sum(g, axis=1) >= 4
        pt, eta, phi, e, q, ty = (a[k][g][ev] for k in ("lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge", "lep_type"))
        o = ak.argsort(pt, ascending=False)
        pt, eta, phi, e, q, ty = _lead([pt[o], eta[o], phi[o], e[o], q[o], ty[o]], 4)
        p = _p4(pt, eta, phi, e)
        m4 = _mass(p.sum(axis=1))
        best = np.full((len(m4), 2), -1.0)
        for (i, j), (k, l) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
            ok = (q[:, i] * q[:, j] < 0) & (q[:, k] * q[:, l] < 0) & (abs(ty[:, i]) == abs(ty[:, j])) & (abs(ty[:, k]) == abs(ty[:, l]))
            ma = _mass(p[:, i] + p[:, j]); mb = _mass(p[:, k] + p[:, l])
            better = ok & ((best[:, 0] < 0) | (np.abs(ma - mb) < np.abs(best[:, 0] - best[:, 1])))
            best[better, 0] = np.maximum(ma, mb)[better]; best[better, 1] = np.minimum(ma, mb)[better]
        keep = (q.sum(axis=1) == 0) & (best[:, 0] > 0)
        out.append(np.stack([m4, best[:, 0], best[:, 1], pt[:, 3], ak.to_numpy(a.runNumber[ev]).astype(float)], axis=1)[keep])
    return np.concatenate(out) if out else np.zeros((0, 5)), ["mass", "mpair_hi", "mpair_lo", "pt4", "run"], n


def atlas_multilep(path):
    """Events with two or more identified, isolated leptons: a compact summary for multi-lepton studies.
    Columns: n electrons, n muons, total charge, pt of the three leading leptons, mass of the opposite-sign
    same-flavour pair closest to the Z, mass of the leading opposite-sign electron-muon pair, mass of the three
    leading leptons, missing momentum, n jets, n b-tagged jets, scalar sum of jet pt, run."""
    t = uproot.open(path)["analysis"]
    keys = set(t.keys())
    br = [b for b in ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_type", "lep_charge", "lep_isMediumID", "lep_isLooseIso", "met", "jet_n",
                      "jet_pt", "jet_btag_quantile", "runNumber"] if b in keys]
    out, n = [], 0
    for a in t.iterate(br, step_size="300 MB"):
        n += len(a)
        g = _leptons(a, keys)
        ev = ak.sum(g, axis=1) >= 2
        if int(ak.sum(ev)) == 0:
            continue
        pt, eta, phi, e, q, ty = (a[k][g][ev] for k in ("lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge", "lep_type"))
        o = ak.argsort(pt, ascending=False)
        pt, eta, phi, e, q, ty = (ak.to_numpy(ak.fill_none(ak.pad_none(x[o], 4, clip=True), 0)).astype(float) for x in (pt, eta, phi, e, q, ty))
        p = _p4(pt, eta, phi, e)
        nel = (np.abs(ty) == 11).sum(axis=1); nmu = (np.abs(ty) == 13).sum(axis=1)
        msf = np.zeros(len(pt)); memu = np.zeros(len(pt))
        for i in range(4):
            for j in range(i + 1, 4):
                okp = (pt[:, i] > 0) & (pt[:, j] > 0) & (q[:, i] * q[:, j] < 0)
                mij = _mass(p[:, i] + p[:, j])
                sf = okp & (np.abs(ty[:, i]) == np.abs(ty[:, j]))
                better = sf & ((msf == 0) | (np.abs(mij - 91.2) < np.abs(msf - 91.2)))
                msf[better] = mij[better]
                df = okp & (np.abs(ty[:, i]) != np.abs(ty[:, j])) & (memu == 0)
                memu[df] = mij[df]
        m3 = np.where(pt[:, 2] > 0, _mass(p[:, 0] + p[:, 1] + p[:, 2]), 0.0)
        z = np.zeros(len(pt))
        met = ak.to_numpy(a.met[ev]).astype(float) if "met" in keys else z
        njet = ak.to_numpy(a.jet_n[ev]).astype(float) if "jet_n" in keys else z
        nb = ak.to_numpy(ak.sum(a.jet_btag_quantile[ev] >= 4, axis=1)).astype(float) if "jet_btag_quantile" in keys else z
        ht = ak.to_numpy(ak.sum(a.jet_pt[ev], axis=1)).astype(float) if "jet_pt" in keys else z
        out.append(np.stack([nel, nmu, q.sum(axis=1), pt[:, 0], pt[:, 1], pt[:, 2], msf, memu, m3, met, njet, nb, ht,
                             ak.to_numpy(a.runNumber[ev]).astype(float)], axis=1))
    cols = ["nel", "nmu", "qsum", "pt1", "pt2", "pt3", "m_sf", "m_emu", "m3l", "met", "njet", "nbjet", "ht", "run"]
    return np.concatenate(out) if out else np.zeros((0, len(cols))), cols, n


REDUCERS = {"atlas_3lep": atlas_multilep, "atlas_2l2j": atlas_multilep, "atlas_gamgam": atlas_gamgam, "atlas_gamgamx": atlas_gamgam,   # x = second pass of files first reduced without the extra columns
             "atlas_mumu": atlas_mumu, "atlas_ee": atlas_ee, "atlas_4l": atlas_4l}
