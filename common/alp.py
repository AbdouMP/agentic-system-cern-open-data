"""ALP formulas used by all three studies.

Lagrangian convention (photon/Z sector):
    L = -(g_agg/4) a F Ftilde - (g_agZ/2) a F Ztilde + ...
Hypercharge-only benchmark (ALP couples to B only, as in the FCC-ee three-photon studies):
    g_agZ = -tan(theta_W) * g_agg
All couplings in GeV^-1, masses and widths in GeV.
"""
import math

MZ = 91.1876
GZ = 2.4952
MH = 125.25
GH_SM = 4.1e-3
SW2 = 0.23122
ALPHA = 1 / 137.036
HBARC_M = 1.973269804e-16  # GeV * m

# FCC-ee baseline samples (4 interaction points)
N_Z = 6.0e12          # Z bosons at the Z pole
BR_Z_HAD = 0.6991
N_ZH = 2.2e6          # ZH events at 240 GeV, 10.8 ab^-1
BR_Z_LL = 2 * 0.03366  # Z -> ee + mumu


def width_a_gamgam(g_agg, ma):
    return g_agg ** 2 * ma ** 3 / (64 * math.pi)


def width_a_gg(g_agluon, ma, alpha_s_k=1.0):
    """a -> gg for L = -(g_aGG/4) a G Gtilde (8 colours); valid for ma >> Lambda_QCD."""
    return 8 * g_agluon ** 2 * ma ** 3 / (64 * math.pi) * alpha_s_k


def width_Z_gam_a(g_agZ, ma):
    if ma >= MZ:
        return 0.0
    return g_agZ ** 2 * MZ ** 3 / (96 * math.pi) * (1 - ma ** 2 / MZ ** 2) ** 3


def br_Z_gam_a(g_agZ, ma):
    return width_Z_gam_a(g_agZ, ma) / GZ


def g_agZ_hypercharge(g_agg):
    return -math.sqrt(SW2 / (1 - SW2)) * g_agg


def g_agg_from_br_hypercharge(br, ma):
    """Photon coupling that gives BR(Z -> gamma a) = br in the hypercharge-only benchmark."""
    t2 = SW2 / (1 - SW2)
    w = br * GZ
    return math.sqrt(w * 96 * math.pi / (t2 * MZ ** 3 * (1 - ma ** 2 / MZ ** 2) ** 3))


def egamma_line(ma, sqrts=MZ):
    """Energy of the photon recoiling against the ALP in e+e- -> gamma a."""
    return (sqrts ** 2 - ma ** 2) / (2 * sqrts)


def decay_length_m(width, ma, energy):
    """Mean lab decay length (m)."""
    if width <= 0:
        return float("inf")
    p = math.sqrt(max(energy ** 2 - ma ** 2, 0.0))
    return p / ma * HBARC_M / width
