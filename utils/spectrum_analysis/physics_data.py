"""Reference data used by the secondary-peak checks.

X-ray energies are K-shell lines (keV) after the LBNL X-Ray Data Booklet.
Background / activation lines follow the HPGe secondary-peaks guide
(Ge activation, neutron inelastic scattering, natural background).
"""

import re

import numpy as np

ELECTRON_MASS_KEV = 510.999
PAIR_THRESHOLD_KEV = 2 * ELECTRON_MASS_KEV

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()
SYMBOL_TO_Z = {s: z for z, s in enumerate(ELEMENTS, start=1)}

# Z: (K-alpha1, K-beta1) in keV
_K_LINES = {
    20: (3.692, 4.013), 22: (4.511, 4.932), 24: (5.415, 5.947), 25: (5.899, 6.490),
    26: (6.404, 7.058), 27: (6.930, 7.649), 28: (7.478, 8.265), 29: (8.048, 8.905),
    30: (8.639, 9.572), 31: (9.252, 10.264), 32: (9.886, 10.982), 33: (10.544, 11.726),
    34: (11.222, 12.496), 35: (11.924, 13.291), 36: (12.649, 14.112), 37: (13.395, 14.961),
    38: (14.165, 15.835), 39: (14.958, 16.738), 40: (15.775, 17.668), 41: (16.615, 18.623),
    42: (17.479, 19.608), 43: (18.367, 20.619), 44: (19.279, 21.657), 45: (20.216, 22.724),
    46: (21.177, 23.819), 47: (22.163, 24.942), 48: (23.174, 26.095), 49: (24.210, 27.276),
    50: (25.271, 28.486), 51: (26.359, 29.726), 52: (27.472, 30.996), 53: (28.612, 32.295),
    54: (29.779, 33.624), 55: (30.973, 34.987), 56: (32.194, 36.378), 57: (33.442, 37.801),
    58: (34.720, 39.258), 59: (36.026, 40.748), 60: (37.361, 42.271), 61: (38.725, 43.826),
    62: (40.118, 45.413), 63: (41.542, 47.038), 64: (42.996, 48.697), 65: (44.482, 50.382),
    66: (45.998, 52.119), 67: (47.547, 53.877), 68: (49.128, 55.681), 69: (50.742, 57.517),
    70: (52.389, 59.370), 71: (54.070, 61.283), 72: (55.790, 63.234), 73: (57.532, 65.223),
    74: (59.318, 67.244), 75: (61.140, 69.310), 76: (63.000, 71.413), 77: (64.896, 73.560),
    78: (66.832, 75.748), 79: (68.803, 77.984), 80: (70.819, 80.253), 81: (72.872, 82.576),
    82: (74.969, 84.936), 83: (77.108, 87.343), 84: (79.290, 89.800), 86: (83.780, 94.870),
    88: (88.470, 100.130), 89: (90.884, 102.850), 90: (93.350, 105.609), 91: (95.868, 108.427),
    92: (98.439, 111.300), 93: (101.059, 114.234), 94: (103.734, 117.228), 95: (106.472, 120.284),
}
# K-alpha1 minus K-alpha2 splitting anchors (keV), interpolated in log space.
_KA_SPLIT = {32: 0.031, 38: 0.068, 48: 0.190, 55: 0.348, 63: 0.640, 74: 1.337, 82: 2.164, 92: 3.774}


def k_xray_lines(z):
    """{'Ka1': E, 'Ka2': E, 'Kb1': E} in keV for element Z (>= 20), else {}."""
    zs = np.array(sorted(_K_LINES))
    if z < zs[0] or z > zs[-1]:
        return {}
    ka1 = float(np.interp(z, zs, [_K_LINES[k][0] for k in zs]))
    kb1 = float(np.interp(z, zs, [_K_LINES[k][1] for k in zs]))
    sz = np.array(sorted(_KA_SPLIT))
    split = float(np.exp(np.interp(z, sz, np.log([_KA_SPLIT[k] for k in sz]))))
    return {"Ka1": ka1, "Ka2": ka1 - split, "Kb1": kb1}


def element_symbol(z):
    return ELEMENTS[z - 1] if 1 <= z <= len(ELEMENTS) else f"Z={z}"


def isotope_z(isotope_name):
    """'88Y' -> 39, '75mGe' -> 32, 'Y-88' -> 39. None if unparsable."""
    m = re.search(r"([A-Z][a-z]?)", re.sub(r"^\d+m?", "", isotope_name)) or re.search(
        r"([A-Z][a-z]?)", isotope_name
    )
    return SYMBOL_TO_Z.get(m.group(1)) if m else None


# Germanium (detector crystal) K X-rays, for X-ray escape peaks.
GE_ESCAPE_LINES = {"Ge Ka": 9.876, "Ge Kb": 10.982}

# Shielding / detector-housing materials -> characteristic X-rays (keV).
FLUORESCENCE_MATERIALS = {
    "Pb": {"Ka2": 72.805, "Ka1": 74.969, "Kb1": 84.936, "Kb2": 87.300},
    "Bi": {"Ka2": 74.815, "Ka1": 77.108, "Kb1": 87.343},
    "W": {"Ka2": 57.981, "Ka1": 59.318, "Kb1": 67.244},
    "Sn": {"Ka2": 25.044, "Ka1": 25.271, "Kb1": 28.486},
    "Cd": {"Ka2": 22.984, "Ka1": 23.174, "Kb1": 26.095},
    "Cu": {"Ka1": 8.048, "Kb1": 8.905},
    "Fe": {"Ka1": 6.404, "Kb1": 7.058},
    "Ge": {"Ka1": 9.886, "Kb1": 10.982},
}

# (energy keV, label, origin) - environmental background and detector activation.
BACKGROUND_LINES = [
    (53.44, "73mGe", "activation of the Ge crystal (neutron capture on 72Ge)"),
    (68.75, "73mGe (53.4+13.3 summed)", "activation of the Ge crystal"),
    (139.68, "75mGe", "activation of the Ge crystal (neutron capture on 74Ge)"),
    (198.35, "71mGe", "activation of the Ge crystal (neutron capture on 70Ge)"),
    (595.85, "74Ge(n,n')", "fast-neutron inelastic scattering in the crystal (asymmetric, sawtooth-like)"),
    (691.55, "72Ge(n,n')", "fast-neutron inelastic scattering in the crystal (asymmetric, sawtooth-like)"),
    (569.70, "207Pb(n,n')", "neutron inelastic scattering in lead shielding"),
    (803.06, "206Pb(n,n')", "neutron inelastic scattering in lead shielding"),
    (843.76, "27Al(n,n')", "neutron inelastic scattering in aluminium (end cap / holder)"),
    (1014.45, "27Al(n,n')", "neutron inelastic scattering in aluminium"),
    (846.77, "56Fe(n,n')", "neutron inelastic scattering in iron/steel"),
    (669.62, "63Cu(n,n')", "neutron inelastic scattering in copper"),
    (962.06, "63Cu(n,n')", "neutron inelastic scattering in copper"),
    (2223.25, "1H(n,g)", "thermal-neutron capture on hydrogen"),
    (1460.82, "40K", "natural background (potassium)"),
    (351.93, "214Pb", "natural background (222Rn progeny)"),
    (295.22, "214Pb", "natural background (222Rn progeny)"),
    (241.99, "214Pb", "natural background (222Rn progeny)"),
    (609.31, "214Bi", "natural background (222Rn progeny)"),
    (1120.29, "214Bi", "natural background (222Rn progeny)"),
    (1764.49, "214Bi", "natural background (222Rn progeny)"),
    (2614.51, "208Tl", "natural background (thorium chain)"),
    (583.19, "208Tl", "natural background (thorium chain)"),
    (238.63, "212Pb", "natural background (thorium chain)"),
    (911.20, "228Ac", "natural background (thorium chain)"),
    (968.97, "228Ac", "natural background (thorium chain)"),
    (186.21, "226Ra", "natural background (uranium chain)"),
    (661.66, "137Cs", "fallout / laboratory contamination"),
]
