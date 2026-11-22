"""Explaining peaks that are not emission lines of an identified isotope.

Every phenomenon from the HPGe secondary-peaks guide has its own function
``check_<phenomenon>(peak, ctx) -> list[Note]``. ``annotate_secondary_peaks``
runs all of them and returns human-readable notes per peak energy.

Evidence levels (following the guide: an energy match alone is support, not proof):
    supported - narrow feature, |delta| <= tol/2, parent line clearly stronger
    possible  - looser match, broad continuum features, or needs a background /
                count-rate / settings check to confirm
"""

from dataclasses import dataclass, field

import numpy as np

from .calibration import energy_to_channel
from .peak_metrics import expected_fwhm_channels, expected_fwhm_kev, measure_peak, measure_structure_width
from .physics_data import (
    BACKGROUND_LINES,
    ELECTRON_MASS_KEV,
    FLUORESCENCE_MATERIALS,
    GE_ESCAPE_LINES,
    PAIR_THRESHOLD_KEV,
    element_symbol,
    isotope_z,
    k_xray_lines,
)

SUPPORTED, POSSIBLE = "supported", "possible"


@dataclass
class Note:
    phenomenon: str
    level: str
    text: str
    delta_keV: float = 0.0

    def __str__(self):
        return f"[{self.level}] {self.phenomenon}: {self.text}"


@dataclass
class SecondaryContext:
    """Everything the checks need about one spectrum."""

    peaks: list                    # dicts with energy, channel, counts, ... (+ measured fields)
    isotopes_by_energy: dict       # observed energy -> [isotope, ...]
    isotope_lines: dict            # isotope -> [{ref_energy, intensity, obs_energy}, ...]
    nudat_db: dict | None = None
    spectrum: np.ndarray | None = None
    coeffs: np.ndarray | None = None
    energy_tol: float = 1.5
    broad_tol: float = 10.0        # backscatter window (+-)
    compton_window: tuple = (15.0, 5.0)  # (below, above) the calculated Compton edge
    calib_offset: float = 0.0      # delta in E_obs = E_true + delta
    n_strong: int = 8              # parents for broad / random-sum checks
    materials: tuple = tuple(FLUORESCENCE_MATERIALS)
    parent_pool: list | None = None  # peaks allowed to act as parent lines
    _strong: list = field(default_factory=list, repr=False)

    def set_parent_pool(self, pool):
        self.parent_pool = list(pool)
        ranked = sorted(self.parent_pool, key=lambda p: -strength(p))
        self._strong = ranked[: self.n_strong]

    def __post_init__(self):
        self.set_parent_pool(self.peaks if self.parent_pool is None else self.parent_pool)

    def label(self, peak):
        isos = self.isotopes_by_energy.get(peak["energy"], [])
        return f"{peak['energy']:.2f} keV" + (f" ({', '.join(isos)})" if isos else "")

    def level(self, delta, tol=None):
        return SUPPORTED if abs(delta) <= 0.5 * (tol or self.energy_tol) else POSSIBLE


def strength(peak):
    """Net area when it was measured, otherwise the raw peak height."""
    for key in ("net_area", "counts"):
        if peak.get(key) is not None and np.isfinite(peak[key]):
            return float(peak[key])
    return 1.0


def _stronger_parents(peak, ctx, min_ratio=1.0, only_strong=False):
    pool = ctx._strong if only_strong else ctx.parent_pool
    s = strength(peak)
    return [p for p in pool if p is not peak and strength(p) >= min_ratio * s]


def _match(energy, expected, tol):
    delta = energy - expected
    return (abs(delta) <= tol), delta


def _width_comment(peak, ctx):
    w = peak.get("structure_fwhm_keV")
    if w is None or ctx.coeffs is None:
        return ""
    exp_w = expected_fwhm_kev(peak["energy"])
    if w > 1.8 * exp_w:
        return f" Peak is broad ({w:.1f} keV vs ~{exp_w:.1f} keV for a photopeak), which supports a continuum structure."
    return f" Peak is narrow ({w:.1f} keV), which is less typical for this broad structure."


# ---------------------------------------------------------------------------
# 1. Escape and annihilation
# ---------------------------------------------------------------------------
def check_single_escape(peak, ctx):
    """Single-escape peak: E = E_parent - 511 keV (parent above 1022 keV)."""
    notes = []
    for p in _stronger_parents(peak, ctx):
        if p["energy"] <= PAIR_THRESHOLD_KEV:
            continue
        ok, d = _match(peak["energy"], p["energy"] - ELECTRON_MASS_KEV, ctx.energy_tol)
        if ok:
            notes.append(Note("Single escape (SEP)", ctx.level(d),
                              f"of {ctx.label(p)}; expected {p['energy'] - ELECTRON_MASS_KEV:.2f} keV, "
                              f"delta = {d:+.2f} keV.", d))
    return notes


def check_double_escape(peak, ctx):
    """Double-escape peak: E = E_parent - 1022 keV."""
    notes = []
    for p in _stronger_parents(peak, ctx):
        if p["energy"] <= PAIR_THRESHOLD_KEV:
            continue
        ok, d = _match(peak["energy"], p["energy"] - PAIR_THRESHOLD_KEV, ctx.energy_tol)
        if ok:
            notes.append(Note("Double escape (DEP)", ctx.level(d),
                              f"of {ctx.label(p)}; expected {p['energy'] - PAIR_THRESHOLD_KEV:.2f} keV, "
                              f"delta = {d:+.2f} keV.", d))
    return notes


def check_annihilation(peak, ctx):
    """511 keV annihilation peak (beta+ decay or pair production in nearby material)."""
    expected = ELECTRON_MASS_KEV + ctx.calib_offset
    tol = ctx.energy_tol + 0.5  # annihilation peaks are Doppler-broadened
    ok, d = _match(peak["energy"], expected, tol)
    if not ok:
        return []
    high = [p for p in ctx.peaks if p["energy"] > PAIR_THRESHOLD_KEV]
    source = "a beta+ emitter in the sample"
    if high:
        source += (" or pair production in the shielding by lines above 1022 keV ("
                   + ", ".join(f"{p['energy']:.1f}" for p in high[:3]) + " keV)")
    return [Note("Annihilation", ctx.level(d, tol),
                 f"~511 keV peak (expected {expected:.2f} keV incl. calibration offset, delta = {d:+.2f} keV); "
                 f"from {source}. The energy alone does not identify an isotope.", d)]


def check_xray_escape(peak, ctx):
    """Ge X-ray escape: E = E_parent - 9.88 (Ka) or - 10.98 (Kb) keV, mostly below ~300 keV."""
    notes = []
    for p in _stronger_parents(peak, ctx, min_ratio=5.0):
        if p["energy"] > 400.0:
            continue
        for name, ex in GE_ESCAPE_LINES.items():
            ok, d = _match(peak["energy"], p["energy"] - ex, ctx.energy_tol)
            if ok:
                notes.append(Note("Ge X-ray escape", ctx.level(d),
                                  f"{name} ({ex:.2f} keV) escaped after absorbing {ctx.label(p)}; "
                                  f"expected {p['energy'] - ex:.2f} keV, delta = {d:+.2f} keV.", d))
    return notes


# ---------------------------------------------------------------------------
# 2. Fluorescence / characteristic X-rays
# ---------------------------------------------------------------------------
def check_fluorescence(peak, ctx):
    """Characteristic X-rays of shielding/detector materials, or of the element
    (or decay daughter) of an identified isotope."""
    notes = []
    observed = [q["energy"] for q in ctx.peaks]

    def companions(lines):
        return sum(any(abs(o - (e + ctx.calib_offset)) <= ctx.energy_tol for o in observed)
                   for e in lines.values())

    for mat in ctx.materials:
        lines = FLUORESCENCE_MATERIALS.get(mat, {})
        for name, e in lines.items():
            ok, d = _match(peak["energy"], e + ctx.calib_offset, ctx.energy_tol)
            if ok:
                n = companions(lines)
                lvl = SUPPORTED if n >= 2 and abs(d) <= 0.5 * ctx.energy_tol else POSSIBLE
                notes.append(Note("Fluorescence X-ray", lvl,
                                  f"{mat} {name} at {e:.2f} keV (shielding/housing material; "
                                  f"{n} of {len(lines)} {mat} K lines seen), delta = {d:+.2f} keV.", d))

    seen = set()
    for iso in ctx.isotope_lines:
        z = isotope_z(iso)
        if z is None:
            continue
        for zz, role in ((z - 1, "EC daughter"), (z, "same element / self-fluorescence"), (z + 1, "beta- daughter")):
            if zz in seen:
                continue
            seen.add(zz)
            for name, e in k_xray_lines(zz).items():
                ok, d = _match(peak["energy"], e + ctx.calib_offset, ctx.energy_tol)
                if ok:
                    notes.append(Note("Characteristic X-ray", ctx.level(d),
                                      f"{element_symbol(zz)} {name} at {e:.2f} keV ({role} of {iso}), "
                                      f"delta = {d:+.2f} keV. Element line, not isotope specific.", d))
    return notes


def _is_isomer(iso):
    import re
    return bool(re.match(r"^\d+m", iso)) or "[" in iso


# ---------------------------------------------------------------------------
# 3. Compton continuum and backscatter
# ---------------------------------------------------------------------------
def compton_edge(e_gamma):
    return e_gamma - e_gamma / (1.0 + 2.0 * e_gamma / ELECTRON_MASS_KEV)


def backscatter_energy(e_gamma):
    return e_gamma / (1.0 + 2.0 * e_gamma / ELECTRON_MASS_KEV)


def check_compton_edge(peak, ctx):
    """Structure near a Compton edge, E_CE = E - E/(1 + 2E/511). The maximum of
    the smeared edge usually sits a few keV *below* the calculated edge."""
    notes = []
    below, above = ctx.compton_window
    for p in _stronger_parents(peak, ctx, only_strong=True):
        if p["energy"] <= peak["energy"]:
            continue
        e_true = p["energy"] - ctx.calib_offset
        expected = compton_edge(e_true) + ctx.calib_offset
        d = peak["energy"] - expected
        if -below <= d <= above:
            notes.append(Note("Compton edge", POSSIBLE,
                              f"of {ctx.label(p)}; calculated edge {expected:.2f} keV, delta = {d:+.2f} keV. "
                              f"An edge is a step, not an emission line." + _width_comment(peak, ctx), d))
    return notes


def check_backscatter(peak, ctx):
    """Backscatter hump, E_BS = E/(1 + 2E/511) (tends to ~255 keV for high E)."""
    notes = []
    for p in _stronger_parents(peak, ctx, only_strong=True):
        if p["energy"] <= peak["energy"] + 50.0:
            continue
        e_true = p["energy"] - ctx.calib_offset
        expected = backscatter_energy(e_true) + ctx.calib_offset
        ok, d = _match(peak["energy"], expected, ctx.broad_tol)
        if ok:
            notes.append(Note("Backscatter", POSSIBLE,
                              f"180 deg scatter of {ctx.label(p)} in the shielding/surroundings; "
                              f"calculated {expected:.2f} keV, delta = {d:+.2f} keV. Expect a broad hump."
                              + _width_comment(peak, ctx), d))
    return notes


# ---------------------------------------------------------------------------
# 4. Summing
# ---------------------------------------------------------------------------
def check_true_coincidence_sum(peak, ctx):
    """True-coincidence sum of two lines of the same isotope (same decay):
    E_sum,obs = E1,obs + E2,obs - delta."""
    s = strength(peak)
    pairs = {}  # (e1, e2) -> [isotopes]
    for iso, lines in ctx.isotope_lines.items():
        obs = sorted({ln["obs_energy"] for ln in lines})
        parents = [q for q in ctx.parent_pool if q["energy"] in obs and strength(q) > s]
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                pairs.setdefault((parents[i]["energy"], parents[j]["energy"]), []).append(iso)
    notes = []
    for (e1, e2), isos in pairs.items():
        expected = e1 + e2 - ctx.calib_offset
        ok, d = _match(peak["energy"], expected, ctx.energy_tol)
        if not ok:
            continue
        text = (f"{e1:.2f} + {e2:.2f} keV ({', '.join(isos)}) -> expected {expected:.2f} keV "
                f"(offset-corrected), delta = {d:+.2f} keV. Grows at close geometry.")
        direct = [(iso, _nudat_line_near(ctx, iso, peak["energy"] - ctx.calib_offset)) for iso in isos]
        direct = [(iso, ln) for iso, ln in direct if ln]
        if direct:
            iso, (e_d, i_d) = max(direct, key=lambda t: t[1][1])
            text += (f" Overlaps a weak direct {iso} line at {e_d:.2f} keV ({i_d:.3g}%): "
                     "the peak may contain both.")
        notes.append(Note("True-coincidence sum", ctx.level(d), text, d))
    return notes


def check_gamma_xray_sum(peak, ctx):
    """Gamma + K X-ray summing (EC daughter or internal conversion): a satellite
    just above a parent line, E = E_parent + E_X."""
    s = strength(peak)
    combos = {}  # (parent energy, Z, line name) -> [(iso, role)]
    for iso, lines in ctx.isotope_lines.items():
        z = isotope_z(iso)
        if z is None:
            continue
        roles = [(z - 1, "EC daughter"), (z + 1, "beta- daughter")]
        if _is_isomer(iso):
            roles.append((z, "isomeric transition"))
        for ln in lines:
            parent = next((q for q in ctx.parent_pool if q["energy"] == ln["obs_energy"]), None)
            if parent is None or strength(parent) <= s:
                continue
            for zz, role in roles:
                for name in ("Ka1", "Kb1"):
                    if name in k_xray_lines(zz):
                        combos.setdefault((parent["energy"], zz, name), []).append((iso, role))
    notes = []
    for (e_p, zz, name), who in combos.items():
        ex = k_xray_lines(zz)[name]
        ok, d = _match(peak["energy"], e_p + ex, ctx.energy_tol)
        if ok:
            origin = " / ".join(f"{role} of {iso}" for iso, role in who)
            notes.append(Note("Gamma + X-ray sum", ctx.level(d),
                              f"{e_p:.2f} keV + {element_symbol(zz)} {name} {ex:.2f} keV ({origin}) "
                              f"-> expected {e_p + ex:.2f} keV, delta = {d:+.2f} keV.", d))
    return notes


def check_random_sum(peak, ctx):
    """Random (pile-up) summing of two strong peaks, including 2*E1.
    Rate ~ R^2 * tau: confirm by lowering the count rate or the shaping time."""
    notes = []
    s = strength(peak)
    strong = [q for q in ctx._strong if strength(q) > s and q is not peak]
    for i in range(len(strong)):
        for j in range(i, len(strong)):
            a, b = strong[i], strong[j]
            isos_a = set(ctx.isotopes_by_energy.get(a["energy"], []))
            isos_b = set(ctx.isotopes_by_energy.get(b["energy"], []))
            if i != j and isos_a & isos_b:
                continue  # same isotope -> reported as true-coincidence sum
            expected = a["energy"] + b["energy"] - ctx.calib_offset
            ok, d = _match(peak["energy"], expected, ctx.energy_tol)
            if ok:
                what = f"2 x {ctx.label(a)}" if i == j else f"{ctx.label(a)} + {ctx.label(b)}"
                notes.append(Note("Random sum (pile-up)", POSSIBLE,
                                  f"{what} -> expected {expected:.2f} keV, delta = {d:+.2f} keV.", d))
    return notes


# ---------------------------------------------------------------------------
# 5. Acquisition, environment and statistics
# ---------------------------------------------------------------------------
def check_threshold_artifact(peak, ctx):
    """Sharp low-energy cut-off from the lower-level discriminator (LLD), a
    display range or zeroed channels - an acceptance limit, not an emission line."""
    if ctx.spectrum is None or "channel" not in peak:
        return []
    spec = np.asarray(ctx.spectrum, dtype=float)
    ch = int(peak["channel"])
    if ch >= 0.05 * len(spec) or min(q["energy"] for q in ctx.peaks) < peak["energy"]:
        return []
    height = max(spec[ch], 1.0)
    w = max(2, int(round(peak.get("fwhm_channels", 4))))
    below = spec[: max(ch - 2 * w, 1)]
    nonzero = np.where(spec[: ch + 1] >= 0.05 * height)[0]
    if len(nonzero) and np.mean(below) < 0.02 * height and (ch - nonzero[0]) <= 3 * w:
        return [Note("Acquisition threshold (LLD)", POSSIBLE,
                     f"counts drop to ~0 just below channel {ch}; this looks like the discriminator / "
                     "software cut-off. Check the acquisition settings and raw channels.")]
    return []


def check_background_activation(peak, ctx):
    """Known environmental background or detector-activation lines (Ge, Pb, Al,
    Cu, Fe neutron reactions, 40K, U/Th chains). Confirm with a background run."""
    notes = []
    for e_ref, label, origin in BACKGROUND_LINES:
        expected = e_ref + ctx.calib_offset
        if "(n,n')" in label:  # recoil tail extends to higher energy
            d = peak["energy"] - expected
            ok = -ctx.energy_tol <= d <= ctx.energy_tol + 8.0
        else:
            ok, d = _match(peak["energy"], expected, ctx.energy_tol)
        if ok:
            notes.append(Note("Background / activation", POSSIBLE,
                              f"{label} at {e_ref:.2f} keV - {origin}; delta = {d:+.2f} keV. "
                              "Verify with a background measurement.", d))
    return notes


def check_statistical_fluctuation(peak, ctx, min_sigma=3.0):
    """Weak structure in the *unsmoothed* data: possibly a statistical
    fluctuation or an artefact of smoothing / background subtraction."""
    sig = peak.get("significance_raw")
    if sig is None or sig >= min_sigma or peak.get("is_broad"):
        return []
    return [Note("Statistical fluctuation / smoothing artefact", POSSIBLE,
                 f"only {sig:.1f} sigma above background in the raw channels "
                 f"(net area {peak.get('net_area', 0):.0f} +- {peak.get('net_area_unc', 0):.0f}). "
                 "Check that it persists in repeated measurements.")]


def check_weak_line_of_identified_isotope(peak, ctx):
    """A NuDat line *below* the matching threshold of an isotope that was
    identified (and not rejected by the intensity check)."""
    best = None
    for iso in ctx.isotope_lines:
        line = _nudat_line_near(ctx, iso, peak["energy"] - ctx.calib_offset)
        if line is None:
            continue
        d = peak["energy"] - (line[0] + ctx.calib_offset)
        if best is None or abs(d) < abs(best[2]):
            best = (iso, line, d)
    if best is None:
        return []
    iso, (e, i), d = best
    return [Note("Weak line of identified isotope", ctx.level(d),
                 f"{iso} line at {e:.2f} keV ({i:.3g}%, below the matching threshold), delta = {d:+.2f} keV.", d)]


ALL_CHECKS = (
    check_weak_line_of_identified_isotope,
    check_annihilation,
    check_single_escape,
    check_double_escape,
    check_xray_escape,
    check_fluorescence,
    check_true_coincidence_sum,
    check_gamma_xray_sum,
    check_random_sum,
    check_compton_edge,
    check_backscatter,
    check_background_activation,
    check_threshold_artifact,
    check_statistical_fluctuation,
)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _nudat_line_near(ctx, iso, energy):
    if not ctx.nudat_db or iso not in ctx.nudat_db:
        return None
    best = None
    for line in ctx.nudat_db[iso]:
        e, i = line.get("energy"), line.get("intensity")
        if e is None or i is None:
            continue
        if abs(float(e) - energy) <= ctx.energy_tol and (best is None or abs(float(e) - energy) < abs(best[0] - energy)):
            best = (float(e), float(i))
    return best


def estimate_calibration_offset(isotope_lines):
    """delta = median(E_obs - E_ref) over all matched isotope lines (0 if none)."""
    diffs = [ln["obs_energy"] - ln["ref_energy"] for lines in isotope_lines.values() for ln in lines]
    return float(np.median(diffs)) if diffs else 0.0


def enrich_peaks_from_spectrum(peaks, spectrum, coeffs):
    """Adds raw-channel measurements (net area, FWHM, significance, structure
    width) to each peak."""
    if spectrum is None:
        return peaks
    L = len(spectrum)
    all_ch = [p["channel"] for p in peaks if p.get("channel") is not None]
    for p in peaks:
        ch = p.get("channel")
        if ch is None and coeffs is not None:
            ch = int(round(energy_to_channel(p["energy"], coeffs, L)))
        if ch is None:
            continue
        m = measure_peak(spectrum, p["energy"], coeffs, channel=int(ch), fwhm_channels=p.get("fwhm"),
                         avoid_channels=all_ch)
        p.setdefault("channel", m["channel"])
        p["fwhm_channels"] = m["fwhm_channels"]
        p["fwhm_keV"] = m["fwhm_keV"] if coeffs is not None else None
        p["net_area"] = m["net_area"]
        p["net_area_unc"] = m["net_area_unc"]
        p["significance_raw"] = m["significance"]
        guess = expected_fwhm_channels(p["energy"], coeffs, L)
        width, _ = measure_structure_width(spectrum, int(ch), guess)
        kpc = m["fwhm_keV"] / m["fwhm_channels"] if coeffs is not None and m["fwhm_channels"] else 1.0
        p["structure_fwhm_keV"] = width * kpc if width > 0 else None
        p["is_broad"] = bool(width > 2.5 * guess)
    return peaks


PARENT_CHECKS = {
    check_single_escape, check_double_escape, check_xray_escape, check_true_coincidence_sum,
    check_gamma_xray_sum, check_random_sum, check_compton_edge, check_backscatter,
}
# Checks that also run on peaks already assigned to an isotope ("also consistent with").
ASSIGNED_CHECKS = (check_annihilation, check_fluorescence, check_background_activation)


BROAD_PHENOMENA = {"Compton edge", "Backscatter"}
NARROW_PHENOMENA = {
    "Weak line of identified isotope",
    "Single escape (SEP)", "Double escape (DEP)", "Ge X-ray escape", "True-coincidence sum",
    "Gamma + X-ray sum", "Random sum (pile-up)", "Fluorescence X-ray", "Characteristic X-ray",
}


def _apply_shape(notes, peak):
    """The guide: judge energy, shape and width together. A broad structure is
    unlikely to be a narrow-line effect and vice versa."""
    broad = peak.get("is_broad")
    if broad is None:
        return notes
    for n in notes:
        if broad and n.phenomenon in NARROW_PHENOMENA:
            n.level = POSSIBLE
            n.text += " (but the structure is broad, unlike a photopeak-like line)"
            n.shape_mismatch = True
        elif not broad and n.phenomenon in BROAD_PHENOMENA:
            n.shape_mismatch = True
        elif broad and n.phenomenon in BROAD_PHENOMENA and abs(n.delta_keV) <= 0.5 * 10.0:
            n.level = SUPPORTED
    return notes


def _best_per_phenomenon(notes):
    best = {}
    for n in notes:
        cur = best.get(n.phenomenon)
        if cur is None or (n.level == SUPPORTED, -abs(n.delta_keV)) > (cur.level == SUPPORTED, -abs(cur.delta_keV)):
            best[n.phenomenon] = n
    ordered = sorted(
        best.values(),
        key=lambda n: (n.phenomenon.startswith("Statistical"), getattr(n, "shape_mismatch", False),
                       n.level != SUPPORTED, abs(n.delta_keV)),
    )
    return ordered


def annotate_secondary_peaks(
    peaks,
    isotope_lines,
    nudat_db=None,
    spectrum=None,
    coeffs=None,
    energy_tol=1.5,
    broad_tol=10.0,
    compton_window=(15.0, 5.0),
    materials=None,
    checks=ALL_CHECKS,
    doubtful_isotopes=(),
):
    """Runs every phenomenon check and explains the peaks that were not assigned
    to an isotope.

    Parent lines (for escape / sum / Compton / backscatter) are taken in two passes:
      1. only peaks assigned to an isotope (real emission lines);
      2. for peaks still unexplained, also the other unexplained peaks
         (an isotope may be missing from the library match).
    Peaks explained in pass 1 never act as parents, so an escape peak is not
    explained as "escape of an escape peak". Only the best match per phenomenon
    is kept.

    ``doubtful_isotopes`` (e.g. those the intensity check rejected) are not used
    as parent lines, and a peak matched *only* to doubtful isotopes gets the full
    set of checks, so e.g. a backscatter hump that happens to sit on a library
    line is still recognised.

    Assigned peaks get "also consistent with" notes from the annihilation,
    fluorescence and background checks (e.g. a Pb X-ray that happens to match a
    library line).

    Returns:
        notes: {energy: [str, ...]}
        unexplained: sorted list of unassigned energies with no explanation.
        calib_offset: the delta (keV) used for offset-corrected predictions.
    """
    peaks = enrich_peaks_from_spectrum([dict(p) for p in peaks], spectrum, coeffs)
    isotopes_by_energy = {}
    for iso, lines in isotope_lines.items():
        for ln in lines:
            isotopes_by_energy.setdefault(ln["obs_energy"], [])
            if iso not in isotopes_by_energy[ln["obs_energy"]]:
                isotopes_by_energy[ln["obs_energy"]].append(iso)

    doubtful_isotopes = set(doubtful_isotopes)
    trusted_lines = {iso: v for iso, v in isotope_lines.items() if iso not in doubtful_isotopes}
    trusted_energies = {ln["obs_energy"] for v in trusted_lines.values() for ln in v}
    assigned = [p for p in peaks if p["energy"] in trusted_energies]
    unassigned = [p for p in peaks if p["energy"] not in trusted_energies]

    trusted_by_energy = {
        e: [i for i in isos if i not in doubtful_isotopes] for e, isos in isotopes_by_energy.items()
    }
    ctx = SecondaryContext(
        peaks=peaks,
        isotopes_by_energy={e: v for e, v in trusted_by_energy.items() if v},
        isotope_lines=trusted_lines,
        nudat_db=nudat_db,
        spectrum=spectrum,
        coeffs=coeffs,
        energy_tol=energy_tol,
        broad_tol=broad_tol,
        compton_window=compton_window,
        calib_offset=estimate_calibration_offset(trusted_lines or isotope_lines),
        materials=tuple(materials) if materials else tuple(FLUORESCENCE_MATERIALS),
        parent_pool=assigned,
    )

    notes = {}
    # Pass 1: parents = assigned lines only
    found_by_peak = {}
    for peak in unassigned:
        found_by_peak[peak["energy"]] = [n for check in checks for n in check(peak, ctx)]
    explained = {e for e, f in found_by_peak.items() if any(not n.phenomenon.startswith("Statistical") for n in f)}

    # Pass 2: still-unexplained peaks may be parents of each other
    leftovers = [p for p in unassigned if p["energy"] not in explained]
    if leftovers:
        ctx.set_parent_pool(assigned + leftovers)
        for peak in leftovers:
            found_by_peak[peak["energy"]] += [
                n for check in checks if check in PARENT_CHECKS for n in check(peak, ctx)
            ]

    unexplained = []
    for peak in unassigned:
        found = _best_per_phenomenon(_apply_shape(found_by_peak[peak["energy"]], peak))
        doubtful = isotopes_by_energy.get(peak["energy"])
        if found:
            prefix = (f"Matched to {', '.join(doubtful)} (rejected by the intensity check); more likely: "
                      if doubtful else "")
            notes[peak["energy"]] = [prefix + str(n) for n in found]
        elif not doubtful:
            unexplained.append(peak["energy"])

    for peak in assigned:
        also = _best_per_phenomenon([n for check in ASSIGNED_CHECKS if check in checks for n in check(peak, ctx)])
        if also:
            isos = ", ".join(i for i in isotopes_by_energy[peak["energy"]] if i not in doubtful_isotopes)
            notes[peak["energy"]] = [f"Assigned to {isos}, but also consistent with: {n}" for n in also]

    return notes, sorted(unexplained), ctx.calib_offset
