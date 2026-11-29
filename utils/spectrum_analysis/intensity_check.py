"""Do the observed peak sizes of an isotope match its NuDat emission intensities?

Why not compare peak *heights* to intensities directly?
  1. Detector efficiency falls steeply with energy (roughly E^-0.9 above
     ~150 keV), so a 75% line at 1.8 MeV can give a *smaller* peak than a 25%
     line at 300 keV and still be perfectly consistent.
  2. Peak width grows with energy, so equal areas give unequal heights.
     The metric therefore uses background-subtracted *net areas* measured on
     the raw channels.
  3. Every area has Poisson uncertainty (and the background adds to it).

Model: expected_area_j = k * I_j * eps(E_j), with one free scale k per
isotope (activity x live time x absolute efficiency). k is fitted by
weighted least squares and the residuals give a chi^2:

    chi^2 = sum_j (N_j - k I_j eps_j)^2 / (sigma_N,j^2 + (s * k I_j eps_j)^2)

where s (``rel_sys_unc``) covers the efficiency model, coincidence summing
and attenuation. Lines that NuDat says should be there but that the peak
finder did *not* report are included too, with their measured net area at the
expected position - so a strong line that is missing pulls the score down.

consistency_score = p-value of chi^2 with (n_lines - 1) degrees of freedom.
"""

import numpy as np
from scipy.stats import chi2 as chi2_dist

from .calibration import compute_energies, energy_to_channel
from .peak_metrics import expected_fwhm_channels, make_efficiency, measure_peak


def _candidate_lines(iso, matched, nudat_db, min_line_intensity, e_min, e_max, peak_energies, tol, offset):
    lines = {round(m["ref_energy"], 3): {**m, "matched": True} for m in matched}
    for line in (nudat_db or {}).get(iso, []):
        e, i = line.get("energy"), line.get("intensity")
        if e is None or i is None:
            continue
        e, i = float(e), float(i)
        if i >= min_line_intensity and e_min <= e <= e_max and round(e, 3) not in lines:
            near = [o for o in peak_energies if abs(o - (e + offset)) <= tol]
            obs = min(near, key=lambda o: abs(o - (e + offset))) if near else None
            lines[round(e, 3)] = {"ref_energy": e, "intensity": i, "obs_energy": obs, "matched": False}
    return sorted(lines.values(), key=lambda d: d["ref_energy"])


def _group_unresolved(lines, coeffs, L):
    """Lines closer than ~1 FWHM, or assigned to the same observed peak, cannot be
    separated: treat them as one observable (their intensities add up)."""
    groups = []
    for ln in lines:
        fw = expected_fwhm_channels(ln["ref_energy"], coeffs, L)
        ch = energy_to_channel(ln["ref_energy"], coeffs, L)
        same_peak = groups and ln["obs_energy"] is not None and ln["obs_energy"] == groups[-1]["obs_energy"]
        if groups and (same_peak or abs(ch - groups[-1]["channel_ref"]) < fw):
            g = groups[-1]
            g["members"].append(ln)
            if ln["obs_energy"] is not None and g["obs_energy"] is None:
                g["obs_energy"] = ln["obs_energy"]
        else:
            groups.append({"members": [ln], "channel_ref": ch, "obs_energy": ln["obs_energy"]})
    return groups


def check_intensity_consistency(
    spectrum,
    coeffs,
    isotope_lines,
    nudat_db=None,
    isotopes_by_energy=None,
    calib_offset=0.0,
    efficiency=None,
    rel_sys_unc=0.2,
    min_line_intensity=10.0,
    min_energy=40.0,
    p_consistent=0.05,
    p_inconsistent=0.001,
    peak_energies=None,
    energy_tol=1.5,
):
    """Scores every matched isotope by how well its peak areas follow NuDat.

    Args:
        spectrum: raw counts of ONE spectrum.
        coeffs: *raw* calibration coefficients (keV).
        isotope_lines: {iso: [{ref_energy, intensity, obs_energy}, ...]} from matching.
        nudat_db: NuDat dict, used to add expected-but-undetected lines.
        efficiency: None (generic HPGe shape), a callable eps(E), or
            (energies, efficiencies) of your measured efficiency calibration.
        rel_sys_unc: relative systematic uncertainty per line (default 20%).
        min_line_intensity: NuDat lines at/above this intensity (%) are tested, including
            lines weaker than the matching threshold: their absence is evidence too.
        peak_energies: all reported peak energies (to recognise lines that were found
            by the peak finder but not used for matching).

    Returns:
        {iso: {verdict, consistency_score, chi2, dof, scale_k, lines: [...]}}
    """
    spectrum = np.asarray(spectrum, dtype=float)
    L = len(spectrum)
    eps = make_efficiency(efficiency)
    e_max = float(compute_energies(coeffs, L)[-1]) - 5.0
    isotopes_by_energy = isotopes_by_energy or {}
    peak_channels = [energy_to_channel(e, coeffs, L) for e in (peak_energies or [])]
    report = {}

    for iso, matched in isotope_lines.items():
        lines = _candidate_lines(iso, matched, nudat_db, min_line_intensity, min_energy, e_max,
                                 peak_energies or [], energy_tol, calib_offset)
        groups = _group_unresolved(lines, coeffs, L)

        rows, N, sN, X = [], [], [], []
        for g in groups:
            if g["obs_energy"] is not None:
                ch = int(round(energy_to_channel(g["obs_energy"], coeffs, L)))
            else:
                ch = int(round(energy_to_channel(g["members"][0]["ref_energy"] + calib_offset, coeffs, L)))
            e_ref = g["members"][0]["ref_energy"]
            fw = expected_fwhm_channels(e_ref, coeffs, L)
            # Another reported peak this close contaminates the simple window
            # measurement: the line is "blended" and left out of the chi^2.
            neighbours = [c for c in peak_channels if 0.5 < abs(c - ch) < (2.5 if g["obs_energy"] else 3.0) * fw]
            # The observed peak belongs to ANOTHER isotope (e.g. a weak 131I line under the
            # big 133Ba 81 keV peak): its area cannot be attributed to this isotope.
            owners = isotopes_by_energy.get(g["obs_energy"], []) if g["obs_energy"] is not None else []
            if owners and iso not in owners:
                neighbours = neighbours or [ch]
            m = measure_peak(spectrum, e_ref, coeffs, channel=ch, avoid_channels=peak_channels)
            x = float(sum(ln["intensity"] * eps(ln["ref_energy"]) for ln in g["members"]))
            shared = [o for o in isotopes_by_energy.get(g["obs_energy"], []) if o != iso]
            rows.append({
                "ref_keV": [round(ln["ref_energy"], 2) for ln in g["members"]],
                "intensity_pct": round(sum(ln["intensity"] for ln in g["members"]), 3),
                "observed_keV": g["obs_energy"],
                "detected": g["obs_energy"] is not None,
                "rel_efficiency": round(x / max(sum(ln["intensity"] for ln in g["members"]), 1e-12), 4),
                "blended": bool(neighbours),
                "net_area": round(m["net_area"], 1),
                "net_area_unc": round(m["net_area_unc"], 1),
                **({"shared_with": shared} if shared else {}),
            })
            N.append(m["net_area"])
            sN.append(m["net_area_unc"])
            X.append(x)

        N, sN, X = np.array(N), np.array(sN), np.array(X)
        detected = np.array([r["detected"] for r in rows])
        if len(rows) == 0 or not detected.any():
            continue
        usable = ~np.array([r["blended"] for r in rows])
        if not usable[detected].any():
            usable[:] = True  # nothing clean: fall back to using everything
        all_rows, rows = rows, [r for r, u in zip(rows, usable) if u]
        N, sN, X, detected = N[usable], sN[usable], X[usable], detected[usable]

        # Weighted LSQ for k with the systematic term; a few fixed-point iterations.
        k = max(np.sum(N[detected]) / max(np.sum(X[detected]), 1e-12), 1e-12)
        for _ in range(10):
            var = sN**2 + (rel_sys_unc * k * X) ** 2
            k_new = np.sum(N * X / var) / np.sum(X**2 / var)
            if k_new <= 0:
                break
            if abs(k_new - k) <= 1e-6 * k:
                k = k_new
                break
            k = k_new
        var = sN**2 + (rel_sys_unc * k * X) ** 2
        expected = k * X
        pulls = (N - expected) / np.sqrt(var)
        chi2 = float(np.sum(pulls**2))
        dof = len(rows) - 1

        for r, e, pull in zip(rows, expected, pulls):
            r["expected_area"] = round(float(e), 1)
            r["obs_over_expected"] = round(float(r["net_area"] / e), 3) if e > 0 else None
            r["pull_sigma"] = round(float(pull), 2)
        for r in all_rows:
            if r["blended"] and "expected_area" not in r:
                owners = [o for o in isotopes_by_energy.get(r["observed_keV"], []) if o != iso]
                r["note"] = (f"peak belongs to {', '.join(owners)} - not used in the score" if owners
                             else "blended with a neighbouring peak - not used in the score")

        missing = [r for r in rows if not r["detected"] and r["pull_sigma"] < -3.0]
        undetected_present = [r for r in rows if not r["detected"] and r["net_area"] > 3 * r["net_area_unc"]]

        if dof <= 0:
            score, verdict = None, "single line - intensity ratios cannot be tested"
        else:
            score = float(chi2_dist.sf(chi2, dof))
            if score >= p_consistent:
                verdict = "consistent"
            elif score >= p_inconsistent:
                verdict = "tension"
            else:
                verdict = "inconsistent"
        if missing:
            verdict += "; expected line(s) missing: " + ", ".join(
                f"{r['ref_keV'][0]:.1f} keV ({r['intensity_pct']:.3g}%)" for r in missing
            )
        if undetected_present:
            verdict += "; present in raw data but not reported by the peak finder: " + ", ".join(
                f"{r['ref_keV'][0]:.1f} keV" for r in undetected_present
            )

        report[iso] = {
            "verdict": verdict,
            "consistency_score": None if score is None else round(score, 4),
            "chi2": round(chi2, 2),
            "dof": dof,
            "scale_k": float(f"{k:.4g}"),
            "lines": all_rows,
        }
    return report


# ---------------------------------------------------------------------------
# Explicit counts <-> intensity translation
# ---------------------------------------------------------------------------
def observed_relative_intensities(spectrum, coeffs, lines, efficiency=None, calib_offset=0.0,
                                  peak_energies=None):
    """Translates measured peak counts into *relative* emission intensities.

    For every line j:   I_obs,j  ~  N_j / eps(E_j)
    where N_j is the background-subtracted net area measured on the raw channels
    and eps is the relative full-energy-peak efficiency. The result is scaled so
    that sum(I_obs) == sum(I_NuDat) over the lines, i.e. it is directly comparable
    to the NuDat intensities (%). Absolute activity / live time / solid angle
    cancel in the ratio, which is why only the *shape* of eps(E) is needed.

    Args:
        lines: list of (energy_keV, nudat_intensity_pct), or NuDat line dicts.
        efficiency: None (generic HPGe shape), callable eps(E), or (energies, effs).
    Returns:
        list of dicts: energy, nudat_intensity, net_area, net_area_unc,
        rel_efficiency, observed_intensity, observed_intensity_unc.
    """
    spectrum = np.asarray(spectrum, dtype=float)
    L = len(spectrum)
    eps = make_efficiency(efficiency)
    avoid = [energy_to_channel(e, coeffs, L) for e in (peak_energies or [])]
    rows = []
    for ln in lines:
        e, i = (float(ln["energy"]), float(ln["intensity"])) if isinstance(ln, dict) else map(float, ln)
        ch = int(round(energy_to_channel(e + calib_offset, coeffs, L)))
        m = measure_peak(spectrum, e, coeffs, channel=ch, avoid_channels=avoid)
        eff = float(eps(e))
        rows.append({"energy": e, "nudat_intensity": i, "net_area": m["net_area"],
                     "net_area_unc": m["net_area_unc"], "rel_efficiency": eff,
                     "raw": m["net_area"] / eff, "raw_unc": m["net_area_unc"] / eff})
    total_raw = sum(max(r["raw"], 0.0) for r in rows)
    scale = sum(r["nudat_intensity"] for r in rows) / total_raw if total_raw > 0 else 0.0
    for r in rows:
        r["observed_intensity"] = r.pop("raw") * scale
        r["observed_intensity_unc"] = r.pop("raw_unc") * scale
    return rows


def estimate_relative_efficiency(spectrum, coeffs, lines, calib_offset=0.0, peak_energies=None,
                                 degree=2, min_significance=5.0):
    """Builds a relative efficiency curve from a spectrum of a KNOWN multi-line
    source (e.g. 152Eu, 133Ba, 88Y): eps_j ~ N_j / I_j, fitted in log-log space
    with a polynomial of ``degree``.

    Returns (curve, points): ``curve`` is a callable eps(E) that can be passed as
    ``efficiency=`` everywhere; ``points`` = (energies, efficiencies) of the
    individual lines (also accepted as ``efficiency=``). Use only lines without
    strong true-coincidence summing for the best curve.
    """
    rows = observed_relative_intensities(spectrum, coeffs, lines, efficiency=lambda e: 1.0,
                                         calib_offset=calib_offset, peak_energies=peak_energies)
    good = [r for r in rows if r["net_area"] > min_significance * r["net_area_unc"] and r["nudat_intensity"] > 0]
    if len(good) < 2:
        raise ValueError("Need at least two significant lines to estimate an efficiency curve.")
    e = np.array([r["energy"] for r in good])
    eff = np.array([r["net_area"] / r["nudat_intensity"] for r in good])
    eff = eff / eff.max()
    deg = int(min(degree, len(good) - 1))
    w = np.array([r["net_area"] / r["net_area_unc"] for r in good])
    poly = np.polyfit(np.log(e), np.log(eff), deg, w=w)
    e_lo, e_hi = e.min(), e.max()

    def curve(energy_kev):
        x = np.log(np.clip(np.asarray(energy_kev, dtype=float), e_lo, e_hi))  # no wild extrapolation
        return np.exp(np.polyval(poly, x))

    return curve, (e, eff)
