"""Isotope identification against the NuDat gamma-line database."""

import json
from pathlib import Path
from typing import Union

import numpy as np

from .calibration import resolve_calibration
from .intensity_check import check_intensity_consistency
from .peak_io import load_peaks
from .assignment import resolve_peak_assignments, robust_calibration_offset
from .secondary_peaks import annotate_secondary_peaks

UNASSIGNED_KEY = "doesn't belong to any isotopes"
SECONDARY_KEY = "secondary_peaks"
INTENSITY_KEY = "intensity_consistency"
ASSIGNMENT_KEY = "peak_assignment"


def load_isotope_dict(nudat_path):
    """Loads nudat_gamma.json."""
    with open(nudat_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _match_isotope_lines(
    energies: list[float],
    nudat_db: dict[str, list[dict]],
    intensity_threshold: float,
    energy_tol: float,
    min_energy: float,
    require_all: bool,
) -> dict[str, list[dict]]:
    """Line-level matching: {iso: [{ref_energy, intensity, obs_energy}, ...]}."""
    valid_peaks = [e for e in energies if e >= min_energy]
    matches: dict[str, list[dict]] = {}

    for isotope, gamma_lines in nudat_db.items():
        if not gamma_lines:
            continue
        ref_lines = []
        for line in gamma_lines:
            raw_energy, raw_intensity = line.get("energy"), line.get("intensity")
            if raw_energy is None or raw_intensity is None:
                continue
            e, i = float(raw_energy), float(raw_intensity)
            if i >= intensity_threshold and e >= min_energy:
                ref_lines.append((e, i))
        if not ref_lines:
            continue

        line_hits = [
            (e, i, [obs for obs in valid_peaks if abs(obs - e) <= energy_tol])
            for e, i in ref_lines
        ]
        hit_flags = [len(h) > 0 for _, _, h in line_hits]
        if (all(hit_flags) if require_all else any(hit_flags)):
            matches[isotope] = [
                {"ref_energy": e, "intensity": i, "obs_energy": obs}
                for e, i, hits in line_hits
                for obs in hits
            ]
    return matches


match_isotope_lines = _match_isotope_lines  # public name


def _match_sample_isotopes(
    energies: list[float],
    nudat_db: dict[str, list[dict]],
    intensity_threshold: float,
    energy_tol: float,
    min_energy: float,
    require_all: bool,
) -> dict[str, list[float]]:
    """Matches a single spectrum's peak energies (keV) against NuDat gamma lines.
    Returns {iso: [matched energies], "doesn't belong to any isotopes": [...]}."""
    matches = _match_isotope_lines(
        energies, nudat_db, intensity_threshold, energy_tol, min_energy, require_all
    )
    result = {iso: sorted({m["obs_energy"] for m in lines}) for iso, lines in matches.items()}
    assigned = {e for v in result.values() for e in v}
    result[UNASSIGNED_KEY] = [e for e in energies if e not in assigned]
    return result


def _pick(batch, idx):
    """Selects sample ``idx`` from a 1D (shared) or 2D (per-sample) array, or None."""
    if batch is None:
        return None
    arr = np.asarray(batch, dtype=float)
    return arr[idx] if arr.ndim > 1 else arr


def identify_isotope_lines(
    energies,
    nudat_db,
    intensity_threshold=10.0,
    energy_tol=1.5,
    min_energy=40.0,
    require_all=True,
    spectrum=None,
    coeffs=None,
    check_intensities=True,
    efficiency=None,
    rel_sys_unc=0.2,
    intensity_check_min_line=1.0,
    exclusive_assignment=True,
    decay_time_s=None,
    typical_delay_s=86400.0,
    weak_line_floor=0.1,
):
    """Matching pipeline for ONE spectrum, shared by ``extract_isotopes`` and the metrics.

    1. library match (every isotope with all lines >= T present)
    2. calibration offset from multi-line isotopes
    3. intensity check of the raw matches (used as a prior)
    4. exclusive peak -> isotope assignment (half-life, support, weak lines, decay chains)
    5. intensity check of the final assignment

    Returns dict: isotope_lines, intensity_report, assignment_notes, priors, calib_offset.
    """
    isotope_lines = _match_isotope_lines(energies, nudat_db, intensity_threshold, energy_tol, min_energy, require_all)
    offset = robust_calibration_offset(isotope_lines)
    can_check = check_intensities and spectrum is not None and coeffs is not None

    def intensity(lines):
        if not (can_check and lines):
            return None
        by_energy = {}
        for iso, ls in lines.items():
            for m in ls:
                by_energy.setdefault(m["obs_energy"], []).append(iso)
        return check_intensity_consistency(
            spectrum, coeffs, lines, nudat_db=nudat_db, isotopes_by_energy=by_energy, calib_offset=offset,
            efficiency=efficiency, rel_sys_unc=rel_sys_unc,
            min_line_intensity=min(intensity_check_min_line, intensity_threshold), min_energy=min_energy,
            peak_energies=energies, energy_tol=energy_tol,
        )

    report = intensity(isotope_lines)
    notes, priors = {}, {}
    if exclusive_assignment and isotope_lines:
        isotope_lines, notes, priors = resolve_peak_assignments(
            energies, nudat_db, isotope_lines, intensity_threshold=intensity_threshold, energy_tol=energy_tol,
            min_energy=min_energy, require_all=require_all, calib_offset=offset, intensity_report=report,
            decay_time_s=decay_time_s, typical_delay_s=typical_delay_s, weak_line_floor=weak_line_floor,
            spectrum=spectrum, coeffs=coeffs, efficiency=efficiency,
        )
        report = intensity(isotope_lines)
    return {"isotope_lines": isotope_lines, "intensity_report": report, "assignment_notes": notes,
            "priors": priors, "calib_offset": offset}


def extract_isotopes(
    peak_list: Union[str, Path, list, dict],
    nudat_path: Union[str, Path, dict],
    intensity_threshold: float = 10.0,
    energy_tol: float = 1.5,
    min_energy: float = 40.0,
    require_all: bool = True,
    spectra=None,
    calib_coeffs=None,
    bounds_path=None,
    annotate_secondary: bool = True,
    check_intensities: bool = True,
    efficiency=None,
    rel_sys_unc: float = 0.2,
    intensity_check_min_line: float = 1.0,
    exclusive_assignment: bool = True,
    decay_time_s=None,
    typical_delay_s: float = 86400.0,
    weak_line_floor: float = 0.1,
) -> dict:
    """
    Identifies isotopes from extracted gamma photopeaks using a NuDat JSON database,
    resolves contested peaks, explains the leftover peaks, and checks intensity consistency.

    Args:
        peak_list: Peaks .txt report (from ``save_extracted_peaks_to_files*``), a legacy
                   CSV, raw text, a DataFrame, a list of row dicts, or an
                   ``extract_gamma_peaks*`` result dict.
        nudat_path: Path to nudat_gamma.json or an already-loaded NuDat dictionary.
        intensity_threshold: Minimum NuDat gamma intensity (%) for candidate lines.
        energy_tol: Energy matching tolerance in keV.
        min_energy: Minimum gamma energy (keV) considered during matching.
        require_all: If True every line above the threshold must be detected.
        spectra: Optional raw counts - one 1D spectrum, or a 2D batch aligned with
                 the sample ids. Enables width/significance/threshold checks and
                 the intensity-consistency metric.
        calib_coeffs: Calibration for ``spectra`` (1D shared or 2D per sample).
        bounds_path: Only if ``calib_coeffs`` are min-max normalised.
        annotate_secondary: Explain unassigned peaks (escape, annihilation, sums, ...).
        check_intensities: Run ``check_intensity_consistency`` (needs spectra + calibration).
        efficiency / rel_sys_unc: Passed to ``check_intensity_consistency``.
        intensity_check_min_line: NuDat lines down to this intensity (%) are included in
            the intensity check (an expected-but-missing line lowers the score).
        exclusive_assignment: One peak -> one isotope (see ``assignment.py``).
        decay_time_s: Sample age (production / reference date -> measurement) in seconds,
            if known; isotopes are then weighted by f = 2^(-t/T1/2).
        typical_delay_s: Used instead of the sample age when it is unknown (default 1 day).
        weak_line_floor: Weakest NuDat line (%) of an established isotope that may claim a peak.

    Returns (single sample; multi-sample results are keyed by sample id):
        {
          <isotope>: [assigned energies],
          "peak_assignment": {"<energy>": "Assigned to 133Ba [...]; rejected: 47Sc, 123I"},
          "secondary_peaks": {"<energy>": ["[supported] Double escape (DEP): ...", ...]},
          "doesn't belong to any isotopes": [energies with no explanation],
          "intensity_consistency": {<isotope>: {verdict, consistency_score, ...}},
        }
    """
    nudat_db = nudat_path if isinstance(nudat_path, dict) else load_isotope_dict(nudat_path)
    peaks_by_sample = load_peaks(peak_list)

    results = {}
    for sample_id, peaks in peaks_by_sample.items():
        energies = [p["energy"] for p in peaks]
        spectrum = _pick(spectra, sample_id - 1)
        coeffs = resolve_calibration(_pick(calib_coeffs, sample_id - 1), bounds_path)

        ident = identify_isotope_lines(
            energies, nudat_db, intensity_threshold=intensity_threshold, energy_tol=energy_tol,
            min_energy=min_energy, require_all=require_all, spectrum=spectrum, coeffs=coeffs,
            check_intensities=check_intensities, efficiency=efficiency, rel_sys_unc=rel_sys_unc,
            intensity_check_min_line=intensity_check_min_line, exclusive_assignment=exclusive_assignment,
            decay_time_s=decay_time_s, typical_delay_s=typical_delay_s, weak_line_floor=weak_line_floor,
        )
        isotope_lines, intensity_report = ident["isotope_lines"], ident["intensity_report"]
        result = {
            iso: sorted({m["obs_energy"] for m in lines}) for iso, lines in isotope_lines.items()
        }
        assigned = {e for v in result.values() for e in v}
        if ident["assignment_notes"]:
            result[ASSIGNMENT_KEY] = {f"{e:.2f}": t for e, t in sorted(ident["assignment_notes"].items())}

        # Isotopes the intensity check rejects are not trusted as parent lines
        # when explaining the remaining peaks.
        doubtful = {
            iso for iso, rep in (intensity_report or {}).items()
            if rep["verdict"].startswith("inconsistent")
        }

        if annotate_secondary:
            notes, unexplained, _ = annotate_secondary_peaks(
                peaks,
                isotope_lines,
                nudat_db=nudat_db,
                spectrum=spectrum,
                coeffs=coeffs,
                energy_tol=energy_tol,
                doubtful_isotopes=doubtful,
            )
            result[SECONDARY_KEY] = {f"{e:.2f}": v for e, v in sorted(notes.items())}
            result[UNASSIGNED_KEY] = unexplained
        else:
            result[UNASSIGNED_KEY] = [e for e in energies if e not in assigned]

        if intensity_report is not None:
            result[INTENSITY_KEY] = intensity_report
        results[sample_id] = result

    if len(results) == 1:
        return next(iter(results.values()))
    return results
