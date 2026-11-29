"""Gamma-spectrum analysis: peak extraction, isotope identification,
secondary-peak explanation and intensity-consistency checks.

Typical use:
    from utils.spectrum_analysis import (
        extract_gamma_peaks, extract_gamma_peaks_smoothed,
        save_extracted_peaks_to_files, save_extracted_peaks_to_files_smoothed,
        extract_isotopes, load_isotope_dict,
    )
"""

from .calibration import (
    compute_energies,
    normalize_coeffs,
    resolve_calibration,
    unnormalize_coeffs,
)
from .intensity_check import (
    check_intensity_consistency,
    estimate_relative_efficiency,
    observed_relative_intensities,
)
from .assignment import (
    decay_factor,
    load_half_lives,
    pretty_isotope_name,
    resolve_peak_assignments,
    robust_calibration_offset,
    time_factor,
)
from .isotope_identification import (
    ASSIGNMENT_KEY,
    INTENSITY_KEY,
    SECONDARY_KEY,
    UNASSIGNED_KEY,
    extract_isotopes,
    identify_isotope_lines,
    load_isotope_dict,
    match_isotope_lines,
)
from .peak_extraction import (
    PEAK_EXTRACTORS,
    extract_gamma_peaks,
    extract_gamma_peaks_smoothed,
    gaussian,
    get_peak_extractor,
)
from .peak_metrics import default_relative_efficiency, make_efficiency
from .peak_io import (
    load_peaks,
    save_extracted_peaks_to_files,
    save_extracted_peaks_to_files_smoothed,
)
from .secondary_peaks import (
    ALL_CHECKS,
    annotate_secondary_peaks,
    estimate_calibration_offset,
    check_annihilation,
    check_background_activation,
    check_backscatter,
    check_compton_edge,
    check_double_escape,
    check_fluorescence,
    check_gamma_xray_sum,
    check_random_sum,
    check_single_escape,
    check_statistical_fluctuation,
    check_threshold_artifact,
    check_true_coincidence_sum,
    check_weak_line_of_identified_isotope,
    check_xray_escape,
)

PEAK_SAVERS = {
    "savgol": save_extracted_peaks_to_files,
    "smoothed": save_extracted_peaks_to_files_smoothed,
}
