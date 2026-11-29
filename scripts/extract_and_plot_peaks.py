import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import plot
from utils.spectrum_analysis import (
    INTENSITY_KEY,
    PEAK_SAVERS,
    extract_isotopes,
    load_isotope_dict,
    load_peaks,
    resolve_calibration,
)
from utils.spectrum_analysis.viewer import make_spectrum_viewer

DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results" / "extracted_peaks"
DEFAULT_NUDAT_PATH = PROJECT_ROOT / "data" / "nudat_gamma.json"

def load_spectrum_txt(txt_path: Path) -> np.ndarray:
    """Loads a 1D counts array from a tab-separated 'Channel\\tCounts' .txt file."""
    data = np.loadtxt(txt_path, delimiter="\t", skiprows=1, dtype=float)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(
            f"Expected 2 columns (Channel, Counts) in {txt_path}, got shape {data.shape}"
        )

    channels = data[:, 0].astype(int)
    counts = data[:, 1]

    if np.array_equal(channels, np.arange(len(channels))):
        return counts

    spectrum = np.zeros(int(channels.max()) + 1, dtype=float)
    spectrum[channels] = counts
    return spectrum


def load_calib_coeffs_txt(coeff_path: Path) -> np.ndarray:
    """Loads polynomial calibration coefficients from a 'c0: <val>' style .txt file."""
    coeffs_by_idx = {}
    pattern = re.compile(r"^c(\d+)\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)$")

    with open(coeff_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            match = pattern.match(stripped)
            if match:
                coeffs_by_idx[int(match.group(1))] = float(match.group(2))

    if not coeffs_by_idx:
        raise ValueError(f"No calibration coefficients (c0, c1, ...) found in: {coeff_path}")

    return np.array([coeffs_by_idx[i] for i in sorted(coeffs_by_idx)], dtype=float)


def resolve_coeff_path(spectrum_path: Path, explicit_coeff_file: str | None) -> Path | None:
    """Finds the calibration coefficient file explicitly or by mapping spectra_txt -> coeff_txt."""
    if explicit_coeff_file is not None:
        p = Path(explicit_coeff_file)
        if not p.is_absolute() and not p.exists():
            p = PROJECT_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Calibration coefficient file not found: {p}")
        return p

    parts = list(spectrum_path.parts)
    if "spectra_txt" in parts:
        idx = parts.index("spectra_txt")
        parts[idx] = "coeff_txt"
        inferred = Path(*parts)
        if inferred.exists():
            return inferred

    return None

def resolve_nudat_path(explicit_nudat_file: str | None = None) -> Path:
    """Resolves the NuDat gamma JSON path, defaulting to data/nudat_gamma.json."""
    
    path = Path(explicit_nudat_file) if explicit_nudat_file is not None else DEFAULT_NUDAT_PATH
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"NuDat JSON file not found: {path}")

    return path


def main():
    parser = argparse.ArgumentParser(
        description="Extract gamma photopeaks, identify isotopes, explain secondary peaks and plot a .txt spectrum."
    )
    parser.add_argument(
        "spectrum_file",
        type=str,
        nargs="?",
        default="data/BAQ/spectra_txt/Y88-CMI2020-5cm-150321-50.txt",
        help="Path to the input .txt spectrum file.",
    )
    parser.add_argument("--coeff-file", type=str, default=None,
                        help="Path to calibration coeff .txt file (auto-detected from coeff_txt/ if omitted).")
    parser.add_argument("--nudat-file", type=str, default=None,
                        help="Path to nudat_gamma.json (auto-detected if omitted).")
    parser.add_argument("--calib-coeffs", type=float, nargs="+", default=None,
                        help="Manual calibration coefficients override.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: results/extracted_peaks/<spectrum name>/<method>/).")
    parser.add_argument("--bounds-path", type=str, default=None,
                        help="Only if the calibration coefficients are min-max normalised.")
    parser.add_argument("--method", choices=sorted(PEAK_SAVERS), default="savgol",
                        help="savgol = extract_gamma_peaks, smoothed = extract_gamma_peaks_smoothed (Mariscotti).")
    # savgol version
    parser.add_argument("--min-prominence", type=float, default=3.5, help="[savgol] Prominence in Anscombe units.")
    parser.add_argument("--window-len", type=int, default=13, help="[savgol] Savitzky-Golay window (~1.5 x FWHM).")
    # smoothed version
    parser.add_argument("--fwhm", type=float, default=8.0, help="[smoothed] Estimated FWHM in channels.")
    parser.add_argument("--confidence-factor", type=float, default=3.5, help="[smoothed] Significance f.")
    parser.add_argument("--smoothing-iterations", type=int, default=5, help="[smoothed] Boxcar passes z.")
    parser.add_argument("--extract-min-energy", type=float, default=0.0,
                        help="[smoothed] Discriminator for peak extraction (keV).")
    # both
    parser.add_argument("--min-distance", type=int, default=20, help="Minimum peak separation (channels).")
    # isotope identification
    parser.add_argument("--min-energy", type=float, default=40.0, help="Minimum energy for isotope matching (keV).")
    parser.add_argument("--intensity-threshold", type=float, default=10.0,
                        help="Minimum NuDat intensity (%%) threshold T for isotope matching.")
    parser.add_argument("--energy-tol", type=float, default=1.5, help="Energy matching tolerance in keV.")
    parser.add_argument("--allow-partial-lines", action="store_true",
                        help="Allow isotope match even if weaker lines above T are not all detected.")
    parser.add_argument("--no-secondary", action="store_true", help="Skip the secondary-peak explanations.")
    parser.add_argument("--no-intensity-check", action="store_true", help="Skip the intensity-consistency metric.")
    parser.add_argument("--no-exclusive", action="store_true",
                        help="Allow one peak to be assigned to several isotopes (old behaviour).")
    parser.add_argument("--sample-age-days", type=float, default=None,
                        help="Time from production / reference date to measurement (days). Isotopes are "
                             "weighted by the decay factor f = 2^(-t/T1/2).")
    parser.add_argument("--typical-delay-days", type=float, default=1.0,
                        help="Soft half-life prior when the sample age is unknown (days).")
    parser.add_argument("--gui", action="store_true", help="Open the interactive zoomable viewer when done.")
    parser.add_argument("--no-viewer", action="store_true", help="Do not write the interactive viewer.")
    parser.add_argument("--missed-sigma", type=float, default=3.0,
                        help="Significance (raw counts) for 'possible missed peak' markers in the viewer.")
    parser.add_argument("--viewer-cdn", action="store_true",
                        help="Load plotly.js from the internet (small file) instead of embedding it (~4 MB).")
    args = parser.parse_args()

    input_path = Path(args.spectrum_file)
    if not input_path.is_absolute() and not input_path.exists():
        input_path = PROJECT_ROOT / input_path
    if not input_path.exists():
        raise FileNotFoundError(f"Spectrum file not found: {input_path}")

    stem = input_path.stem
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_RESULTS_ROOT / stem / args.method
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load spectrum
    spectrum = load_spectrum_txt(input_path) # (L,)
    spectra_batch = spectrum[np.newaxis, :]  # (1,L)

    # 2. Load calibration coefficients
    calib_coeffs = None
    if args.calib_coeffs is not None:
        calib_coeffs = np.asarray(args.calib_coeffs, dtype=float)[np.newaxis, :]
    else:
        coeff_path = resolve_coeff_path(input_path, args.coeff_file)
        if coeff_path is not None:
            coeffs_1d = load_calib_coeffs_txt(coeff_path)
            calib_coeffs = coeffs_1d[np.newaxis, :]
            print(f"Loaded calibration coefficients from {coeff_path}: {coeffs_1d}")
        else:
            print("No calibration file found; running in Channel space.")

    # 3. Load NuDat gamma database
    nudat_path = resolve_nudat_path(args.nudat_file)
    nudat_db = load_isotope_dict(nudat_path) if nudat_path is not None else None
    if nudat_path is not None:
        print(f"Loaded NuDat database from {nudat_path}")
    else:
        print("nudat_gamma.json not found; skipping isotope identification.")

    if args.method == "savgol":
        peak_kwargs = dict(
            min_prominence=args.min_prominence,
            min_distance=args.min_distance,
            window_len=args.window_len,
        )
    else:
        peak_kwargs = dict(
            confidence_factor=args.confidence_factor,
            fwhm=args.fwhm,
            smoothing_iterations=args.smoothing_iterations,
            min_distance=args.min_distance,
            min_energy=args.extract_min_energy,
        )

    # 4. Extract peaks and save them as one .txt report
    peaks_txt_path = output_dir / f"{stem}_peaks.txt"
    PEAK_SAVERS[args.method](
        spectra_batch,
        save_dir=str(output_dir),
        calib_coeffs=calib_coeffs,
        bounds_path=args.bounds_path,
        filename=peaks_txt_path.name,
        **peak_kwargs,
    )

    # 5. Identify isotopes, explain leftover peaks, check intensities
    if nudat_db is not None and calib_coeffs is not None:
        isotope_dict = extract_isotopes(
            peaks_txt_path,
            nudat_db,
            intensity_threshold=args.intensity_threshold,
            energy_tol=args.energy_tol,
            min_energy=args.min_energy,
            require_all=not args.allow_partial_lines,
            spectra=spectra_batch,
            calib_coeffs=calib_coeffs,
            bounds_path=args.bounds_path,
            annotate_secondary=not args.no_secondary,
            check_intensities=not args.no_intensity_check,
            exclusive_assignment=not args.no_exclusive,
            decay_time_s=None if args.sample_age_days is None else args.sample_age_days * 86400.0,
            typical_delay_s=args.typical_delay_days * 86400.0,
        )
    else:
        isotope_dict = {}

    iso_json_path = output_dir / f"{stem}_isotopes.json"
    with open(iso_json_path, "w", encoding="utf-8") as jf:
        json.dump(isotope_dict, jf, indent=2)

    summary = {k: v for k, v in isotope_dict.items() if k != INTENSITY_KEY}
    print("Extracted Isotopes:", json.dumps(summary, indent=2))
    for iso, rep in isotope_dict.get(INTENSITY_KEY, {}).items():
        print(f"Intensity check {iso}: {rep['verdict']} (score={rep['consistency_score']})")

    # 6. Plot and save spectrum with energy annotations
    plot.plot_and_save_spectra(
        spectra_batch,
        str(output_dir),
        stem,
        calib_coeffs=calib_coeffs,
        detect_peaks=True,
        peak_method=args.method,
        bounds_path=args.bounds_path,
        **peak_kwargs,
    )

    default_plot = output_dir / "spectrum_001.png"
    if default_plot.exists():
        default_plot.replace(output_dir / f"{stem}_spectrum.png")
        
    # 7. Interactive, zoomable viewer
    if not args.no_viewer:
        try:
            viewer_path = make_spectrum_viewer(
                spectrum,
                resolve_calibration(calib_coeffs[0], args.bounds_path) if calib_coeffs is not None else None,
                load_peaks(peaks_txt_path).get(1, []),
                result=isotope_dict,
                nudat_db=nudat_db,
                save_path=output_dir / f"{stem}_viewer.html",
                title=stem,
                method=args.method,
                peak_kwargs=peak_kwargs,
                energy_tol=args.energy_tol,
                min_energy=args.min_energy,
                offline=not args.viewer_cdn,
                min_candidate_sigma=args.missed_sigma,
                open_browser=args.gui,
            )
            print(f"Interactive viewer: {viewer_path}")
        except ImportError as exc:
            print(f"Skipping interactive viewer: {exc}")

    print(f"All outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
